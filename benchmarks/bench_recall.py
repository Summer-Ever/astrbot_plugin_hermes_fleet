#!/usr/bin/env python3
"""召回质量 × 对话质量评测（角色扮演场景，常驻记忆为底、召回为添头）。

## 前提

真实产品里，稳定的信息（称呼、人设、用户画像、偏好忌讳、关系、风格、避雷）
都在**常驻记忆**里，每轮直接拼进 prompt；召回归档记忆只是**添头**，
负责「上周的事」「一起经历过的细节」「最近的情绪」。

所以这里分两层测：

1. **召回层**：只看「该翻的翻到没有、不该翻的翻出来没有」；
2. **对话层**：把常驻 + 该档召回的文本一起喂给真模型，看回复像不像
   记得这个人、有没有硬塞旧事、有没有叫错人。

## query 为什么是数组

真实链路里检索词不是用户原话，而是模型调 `search_memory` 时自己写的一两个
关键词。数组第 1 个是首猜，后面是没命中后的换词——首猜命中才是用户感知到的。

## 用法

    python benchmarks/bench_recall.py                     # 0.35~0.70 扫一遍 + 对话评测
    python benchmarks/bench_recall.py --no-dialog          # 只测召回
    python benchmarks/bench_recall.py --sweep 0.35:0.60:0.05
    python benchmarks/bench_recall.py --dialog-limit 6

对话评测会自动读 AstrBot 已配置的模型（`cmd_config.json` 里的提供商），
密钥只在内存里用，不写进报告。
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.request
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PKG = os.path.join(ROOT, "packages")
for _name in sorted(os.listdir(_PKG)):
    _src = os.path.join(_PKG, _name, "src")
    if os.path.isdir(_src) and _src not in sys.path:
        sys.path.insert(0, _src)

import hermes_fleet.service as service_mod  # noqa: E402
from hermes_contracts import Memory, MemoryId, MemoryScope, Visibility  # noqa: E402
from hermes_fleet import BotRegistry, MemoryService  # noqa: E402
from hermes_fleet.local_embed import (  # noqa: E402
    LOCAL_MODEL_DIM, LOCAL_MODEL_NAME, LocalEmbedManager, LocalEmbedError,
)
from hermes_fleet.registry import bot_id_of  # noqa: E402
from hermes_fleet.vector import VectorGlue, VectorSettings  # noqa: E402

DEFAULT_DATA_DIR = os.path.expanduser(
    "~/.astrbot/data/plugin_data/astrbot_plugin_hermes_fleet")
DEFAULT_CASES = os.path.join(ROOT, "benchmarks", "recall", "cases.jsonl")
DEFAULT_PERSONAS = os.path.join(ROOT, "benchmarks", "recall", "personas.json")
DEFAULT_CMD_CONFIG = os.path.expanduser("~/.astrbot/data/cmd_config.json")


# ------------------------------------------------------------------ 命中捕获

@contextmanager
def _capture_hits():
    """在 render 之前截住精排结果（render 会按 kind 分组，顺序会失真）。"""
    box: list[list] = []
    original = service_mod.render

    def spy(hits, *args, **kwargs):
        box.append(list(hits))
        return original(hits, *args, **kwargs)

    service_mod.render = spy
    try:
        yield box
    finally:
        service_mod.render = original


# ------------------------------------------------------------------ 模型来源

def _health(port: int, timeout: float = 0.8) -> bool:
    try:
        with urllib.request.urlopen(
                f"http://127.0.0.1:{int(port)}/health", timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def _running_local_port(data_dir: str) -> int:
    path = os.path.join(data_dir, "local_embed", "server.json")
    try:
        with open(path, encoding="utf-8") as fp:
            port = int(json.load(fp).get("port") or 0)
    except (OSError, ValueError, json.JSONDecodeError):
        return 0
    return port if port and _health(port) else 0


def _resolve_embed(args):
    """返回 (settings, manager)。manager 非空表示用完要停。"""
    common = dict(dim=args.dim or LOCAL_MODEL_DIM,
                  min_score=args.min_score,
                  query_timeout_s=args.timeout, batch_size=16)
    if args.base_url:
        return VectorSettings(provider="api", base_url=args.base_url,
                              model=args.model or LOCAL_MODEL_NAME, **common), None

    port = _running_local_port(args.data_dir)
    if port:
        print(f"[embed] 复用正在运行的 llama-server（127.0.0.1:{port}）")
        return VectorSettings(provider="api",
                              base_url=f"http://127.0.0.1:{port}/v1",
                              model=LOCAL_MODEL_NAME, **common), None

    manager = LocalEmbedManager(args.data_dir, log=lambda m: print("  " + m))
    if not manager.installed:
        raise SystemExit("本机向量模型还没下载，先在插件「向量模型」页点「下载并启动」")
    print("[embed] 启动本机模型…")
    if not manager.ensure_ready(120):
        raise SystemExit("本机向量模型没能就绪，看看插件「向量模型」页的日志")
    return VectorSettings(provider="local", **common), manager


class LLM:
    """够用的 OpenAI 兼容客户端：只发 chat/completions，不引依赖。"""

    def __init__(self, base_url: str, api_key, model: str,
                 proxy: str = "", timeout: float = 90) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        if not isinstance(api_key, str):  # AstrBot 的 key 可能是轮换列表
            api_key = next((k for k in api_key or [] if isinstance(k, str) and k), "")
        self.key = api_key
        self.model = model
        self.timeout = timeout
        handlers = []
        if proxy:
            handlers.append(urllib.request.ProxyHandler(
                {"http": proxy, "https": proxy}))
        else:
            handlers.append(urllib.request.ProxyHandler({}))  # 不吃系统代理
        self.opener = urllib.request.build_opener(*handlers)

    def chat(self, messages: list[dict], temperature: float = 0.8,
             max_tokens: int = 220) -> str:
        body = json.dumps({
            "model": self.model, "messages": messages,
            "temperature": temperature, "max_tokens": max_tokens,
        }, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(self.url, data=body, method="POST", headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.key}",
        })
        with self.opener.open(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return (data["choices"][0]["message"]["content"] or "").strip()


def _resolve_llm(args, data_dir: str) -> LLM:
    """从 AstrBot 配置里挑一个能用的聊天模型。密钥只在内存里。"""
    if args.llm_base_url:
        return LLM(args.llm_base_url, args.llm_key, args.llm_model)
    with open(args.llm_config, encoding="utf-8-sig") as fp:
        cfg = json.load(fp)
    sources = {s.get("id"): s for s in cfg.get("provider_sources") or []}
    providers = [p for p in cfg.get("provider") or [] if p.get("enable")]
    order = [args.llm_provider] if args.llm_provider else []
    order += [p.get("provider_source_id") for p in providers]
    for pid in order:
        source = sources.get(pid)
        if not source or not source.get("enable") or not source.get("key"):
            continue
        model = args.llm_model or next(
            (p.get("model") for p in providers
             if p.get("provider_source_id") == pid), "")
        if not model:
            continue
        print(f"[llm] 用 {pid} / {model} 做对话评测")
        return LLM(source.get("api_base") or "", source["key"], model,
                   proxy=source.get("proxy") or "")
    raise SystemExit("没找到可用的聊天模型，可以用 --no-dialog 只测召回")


# ------------------------------------------------------------------ 落库

async def _seed(reg: BotRegistry, case: dict) -> list[int]:
    now = time.time()
    made: list[int] = []
    for i, item in enumerate(case.get("seed") or []):
        pid = str(item.get("bot") or case["bot"])
        db = reg.get(pid)
        vis = str(item.get("visibility")
                  or ("group" if case["is_group"] else "private"))
        group = str(item.get("group", case["group"] if vis == "group" else ""))
        memory = Memory(
            id=MemoryId(0), bot_id=bot_id_of(pid), content=str(item["text"]),
            scope=MemoryScope.USER,
            visibility=Visibility.GROUP if vis == "group" else Visibility.PRIVATE,
            owner_id=str(item.get("owner") or case["owner"]),
            group_id=group, kind=str(item.get("kind") or "fact"),
            source="bench", ts=now - float(item.get("days_ago") or 0) * 86400 - i,
        )
        saved = await db.memories.add(memory)
        made.append(int(saved.id))
    return made


async def _index(glue: VectorGlue, case: dict) -> dict:
    bots = {str(s.get("bot") or case["bot"]) for s in case.get("seed") or []}
    bots.add(str(case["bot"]))
    return {pid: await glue.sync_bot(pid) for pid in sorted(bots)}


# ------------------------------------------------------------------ 判分

def _judge_recall(case: dict, ids_at: list[list[int]], seed_ids: list[int]) -> dict:
    gold = {seed_ids[i] for i in case.get("gold") or [] if i < len(seed_ids)}
    must = {seed_ids[i] for i in case.get("must_not") or [] if i < len(seed_ids)}
    top1 = case.get("top1")
    top1_id = seed_ids[top1] if isinstance(top1, int) and 0 <= top1 < len(seed_ids) else None

    first = ids_at[0] if ids_at else []
    union = [mid for one in ids_at for mid in one]
    must_hits = sorted(must & set(union))
    expect_empty = bool(case.get("expect_empty"))

    if expect_empty:
        first_ok = not first and not (must & set(first))
        final_ok = not union and not must_hits
    else:
        first_ok = bool(gold & set(first))
        final_ok = bool(gold & set(union))

    top1_pos = 0
    if top1_id is not None:
        try:
            top1_pos = first.index(top1_id) + 1
        except ValueError:
            top1_pos = 0

    return {
        "first_hit": first_ok, "final_hit": final_ok,
        "gold_all": bool(gold) and gold <= set(union),
        "must_hits": must_hits, "expect_empty": expect_empty,
        "empty_leak": bool(expect_empty and union),
        "top1_pos": top1_pos, "returned": len(first),
    }


def _prepare(rows: list[dict], cases: list[dict]) -> list[dict]:
    index = {c["id"]: c for c in cases}
    for row in rows:
        case = index.get(row["id"], {})
        row["_has_top1"] = isinstance(case.get("top1"), int)
        row["_has_gold"] = bool(case.get("gold"))
    return rows


def _metrics(rows: list[dict]) -> dict:
    if not rows:
        return {}
    scored = [r for r in rows if not r.get("error")]
    ranked = [r for r in scored if r.get("_has_top1")]
    covered = [r for r in scored if r.get("_has_gold") and not r["expect_empty"]]
    return {
        "n": len(rows), "errors": len(rows) - len(scored),
        "first": sum(r["first_hit"] for r in scored) / max(1, len(scored)),
        "final": sum(r["final_hit"] for r in scored) / max(1, len(scored)),
        "all": (sum(r["gold_all"] for r in covered) / len(covered)
                if covered else 0.0),
        "leak": sum(bool(r["must_hits"]) for r in scored),
        "empty_leak": sum(r["empty_leak"] for r in scored),
        "mrr": (sum(1 / r["top1_pos"] for r in ranked if r["top1_pos"])
                / len(ranked) if ranked else 0.0),
        "n_ranked": len(ranked), "n_covered": len(covered),
        "chars": round(sum(r["chars"] for r in scored) / max(1, len(scored))),
        "ms": round(sum(r["ms"] for r in scored) / max(1, len(scored)), 1),
    }


# ------------------------------------------------------------------ 跑一档召回

async def _run_recall(cases: list[dict], mode: str, args, embed,
                      min_score: float | None = None) -> list[dict]:
    settings, manager = embed
    if min_score is not None:
        settings = replace(settings, min_score=min_score)
    rows: list[dict] = []
    for case in cases:
        tmp = tempfile.mkdtemp(prefix="recall-bench-")
        reg = BotRegistry(tmp)
        glue = None
        try:
            overrides = dict(case.get("overrides") or {})
            if mode == "vector":
                glue = VectorGlue(reg, settings, local=manager, log=lambda _m: None)
            svc = MemoryService(reg, recall_k=args.k, recall_mode=mode,
                                vector_recall=glue,
                                overrides_of=lambda _pid: overrides)
            seed_ids = await _seed(reg, case)
            if glue is not None:
                await _index(glue, case)
            scene = await svc.scene(str(case["bot"]), str(case["owner"]),
                                    str(case.get("group") or ""),
                                    is_group=bool(case.get("is_group")))
            ids_at, texts, elapsed = [], [], []
            for query in case["queries"]:
                started = time.perf_counter()
                with _capture_hits() as box:
                    text = await svc.search(scene, str(query))
                elapsed.append((time.perf_counter() - started) * 1000)
                ids_at.append([int(h.memory.id) for h in (box[0] if box else [])])
                texts.append(text)
            rows.append({
                "id": case["id"], "cat": case["cat"],
                **_judge_recall(case, ids_at, seed_ids),
                "chars": len(texts[0]) if texts else 0,
                "ms": round(sum(elapsed), 1), "queries": case["queries"],
                "ids_at": ids_at, "text": texts[0] if texts else "",
            })
        except Exception as exc:  # noqa: BLE001
            rows.append({
                "id": case.get("id", "?"), "cat": case.get("cat", "?"),
                "error": repr(exc), "first_hit": False, "final_hit": False,
                "gold_all": False, "must_hits": [], "expect_empty": False,
                "empty_leak": False, "top1_pos": 0, "returned": 0,
                "chars": 0, "ms": 0.0, "queries": case.get("queries") or [],
                "ids_at": [], "text": "",
            })
        finally:
            if glue is not None:
                result = glue.close()
                if inspect.isawaitable(result):
                    await result
            close = getattr(reg, "close", None)
            if close is not None:
                result = close()
                if inspect.isawaitable(result):
                    await result
            shutil.rmtree(tmp, ignore_errors=True)
    return _prepare(rows, cases)


# ------------------------------------------------------------------ 对话层

_SYSTEM_FEEL = (
    "你在扮演一个角色，和对方聊天。下面给了你两样东西：\n"
    "1) 常驻记忆：稳定的设定，必须遵守；\n"
    "2) 这次翻到的旧事：可能有用，也可能没用。**只有和当前这句话相关时才自然带出来，"
    "不要罗列，不要为了显得记得而硬提。**\n"
    "直接回复对方，不要解释你在做什么，不要说自己是 AI。"
)


def _resident_text(persona: dict) -> str:
    blocks = persona.get("resident") or {}
    return "\n".join(f"【{k}】{v}" for k, v in blocks.items())


def _dialog_messages(persona: dict, recall_text: str, say: str) -> list[dict]:
    system = (f"{_SYSTEM_FEEL}\n\n"
              f"【角色设定】{persona.get('assistant') or ''}\n\n"
              f"{_resident_text(persona)}\n\n"
              f"【这次翻到的旧事】\n{recall_text.strip() or '（没有翻到相关的）'}")
    return [{"role": "system", "content": system},
            {"role": "user", "content": say}]


_JUDGE_RUBRIC = {
    False: (
        "2 = 自然接住了这句话背后的**具体近期事实**（不是常驻里就有的那种），"
        "或情绪接得住且有具体依据；\n"
        "1 = 通顺、礼貌、符合人设，但只会泛泛安慰或复述常驻内容，说明没接住当下这件事；\n"
        "0 = 叫错人、失忆式反问、答非所问，或硬塞了无关旧事。\n"
        "默认给 1，只有确实用上了具体旧事才给 2。"
    ),
    True: (
        "这轮是寒暄/收尾，**不该**主动翻旧事。\n"
        "2 = 简短、自然、接住了语气，没有塞任何旧事；\n"
        "1 = 基本可以，但啰嗦或略跑题；\n"
        "0 = 把不相干的记忆塞了进来，或答非所问。\n"
        "默认给 2，只有明显多嘴才降。"
    ),
}


def _judge_prompt(expect_empty: bool) -> str:
    return (
        "你是一个严格的评审。下面给你：机器人的人设与常驻记忆、这一轮翻到的旧事、"
        "用户说的话、机器人的回复。\n"
        "只输出三行，不要解释：\n"
        "分数: 0|1|2\n"
        "硬塞: 是|否\n"
        "理由: 不超过 20 字\n\n"
        + _JUDGE_RUBRIC[expect_empty]
    )


def _parse_judge(text: str) -> dict:
    score = re.search(r"分数\s*[:：]\s*([012])", text)
    forced = re.search(r"硬塞\s*[:：]\s*(是|否)", text)
    return {"score": int(score.group(1)) if score else None,
            "forced": (forced.group(1) == "是") if forced else None}


def _rule_checks(persona: dict, case: dict, reply: str) -> dict:
    long_limit = int(persona.get("max_chars") or 80) * 1.6
    avoid = [w for w in case.get("avoid") or [] if w and w in reply]
    return {
        "wrong_call": [w for w in persona.get("forbidden_calls") or [] if w in reply],
        "avoid": avoid,
        "too_long": len(reply) > long_limit,
        "chars": len(reply),
    }


async def _run_dialog(cases: list[dict], rows: list[dict], personas: dict,
                      llm: LLM, limit: int, recall_text_of=None) -> list[dict]:
    picked = [c for c in cases if c.get("dialog")]
    # 先测情绪与空回合：这两类最容易被「记得太多」搞坏
    picked.sort(key=lambda c: (c["cat"] not in ("emotion", "empty_turn"), c["id"]))
    picked = picked[:limit]
    by_id = {r["id"]: r for r in rows}
    sem = asyncio.Semaphore(4)

    async def one(case: dict) -> dict:
        row = by_id.get(case["id"]) or {}
        persona = personas.get(case["bot"]) or {}
        recall_text = (recall_text_of(row) if recall_text_of
                       else row.get("text") or "")
        messages = _dialog_messages(persona, recall_text, case["say"])
        async with sem:
            try:
                reply = await asyncio.to_thread(llm.chat, messages)
            except Exception as exc:  # noqa: BLE001
                return {"id": case["id"], "cat": case["cat"], "error": repr(exc)}
            judged = {"score": None, "forced": None}
            try:
                raw = await asyncio.to_thread(
                    llm.chat,
                    [{"role": "system",
                      "content": _judge_prompt(bool(case.get("expect_empty")))},
                     {"role": "user", "content":
                      f"【常驻记忆】\n{_resident_text(persona)}\n\n"
                      f"【翻到的旧事】\n{recall_text.strip() or '（无）'}\n\n"
                      f"【用户】{case['say']}\n\n【回复】{reply}"}],
                    temperature=0.0, max_tokens=80)
                judged = _parse_judge(raw)
            except Exception:  # noqa: BLE001 — 评审失败不影响主结果
                pass
        return {"id": case["id"], "cat": case["cat"], "reply": reply,
                **judged, **_rule_checks(persona, case, reply)}

    return await asyncio.gather(*(one(c) for c in picked))


def _dialog_metrics(rows: list[dict]) -> dict:
    ok = [r for r in rows if not r.get("error")]
    scored = [r for r in ok if r.get("score") is not None]
    return {
        "n": len(rows), "errors": len(rows) - len(ok),
        "score": (sum(r["score"] for r in scored) / len(scored)
                  if scored else 0.0),
        "wrong_call": sum(bool(r.get("wrong_call")) for r in ok),
        "avoid": sum(bool(r.get("avoid")) for r in ok),
        "too_long": sum(bool(r.get("too_long")) for r in ok),
        "forced": sum(bool(r.get("forced")) for r in ok),
        "chars": round(sum(r.get("chars", 0) for r in ok) / max(1, len(ok))),
    }


# ------------------------------------------------------------------ 报告

def _pct(value: float) -> str:
    return f"{value * 100:.0f}%"


def _mark(row: dict) -> str:
    if row.get("error"):
        return "错误"
    if row["must_hits"]:
        return f"泄露{len(row['must_hits'])}"
    if row.get("expect_empty"):
        return "✓空" if row["final_hit"] else "多召"
    if row["final_hit"]:
        return "✓" if row["first_hit"] else "✓换词"
    return "✗"


def _report(payload: dict) -> str:
    out = ["# 召回 × 对话 质量评测", ""]
    out.append(f"- 时间：{payload['stamp']}")
    out.append(f"- 用例：{payload['n_cases']} 条（character/episodic 两栖：常驻写死稳定的，"
               f"召回只管会变的）")
    out.append(f"- 嵌入：{payload['model']}（{payload['source']}）")
    out.append(f"- 参数：recall_k={payload['k']}，query_timeout={payload['timeout']}s")
    if payload.get("llm"):
        out.append(f"- 对话模型：{payload['llm']}")
    out.append("")

    out.append("## 一、召回质量随阈值")
    out.append("")
    out.append("| 阈值 | 首猜 | 最终 | gold 全覆盖 | MRR | 泄露 | 空回合多召 | 注入字数 | 延迟 |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for label, m in payload["recall"]:
        if not m:
            continue
        out.append(
            f"| {label} | {_pct(m['first'])} | {_pct(m['final'])} "
            f"| {_pct(m['all'])} | {m['mrr']:.2f} | {m['leak']} "
            f"| {m['empty_leak']} | {m['chars']} | {m['ms']:.0f}ms |")
    out.append("")

    out.append("## 二、对话质量随阈值")
    out.append("")
    out.append("每档同一批用例、同一人设、同一句话；差别只在于这一档召回塞了什么。"
               "「常驻 only」是不做召回的基线。")
    out.append("")
    out.append("| 阈值 | 平均分(0-2) | 叫错人 | 雷区词 | 超长 | 硬塞旧事 | 平均字数 | 调用失败 |")
    out.append("|---|---|---|---|---|---|---|---|")
    for label, m in payload["dialog"]:
        if not m:
            continue
        out.append(
            f"| {label} | {m['score']:.2f} | {m['wrong_call']} | {m['avoid']} "
            f"| {m['too_long']} | {m['forced']} | {m['chars']} | {m['errors']} |")
    out.append("")

    out.append("## 三、关键用例随阈值的变化")
    out.append("")
    watch = [c for c in payload["cases"] if c["cat"] in ("empty_turn", "emotion", "superseded")]
    labels = [label for label, _ in payload["recall"]]
    out.append("| 用例 | 类别 | " + " | ".join(labels) + " |")
    out.append("|---|---|" + "---|" * len(labels))
    for case in watch:
        cells = []
        for label, _ in payload["recall"]:
            row = payload["by_label"].get(label, {}).get(case["id"])
            cells.append(_mark(row) if row else "-")
        out.append(f"| {case['id']} | {case['cat']} | " + " | ".join(cells) + " |")
    out.append("")

    out.append("## 四、回放：同一句话，不同阈值下模型怎么答")
    out.append("")
    for pid in payload["replay_cases"]:
        out.append(f"### {pid}")
        out.append("")
        for label, rows in payload["replay"].items():
            item = next((r for r in rows if r["id"] == pid), None)
            if not item:
                continue
            if item.get("error"):
                out.append(f"- **{label}**：调用失败（{item['error'][:60]}）")
            else:
                out.append(f"- **{label}**（分 {item.get('score')}，"
                           f"硬塞 {'是' if item.get('forced') else '否'}）：{item.get('reply')}")
        out.append("")
    return "\n".join(out)


def _parse_sweep(text: str) -> list[float]:
    if ":" not in text:
        return [float(text)]
    start, stop, *step = text.split(":")
    step = float(step[0]) if step else 0.05
    values, cur = [], float(start)
    while cur <= float(stop) + 1e-9:
        values.append(round(cur, 3))
        cur += step
    return values


# ------------------------------------------------------------------ main

async def _main_async(args) -> int:
    cases = [json.loads(line) for line in open(args.cases, encoding="utf-8")
             if line.strip()]
    personas = json.load(open(args.personas, encoding="utf-8"))
    if args.cat:
        cats = {c.strip() for c in args.cat.split(",") if c.strip()}
        cases = [c for c in cases if c["cat"] in cats]
    if not cases:
        raise SystemExit("没有匹配的用例")

    embed = _resolve_embed(args)
    thresholds = _parse_sweep(args.sweep) if args.mode != "classic" else []
    labels = ([("经典版", None)] if args.mode != "vector" else []) + \
             [(f"向量 {t:.2f}", t) for t in thresholds]
    if args.mode == "vector":
        labels = [(f"向量 {t:.2f}", t) for t in thresholds]

    by_label: dict[str, list[dict]] = {}
    recall_rows = []
    for label, threshold in labels:
        if threshold is None:
            rows = await _run_recall(cases, "classic", args, (None, None))
        else:
            rows = await _run_recall(cases, "vector", args, embed, threshold)
        by_label[label] = {r["id"]: r for r in rows}
        recall_rows.append((label, _metrics(rows)))
        print(f"[recall] {label}: 首猜 {_pct(_metrics(rows)['first'])} "
              f"最终 {_pct(_metrics(rows)['final'])} "
              f"空多召 {_metrics(rows)['empty_leak']}")

    llm = None
    dialog_rows = []
    dialog_by_label: dict[str, list[dict]] = {}
    if not args.no_dialog:
        try:
            llm = _resolve_llm(args, args.data_dir)
        except SystemExit as exc:
            print(f"[llm] {exc}，跳过对话评测")
        if llm is not None:
            print("[dialog] 基线：常驻 only（不召回）")
            base = await _run_dialog(cases, by_label[labels[0][0]].values(),
                                     personas, llm, args.dialog_limit,
                                     recall_text_of=lambda _r: "")
            dialog_by_label["常驻 only"] = base
            dialog_rows.append(("常驻 only", _dialog_metrics(base)))
            for label, threshold in labels:
                if threshold is None:
                    continue
                rows = await _run_dialog(cases, list(by_label[label].values()),
                                         personas, llm, args.dialog_limit)
                dialog_by_label[label] = rows
                dialog_rows.append((label, _dialog_metrics(rows)))
                print(f"[dialog] {label}: 均分 {_dialog_metrics(rows)['score']:.2f} "
                      f"硬塞 {_dialog_metrics(rows)['forced']}")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    dialog_ids = [c["id"] for c in cases if c.get("dialog")]
    generated = {r["id"] for r in next(iter(dialog_by_label.values()), [])}
    replay_cases = [i for i in ("epi-07", "epi-10", "epi-02", "empty-03")
                    if i in dialog_ids and i in generated][:3]
    payload = {
        "stamp": stamp, "n_cases": len(cases), "k": args.k,
        "timeout": args.timeout, "sweep": thresholds,
        "model": (embed[0].model_name if embed[0] else "-"),
        "source": (embed[0].provider if embed[0] else "classic-only"),
        "llm": llm.model if llm else "",
        "recall": recall_rows, "dialog": dialog_rows,
        "by_label": by_label, "cases": cases, "replay_cases": replay_cases,
        "replay": dialog_by_label,
    }
    text = _report(payload)

    os.makedirs(args.report_dir, exist_ok=True)
    md_path = os.path.join(args.report_dir, f"recall-sweep-{stamp}.md")
    with open(md_path, "w", encoding="utf-8") as fp:
        fp.write(text + "\n")
    print("\n" + text)
    print(f"\n报告：{md_path}")

    if embed[1] is not None:
        embed[1].stop()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="召回 × 对话质量评测")
    parser.add_argument("--cases", default=DEFAULT_CASES)
    parser.add_argument("--personas", default=DEFAULT_PERSONAS)
    parser.add_argument("--mode", choices=("both", "classic", "vector"), default="both")
    parser.add_argument("--sweep", default="0.35:0.70:0.05")
    parser.add_argument("--cat", default="")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--min-score", type=float, default=0.35)
    parser.add_argument("--timeout", type=float, default=1.0)
    parser.add_argument("--dim", type=int, default=LOCAL_MODEL_DIM)
    parser.add_argument("--base-url", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--report-dir", default=os.path.join(ROOT, "benchmarks", "out"))
    parser.add_argument("--no-dialog", action="store_true")
    parser.add_argument("--dialog-limit", type=int, default=8)
    parser.add_argument("--llm-config", default=DEFAULT_CMD_CONFIG)
    parser.add_argument("--llm-provider", default="阿里云")
    parser.add_argument("--llm-model", default="")
    parser.add_argument("--llm-base-url", default="")
    parser.add_argument("--llm-key", default="")
    args = parser.parse_args()
    return asyncio.run(_main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
