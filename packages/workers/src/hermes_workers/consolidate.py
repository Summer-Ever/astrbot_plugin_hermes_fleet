"""整理 worker：把重复的记忆合并成一条。

## 分工

本地配对（`pairing.py`）只负责**召回候选**，模型负责**判断**是否等价，
`MemoryStore.merge` 负责**软删除**。三者谁都替代不了谁：

- 纯本地阈值决定合并 → 会把「喜欢乌龙茶」和「喜欢龙井」当成重复，永久丢信息；
- 纯模型扫描整个库 → 100 个账号下成本不可控，且每次都在赌上下文长度；
- 物理删除 → 判错了无法回滚，而合并不可能次次判对。

## 为什么不用持久化状态

判断「这个作用域该不该整理」需要记住上次整理时的条数。这里把它放在内存
（`_last`），重启即归零。代价是重启后可能对同一批记忆再问一次模型；
换来的收益是不需要在 `memories` 里塞一张「整理进度」表——那张表一旦和实际
数据不一致（合并失败、回滚、手工改库），就会永久性地跳过某些作用域，
而且没人会发现。

重启成本是「多花一次模型调用」，状态表成本是「静默漏整理」，选前者。

## 三重刹车

整理会写库，必须有上限，否则一次模型抽风能把整库并成十条：

1. 每个作用域每轮最多合并 `max_merges` 条；
2. 每个作用域每轮最多处理 `max_groups` 组；
3. 条数没有明显增长（< `growth`）且未到冷却期时直接跳过——
   模型说「保持分开」时条数不变，没有这道闸就会每轮重复烧钱。
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from hermes_contracts import (
    BotId,
    LlmProvider,
    Memory,
    MemoryId,
    MemoryKey,
    MemoryStore,
    clip,
    MAX_MEMORY_CHARS,
)
from hermes_contracts.models import ChatMessage

from .pairing import DEFAULT_THRESHOLD, MAX_GROUP_SIZE, build_groups
from .prompt import (
    CONSOLIDATE_PROMPT,
    SUPERSEDE_PROMPT,
    build_listing,
    build_supersede_listing,
    looks_like_complete_array,
    parse_decisions,
    parse_supersede,
)

# 一个作用域有多少条记忆才值得整理。太低的阈值会让整理频繁打扰模型，
# 而两三条记忆之间的「重复」往往只是表述不同，合并没有收益。
DEFAULT_MIN_ACTIVE = 30


# 版本取代只对「稳定属性」成立：共同经历（episode）和情绪（emotion）是
# 发生过的事，两条再相似也不是同一槽位的两个取值。实测把它们交给模型，
# 会让「倾诉喜欢你」被「发图惹生气」取代。
_STABLE_KINDS = frozenset({"fact", "preference", "profile"})
# 长文本几乎都是流程/事件记录；真正的属性更新都很短（实测偏好 ≤54 字、
# 档案 ≤71 字，而误判样本是 255/429 字）。
_MAX_SUPERSEDE_CHARS = 100


@dataclass
class ConsolidateOutcome:
    scopes_seen: int = 0
    scopes_done: int = 0
    groups: int = 0
    merged: int = 0
    superseded: int = 0
    failures: int = 0
    skipped: int = 0
    last_error: str = ""

    def add(self, other: "ConsolidateOutcome") -> "ConsolidateOutcome":
        self.scopes_seen += other.scopes_seen
        self.scopes_done += other.scopes_done
        self.groups += other.groups
        self.merged += other.merged
        self.superseded += other.superseded
        self.failures += other.failures
        self.skipped += other.skipped
        if other.last_error:
            self.last_error = other.last_error
        return self

    def __str__(self) -> str:
        if self.scopes_seen == 0:
            return "没有达到整理阈值的作用域"
        s = (f"检查 {self.scopes_done}/{self.scopes_seen} 个作用域，"
             f"合并 {self.merged} 条记忆")
        if self.groups:
            s += f"（{self.groups} 组）"
        if self.superseded:
            s += f"，更新 {self.superseded} 条旧记忆"
        if self.skipped:
            s += f"，跳过 {self.skipped} 个（条数未增长）"
        if self.failures:
            s += f"，失败 {self.failures} 个"
        return s


class MemoryConsolidator:
    """按作用域合并重复记忆。只依赖端口，不碰具体存储实现。"""

    def __init__(
        self,
        llm: LlmProvider,
        *,
        now=time.time,
        min_active: int = DEFAULT_MIN_ACTIVE,
        growth: int = 8,
        cooldown: float = 6 * 3600,
        scan_limit: int = 200,
        threshold: float = DEFAULT_THRESHOLD,
        max_groups: int = 8,
        max_group_size: int = MAX_GROUP_SIZE,
        max_merges: int = 20,
        max_tokens: int = 800,
        max_scopes: int = 4,
        semantic_pairs: Callable[[Sequence[str]], Awaitable[Sequence[tuple[int, int]]]]
        | None = None,
        # 冲突候选是**另一条通道**：它返回「高相似但极性相反」的对，
        # 交给模型判「新的有没有推翻旧的」。不能混进合并分组——那些对
        # 正是被极性粗筛挡在合并之外的，混进去就会把「喜欢/讨厌」并成一条。
        conflict_pairs: Callable[[Sequence[str]], Awaitable[Sequence[tuple[int, int]]]]
        | None = None,
        max_conflicts: int = 10,
        log: Callable[[str], None] | None = None,
    ) -> None:
        self.llm = llm
        self._now = now
        # 语义召回是**加边**不是替代：不传（或传了但返回空/报错）时，行为
        # 与纯字面配对完全一致。编排层据此实现「默认语义、字面兜底」。
        self.semantic_pairs = semantic_pairs
        self.conflict_pairs = conflict_pairs
        self.max_conflicts = max(1, int(max_conflicts))
        self._log = log or (lambda _msg: None)
        self.min_active = max(2, int(min_active))
        self.growth = max(1, int(growth))
        self.cooldown = max(60.0, float(cooldown))
        # 一次只看最近 scan_limit 条：整理的目标是「近期反复总结出的重复」，
        # 把三年前的老记忆一起拉进来只会让配对结果变得无法解释。
        self.scan_limit = max(10, int(scan_limit))
        self.threshold = float(threshold)
        self.max_groups = max(1, int(max_groups))
        self.max_group_size = max(2, int(max_group_size))
        self.max_merges = max(1, int(max_merges))
        self.max_tokens = max(200, int(max_tokens))
        self.max_scopes = max(1, int(max_scopes))
        # (bot, scope, owner, group) -> (上次看到的条数, 上次时间)
        self._last: dict[tuple, tuple[int, float]] = {}

    # ------------------------------------------------------------ 入口

    async def run_bot(
        self,
        bot_id: BotId,
        *,
        memories: MemoryStore,
        force: bool = False,
    ) -> ConsolidateOutcome:
        out = ConsolidateOutcome()
        # force 是「人主动点的」：命令、管理台的执行按钮。这时不能套
        # 「攒够多少条才值得整理」的自动阈值——用户库里只有 20 条重复，
        # 点了按钮却回「没有达到阈值的作用域」，等于功能坏了。
        # 自动整理（force=False）仍守 min_active，控制模型调用量。
        floor = 2 if force else self.min_active
        try:
            scopes = await memories.list_scopes(bot_id, min_active=floor)
        except Exception as exc:
            out.failures += 1
            out.last_error = f"枚举作用域失败：{exc}"
            return out

        out.scopes_seen = len(scopes)
        for key, count in list(scopes)[: self.max_scopes]:
            if not force and not self._should_run(key, count):
                out.skipped += 1
                continue
            try:
                merged, groups, superseded = await self.consolidate_scope(
                    key, count=count, memories=memories)
            except Exception as exc:
                # 单个作用域失败不影响其他作用域：某个人的库里有格式异常的
                # 记忆，不该让其余上千人永远得不到整理。
                out.failures += 1
                out.last_error = f"{key.scope}/{key.owner_id or key.group_id}: {exc}"
                # 失败也要落状态，否则下一轮会立刻重试同一个失败点，
                # 变成死循环烧模型。
                self._mark(key, count)
                continue
            out.scopes_done += 1
            out.groups += groups
            out.merged += merged
            out.superseded += superseded
        return out

    async def consolidate_scope(
        self,
        key: MemoryKey,
        *,
        count: int,
        memories: MemoryStore,
    ) -> tuple[int, int, int]:
        """整理一个作用域，返回 `(合并条数, 处理的组数, 版本取代条数)`。"""
        decided = await self._decide(key, count=count, memories=memories)
        if decided is None:
            merged, groups = 0, 0
        else:
            by_id, decisions, allowed = decided
            merged = await self._apply(
                decisions, by_id=by_id, allowed=allowed, memories=memories)
            groups = len(decisions)
        # 冲突取代放在合并之后：先并掉「同一件事说了两遍」，剩下的才是
        # 真正的不同版本，此时再判「新的有没有推翻旧的」误判更少。
        superseded, _plans = await self._supersede(key, memories=memories, apply=True)
        self._mark(key, count)
        return merged, groups, superseded

    async def preview_bot(self, bot_id: BotId, *, memories: MemoryStore) -> dict:
        """只读预览：调模型判断该并哪些，但一条都不写。

        与 `run_bot` 共用 `_decide()`，保证「预览看到的组」＝「执行时会处理
        的组」。不看条数增长与冷却：预览是用户当下主动要求的。

        `min_active` 固定取 2 而不是 `self.min_active`：预览是管理台按钮，
        一个只有十几条记忆的账号也需要能整理。套用 30 条的自动阈值会显示
        「0 组建议」，而库里明明躺着三条「希望被称呼为 X」。
        """
        scopes = await memories.list_scopes(bot_id, min_active=2)
        examined = list(scopes)[: self.max_scopes]
        plans: list[dict] = []
        for key, count in examined:
            raw_scope = getattr(key, "scope", "")
            plan = {
                # 枚举在 3.11+ 的 str() 是「MemoryScope.USER」，页面要原始值。
                "scope": str(getattr(raw_scope, "value", raw_scope)),
                "owner_id": str(key.owner_id or ""),
                "group_id": str(key.group_id or ""),
                "active": int(count),
                "groups": [],
                "supersede": [],
                "error": "",
            }
            try:
                plan["groups"] = await self.preview_scope(
                    key, count=count, memories=memories)
                _, plan["supersede"] = await self._supersede(
                    key, memories=memories, apply=False)
            except Exception as exc:
                plan["error"] = str(exc)
            plans.append(plan)
        # 报「真正检查了几个」而不是「库里一共有几个」：后者被 max_scopes
        # 截断时会让页面写「检查 10 个」，实际只问了 2 个。
        return {"scopes": len(examined), "plans": plans}

    async def preview_scope(
        self,
        key: MemoryKey,
        *,
        count: int,
        memories: MemoryStore,
    ) -> list[dict]:
        """预览一个作用域会怎么合并；每一项是一组「保留谁、并掉谁」。"""
        decided = await self._decide(key, count=count, memories=memories)
        if decided is None:
            return []
        by_id, decisions, allowed = decided
        active = set(allowed) & set(by_id)
        plan: list[dict] = []
        for decision in decisions:
            if len(plan) >= self.max_merges:
                break
            keep = int(decision["keep"])
            if keep not in active:
                continue
            sources = [x for x in decision["merge"] if x in active and x != keep]
            if not sources:
                continue
            plan.append({
                "keep": {"id": keep, "content": by_id[keep].content},
                "merge": [
                    {"id": int(x), "content": by_id[int(x)].content}
                    for x in sources
                ],
                "content": str(decision.get("content") or "").strip(),
            })
            active.difference_update(sources)
        return plan

    @staticmethod
    def _supersedable(m: Any) -> bool:
        """能不能参与「版本取代」：只有简短、稳定的属性事实可以。"""
        return (str(getattr(m, "kind", "") or "") in _STABLE_KINDS
                and len(str(getattr(m, "content", "") or "")) <= _MAX_SUPERSEDE_CHARS)

    async def _supersede(
        self,
        key: MemoryKey,
        *,
        memories: MemoryStore,
        apply: bool,
    ) -> tuple[int, list[dict]]:
        """判「新版本是否推翻旧版本」，可选落库。返回 `(生效条数, 预览清单)`。

        与合并是两条独立通道：合并处理「同一件事说两遍」，取代处理
        「这件事变了」。后者的候选来自语义层的高相似+极性相反对，所以
        它不会进入合并分组，也就不会出现「把喜欢和讨厌并成一条」。
        """
        if self.conflict_pairs is None:
            return 0, []
        try:
            items = [m for m in await memories.list_active(key, limit=self.scan_limit)
                     if m.is_active]
        except Exception as exc:  # noqa: BLE001 — 取代是增强，读失败不能拖垮整理
            self._log(f"[hermes_fleet] 版本取代读取失败，跳过：{type(exc).__name__}: {exc}")
            return 0, []
        if len(items) < 2:
            return 0, []
        try:
            raw = list(await self.conflict_pairs([m.content for m in items]))
        except Exception as exc:  # noqa: BLE001
            self._log(f"[hermes_fleet] 冲突候选召回失败，跳过版本取代："
                      f"{type(exc).__name__}: {exc}")
            return 0, []

        allowed: set[tuple[int, int]] = set()
        listed_old: set[int] = set()
        listing: list[tuple[int, str, int, str]] = []
        for i, j in raw:
            if not (0 <= int(i) < len(items) and 0 <= int(j) < len(items)) or i == j:
                continue
            first, second = items[int(i)], items[int(j)]
            # 旧/新按 id 定：id 单调递增，比较 id 比比较时间戳可靠
            # （总结写入的 updated_ts 可能为 0）。
            old, new = (first, second) if int(first.id) < int(second.id) else (second, first)
            if int(old.id) == int(new.id):
                continue
            if not self._supersedable(old) or not self._supersedable(new):
                continue
            # 一条旧记忆只能被一个版本取代。同一批候选里若出现多个「新」，
            # 取排在最前的那个（反义优先、余弦更高），避免预览里 #34 同时
            # 被 #37 和 #41 取代这种自相矛盾的建议。
            if int(old.id) in listed_old:
                continue
            pair = (int(old.id), int(new.id))
            if pair in allowed:
                continue
            allowed.add(pair)
            listed_old.add(pair[0])
            listing.append((pair[0], old.content, pair[1], new.content))
            if len(listing) >= self.max_conflicts:
                break
        if not allowed:
            return 0, []

        try:
            result = await self.llm.complete(
                [
                    ChatMessage(role="system", content=SUPERSEDE_PROMPT),
                    ChatMessage(role="user", content=build_supersede_listing(listing)),
                ],
                purpose="consolidate",
                max_tokens=self.max_tokens,
            )
        except Exception as exc:  # noqa: BLE001
            self._log(f"[hermes_fleet] 版本取代判定失败，本轮跳过："
                      f"{type(exc).__name__}: {exc}")
            return 0, []
        if not looks_like_complete_array(result.text):
            # 截断的输出可能只包含半条决策，照它执行等于随机隐藏记忆。
            self._log("[hermes_fleet] 版本取代输出不完整，本轮跳过")
            return 0, []

        decided = parse_supersede(result.text, allowed)
        by_id = {int(m.id): m for m in items}
        plans: list[dict] = []
        applied = 0
        for old_id, new_id in decided:
            plans.append({
                "old": {"id": old_id, "content": by_id[old_id].content},
                "new": {"id": new_id, "content": by_id[new_id].content},
            })
            if not apply:
                continue
            try:
                if await memories.mark_superseded(
                        MemoryId(old_id), MemoryId(new_id), at=self._now()):
                    applied += 1
            except Exception as exc:  # noqa: BLE001
                self._log(f"[hermes_fleet] 写入版本取代失败 {old_id}->{new_id}：{exc}")
        return applied, plans

    async def _decide(
        self,
        key: MemoryKey,
        *,
        count: int,
        memories: MemoryStore,
    ) -> tuple[dict[int, Memory], list[dict], set[int]] | None:
        """共同前半段：拉活跃记忆 → 本地配对 → 问模型 → 校验 id 白名单。

        返回 `None` 表示这个作用域配不出组（记忆太少或都不够相似）。
        真实整理与预览共用这一段，避免两条路径的判断规则漂移。
        """
        items = [m for m in await memories.list_active(key, limit=self.scan_limit) if m.is_active]
        if len(items) < 2:
            return None

        contents = [m.content for m in items]
        extra: Sequence[tuple[int, int]] = ()
        if self.semantic_pairs is not None:
            try:
                extra = list(await self.semantic_pairs(contents))
            except Exception as exc:
                # 语义配对失败（模型没起来、超时、维度不对）不能让整理停摆：
                # 记一行，退回纯字面配对。
                self._log(
                    f"[hermes_fleet] 语义配对失败，退回字面配对："
                    f"{type(exc).__name__}: {exc}")
                extra = ()

        groups = build_groups(
            contents,
            threshold=self.threshold,
            max_group_size=self.max_group_size,
            extra_pairs=extra,
        )
        if not groups:
            return None

        by_id = {int(m.id): m for m in items}
        picked = [
            [(int(items[i].id), clip(items[i].content, 120)) for i in g]
            for g in groups[: self.max_groups]
        ]
        # 允许模型操作的 id 只有「真的列进提示词的那几张」。
        # 用整个作用域当白名单是错的：模型只要写出一个扫描到但没列给它的
        # 编号，就能把一条无关记忆并掉——实测确实发生过（用例抓到）。
        allowed = {mid for group in picked for mid, _ in group}
        result = await self.llm.complete(
            [
                ChatMessage(role="system", content=CONSOLIDATE_PROMPT),
                ChatMessage(role="user", content=build_listing(picked)),
            ],
            purpose="consolidate",
            max_tokens=self.max_tokens,
            temperature=0.1,
        )
        if getattr(result, "is_truncated", False):
            raise RuntimeError("整理输出被截断，本轮放弃（下轮重试）")

        raw = getattr(result, "text", "") or ""
        decisions = parse_decisions(raw)
        if not decisions and raw.strip() and not looks_like_complete_array(raw):
            raise RuntimeError("整理输出不完整（缺少闭合的 JSON 数组），本轮放弃")
        return by_id, decisions, allowed

    # ------------------------------------------------------------ 落库

    async def _apply(
        self,
        decisions: list[dict],
        *,
        by_id: dict[int, Memory],
        allowed: set[int],
        memories: MemoryStore,
    ) -> int:
        """把模型的判断落成合并 + 改写。

        模型写的 id 一律视为不可信：它可能写出没列给它的编号、已经并掉的编号、
        或者同一个编号既 keep 又 merge。这里逐条校验，宁可少合并。
        """
        active = set(allowed) & set(by_id)
        now = self._now()
        merged = 0

        for decision in decisions:
            if merged >= self.max_merges:
                break
            keep = int(decision["keep"])
            if keep not in active:
                continue
            sources = [
                x for x in decision["merge"]
                if x in active and x != keep
            ]
            if not sources:
                continue

            keeper = by_id[keep]
            new_content = str(decision.get("content") or "").strip()
            if new_content and new_content != keeper.content:
                # 只有在合并确实发生时改写表述：改写本身是「压缩多条为一条」，
                # 单独改写一条没有收益，却会丢掉原始措辞。
                try:
                    await memories.update(replace(
                        keeper,
                        content=clip(new_content, MAX_MEMORY_CHARS),
                        updated_ts=now,
                    ))
                except Exception:
                    # 改写失败就放弃这一组：如果继续 merge，被并掉的条目
                    # 已经不活跃，而 keeper 还是旧表述，信息就真的少了。
                    continue

            try:
                done = await memories.merge(
                    [MemoryId(x) for x in sources], MemoryId(keep), at=now)
            except ValueError:
                # 自环或成环：实现层拒绝的正是最危险的两类错，直接跳过。
                continue
            merged += int(done or 0)
            # 只把被并掉的移出活动集；keep 仍然活跃，否则后续决策会误以为
            # 「这条已经不存在」而全部跳过（同一个 keep 被写两次时尤其明显）。
            active.difference_update(sources)
        return merged

    # ------------------------------------------------------------ 状态

    def _sig(self, key: MemoryKey) -> tuple:
        return (str(key.bot_id), str(key.scope), key.owner_id, key.group_id)

    def _mark(self, key: MemoryKey, count: int) -> None:
        self._last[self._sig(key)] = (int(count), self._now())

    def _should_run(self, key: MemoryKey, count: int) -> bool:
        last = self._last.get(self._sig(key))
        if last is None:
            return True
        last_count, last_ts = last
        if self._now() - last_ts >= self.cooldown:
            return True
        return int(count) >= last_count + self.growth
