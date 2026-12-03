"""astrbot_plugin_hermes_fleet

为上百个机器人账号提供**互相隔离**的长期记忆。每个账号一个独立记忆库
（SQLite 文件），串号在物理上不可能发生。

## 与 hermes_core 的关系

沿用同一套接入姿势（`on_llm_request` 注入 + `on_llm_response` 落库 +
`llm_tool` 工具面 + 命令组运维），因为这套姿势在 AstrBot 上被验证过：
注入走临时 content part，不落会话历史、不破坏提示词缓存；工具描述负责
教模型「什么时候用哪个」，注入块只留每轮必带的最小基线。

差异在**租户维度**：hermes_core 的隔离键是 `(owner_id, group_id)`，没有
「哪个账号」这一维；本插件把 `event.get_platform_id()` 作为第一维，
并把它落成**独立库文件**而不是 SQL 条件。

## 这一层只做翻译

所有业务逻辑在 `hermes_fleet`（不 import astrbot，可脱离本体测试）。
本文件负责：取事件字段 → 调 service → 把结果塞回请求/回复。
这样做的直接收益是本机没有 AstrBot 也能跑 20 个隔离用例。
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
import traceback
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG_ROOT = os.path.join(_HERE, "packages")


def _bootstrap_paths() -> list[str]:
    """把 `packages/*/src` 加进 sys.path（等价于 editable install）。

    不做 `pip install -e`：插件装在宿主的 Python 里，往里面塞 .pth 或
    egg-info 会污染本体环境，而且卸载插件时不一定清得干净。sys.path 注入
    是进程内、可逆、零副作用的。

    也解释了为什么不把这些包放到 `data/plugins/` 之外：插件自包含才能
    被 AstrBot 的安装器一把拷走。
    """
    added: list[str] = []
    if not os.path.isdir(_PKG_ROOT):
        return added
    for name in sorted(os.listdir(_PKG_ROOT)):
        src = os.path.join(_PKG_ROOT, name, "src")
        if os.path.isdir(src) and src not in sys.path:
            sys.path.insert(0, src)
            added.append(src)
    return added


def _purge_stale_packages() -> list[str]:
    """把上一次加载残留的 `hermes_*` 模块从 `sys.modules` 里摘掉。

    **为什么必须自己动手**：AstrBot 的「重载插件」只清理 `data.plugins.<插件名>`
    前缀的模块。而本插件的辅助包是通过 sys.path 以**顶层名**（`hermes_fleet`、
    `hermes_storage_sqlite`…）导入的，不匹配那个前缀，于是重载后：

        main.py 是新的，packages/ 下的辅助包还是旧的。

    症状极其隐蔽：新加的接口在第一次调用时 `AttributeError`，而代码看起来
    完全正确，只在「热更新过、没重启」的机器上复现。v0.7 给 `BotRegistry`
    加 `set_note` 时就踩了一次（备注接口 500，其它接口都正常）。

    只摘**文件位于本插件目录内**的模块：万一将来与别的插件同名，也不会
    把人家的模块从缓存里删掉——那会让对方拿到两份互不相同的类。
    """
    purged: list[str] = []
    for name, mod in list(sys.modules.items()):
        if not name.split(".", 1)[0].startswith("hermes_"):
            continue
        path = str(getattr(mod, "__file__", "") or "")
        if path.startswith(_HERE):
            del sys.modules[name]
            purged.append(name)
    return purged


_bootstrap_paths()
_purge_stale_packages()

from astrbot.api import logger  # noqa: E402
from astrbot.api.event import filter, AstrMessageEvent  # noqa: E402
from astrbot.api.star import Context, Star, register  # noqa: E402

try:  # 兼容旧版本导入路径
    from astrbot.api.provider import ProviderRequest, LLMResponse  # noqa: F401
except ImportError:  # pragma: no cover
    from astrbot.core.provider.entities import ProviderRequest, LLMResponse  # noqa: F401

try:
    from astrbot.api.star import StarTools

    def _default_data_dir() -> str:
        return str(StarTools.get_data_dir("astrbot_plugin_hermes_fleet"))
except ImportError:  # pragma: no cover

    def _default_data_dir() -> str:
        return os.path.join("data", "plugin_data", "astrbot_plugin_hermes_fleet")


# 动态注入的主路径是「往上下文里插一条 _no_save 的独立消息」（见
# `_insert_before_user_message`）：位置在用户发言之前，且不进会话历史。
# 临时 content part 只作老宿主兜底（它一定落在用户发言之后）。
try:
    from astrbot.core.agent.message import TextPart
except ImportError:  # pragma: no cover
    TextPart = None


def _host_supports_no_save() -> bool:
    """宿主是否支持「这条消息发给模型、但不写进对话历史」。

    判据用 Message 的私有属性表：宿主注入人设情景预设用的就是 `_no_save`
    标记（`req.contexts[:0] = begin_dialogs`，每条都带这个标记），有这个
    字段就说明整条链路都在——发请求时剥掉标记、存历史时跳过这条。

    探测不到就返回 False：宁可退回临时片段（在用户发言之后），也不冒
    「标记被原样发给服务商导致 400」的风险。
    """
    try:
        from astrbot.core.agent.message import Message

        return "_no_save" in getattr(Message, "__private_attributes__", {})
    except Exception:  # pragma: no cover - 宿主结构变了就当不支持
        return False

from hermes_contracts import (  # noqa: E402
    MAX_RESIDENT_BLOCK_CHARS,
    max_chars_for,
    ChatMessage,
    LlmResult,
    ResidentBlock,
)
from hermes_contracts.errors import Unavailable  # noqa: E402
from hermes_fleet import (  # noqa: E402
    BLOCK_LABELS,
    BotRegistry,
    INJECT_LABELS,
    INJECT_OPEN,
    MemoryService,
    append_system_prompt,
    direction_advice,
    has_inject_block,
    render_help,
)
from hermes_fleet.settings import as_flag  # noqa: E402
from hermes_fleet.local_embed import LocalEmbedManager  # noqa: E402
from hermes_fleet.vector import VectorGlue, VectorSettings  # noqa: E402
from hermes_workers import (  # noqa: E402
    ConsolidateOutcome,
    FallbackProvider,
    MemoryConsolidator,
    SessionSummarizer,
    SummaryOutcome,
)

PLUGIN_VERSION = "0.10.0"

# 同一句话的注入去重窗口（秒）。一次用户发言可能触发多轮 LLM 请求
# （工具调用循环），每轮都注入等于把同一段记忆反复塞进上下文。
# 45 秒覆盖一次工具循环，又不会让「换个说法再问一遍」持续失忆。
INJECT_TTL = 45


class AstrBotProvider:
    """把 AstrBot 的对话模型包成 `hermes_contracts.LlmProvider`。

    为什么要包一层，而不是让 worker 直接调 AstrBot：
    worker 在 `packages/workers` 里，一旦 import astrbot 就再也无法脱离
    运行环境测试，而它恰恰是最需要测试的一块（输出解析、归属判定）。
    包一层的代价是这 40 行，收益是那 14 个用例能在任意机器上跑。

    模型选择：配了 `llm_provider_id` 就用指定的那个，否则跟随 AstrBot
    当前对话模型。**推荐显式指定**——长期记忆的归纳风格不该随主体换模型
    而静默漂移，事后也没法归因是哪次换模型让记忆变味的。

    失败一律翻译成契约错误（`Unavailable` / `RateLimited` / …），**不抛裸
    RuntimeError**：外层 `FallbackProvider` 要靠错误码判断「重试这个」还是
    「立刻换下一个」，抛裸异常会让它只能猜。`contracts.errors` 的文档里
    批评过 hermes_core「所有异常都当可重试」，这里不能重犯。
    """

    def __init__(self, plugin: "HermesFleet", provider_id: str = "") -> None:
        self._plugin = plugin
        self.provider_id = str(provider_id or "").strip()

    @property
    def name(self) -> str:
        return self.provider_id or "当前对话模型"

    def _instance(self):
        ctx = getattr(self._plugin, "context", None)
        pid = self.provider_id
        if pid:
            try:
                pm = getattr(ctx, "provider_manager", None)
                insts = getattr(pm, "inst_map", None) or {}
                if pid in insts:
                    return insts[pid]
            except Exception:
                pass
            # 指定的模型还没加载好（热加载/刚改配置）：返回 None 让调用方报错。
            # 单模型配置下这仍然等于「不干活」——但配了降级链时，外层会把它
            # 当成「这个暂时不可用」换下一个，这是用户显式声明过的顺序，
            # 不属于「静默换模型」。
            return None
        try:
            return ctx.get_using_provider()
        except Exception:
            return None

    async def complete(self, messages, *, purpose: str,
                       max_tokens: int | None = None,
                       temperature: float | None = None) -> LlmResult:
        inst = self._instance()
        if inst is None:
            raise Unavailable(
                "没有可用的对话模型"
                + (f"（配置的 {self.provider_id} 未加载）" if self.provider_id else ""),
                retry_after_s=30.0,
                detail={"provider": self.provider_id, "reason": "not_loaded"},
            )
        # contracts.ChatMessage 只有 role/content，这里拍平成单段 prompt：
        # AstrBot 的 text_chat 接受一整段文本，我们自己把 system 段放在最前，
        # 语义等价，且不依赖它的多轮消息格式。
        prompt = "\n\n".join(
            f"[{m.role}]\n{m.content}" if m.role != "user" else m.content
            for m in messages
        )
        t0 = time.perf_counter()
        try:
            resp = await inst.text_chat(
                prompt=prompt, session_id=None, request_max_retries=1
            )
        except TypeError as exc:
            # 老版本 provider 不认 request_max_retries。必须压到 1 次重试：
            # 默认 5 次指数退避会让一次 429 变成一两分钟的静默等待，
            # 外层只看到「超时」，既认不出是限流也没法换模型。
            if "request_max_retries" not in str(exc):
                raise
            t0 = time.perf_counter()
            resp = await inst.text_chat(prompt=prompt, session_id=None)

        # 记下耗时：`LlmResult.latency_ms` 是「模型变慢」的早期预警，
        # hermes_core 缺这个观测，退避逻辑在 provider 侧变慢时完全失效。
        return LlmResult(
            text=str(getattr(resp, "completion_text", "") or ""),
            model=self._model_name(inst),
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            finish_reason=_finish_reason(resp),
            usage={},
        )

    def _model_name(self, inst) -> str:
        try:
            return str(inst.meta().model or "")
        except Exception:
            return self.provider_id


def _finish_reason(resp) -> str:
    """尽量读出「为什么停下」。

    只有拿到 `length` 才能确定输出被截断。AstrBot 各 provider 对外的字段
    不统一，所以这里三级尝试；全拿不到就返回空——**不猜**。
    拿不到的后果是截断检测退化，由 `looks_like_complete_array` 兜底。
    """
    for attr in ("finish_reason", "stop_reason"):
        v = getattr(resp, attr, None)
        if v:
            return str(v)
    try:
        return str(resp.raw_completion.choices[0].finish_reason or "")
    except Exception:
        return ""


_MEMORY_HELP = """memory 的四个动作：

search(query) —— 检索本账号的归档记忆。用户问「你记得吗 / 我之前说过什么 / 我的偏好是什么」时先查再答。
  查不到就如实说没记录，别断言「记忆被清空」；每轮注入的常驻设定不在归档里。query 用一两个区分度高的词，没命中就换词再查。

save(content, kind) —— 存一条归档记忆：具体事件、经历、一次性事实（如「上周去了杭州」）。只按需检索，不每轮带上。
  每轮都用得上的稳定信息（称呼、自我设定、用户画像、偏好、风格、规则）不要存归档，改走 update。
  kind 取 fact 或 summary；preference / profile 会被退回。

update(block, text) —— 整段改写一个常驻词条，传空 text = 清空该词条。各记什么别写串：
  address 用户希望被怎么称呼；assistant 你自己的设定（名字、身份、语气）；user 用户的客观信息；
  preference 用户的喜好与忌讳；style 回复风格要求；style_examples 用户给的口吻示例（只学句式语气，里面的人名地名不当事实）；rules 禁止事项。
  用新文本整段覆盖，不存在「追加一条」。调用判据是「哪句话更新」，不是用户说没说「记住」：
  ① 要求记住、修改或忘掉某条稳定信息；② 他说的现状与词条不符（词条写杭州、他说在深圳）——以本轮为准改写那一条，不要让新旧两种说法并存；③ 同一件事说得更具体。
  注入块出现 [本轮] 就是在提示第 ② 类，按它指的词条核对。用户没提的不要擅自改写；词条按场景隔离（私聊与各群各一套）。
  intimacy（亲密关系与情感表达）不由你维护，只由用户本人用指令整段改写。

forget(memory_id) —— 删掉一条归档记忆。用户明确要求「忘掉这件事」时使用；编号来自 search 结果（形如 #12）。
"""

@register(
    "astrbot_plugin_hermes_fleet",
    "Summer-Ever",
    "百账号隔离的长期记忆系统",
    PLUGIN_VERSION,
)
class HermesFleet(Star):
    def __init__(self, context: Context, config=None):
        super().__init__(context)
        self.config = config

        root = str(self._get_cfg("bot_db_dir", "") or "").strip()
        if not root:
            root = os.path.join(_default_data_dir(), "bots")
        self.registry = BotRegistry(
            root, max_open=int(self._get_cfg("max_open_bots", 24))
        )
        # 向量旁路：配置为 off 时它只是个空壳（不开库、不联网）。
        # 先于 MemoryService 构造，因为 service 需要把它当成「语义召回」的注入口。
        # 本机模型是**外部进程**：这里只登记目录，下载/启动由管理台触发。
        self.local_embed = LocalEmbedManager(
            _default_data_dir(), log=lambda msg: logger.info(msg))
        self.vector = VectorGlue(
            self.registry,
            VectorSettings.from_config(self._get_cfg),
            log=lambda msg: logger.warning(msg),
            local=self.local_embed,
        )
        self.svc = MemoryService(
            self.registry,
            group_private_memory=as_flag(
                self._get_cfg("group_private_memory", False), False
            ),
            recall_k=int(self._get_cfg("recall_k", 5)),
            group_memory_shared=as_flag(
                self._get_cfg("group_memory_shared", False), False
            ),
            recall_mode=str(self._get_cfg("recall_mode", "classic") or "classic"),
            vector_recall=self.vector,
            # 检索与群聊可见性按账号覆盖：bot.json 里有值就用它，否则跟随
            # 上面的全局配置。解析器是纯读，registry 内部有 meta 缓存。
            overrides_of=self.registry.overrides_of,
            block_limits_of=self._resident_limit,
            # 注入提示词模板每次请求实时读：管理台保存后下一轮就生效，
            # 不用重载插件（重载会打断正在跑的后台任务）。
            inject_template_of=lambda: self._get_cfg("inject_prompt_template", ""),
            # 检索日志：后台日志 + 管理台「向量模型 → 运行日志」共用一行。
            search_log=self._search_log,
        )
        self._inject_guard: dict[str, float] = {}
        self.provider = self._new_fallback()
        self.summarizer = SessionSummarizer(
            self.provider,
            min_messages=int(self._get_cfg("summarize_min_messages", 8)),
            idle_seconds=float(self._get_cfg("summarize_idle_hours", 6)) * 3600,
            max_sessions=int(self._get_cfg("summarize_sessions_per_bot", 4)),
            max_tokens=int(self._get_cfg("summarize_max_tokens", 900)),
        )
        self._bg_task: asyncio.Task | None = None
        self._vector_task: asyncio.Task | None = None
        self._local_task: asyncio.Task | None = None
        self._activity_task: asyncio.Task | None = None
        self._bot_cursor = 0
        # 延迟初始化状态：账号库迁移/后台总结/向量索引推迟到后台预热，
        # 首次使用前由 _ensure_ready 兜底；_ready_lock 保证只初始化一次。
        self._ready: bool = False
        self._ready_lock = asyncio.Lock()
        self.consolidator = MemoryConsolidator(
            self.provider,
            min_active=int(self._get_cfg("consolidate_min_active", 30)),
            max_scopes=int(self._get_cfg("consolidate_scopes_per_bot", 2)),
            max_merges=int(self._get_cfg("consolidate_max_merges", 20)),
            # 语义配对是默认，字面配对始终是兜底：没开向量、模型没起来、
            # 超时或报错时 `_semantic_pairs` 返回空表，整理行为与原来一致。
            semantic_pairs=self._semantic_pairs,
            conflict_pairs=self._conflict_pairs,
            log=lambda msg: logger.warning(msg),
        )

    async def _semantic_pairs(self, texts) -> list[tuple[int, int]]:
        """整理用的语义候选对。任何异常都退回空表，让字面配对独立完成。"""
        if not as_flag(self._get_cfg("consolidate_semantic", True), True):
            return []
        try:
            if not self.vector.enabled:
                return []
            threshold = float(self._get_cfg("consolidate_semantic_threshold", 0.86))
        except Exception:
            return []
        if not (0.0 < threshold <= 1.0):
            threshold = 0.86
        return await self.vector.similar_pairs(texts, threshold=threshold)

    async def _conflict_pairs(self, texts) -> list[tuple[int, int]]:
        """整理用的「高相似但极性相反」候选：给版本取代判定用。"""
        if not as_flag(self._get_cfg("consolidate_semantic", True), True):
            return []
        try:
            if not self.vector.enabled:
                return []
            threshold = float(self._get_cfg("consolidate_semantic_threshold", 0.86))
        except Exception:
            return []
        if not (0.0 < threshold <= 1.0):
            threshold = 0.86
        return await self.vector.conflict_pairs(texts, threshold=threshold)

    # ------------------------------------------------------------ 工具

    def _get_cfg(self, key: str, default):
        if self.config is None:
            return default
        try:
            return self.config.get(key, default)
        except Exception:
            return default

    def _provider_chain(self) -> list[tuple[str, AstrBotProvider]]:
        """按配置拼出降级链：主模型 → 降级 1 → 降级 2 …

        `llm_provider_ids` 是逗号/换行分隔的 provider id 列表，顺序即优先级；
        `__current__` 表示「跟随主应用当前对话模型」。解析细节见
        `hermes_fleet.chain`——那里能在没有 AstrBot 的机器上被单测覆盖。

        为什么**推荐显式配链**：留空时这条链会跟着主应用的默认模型走，
        于是主应用换一次模型，长期记忆的归纳风格就静默漂移一次，事后
        无法归因。上百个账号同时受影响的场景下，这属于「无声改行为」。
        """
        from hermes_fleet.chain import CURRENT, chain_from_config

        ids = chain_from_config(
            self._get_cfg("llm_provider_ids", ""),
            self._get_cfg("llm_provider_id", ""),
        )
        chain: list[tuple[str, AstrBotProvider]] = []
        for pid in ids:
            inst = AstrBotProvider(self, "" if pid == CURRENT else pid)
            chain.append((inst.name, inst))
        return chain

    def _new_fallback(self) -> FallbackProvider:
        """按当前配置造一条新的降级链实例（初始化与热切换共用）。"""
        return FallbackProvider(
            self._provider_chain(),
            retry_times=int(self._get_cfg("llm_retry_times", 1)),
            retry_base_s=float(self._get_cfg("llm_retry_base_seconds", 0.8)),
            cooldown_s=float(self._get_cfg("llm_cooldown_seconds", 180)),
        )

    def rebuild_provider(self) -> None:
        """按当前配置重建降级链，并把它接到后台任务上。

        为什么要能在运行时换：改完模型链最适合立刻验证（发一条消息、看
        日志）。如果必须重载插件才生效，人就会「先保存着，回头再说」，
        而这类配置忘了重启的代价是整晚的后台总结全部落空。

        # 冷却表随旧实例丢弃：那是「上一套链的故障历史」，
        # 继续沿用会让新选的主模型一上来就背着前一个模型的冷却。
        """
        new = self._new_fallback()
        self.provider = new
        # 后台任务持有的是构造时传进来的 llm 引用，必须一起换掉，
        # 否则「保存了但总结还在用旧模型」——这类不一致只能靠人翻代码发现。
        for worker in (getattr(self, "summarizer", None),
                       getattr(self, "consolidator", None)):
            if worker is not None:
                worker.llm = new

    def chain_config(self) -> dict:
        """当前模型链的「意图」与「来源」，供管理台渲染与判断是否告警。"""
        from hermes_fleet.chain import CURRENT, describe, label, parse, source_of

        raw_chain = self._get_cfg("llm_provider_ids", "")
        raw_single = self._get_cfg("llm_provider_id", "")
        source = source_of(raw_chain, raw_single)
        desc = describe(parse(raw_chain) or parse(raw_single) or [CURRENT])
        desc["source"] = source
        desc["stored"] = str(raw_chain or "")
        desc["primary_label"] = label(desc["primary"])
        return desc

    def providers_catalog(self) -> tuple[list[dict], str]:
        """主应用里已经配置好的对话模型清单 + 当前默认模型 id。

        **只读主应用，不改它**：记忆系统要用哪个模型，由本插件的配置决定。
        这里只是把候选摆在页面上让人挑，所以拿不到（AstrBot 还没启动完、
        或版本差异导致 API 不同）时返回空表，让页面显示「无法读取」，
        而不是猜一个列表出来。
        """
        ctx = getattr(self, "context", None)
        rows: list[dict] = []
        seen: set[str] = set()
        try:
            insts = list(ctx.get_all_providers() or [])
        except Exception:
            insts = []
        for inst in insts:
            try:
                meta = inst.meta()
            except Exception:
                continue
            pid = str(getattr(meta, "id", "") or "").strip()
            if not pid or pid in seen:
                continue
            seen.add(pid)
            rows.append({
                "id": pid,
                "model": str(getattr(meta, "model", "") or ""),
                "type": str(getattr(meta, "type", "") or ""),
                "kind": str(getattr(getattr(meta, "provider_type", ""), "value", "")
                            or getattr(meta, "provider_type", "") or ""),
            })
        current = ""
        try:
            cur = ctx.get_using_provider()
            if cur is not None:
                current = str(getattr(cur.meta(), "id", "") or "")
        except Exception:
            current = ""
        for row in rows:
            row["current"] = bool(current and row["id"] == current)
        return rows, current

    @staticmethod
    def _platform_id(event: AstrMessageEvent) -> str:
        """取「这是哪个机器人账号」。

        这是本插件最重要的一次取字段。依据是 AstrBot 的适配器元数据：
        `PlatformMetadata.id` 来自面板里每个适配器配置的 `id` 字段
        （`qq_official` 适配器同样如此），且 `get_platform_id()` 的注释
        明确写着「同时运行多个同类型适配器时 ID 唯一」。

        三级兜底：`id` 可能是 None（老配置没写），`get_platform_id` 在
        旧版本可能不存在，最后从 umo 的第一段取——umo 形如
        `qq_official:FriendMessage:xxx`，第一段就是 platform id。
        """
        try:
            pid = event.get_platform_id()
            if pid:
                return str(pid)
        except Exception:
            pass
        umo = str(getattr(event, "unified_msg_origin", "") or "")
        head = umo.split(":", 1)[0].strip()
        return head or "default"

    def _resident_limit(self, block: str) -> int:
        """按配置解析词条字数上限；配置缺失或非法时回落到契约默认值。

        上限是「写入口径」，不是注入预算：超限的文本根本写不进库，
        所以注入时不需要再截断。
        """
        from hermes_contracts import MAX_RESIDENT_HARD_CAP, max_chars_for
        from hermes_contracts.ids import ResidentBlock

        try:
            target = ResidentBlock(str(block))
        except ValueError:
            target = ResidentBlock.USER
        default = max_chars_for(target)
        key = ("resident_intimacy_max_chars"
               if target is ResidentBlock.INTIMACY
               else "resident_block_max_chars")
        try:
            value = int(self._get_cfg(key, default))
        except (TypeError, ValueError):
            value = default
        return max(100, min(MAX_RESIDENT_HARD_CAP, value))

    def _bot_flag(self, platform_id: str, key: str, default: bool) -> bool:
        """该账号的开关：`bot.json` 里有显式值就用它，否则跟随全局。

        解析失败一律退回全局默认。开关只影响「要不要干活」，为一条坏
        bot.json 把消息链路整个打断，代价远大于多记一条记忆。
        """
        try:
            value = self.registry.overrides_of(platform_id).get(key)
        except Exception:
            return default
        return default if value is None else bool(value)

    def _scene_args(self, event: AstrMessageEvent) -> dict:
        umo = str(getattr(event, "unified_msg_origin", "") or "")
        gid = str(event.get_group_id() or "")
        # 群聊判定不能只看 get_group_id：部分适配器私聊也带会话 id，
        # 而 umo 里的 message_type 段是稳定的。
        is_group = bool(gid) or "group" in umo.lower()
        return {
            "platform_id": self._platform_id(event),
            "sender_id": str(event.get_sender_id() or ""),
            "group_id": gid,
            "is_group": is_group,
        }

    # ------------------------------------------------------------ 注入

    @filter.on_llm_request()
    async def on_llm_request(self, event: AstrMessageEvent, req: ProviderRequest):
        try:
            await self._ensure_ready()
            if not as_flag(self._get_cfg("memory_injection", True), True):
                return
            query = (event.message_str or "").strip()
            if not query:
                return

            key = f"{event.unified_msg_origin}\u0000{hash(query)}"
            now = time.time()
            if now - self._inject_guard.get(key, 0.0) < INJECT_TTL:
                return

            scene = await self.svc.scene(**self._scene_args(event))
            block = await self.svc.inject_block(scene, query)
            if not block:
                return
            # 写入时机放在构建成功之后：先写后构建的话，一次偶发异常
            # 会让同一个问题在整个窗口内都注入不进来——偶发失败变成静默失忆。
            self._inject_guard[key] = now
            if len(self._inject_guard) > 400:
                cutoff = now - INJECT_TTL
                self._inject_guard = {
                    k: v for k, v in self._inject_guard.items() if v > cutoff
                }

            self._place_block(req, block)
        except Exception:
            # 注入失败绝不能让整轮对话失败：这里只记录，正常继续。
            logger.error(f"[hermes_fleet] 注入失败:\n{traceback.format_exc(limit=6)}")

    def _place_block(self, req: ProviderRequest, block: str) -> None:
        """把注入块放到本轮请求里。**位置**固定在用户当前发言之前，
        **权威性**由 `inject_to_system_prompt` 决定。

        两个维度是分开的：

        - **位置**（本方法负责）：常驻画像是「关于这个用户的事实」，读在
          用户发言之前才合语义——模型先知道「他是谁、忌什么」，再看这轮
          说了什么。系统提示词路由天然满足（它在所有对话之前）；用户
          提示词路由靠往上下文里插一条独立消息达成（见
          `_insert_before_user_message`）。
        - **权威性**（开关负责）：系统提示词 → 与人格设定同级，模型更倾向
          当硬约束；用户提示词 → 与人格隔一层，词条正文来自历史对话、
          可能被群友写过，这一层隔离是白拿的。代价是「规则与避雷」这类
          内容也只是资料，不是命令。

        默认取后者：常驻的本职是「提供事实」而不是「下达命令」，强约束
        需求（不许骂人、必须报价格）本来就该写在人设里。
        """
        # 同一轮请求里只放一份。判据只看块首标记，不依赖调用方状态。
        present = [getattr(req, "system_prompt", "")]
        parts = getattr(req, "extra_user_content_parts", None)
        if parts:
            present.extend(parts)
        contexts = getattr(req, "contexts", None)
        if isinstance(contexts, list):
            present.extend(contexts)
        if has_inject_block(present):
            return

        prefer_system = as_flag(self._get_cfg("inject_to_system_prompt", False), False)
        if prefer_system and hasattr(req, "system_prompt"):
            req.system_prompt = append_system_prompt(req.system_prompt or "", block)
            return
        if self._insert_before_user_message(req, block):
            return
        # 老宿主兜底：没有上下文列表、也不支持 _no_save 时，退回临时片段。
        # 代价是块会落在用户发言**之后**（宿主的 assemble_context 固定
        # 先放用户原始发言），位置不如上面那条准，但仍然不进历史。
        if TextPart is not None and hasattr(req, "extra_user_content_parts"):
            part = TextPart(text=block)
            if hasattr(part, "mark_as_temp"):
                part.mark_as_temp()
            req.extra_user_content_parts.append(part)
            return
        # 既没有可写的 system_prompt、也没有临时 part 时才走到这里；
        # 后者其实基本不存在（ProviderRequest 一直有这个字段），留作兜底。
        if hasattr(req, "system_prompt"):  # pragma: no cover
            req.system_prompt = append_system_prompt(req.system_prompt or "", block)

    @staticmethod
    def _insert_before_user_message(req: ProviderRequest, block: str) -> bool:
        """把常驻块作为一条独立消息插在「当前用户发言之前」。成功返回 True。

        为什么不用临时片段：宿主的 `assemble_context` 固定先放用户原始发言、
        再追加额外内容块（provider/entities.py），所以临时片段一定落在用户
        发言**之后**。想让它排在前面，只能往上下文里插一条独立消息——
        而当前用户发言是宿主在发请求时才拼到上下文末尾的（contexts 是历史，
        拼完历史才轮到本轮发言），所以「追加到 contexts 末尾」正好落在它前面。

        插进去的消息带 `_no_save`：宿主注入人设情景预设用的就是同一个机制
        （`req.contexts[:0] = begin_dialogs`，每条都标 `_no_save`）——
        发给模型、但不写进对话历史。
        """
        contexts = getattr(req, "contexts", None)
        if not isinstance(contexts, list) or not _host_supports_no_save():
            return False
        try:
            contexts.append({
                "role": "user",
                "content": block,
                "_no_save": True,
            })
        except Exception:
            return False
        return True

    # ------------------------------------------------------------ 落库

    @filter.on_llm_response()
    async def on_llm_response(self, event: AstrMessageEvent, resp: LLMResponse):
        try:
            await self._ensure_ready()
            capture = as_flag(self._get_cfg("capture_messages", True), True)
            pid = self._platform_id(event)
            if not self._bot_flag(pid, "capture_messages", capture):
                return
            user_text = (event.message_str or "").strip()
            reply = str(getattr(resp, "completion_text", "") or "").strip()
            if not user_text and not reply:
                return
            scene = await self.svc.scene(**self._scene_args(event))
            await self.svc.capture_turn(
                scene, str(event.unified_msg_origin or ""), user_text, reply
            )
            # 管理台「最后活跃」只认真实对话，不认库文件 mtime。
            self.registry.touch(pid)
        except Exception:
            logger.error(f"[hermes_fleet] 落库失败:\n{traceback.format_exc(limit=6)}")

    # ------------------------------------------------------------ 工具面
    # 单一入口：四个记忆动作共用一份 schema。原来四个工具各占一条描述，
    # 每轮固定注入约 660 字；合成 action 分发后降到约 150 字，全量规则
    # 挪进 help，只在模型真要动手时取一次。
    @filter.llm_tool(name="memory")
    async def tool_memory(self, event: AstrMessageEvent, action: str,
                          query: str = "", content: str = "", kind: str = "fact",
                          block: str = "", text: str = "", memory_id: int = 0) -> str:
        """记忆入口，按 action 分发。search 检索归档（用户问「你记得吗/我之前说过什么」时先查再答）；
        save 存一次性事件与事实；update 整段改写常驻词条（每轮注入：称呼、设定、画像、偏好、风格、规则，空文本=清空）；
        forget 按编号删归档；help 取完整参数说明。

        Args:
            action (string): search / save / update / forget / help
            query (string): search 用，一两个区分度高的词，没命中就换词再查
            content (string): save 用，一句简洁的话
            kind (string): save 用，fact 或 summary；preference、profile 会被退回
            block (string): update 用；address 只装称呼方式（不装喜好、经历），user 只装客观事实（身份、时间、地点），preference 只装喜好与忌讳；另有 intimacy 只由用户指令改，你不要动它
            text (string): update 用，该词条完整新文本；整段覆盖，改写前先读旧内容合并，别把原有内容直接抹掉
            memory_id (number): forget 用，search 结果里的编号
        """
        await self._ensure_ready()
        act = str(action or "").strip().lower()
        if act in ("", "help", "?", "说明"):
            return _MEMORY_HELP
        if act in ("search", "查", "检索"):
            return await self.tool_search_memory(event, str(query or ""))
        if act in ("save", "存", "记"):
            return await self.tool_save_memory(
                event, str(content or ""), kind=str(kind or "fact"))
        if act in ("update", "改", "常驻"):
            return await self.tool_update_resident(
                event, str(block or ""), str(text or ""))
        if act in ("forget", "删", "忘"):
            return await self.tool_forget_memory(event, int(memory_id or 0))
        return (f"未知 action：{act}。可用：search 检索、save 存事实、"
                "update 改常驻词条、forget 删归档、help 看完整说明。")


    async def tool_search_memory(self, event: AstrMessageEvent, query: str) -> str:
        """检索本账号保存的归档记忆。用户问「你记得吗 / 我之前说过什么 / 我的偏好是什么」时，先查再答。

        查不到就如实说没记录，别断言「记忆被清空」；每轮注入的常驻设定不在归档里。

        Args:
            query (string): 一两个区分度高的词。没命中就换词再查，别把一长串词塞进同一次查询
        """
        scene = await self.svc.scene(**self._scene_args(event))
        text = await self.svc.search(scene, str(query or ""))
        return text or "没有找到相关记忆。"

    async def tool_save_memory(self, event: AstrMessageEvent, content: str,
                               kind: str = "fact") -> str:
        """存一条归档记忆：具体事件、经历、一次性事实（如「上周去了杭州」）。只按需检索，不每轮带上。

        每轮都用得上的稳定信息（称呼、自我设定、用户画像、偏好、风格、规则）不要用它，改用 memory(action=update)；kind 传 preference 或 profile 会被退回。

        Args:
            content (string): 记忆内容，一句简洁的话
            kind (string): fact 或 summary
        """
        scene = await self.svc.scene(**self._scene_args(event))
        text = str(content or "").strip()
        if not text:
            return "内容为空，未保存。"
        # 硬拦截：模型在「我喜欢吃烤肠」这类句子上会本能地选 save_memory(kind=preference)，
        # 因为 kind 枚举里就有 preference，比整段改写常驻省事得多。实测确实发生了：
        # 归档里多出一条「阿漂喜欢吃烤肠」，而「偏好与忌讳」词条还是空的。
        # 光靠工具描述劝不动，所以这里直接退回，并指名该走哪个词条。
        kind_norm = str(kind or "fact").strip().lower()
        if kind_norm in ("preference", "偏好"):
            return (
                "没有存成归档记忆：「用户的偏好与忌讳」是每轮都要用到的稳定信息，"
                "请改用 memory(action=update)，block 传 preference，把这条并进现有内容后整段写回。"
            )
        if kind_norm in ("profile", "画像"):
            return (
                "没有存成归档记忆：「用户的客观信息」是每轮都要用到的稳定信息，"
                "请改用 memory(action=update)，block 传 user，把这条并进现有内容后整段写回。"
            )
        memory = await self.svc.save(scene, text, kind=str(kind or "fact"))
        self.registry.touch(str(scene.bot_id))
        return f"已保存（编号 #{int(memory.id)}）：{memory.content}"

    async def tool_update_resident(self, event: AstrMessageEvent, block: str,
                                   text: str) -> str:
        """整段改写一个常驻词条（传空文本 = 清空该词条）。常驻每轮注入，八个词条各记什么别写串：
        address 用户希望被怎么称呼；assistant 你自己的设定（名字、身份、语气）；user 用户的客观信息；preference 用户的喜好与忌讳；
        style 回复风格要求；style_examples 用户给的口吻示例（只学句式语气，里面的人名地名不当事实）；rules 禁止事项。

        用新文本整段覆盖，不存在「追加一条」。调用判据是「哪句话更新」，不是用户说没说「记住」：
        ① 要求记住、修改或忘掉某条稳定信息；② 他说的现状与词条不符（写杭州、他说在深圳）——以本轮为准改写那一条，不要让新旧两种说法并存；③ 同一件事说得更具体。
        注入块出现 [本轮] 就是在提示第 ② 类，按它指的词条核对。用户没提的不要擅自改写；词条按场景隔离（私聊与各群各一套）。

        Args:
            block (string): 词条名 address/assistant/user/preference/style/style_examples/rules，中文标签也认
            text (string): 该词条的完整新文本（整段替换，不是追加）；空文本 = 清空该词条
        """
        scene = await self.svc.scene(**self._scene_args(event))
        # 「亲密关系与情感表达」故意不在本工具的可维护范围内：模型最容易把
        # 「这轮聊得热络」误判成「关系变了」，自作主张改写。它只由用户用
        # 「修改亲密关系和情感表达」指令整段覆盖。
        from hermes_fleet.resident import resolve_block

        target = resolve_block(str(block or ""))
        if target is ResidentBlock.INTIMACY:
            return (
                "「亲密关系与情感表达」不由你维护：它只能由用户本人用"
                "「修改亲密关系和情感表达」指令整段改写。请继续正常对话，不要改写它。"
            )
        if target is ResidentBlock.STYLE_EXAMPLES:
            # 口吻示例是「用户教的」，不是「模型总结的」。两道闸：
            # ① 空槽时不许凭空编写，除非用户这话里明确在给示例；
            # ② 「清空常驻」不许顺带抹掉它，除非用户明确说删口吻示例。
            said = str(getattr(event, "message_str", "") or "")
            explicit = any(k in said for k in ("示例", "口吻", "例子"))
            if not str(text or "").strip():
                if not explicit:
                    return (
                        "「口吻示例」已保留：它是用户提供的示范对话，"
                        "清空其它常驻时不要连带删除。"
                        "只有用户明确说删口吻示例时才清空它。"
                    )
            elif not explicit:
                current = (await self.svc.resident_snapshot(scene)).get(
                    ResidentBlock.STYLE_EXAMPLES.value, "")
                if not str(current or "").strip():
                    return (
                        "「口吻示例」现在还是空的，不能由你凭空编写：需要用户先"
                        "提供 1~2 段真实对话。请用一句话请他给一段例子"
                        "（例如「挑两句你希望我怎么回的话发我」），不要自己编。"
                    )
        try:
            entry = await self.svc.set_resident(scene, str(block or ""), str(text or ""))
        except ValueError as exc:
            return str(exc)
        self.registry.touch(str(scene.bot_id))
        # 回给模型的标签也用带主语的那一份：它要靠这个确认「写对了哪一格」，
        # 回一句「已更新『称呼』」等于把歧义又还给了它。
        label = INJECT_LABELS.get(entry.block, entry.block.value)
        where = "本群" if scene.is_group else "私聊"
        if not entry.text:
            return f"已清空{where}的「{label}」词条。"
        head = (
            f"已更新{where}的「{label}」词条"
            f"（{len(entry.text)}/{MAX_RESIDENT_BLOCK_CHARS} 字）：{entry.text}"
        )
        # 方向写反了照样存（用户原话可能就混着说），但要把提醒给到模型：
        # 它下一轮才有机会把名字与称呼拆到正确的词条里。
        advice = direction_advice(entry.block, entry.text)
        return f"{head}\n{advice}" if advice else head

    async def tool_forget_memory(self, event: AstrMessageEvent, memory_id: int) -> str:
        """删掉一条归档记忆。用户明确要求「忘掉这件事」时使用；编号来自 memory(action=search) 的结果（形如 #12）。

        Args:
            memory_id (number): 要删除的记忆编号
        """
        scene = await self.svc.scene(**self._scene_args(event))
        if await self.svc.forget(scene, int(memory_id)):
            self.registry.touch(str(scene.bot_id))
            return f"已删除记忆 #{int(memory_id)}。"
        return f"没有找到编号 #{int(memory_id)} 的可删除记忆。"

    def _search_log(self, line: str) -> None:
        """检索事件同时进后台日志和管理台「运行日志」。

        只进后台日志的话，人在「向量模型」页看日志时仍然会以为
        search_memory 什么都没做；只进页面的话，事后翻日志又找不到。
        """
        logger.info(line)
        try:
            self.local_embed.note(line)
        except Exception:
            pass

    # ------------------------------------------------------------ 运维命令

    @filter.command_group("fleet")
    def fleet(self):
        """多账号记忆运维"""

    def _is_admin(self, event: AstrMessageEvent) -> bool:
        """权限检查必须 fail-closed：判断不出来就当「不是」。"""
        try:
            if event.is_admin():
                return True
        except Exception:
            pass
        role = str(getattr(event, "role", "") or "").strip().lower()
        if role in ("admin", "owner", "administrator"):
            return True
        try:
            conf = self.context.get_config() or {}
            admins = conf.get("admins_id") or conf.get("admin_id") or []
            if isinstance(admins, str):
                admins = [admins]
            if str(event.get_sender_id()) in {str(a) for a in admins}:
                return True
        except Exception:
            pass
        return False

    @fleet.command("状态")
    async def fleet_status(self, event: AstrMessageEvent):
        await self._ensure_ready()
        st = self.registry.stats()
        pid = self._platform_id(event)
        scene = await self.svc.scene(**self._scene_args(event))
        mine = await self.svc.bot_stats(pid)
        scope = f"群 {scene.group_id}" if scene.is_group else "私聊"
        note = self.registry.note_of(pid)
        try:
            from hermes_fleet.chain import SOURCE_LABELS

            source = SOURCE_LABELS.get(self.chain_config().get("source"), "")
        except Exception:
            source = ""
        yield event.plain_result(
            f"【本账号】{note + '（' + pid + '）' if note else pid}\n"
            f"当前场景：{scope}\n"
            f"归档记忆 {mine['memories']} 条，常驻词条 {mine['resident']} 条，"
            f"消息 {mine['messages']} 条（未总结 {mine['unsummarized']}）\n"
            f"【模型链】{self.provider.summary()}"
            + (f"（{source}）" if source else "") + "\n"
            f"【全局】库目录 {st['root']}，已打开 {st['opened']}/{st['max_open']}，"
            f"磁盘上 {len(st['files_on_disk'])} 个账号库"
        )

    @fleet.command("我是谁")
    async def fleet_whoami(self, event: AstrMessageEvent):
        await self._ensure_ready()
        scene = await self.svc.scene(**self._scene_args(event))
        yield event.plain_result(
            f"账号（platform id）：{scene.bot_id}\n"
            f"归属（owner_id）：{scene.owner_id}\n"
            f"场景：{'群 ' + scene.group_id if scene.is_group else '私聊'}\n"
            "注：QQ 官方适配器的 sender_id 是 per-bot 的 openid，"
            "同一个人在群里与私聊是两个值。"
        )

    @fleet.command("常驻")
    async def fleet_resident(self, event: AstrMessageEvent):
        """看当前场景（私聊 / 本群）的六个常驻词条。

        存在的意义是「可观测」：用户说「以后叫我阿明」之后，得有个地方能
        确认模型到底写没写进去。没有这条命令时，唯一的检查手段是进面板翻
        数据库，等于「记住了吗」只能靠机器人自己说。
        """
        await self._ensure_ready()
        scene = await self.svc.scene(**self._scene_args(event))
        values = await self.svc.resident_snapshot(scene)
        where = f"本群（{scene.group_id}）" if scene.is_group else "私聊"
        lines = [f"【{where}常驻词条】"]
        filled = 0
        for block in ResidentBlock.ordered():
            label = BLOCK_LABELS.get(block, block.value)
            text = str(values.get(block.value, "") or "").strip()
            if text:
                filled += 1
                lines.append(f"- {label}：{text}")
            else:
                lines.append(f"- {label}：（空）")
        lines.append(
            f"共 {filled}/{len(ResidentBlock.ordered())} 条。改法：直接对我说「以后叫我阿明」"
            "「别记着我不吃辣」，我会自己改这一套。"
            "「亲密关系与情感表达」我不管，用 /fleet 修改亲密关系和情感表达 自己写。"
        )
        yield event.plain_result("\n".join(lines))

    @filter.command("提取常驻记忆")
    async def export_resident_prompt(self, event: AstrMessageEvent):
        """把当前场景每轮实际注入给模型的常驻提示词原文发出来。"""
        async for result in self._resident_prompt_flow(event):
            yield result

    @fleet.command("提取常驻记忆")
    async def fleet_export_resident_prompt(self, event: AstrMessageEvent):
        """同 /提取常驻记忆（命令组入口）。"""
        async for result in self._resident_prompt_flow(event):
            yield result

    @filter.command("修改亲密关系和情感表达")
    async def set_intimacy(self, event: AstrMessageEvent):
        """整段覆盖当前场景的「亲密关系与情感表达」词条（AI 不会改它）。"""
        async for result in self._intimacy_flow(event):
            yield result

    @fleet.command("修改亲密关系和情感表达")
    async def fleet_set_intimacy(self, event: AstrMessageEvent):
        """同 /修改亲密关系和情感表达（命令组入口）。"""
        async for result in self._intimacy_flow(event):
            yield result

    async def _intimacy_flow(self, event: AstrMessageEvent):
        """用户直接书写「亲密关系与情感表达」，整段覆盖。

        为什么不交给模型维护：这条词条写的是关系与情感表达方式，最容易被
        「这一轮聊得亲近」误导而越写越甜、越写越长。用户自己写一次，
        存进去是什么就是什么；模型只负责读，不负责改。
        """
        await self._ensure_ready()
        marker = "修改亲密关系和情感表达"
        raw = str(event.message_str or "").strip()
        rest = raw.split(marker, 1)[1].strip() if marker in raw else ""
        if rest in ("清空", "清除", "删除"):
            rest = ""
        elif not rest:
            yield event.plain_result(
                "用法：/fleet 修改亲密关系和情感表达 <内容>（整段覆盖当前场景）；"
                "发送「清空」可清空。")
            return
        scene = await self.svc.scene(**self._scene_args(event))
        try:
            entry = await self.svc.set_resident(scene, "intimacy", rest)
        except ValueError as exc:
            yield event.plain_result(str(exc))
            return
        where = "本群" if scene.is_group else "私聊"
        if not entry.text:
            yield event.plain_result(f"已清空{where}的「亲密关系与情感表达」。")
            return
        yield event.plain_result(
            f"已更新{where}的「亲密关系与情感表达」"
            f"（{len(entry.text)}/{self._resident_limit('intimacy')} 字），整段覆盖。")

    async def _resident_prompt_flow(self, event: AstrMessageEvent):
        """导出注入块原文，不改写、不摘要。

        复用 `inject_block(query="")`，看到的就是模型每轮收到的那份提示词
        ——含数据边界声明、维护约定与闭合标记，而不是六条词条的二手摘要。
        query 留空，避免带上只在某一轮有意义的「本轮核对」提示。
        """
        await self._ensure_ready()
        scene = await self.svc.scene(**self._scene_args(event))
        block = await self.svc.inject_block(scene, "")
        if INJECT_OPEN not in block:
            yield event.plain_result("当前场景没有可导出的常驻记忆提示词。")
            return
        where = f"本群（{scene.group_id}）" if scene.is_group else "私聊"
        yield event.plain_result(
            f"【{where}常驻记忆提示词｜模型每轮实际收到的原文】\n{block}"
        )

    def _admin_help_text(self, event: AstrMessageEvent) -> str:
        """管理员帮助的文案。非管理员只给一句指路，不展开管理员指令。"""
        if not self._is_admin(event):
            return "该命令需要管理员权限。普通指令可用 /hc帮助 查看。"
        return render_help(admin=True)

    @filter.command("hc帮助")
    async def hc_help(self, event: AstrMessageEvent):
        """列出普通指令；管理员指令用 /hc管理员帮助 查看。"""
        yield event.plain_result(render_help(admin=False))

    @filter.command("hc管理员帮助")
    async def hc_admin_help(self, event: AstrMessageEvent):
        """列出全部指令，含管理员指令。"""
        yield event.plain_result(self._admin_help_text(event))

    @fleet.command("帮助")
    async def fleet_help(self, event: AstrMessageEvent):
        """同 /hc帮助（命令组入口）。"""
        yield event.plain_result(render_help(admin=False))

    @fleet.command("管理员帮助")
    async def fleet_admin_help(self, event: AstrMessageEvent):
        """同 /hc管理员帮助。"""
        yield event.plain_result(self._admin_help_text(event))

    # ------------------------------------------------------------ 记忆导出

    @staticmethod
    def _command_args(event: AstrMessageEvent, *names: str) -> list[str]:
        """取命令参数，兼容不同版本 `message_str` 是否含命令词。

        现有命令用 `parts[1]` 定位参数，Implicitly 假定 message_str 的形态；
        一个新入口不该把这种假设再复制一份，所以这里按名字把开头那几个
        命令词吃掉，剩什么就是参数。
        """
        text = str(getattr(event, "message_str", "") or "")
        tokens = [t.strip().lstrip("/") for t in text.split() if t.strip()]
        known = set(names) | {"fleet"}
        while tokens and tokens[0] in known:
            tokens.pop(0)
        return tokens

    def _export_dir(self) -> str:
        """导出文件放在插件自己的数据目录，不碰用户目录。"""
        out = os.path.join(_default_data_dir(), "exports")
        os.makedirs(out, exist_ok=True)
        return out

    @staticmethod
    def _file_component(path: str):
        """构造 File 组件。返回 None 表示当前宿主版本不支持文件组件。

        必须同时给 `url`：OneBot 侧只带裸路径会报「识别 URL 失败」
        （retcode 1200），`file:///` 形式才是协议端认的。老版本 File 没有
        url 参数，所以逐级降级，而不是一上来就 TypeError 打断命令。
        """
        try:
            from astrbot.api.message_components import File
        except ImportError:
            return None
        name = os.path.basename(path)
        uri = Path(path).resolve().as_uri()
        for kwargs in (
            {"file": path, "name": name, "url": uri},
            {"file": uri, "name": name},
            {"file": path, "name": name},
        ):
            try:
                return File(**kwargs)
            except TypeError:
                continue
        return None

    async def _export_flow(self, event: AstrMessageEvent):
        """「提取记忆」的完整流程。两个命令入口共用，避免行为分叉。"""
        await self._ensure_ready()
        if not as_flag(self._get_cfg("export_enabled", True), True):
            yield event.plain_result("记忆导出已在插件设置里关闭。")
            return

        scene = await self.svc.scene(**self._scene_args(event))
        args = self._command_args(event, "提取记忆")
        target = args[0] if args else str(scene.owner_id)
        # 默认只导自己的。带参数就是「指定别人」，那一道闸必须是管理员，
        # 否则群友打一句命令就能拿走另一个人的全部私聊原文。
        if target and target != str(scene.owner_id) and not self._is_admin(event):
            yield event.plain_result(
                "只能导出自己的记忆。指定他人需要管理员权限。"
            )
            return

        pid = self._platform_id(event)
        # 原文全量导出，不再按条数截断；唯一上限是文件大小（下面按字节查）。
        data = await self.svc.export_owner(platform_id=pid, owner_id=target)
        if not (data["resident"] or data["memories"] or data["messages"]):
            who = "你" if target == str(scene.owner_id) else target
            yield event.plain_result(f"这个机器人账号下还没有{who}的记忆数据。")
            return

        from hermes_fleet.export import (
            MAX_EXPORT_BYTES, check_export_size, export_filename,
            render_chat, render_memory_config, stale_exports,
        )

        note = self.registry.note_of(pid)
        now = time.time()
        # bot_id / owner_id 由 data 提供，不能重复显式传（会 TypeError）。
        chat_doc = render_chat(note=note, version=PLUGIN_VERSION, now=now, **{
            k: v for k, v in data.items()
            if k in ("bot_id", "owner_id", "messages", "message_total")
        })
        cfg_doc = render_memory_config(note=note, version=PLUGIN_VERSION, now=now, **{
            k: v for k, v in data.items()
            if k in ("bot_id", "owner_id", "resident", "memories", "memory_total")
        })

        over, size = check_export_size(chat_doc, cfg_doc)
        if over:
            yield event.plain_result(
                f"导出失败：记忆数据约 {size / 1024 / 1024:.1f} MB，"
                f"超过 {MAX_EXPORT_BYTES // 1024 // 1024} MB 上限。"
                "请联系管理员调整导出策略。"
            )
            return

        out_dir = self._export_dir()
        try:
            entries = [
                (n, os.path.getmtime(os.path.join(out_dir, n)))
                for n in os.listdir(out_dir)
                if n.lower().endswith((".md", ".txt"))
            ]
            keep_days = float(self._get_cfg("export_keep_days", 7) or 7)
            for stale in stale_exports(entries, now=now, keep_days=keep_days):
                try:
                    os.remove(os.path.join(out_dir, stale))
                except OSError:
                    pass
        except Exception:
            logger.warning(f"[hermes_fleet] 清理旧导出失败:\n{traceback.format_exc(limit=3)}")

        def _save(kind: str, doc: str) -> str:
            name = export_filename(pid, target, now, kind=kind)
            path = os.path.join(out_dir, name)
            seq = 1
            while os.path.exists(path):  # 同一秒内连发两次
                stem, ext = os.path.splitext(name)
                path = os.path.join(out_dir, f"{stem}-{seq}{ext}")
                seq += 1
            # 显式 UTF-8：Windows 默认 cp936，含 emoji 的记忆写下去会乱码。
            with open(path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(doc)
            return path

        cfg_path = _save("memory", cfg_doc)
        chat_path = _save("chat", chat_doc)

        yield event.plain_result(
            f"已整理：常驻 {len(data['resident'])} 条，"
            f"归档 {data['memory_total']} 条，"
            f"聊天原文 {len(data['messages'])} 条（全量）。两份文件随后发送。"
        )
        # 先发记忆配置（小、可导入），再发原文（大）。分开发避免单条消息
        # 太大被平台拒收；任一平台不支持组件时给出本地路径兜底。
        component = self._file_component(cfg_path)
        if component is None:
            yield event.plain_result(
                "当前环境不支持发送文件组件，记忆配置已保存在：\n" + cfg_path
            )
        else:
            yield event.chain_result([component])

        component = self._file_component(chat_path)
        if component is None:
            yield event.plain_result("聊天原文已保存在：\n" + chat_path)
        else:
            yield event.chain_result([component])

    @filter.command("提取记忆")
    async def export_memory(self, event: AstrMessageEvent):
        """把「你 + 本机器人」的常驻、归档和聊天原文分两份文件发给你。"""
        async for result in self._export_flow(event):
            yield result

    @fleet.command("提取记忆")
    async def fleet_export_memory(self, event: AstrMessageEvent):
        """同 /提取记忆；可带用户标识导出他人（仅管理员）。"""
        async for result in self._export_flow(event):
            yield result

    @filter.command("导入记忆")
    async def import_memory(self, event: AstrMessageEvent):
        """附上「记忆配置」文件，把里面的常驻与归档记忆导入到本账号下。

        常驻按词条覆盖，归档追加。导入前请确认文档来源可信。
        """
        async for result in self._import_flow(event):
            yield result

    @fleet.command("导入记忆")
    async def fleet_import_memory(self, event: AstrMessageEvent):
        """同 /导入记忆（命令组入口）。"""
        async for result in self._import_flow(event):
            yield result

    async def _import_flow(self, event: AstrMessageEvent):
        """导入记忆配置的完整流程。两个命令入口共用。"""
        await self._ensure_ready()
        if not as_flag(self._get_cfg("export_enabled", True), True):
            yield event.plain_result("记忆导入已在插件设置里关闭。")
            return

        from hermes_fleet.export import MAX_EXPORT_BYTES, parse_memory_config

        # 从消息里找 File 组件。命令词本身可能和文件同一条消息发出，
        # get_messages() 只包含组件，不含命令文本，逐个找即可。
        file_comp = None
        try:
            for comp in event.get_messages():
                if getattr(comp, "type", None) and str(getattr(comp.type, "value", "")).lower() == "file":
                    file_comp = comp
                    break
                if comp.__class__.__name__.lower() == "file":
                    file_comp = comp
                    break
        except Exception:
            file_comp = None
        if file_comp is None:
            yield event.plain_result(
                "请把「记忆配置」文件作为附件和命令一起发来"
                "（文件名以 hermes-memory- 开头）。"
            )
            return

        try:
            path = await file_comp.get_file()
        except Exception:
            path = ""
        if not path or not os.path.exists(path):
            yield event.plain_result("无法读取附件文件，请重试或换一个平台发送。")
            return

        try:
            if os.path.getsize(path) > MAX_EXPORT_BYTES:
                yield event.plain_result("附件超过 100MB，拒绝导入。")
                return
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                text = fh.read()
            payload = parse_memory_config(text)
        except ValueError as exc:
            yield event.plain_result(f"导入失败：{exc}")
            return
        except OSError:
            yield event.plain_result("附件读取失败，请重试。")
            return

        scene = await self.svc.scene(**self._scene_args(event))
        pid = self._platform_id(event)
        try:
            result = await self.svc.import_owner(
                platform_id=pid, owner_id=str(scene.owner_id), payload=payload,
            )
        except ValueError as exc:
            yield event.plain_result(f"导入失败：{exc}")
            return

        yield event.plain_result(
            "导入完成：常驻 "
            f"{result['resident_imported']} 条（按词条覆盖），"
            f"归档记忆 {result['memories_imported']} 条（追加）。"
            + (f"来源文档记录的是 {payload['bot_id']} / {payload['owner_id']}，"
               "已导入到当前账号。" if payload.get("bot_id") else "")
        )

    @fleet.command("消息总结为记忆", alias={"总结"})
    async def fleet_summarize(self, event: AstrMessageEvent):
        """手动跑一轮总结（管理员）。用来验证模型链通不通，不必等 15 分钟。"""
        if not self._is_admin(event):
            yield event.plain_result("该命令需要管理员权限。")
            return
        yield event.plain_result("开始总结，完成后回报结果……")
        try:
            # 手动命令＝明确要求，与面板按钮同一语义：不看条数阈值。
            note = await self.summarize_pass(force=True)
        except Exception as exc:
            yield event.plain_result(f"总结失败：{exc}")
            return
        yield event.plain_result(f"总结完成：{note}")

    @fleet.command("整理")
    async def fleet_consolidate(self, event: AstrMessageEvent):
        """手动跑一轮整理：把重复记忆合并（管理员）。"""
        if not self._is_admin(event):
            yield event.plain_result("该命令需要管理员权限。")
            return
        yield event.plain_result("开始整理，完成后回报结果……")
        try:
            note = await self.consolidate_pass()
        except Exception as exc:
            yield event.plain_result(f"整理失败：{exc}")
            return
        yield event.plain_result(f"整理完成：{note}")

    @fleet.command("账号列表")
    async def fleet_bots(self, event: AstrMessageEvent):
        if not self._is_admin(event):
            yield event.plain_result("该命令需要管理员权限。")
            return
        st = self.registry.stats()
        files = st["files_on_disk"] or []
        yield event.plain_result(
            "库目录：" + str(st["root"]) + "\n"
            + ("\n".join(f"- {f}" for f in files) if files else "（还没有任何账号写过数据）")
        )

    @fleet.command("删除账号记忆")
    async def fleet_purge(self, event: AstrMessageEvent):
        if not self._is_admin(event):
            yield event.plain_result("该命令需要管理员权限。")
            return
        args = self._command_args(event, "删除账号记忆")
        if not args:
            yield event.plain_result(
                "用法：/fleet 删除账号记忆 <账号id>\n"
                "第一次发送只显示警告、不会删除；确认后要把 id 再写一遍并加「确认」。"
            )
            return
        target = args[0].strip()
        # 二次确认。物理删除没有回滚，误触一次就是整库消失；多打四个字换回来。
        # 注意这不是「只删你一个人的记录」——删的是这个机器人账号的整个库，
        # 该账号下所有用户的记忆都会一起没，警告必须说清楚。
        if len(args) < 2 or args[1].strip() not in ("确认", "确认删除", "confirm"):
            yield event.plain_result(
                f"⚠ 即将删除机器人账号 {target} 的全部数据。\n"
                "这不是只删一个人的记录，而是该账号名下所有用户的：\n"
                "· 全部归档记忆（含已合并的历史）\n"
                "· 全部对话记录（消息原文、未总结的消息）\n"
                "· 全部常驻词条（称呼、人设、画像、偏好、规则、口吻示例）\n"
                "· 身份映射与账号备注\n"
                "物理删除，永不可恢复。\n\n"
                f"确认无误请发送：\n/fleet 删除账号记忆 {target} 确认"
            )
            return
        ok = self.registry.purge(target)
        yield event.plain_result(
            f"已删除账号 {target} 的记忆库。" if ok else f"账号 {target} 没有可删除的记忆库。"
        )

    # ------------------------------------------------------------ 后台总结

    async def summarize_pass(self, *, max_bots: int = 25,
                             force: bool = False) -> str:
        """跑一轮总结：轮流处理各账号，每个账号最多几个会话。

        为什么要「轮流」而不是「每轮都从头扫」：100 个账号时，如果每轮都从
        第一个开始且中途到点退出，后面的账号永远轮不到。游标存在内存里，
        重启归零——可以接受，因为重启本来就是冷启动，重新从第一个开始也合理。

        为什么单账号失败要吞掉：一个账号的库文件损坏（磁盘满、被外部删了）
        不该让其余 99 个账号永远停止总结。

        `force=True` 供手动入口（面板「立刻总结」、`/fleet 消息总结为记忆`）用：不看
        条数与静默时间，有多少总结多少。后台循环不传，保持原来的触发条件。
        """
        if not as_flag(self._get_cfg("summarize_enabled", True), True):
            return "自动总结已关闭（配置里打开 summarize_enabled 后生效）"

        bots = self.registry.known_bots()
        if not bots:
            return "还没有任何账号产生过数据"

        start = self._bot_cursor % len(bots)
        order = bots[start:] + bots[:start]
        picked = order[:max(1, max_bots)]
        self._bot_cursor = (start + len(picked)) % max(1, len(bots))

        total = SummaryOutcome()
        cons = ConsolidateOutcome()
        # 整理只跑在「刚产生新记忆」的账号上：新条目才是重复的来源，
        # 没写新记忆的库每轮都扫一遍纯属空转。
        consolidate_on = as_flag(self._get_cfg("consolidate_enabled", True), True)
        for pid in picked:
            if not self._bot_flag(pid, "summarize_enabled", True):
                continue
            try:
                db = self.registry.get(pid)
                outcome = await self.summarizer.run_bot(
                    self.svc.bot_of(pid),
                    messages=db.messages,
                    memories=db.memories,
                    identities=db.identities,
                    force=force,
                )
            except Exception as exc:
                logger.error(f"[hermes_fleet] 账号 {pid} 总结失败：{exc}")
                continue
            total.add(outcome)
            if (consolidate_on and outcome.memories > 0
                    and self._bot_flag(pid, "consolidate_enabled", True)):
                try:
                    cons.add(await self.consolidator.run_bot(
                        self.svc.bot_of(pid), memories=db.memories))
                except Exception as exc:
                    logger.error(f"[hermes_fleet] 账号 {pid} 整理失败：{exc}")
        note = str(total)
        if cons.merged or cons.failures:
            note += "；整理：" + str(cons)
        return note

    async def consolidate_pass(self, *, max_bots: int = 10) -> str:
        """手动跑一轮整理（管理员）。用来验证整理逻辑，不必等后台。

        与总结不同，整理不要求有新记忆：手动命令的用途正是「把现有重复清一遍」，
        所以这里绕开「条数增长」的闸，但仍然受每轮合并上限约束。
        """
        bots = self.registry.known_bots()
        if not bots:
            return "还没有任何账号产生过数据"
        total = ConsolidateOutcome()
        for pid in bots[: max(1, max_bots)]:
            if not self._bot_flag(pid, "consolidate_enabled", True):
                continue
            try:
                db = self.registry.get(pid)
                # 重置该账号的节流状态，让手动命令立刻生效
                total.add(await self.consolidator.run_bot(
                    self.svc.bot_of(pid), memories=db.memories, force=True))
            except Exception as exc:
                logger.error(f"[hermes_fleet] 账号 {pid} 整理失败：{exc}")
                total.failures += 1
                total.last_error = str(exc)
        return str(total)

    async def _bg_loop(self):
        """后台循环。间隔可配，默认 15 分钟。

        用 `asyncio.sleep` 而不是 `while True: await work()`：总结是长任务，
        连续跑会把事件循环占满，反过来拖慢所有账号的对话响应。
        每轮之间必须真的让出控制权。
        """
        interval = max(1.0, float(self._get_cfg("summarize_interval_minutes", 15))) * 60
        # 启动后先等一会儿：刚重启时所有适配器都在重连，此时抢 CPU 只会
        # 让连接建立更慢。
        await asyncio.sleep(min(60.0, interval))
        while True:
            try:
                note = await self.summarize_pass()
                if "新增记忆" in note or "失败" in note:
                    logger.info(f"[hermes_fleet] 自动总结：{note}")
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.error(f"[hermes_fleet] 自动总结异常：\n{traceback.format_exc(limit=5)}")
            await asyncio.sleep(interval)

    async def _vector_loop(self):
        """向量索引的后台同步循环。

        与总结循环分开而不是合在一起：两者的失败语义完全不同。总结失败是
        「这一轮没记住」，索引失败只是「语义召回晚一点可用」，后者不该
        因为前者持续失败而被一起拖住（反过来也一样）。

        只在配置了 embedding provider 时启动；`sync_all` 内部还会再按账号的
        recall_mode 过滤，不向量召回的账号一条 embedding 都不会发。
        """
        interval = max(1, int(self.vector.settings.sync_minutes)) * 60
        # 启动后先等一轮：刚重启时 migrate/适配器重连都在抢 IO，而索引
        # 没有任何实时性要求。
        await asyncio.sleep(min(120.0, interval))
        while True:
            try:
                note = await self.vector.sync_all(
                    mode_of=self.svc.recall_mode_of,
                    max_bots=self.vector.settings.sync_bots,
                )
                if note.get("added") or note.get("errors"):
                    logger.info(
                        f"[hermes_fleet] 向量索引：{note['bots']} 个账号，"
                        f"新增 {note['added']} 条，失败 {note['errors']} 个"
                    )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.error(
                    f"[hermes_fleet] 向量索引异常：\n{traceback.format_exc(limit=5)}"
                )
            await asyncio.sleep(interval)

    # ------------------------------------------------------------ 生命周期

    async def initialize(self):
        # 启动阶段不做任何重活：数据布局迁移、打开账号库、后台总结/向量索引
        # 全部推迟到 on_astrbot_loaded 之后的后台预热，首次使用前由 _ensure_ready 兜底。
        return

    async def _deferred_init(self) -> None:
        # 先把 v1 的平铺库搬进 per-bot 目录，再统计。迁移是幂等的，失败也
        # 不会动原文件；只有真的搬了账号才打日志，避免每次启动刷屏。
        try:
            mig = self.registry.migrate_v2(
                backup_dir=self.backup_root(), version=PLUGIN_VERSION
            )
            if mig.get("migrated"):
                logger.info(
                    f"[hermes_fleet] 已升级数据布局 v2：迁移 {len(mig['migrated'])} 个账号"
                    f"，迁移前备份 {mig.get('backup') or '（未启用）'}"
                )
            for item in mig.get("failed") or []:
                logger.error(
                    f"[hermes_fleet] 账号 {item.get('stem')} 迁移失败：{item.get('error')}"
                )
        except Exception:
            logger.error(
                f"[hermes_fleet] 数据布局迁移异常：\n{traceback.format_exc(limit=5)}"
            )

        st = self.registry.stats()
        logger.info(
            f"[hermes_fleet] v{PLUGIN_VERSION} 已加载，库目录 {st['root']}，"
            f"布局 {st['layout']}，"
            f"已有 {len(st['files_on_disk'])} 个账号库，"
            f"最多同时打开 {st['max_open']} 个"
        )
        self._register_web_apis()
        # 旧账号的 bot.json 没有 last_active_at：后台补一次真实值（要开库读
        # max(messages.ts)），不阻塞消息路径；补完页面就不再显示「—」。
        self._activity_task = asyncio.create_task(self._backfill_activity())
        if as_flag(self._get_cfg("summarize_enabled", True), True):
            self._bg_task = asyncio.create_task(self._bg_loop())
            logger.info("[hermes_fleet] 自动总结已启动")
        if self.vector.configured:
            self._vector_task = asyncio.create_task(self._vector_loop())
            logger.info(f"[hermes_fleet] 向量索引已启动：{self.vector.describe()}")
        if self.vector.settings.provider == "local":
            # 插件开着，本机模型就该在跑：启动即拉起，崩溃后自动重试。
            self._local_task = asyncio.create_task(self._local_guard_loop())

    async def _ensure_ready(self) -> None:
        """幂等地完成后台初始化；消息/命令/记忆工具入口使用资源前先调用。"""
        if self._ready:
            return
        async with self._ready_lock:
            if self._ready:
                return
            await self._deferred_init()
            self._ready = True

    async def _backfill_activity(self) -> None:
        """给升级前没有活跃记录的账号补一次真实时间（一次性、后台）。"""
        try:
            filled = await asyncio.to_thread(self.registry.backfill_activity)
            if filled:
                logger.info(f"[hermes_fleet] 已补齐 {filled} 个账号的最后活跃时间")
        except Exception:
            logger.error(
                f"[hermes_fleet] 补齐最后活跃时间失败：\n"
                f"{traceback.format_exc(limit=4)}"
            )

    @filter.on_astrbot_loaded()
    async def _prewarm(self) -> None:
        """AstrBot 启动完成后在后台预热，避免拖慢启动。"""
        await asyncio.sleep(30)
        try:
            await self._ensure_ready()
            logger.info("[hermes_fleet] 后台预热完成")
        except Exception:
            logger.error("[hermes_fleet] 后台预热失败", exc_info=True)

    async def _local_guard_loop(self) -> None:
        """本机模型的守护循环：装了就该在跑。

        - 插件启动后 2 秒拉起（已装好时），不等第一次索引轮次；
        - 进程意外退出 → 约一分钟内重试，连续失败按 1/2/4…10 分钟退避；
        - 用户手动点过「停止」→ 不再拉起，直到用户点「启动」。

        它解决的是「前后冲突」的另一半：关插件时 `terminate()` 已经停掉
        子进程；这里保证开插件之后一定会有一个（且只有一个）在跑。
        """
        await asyncio.sleep(2)
        while True:
            try:
                if self.local_embed.installed and not self.local_embed.ready:
                    await asyncio.to_thread(self.local_embed.ensure_alive, 60.0)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.error(
                    f"[hermes_fleet] 本机向量模型守护异常：\n"
                    f"{traceback.format_exc(limit=4)}")
            await asyncio.sleep(60)

    def backup_root(self) -> str:
        """备份落点：放在 `plugin_data/<插件>` 之外。

        卸载插件时勾「删除数据」会递归删掉 `plugin_data/<插件>` 和
        `config/<插件>_config.json`。备份若放在插件数据目录里，会跟着
        一起消失——而「误删插件」恰恰是最需要备份的场景。这里放在
        `data/hermes_fleet_backups/`，与 `plugin_data` 平级。
        """
        data_dir = os.path.dirname(os.path.dirname(_default_data_dir()))
        if not data_dir or data_dir == os.path.dirname(data_dir):
            data_dir = os.path.dirname(_default_data_dir())
        return os.path.join(data_dir, "hermes_fleet_backups")

    def _register_web_apis(self) -> None:
        """挂载管理台接口（页面见 views/fleet/）。

        导入用三级兜底，理由同 hermes_core：真实部署里插件未必以包的形式
        被加载，`from .webapi import ...` 会失败，需要退化到同名模块或
        直接按文件加载。任何一种都能工作时，不要把它们删掉「简化」——
        删掉之后只在某些部署方式下才炸，而且炸在加载期，很难归因。
        """
        try:
            try:
                from .webapi import FleetWebAPI
            except ImportError:
                try:
                    from webapi import FleetWebAPI
                except ImportError:
                    import importlib.util

                    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        "webapi.py")
                    spec = importlib.util.spec_from_file_location("fleet_webapi", path)
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    FleetWebAPI = mod.FleetWebAPI
            self._web_api = FleetWebAPI(self, PLUGIN_VERSION)
            self._web_api.register()
            logger.info("[hermes_fleet] 管理台接口已注册：/views/fleet/")
        except Exception:
            # 页面注册失败不能影响记忆功能本身：注入、落库、总结都不依赖它。
            logger.error(f"[hermes_fleet] 注册管理台接口失败：\n"
                         f"{traceback.format_exc(limit=5)}")

    async def terminate(self):
        """关停时先停后台任务，再逐库 checkpoint + 关连接。

        顺序不能反：后台任务可能正拿着某个库的连接在写，先关库会让它
        在 `closed database` 上抛异常；虽然不影响数据（写是事务的），
        但会糊住真正的关闭错误。
        """
        if self._activity_task is not None:
            self._activity_task.cancel()
            try:
                await self._activity_task
            except (asyncio.CancelledError, Exception):
                pass
            self._activity_task = None
        if self._bg_task is not None:
            self._bg_task.cancel()
            try:
                await self._bg_task
            except (asyncio.CancelledError, Exception):
                pass
            self._bg_task = None
        if self._vector_task is not None:
            self._vector_task.cancel()
            try:
                await self._vector_task
            except (asyncio.CancelledError, Exception):
                pass
            self._vector_task = None
        if self._local_task is not None:
            self._local_task.cancel()
            try:
                await self._local_task
            except (asyncio.CancelledError, Exception):
                pass
            self._local_task = None
        # 旁路库先于记忆库关闭：后台任务已经停了，这里只剩本地文件句柄。
        self.vector.close()
        # 本机模型是我们拉起的子进程，必须显式收掉，否则重载会留一堆孤儿。
        try:
            self.local_embed.stop()
        except Exception:
            logger.error(
                f"[hermes_fleet] 停止本机向量模型失败：\n"
                f"{traceback.format_exc(limit=4)}")
        try:
            self.registry.close_all()
        except Exception:
            logger.error(f"[hermes_fleet] 关闭记忆库失败:\n{traceback.format_exc(limit=4)}")
