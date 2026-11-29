"""SQLite 实现跑同一套一致性测试。

这是「SQLite 够用」这个结论的可执行证据：如果实现有语义偏差（跨 bot 泄露、
合并不可回滚、游标重复），这里会红。通过之后，把 `MemoryStore` 换成 Postgres
只需要再写一份同样只声明「我是哪种实现」的文件。
"""

from __future__ import annotations

import shutil
import sqlite3
import tempfile
import unittest

from hermes_contracts.clock import Clock, ManualClock
from hermes_contracts.conformance import MemoryStoreConformance
from hermes_contracts.conformance.fixtures import ALICE, BOT, key, memory
from hermes_contracts.ids import MemoryId
from hermes_contracts.ports import MemoryStore
from hermes_storage_sqlite import SqliteMemoryStore


class TestSqliteMemoryStore(MemoryStoreConformance):
    async def make_store(self, clock: Clock) -> MemoryStore:
        d = tempfile.mkdtemp(prefix="hss_")
        self.addCleanup(shutil.rmtree, d, True)
        store = SqliteMemoryStore(f"{d}/mem.db", clock=clock)
        self.addCleanup(store.close)
        return store


class TestMergeTargetGuard(unittest.IsolatedAsyncioTestCase):
    """合并到不存在的目标必须拒绝。

    否则 sources 的 `merged_into` 会指向一个不存在的 id：这些记忆从此对
    所有查询不可见，管理台也翻不出来，等于静默丢数据。内存实现这里是
    抛 NotFound 的，SQLite 实现不能更宽松。
    """

    def setUp(self) -> None:
        self.clock = ManualClock()
        d = tempfile.mkdtemp(prefix="hss_merge_")
        self.addCleanup(shutil.rmtree, d, True)
        self.store = SqliteMemoryStore(f"{d}/mem.db", clock=self.clock)
        self.addCleanup(self.store.close)

    async def test_merge_into_missing_target_is_rejected(self) -> None:
        src = await self.store.add(memory(self.clock))
        with self.assertRaises(ValueError):
            await self.store.merge([src.id], MemoryId(999_999), at=self.clock.now())
        still = await self.store.get(src.bot_id, src.id)
        self.assertIsNotNone(still)
        self.assertTrue(still.is_active, "拒绝合并后源记忆必须仍然可见")


class TestSupersede(unittest.IsolatedAsyncioTestCase):
    """版本取代：旧内容必须留着，但默认不召回。"""

    def setUp(self) -> None:
        self.clock = ManualClock()
        d = tempfile.mkdtemp(prefix="hss_sup_")
        self.addCleanup(shutil.rmtree, d, True)
        self.store = SqliteMemoryStore(f"{d}/mem.db", clock=self.clock)
        self.addCleanup(self.store.close)

    async def test_被取代的旧版本默认不可见但历史可查(self) -> None:
        old = await self.store.add(memory(self.clock, content="用户不喜欢烤肠"))
        new = await self.store.add(memory(
            self.clock, content="用户超级喜欢吃烤肠", ts=self.clock.now() + 10))
        self.assertTrue(await self.store.mark_superseded(
            old.id, new.id, at=self.clock.now()))

        active = await self.store.list_active(key(), limit=10)
        ids = [int(m.id) for m in active]
        self.assertIn(int(new.id), ids)
        self.assertNotIn(int(old.id), ids, "旧版本不该出现在整理/管理列表")
        self.assertEqual(await self.store.count_active(BOT), 1)

        q = "烤肠"
        current = await self.store.search_candidates(
            key(), query=q, viewer=ALICE, viewer_group="", limit=10)
        self.assertNotIn(int(old.id), [int(m.id) for m in current])

        history = await self.store.search_candidates(
            key(), query=q, viewer=ALICE, viewer_group="", limit=10,
            include_superseded=True)
        self.assertIn(int(old.id), [int(m.id) for m in history])

        kept = await self.store.get(BOT, old.id)
        self.assertIsNotNone(kept)
        self.assertEqual(int(kept.superseded_by), int(new.id))
        self.assertIn("不喜欢", kept.content, "旧内容绝不能丢，要能回答「以前」")

    async def test_自环与已失效的目标都拒绝(self) -> None:
        a = await self.store.add(memory(self.clock, content="A"))
        b = await self.store.add(memory(self.clock, content="B"))
        self.assertFalse(await self.store.mark_superseded(a.id, a.id, at=0))

        await self.store.mark_superseded(a.id, b.id, at=0)
        # 幂等：重复标记不再生效
        self.assertFalse(await self.store.mark_superseded(a.id, b.id, at=0))
        # 不能把条目的新版本指向一个已经失效的节点
        c = await self.store.add(memory(self.clock, content="C"))
        self.assertFalse(await self.store.mark_superseded(c.id, a.id, at=0))

    async def test_老库自动补列(self) -> None:
        d = tempfile.mkdtemp(prefix="hss_mig_")
        self.addCleanup(shutil.rmtree, d, True)
        path = f"{d}/old.db"
        conn = sqlite3.connect(path)
        conn.executescript("""
        create table memories (
          id integer primary key autoincrement, bot_id text not null,
          scope text not null, visibility text not null,
          owner_id text not null default '', group_id text not null default '',
          kind text not null default 'fact', source text not null default '',
          content text not null, ts real not null,
          updated_ts real not null default 0, merged_into integer not null default 0,
          hits integer not null default 0, importance real not null default 0,
          pinned integer not null default 0);
        insert into memories(bot_id,scope,visibility,owner_id,content,ts)
          values ('bot_alpha','user','private','alice','老记忆',1.0);
        """)
        conn.commit()
        conn.close()

        store = SqliteMemoryStore(path, clock=self.clock)
        self.addCleanup(store.close)
        rows = await store.list_active(key(), limit=10)
        self.assertEqual([m.content for m in rows], ["老记忆"])
        self.assertEqual(rows[0].superseded_by, 0)


if __name__ == "__main__":
    unittest.main()
