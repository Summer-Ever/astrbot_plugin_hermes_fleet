"""账号「最后活跃」：只认真实对话，不认库文件 mtime。

背景（真实事故）：账号列表原来按 memory.db/-wal/-shm 的 mtime 排序与告警，
但插件每次探统计、LRU 驱逐、关库都会 checkpoint，`-shm` 更是任何访问都
刷新。结果所有账号都显示「刚刚/一小时前」，沉默了几天的账号永远不告警。
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
for p in ("contracts", "recall", "storage_sqlite", "fleet"):
    sys.path.insert(0, str(_ROOT / "packages" / p / "src"))

from hermes_contracts import Message  # noqa: E402
from hermes_fleet import BotRegistry, bot_file_stem  # noqa: E402
from hermes_fleet.console import accounts_view  # noqa: E402
from hermes_fleet.registry import ACTIVITY_TOUCH_GAP  # noqa: E402


class ActivityBase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="fleet-activity-")
        self.root = os.path.join(self.tmp, "bots")
        self.reg = BotRegistry(self.root, max_open=2)
        self.reg.get("qq-01")
        self.reg.close_bot("qq-01")

    def tearDown(self) -> None:
        self.reg.close_all()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _meta_path(self, pid: str = "qq-01") -> str:
        return os.path.join(self.root, "bots", bot_file_stem(pid), "bot.json")

    def _read_meta(self, pid: str = "qq-01") -> dict:
        with open(self._meta_path(pid), encoding="utf-8") as fp:
            return json.load(fp)

    def _row(self, pid: str = "qq-01") -> dict:
        rows = [r for r in self.reg.accounts() if r["platform_id"] == pid]
        self.assertTrue(rows, "账号应出现在 accounts() 里")
        return rows[0]


class TestTouch(ActivityBase):
    def test_new_account_starts_unknown(self) -> None:
        self.assertEqual(self._row()["last_active_at"], 0.0)
        view = accounts_view(self.reg.accounts(), now=1_800_000_000.0)
        item = view["items"][0]
        self.assertIsNone(item["age_days"])
        self.assertFalse(item["stale"])

    def test_touch_persists(self) -> None:
        self.assertTrue(self.reg.touch("qq-01", ts=1_000.0))
        self.assertAlmostEqual(self._row()["last_active_at"], 1_000.0)
        # 新实例从磁盘读得到
        again = BotRegistry(self.root, max_open=2)
        try:
            row = [r for r in again.accounts() if r["platform_id"] == "qq-01"][0]
            self.assertAlmostEqual(row["last_active_at"], 1_000.0)
        finally:
            again.close_all()

    def test_touch_throttles_and_never_goes_back(self) -> None:
        self.reg.touch("qq-01", ts=1_000.0)
        self.assertFalse(self.reg.touch("qq-01", ts=1_000.0 + ACTIVITY_TOUCH_GAP / 2))
        self.assertAlmostEqual(self._row()["last_active_at"], 1_000.0)
        self.assertTrue(self.reg.touch("qq-01", ts=1_000.0 + ACTIVITY_TOUCH_GAP))
        self.assertAlmostEqual(
            self._row()["last_active_at"], 1_000.0 + ACTIVITY_TOUCH_GAP)
        # 乱序的旧时间不能把新值覆盖回去
        self.assertFalse(self.reg.touch("qq-01", ts=500.0))
        self.assertAlmostEqual(
            self._row()["last_active_at"], 1_000.0 + ACTIVITY_TOUCH_GAP)

    def test_touch_unknown_account_does_not_create_files(self) -> None:
        self.assertFalse(self.reg.touch("never-seen", ts=1_000.0))
        self.assertFalse(os.path.exists(self._meta_path("never-seen")))


class TestFileMtimeIsIgnored(ActivityBase):
    def test_shm_mtime_does_not_count_as_activity(self) -> None:
        path = self.reg.db_path("qq-01")
        old = 1_700_000_000.0
        os.utime(path, (old, old))
        for suffix in ("-wal", "-shm"):
            p = path + suffix
            if not os.path.exists(p):
                open(p, "wb").close()
            os.utime(p, (old, old))
        # 模拟「刚被管理台打开过」：-shm 变成最新
        os.utime(path + "-shm", (old + 10_000, old + 10_000))
        row = self._row()
        self.assertLess(row["last_write_at"], old + 5_000,
                        "-shm 的 mtime 不该被当成最近写入")

    def test_stale_uses_activity(self) -> None:
        now = 1_800_000_000.0
        self.reg.touch("qq-01", ts=now - 30 * 86400)
        view = accounts_view(self.reg.accounts(), stale_days=7, now=now)
        self.assertTrue(view["items"][0]["stale"])


class TestBackfill(ActivityBase):
    def test_backfill_reads_latest_message_ts(self) -> None:
        db = self.reg.get("qq-01")

        async def add() -> None:
            await db.messages.append_batch([
                Message(bot_id="qq-01", session_id="s1", role="user",
                        content="hi", ts=12_345.0),
                Message(bot_id="qq-01", session_id="s1", role="assistant",
                        content="hello", ts=12_346.0),
            ])

        asyncio.run(add())
        self.reg.close_bot("qq-01")

        # 模拟升级前的 bot.json：没有 last_active_at
        meta = self._read_meta()
        meta.pop("last_active_at", None)
        with open(self._meta_path(), "w", encoding="utf-8") as fp:
            json.dump(meta, fp, ensure_ascii=False)

        fresh = BotRegistry(self.root, max_open=2)
        try:
            self.assertEqual(fresh.backfill_activity(), 1)
            row = [r for r in fresh.accounts() if r["platform_id"] == "qq-01"][0]
            self.assertAlmostEqual(row["last_active_at"], 12_346.0)
            # 已经补过的账号不再重复查库
            self.assertEqual(fresh.backfill_activity(), 0)
        finally:
            fresh.close_all()

    def test_backfill_skips_accounts_without_messages(self) -> None:
        fresh = BotRegistry(self.root, max_open=2)
        try:
            self.assertEqual(fresh.backfill_activity(), 0)
        finally:
            fresh.close_all()


if __name__ == "__main__":
    unittest.main()
