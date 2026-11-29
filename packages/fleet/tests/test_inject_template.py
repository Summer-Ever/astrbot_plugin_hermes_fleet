"""注入提示词模板：默认等价、自定义生效、坏模板被拒。

这个功能的风险点很集中：模板一改，注入块可能
  1. 和旧版不再一致（用户没配过却变了行为）；
  2. 丢掉块边界标记（同一轮重复注入、无限变长）；
  3. 丢掉 `{{blocks}}`（常驻白存，用户看不到效果）。
三条都写成用例，改渲染逻辑时先过这里。
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
for p in ("contracts", "storage_sqlite", "recall", "fleet"):
    sys.path.insert(0, str(_ROOT / "packages" / p / "src"))

from hermes_contracts import ResidentBlock  # noqa: E402
from hermes_fleet import MemoryService  # noqa: E402
from hermes_fleet.registry import BotRegistry  # noqa: E402
from hermes_fleet.resident import (  # noqa: E402
    INJECT_CLOSE,
    INJECT_OPEN,
    MAINT_NOTES,
    default_template,
    has_inject_block,
    render_inject,
    validate_template,
)

BLOCKS = {
    ResidentBlock.ADDRESS: "小满",
    ResidentBlock.USER: "27 岁，杭州",
}


class DefaultTemplateTest(unittest.TestCase):
    """没配过模板时，行为必须与旧版逐字节一致。"""

    def test_与内置拼装路径一致(self) -> None:
        cases = [
            (dict(BLOCKS), False, ""),
            (dict(BLOCKS), True, ""),
            ({}, False, ""),
            ({}, True, ""),
            (dict(BLOCKS), True, "我毕业了"),
        ]
        for blocks, is_group, query in cases:
            with self.subTest(is_group=is_group, query=query, n=len(blocks)):
                self.assertEqual(
                    render_inject(blocks, is_group=is_group, query=query),
                    render_inject(blocks, is_group=is_group, query=query,
                                  template=default_template()),
                )

    def test_结构行保留(self) -> None:
        text = render_inject(BLOCKS, is_group=False, template=default_template())
        self.assertTrue(text.startswith(INJECT_OPEN))
        self.assertTrue(text.endswith(INJECT_CLOSE))
        self.assertTrue(has_inject_block([text]))


class CustomTemplateTest(unittest.TestCase):
    def test_改措辞真的生效(self) -> None:
        tpl = default_template().replace("[记忆使用约定]", "[记忆说明]")
        text = render_inject(BLOCKS, is_group=False, template=tpl)
        self.assertIn("[记忆说明]", text)
        self.assertNotIn("[记忆使用约定]", text)

    def test_词条按占位符插入(self) -> None:
        tpl = "{{open}}\n自定义开头\n{{blocks}}\n{{close}}"
        text = render_inject(BLOCKS, is_group=False, template=tpl)
        self.assertIn("自定义开头", text)
        self.assertIn("小满", text)
        self.assertIn("27 岁，杭州", text)

    def test_空片段整行消失(self) -> None:
        tpl = "{{open}}\n{{group}}\n{{header}}\n{{blocks}}\n{{note}}\n{{close}}"
        private = render_inject(BLOCKS, is_group=False, template=tpl)
        self.assertNotIn("\n\n", private)
        group = render_inject(BLOCKS, is_group=True, template=tpl)
        self.assertIn("群聊", group)

    def test_词条里的占位符不被二次展开(self) -> None:
        """词条正文来自历史对话，里面写 `{{note}}` 不能被当成系统占位符。"""
        tpl = "{{open}}\n{{blocks}}\n{{note}}\n{{close}}"
        text = render_inject(
            {ResidentBlock.RULES: "用户在聊 {{note}} 这个词"},
            is_group=False, template=tpl)
        self.assertIn("{{note}}", text)

    def test_自定义模板仍能识别注入块(self) -> None:
        tpl = "{{open}}\n自定义开头\n{{blocks}}\n{{close}}"
        text = render_inject(BLOCKS, is_group=False, template=tpl)
        self.assertTrue(has_inject_block([{"role": "user", "content": text}]))

    def test_维护约定在默认模板里(self) -> None:
        text = render_inject(BLOCKS, is_group=False, template=default_template())
        for note in MAINT_NOTES:
            self.assertIn(note, text)


class ValidateTemplateTest(unittest.TestCase):
    def test_默认模板通过(self) -> None:
        self.assertEqual(validate_template(default_template()), "")

    def test_空模板被拒(self) -> None:
        self.assertTrue(validate_template(""))

    def test_缺词条占位符被拒(self) -> None:
        msg = validate_template("{{open}}\n{{close}}")
        self.assertIn("{{blocks}}", msg)

    def test_缺块边界被拒(self) -> None:
        self.assertIn("块首", validate_template("{{blocks}}"))
        self.assertIn("块尾", validate_template("{{open}}\n{{blocks}}"))

    def test_字面边界也接受(self) -> None:
        tpl = INJECT_OPEN + "\n{{blocks}}\n" + INJECT_CLOSE
        self.assertEqual(validate_template(tpl), "")

    def test_超长被拒(self) -> None:
        tpl = default_template() + "啊" * 9000
        self.assertIn("太长", validate_template(tpl))


class ServiceWiringTest(unittest.IsolatedAsyncioTestCase):
    """回调要每轮现读：保存模板后，不重建 service 就生效。"""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.reg = BotRegistry(str(Path(self.tmp.name) / "bots"), max_open=2)
        self.addCleanup(self.reg.close_all)
        self.current = {"template": ""}
        self.svc = MemoryService(
            self.reg, inject_template_of=lambda: self.current["template"])

    async def test_改模板下一轮就生效(self) -> None:
        scene = await self.svc.scene("qq-01", "u1", "", is_group=False)
        await self.svc.set_resident(scene, "address", "小满")

        before = await self.svc.inject_block(scene, "早")
        self.assertIn(MAINT_NOTES[0], before)

        self.current["template"] = default_template().replace(
            "[记忆使用约定]", "[记忆说明]")
        after = await self.svc.inject_block(scene, "早")
        self.assertIn("[记忆说明]", after)
        self.assertNotIn("[记忆使用约定]", after)

    async def test_回调抛错时退回默认(self) -> None:
        scene = await self.svc.scene("qq-01", "u1", "", is_group=False)
        svc = MemoryService(self.reg, inject_template_of=self._boom)
        text = await svc.inject_block(scene, "早")
        self.assertIn(INJECT_OPEN, text)

    @staticmethod
    def _boom() -> str:
        raise RuntimeError("配置读不到")


if __name__ == "__main__":
    unittest.main()
