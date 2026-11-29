"""语义配对（整理用）的单元测试：阈值、反义粗筛、缓存与降级。

这里刻意不连真的 embedding 服务：`similar_pairs` 只负责「把向量变成
候选对」，真正决定合不合并的是模型，所以用可控向量就能把边界钉死。
"""

from __future__ import annotations

import unittest

from hermes_fleet.vector import VectorGlue, VectorSettings


class FakeEmbedder:
    enabled = True

    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self.mapping = mapping
        self.calls = 0

    async def embed(self, texts):
        self.calls += 1
        return [self.mapping[t] for t in texts]


class BrokenEmbedder:
    enabled = True

    async def embed(self, texts):
        raise RuntimeError("embedding 没起来")


def _glue(embedder) -> VectorGlue:
    return VectorGlue(
        None,  # 语义配对不碰 registry
        VectorSettings(provider="local", batch_size=8),
        embedder=embedder,
    )


class TestSimilarPairs(unittest.IsolatedAsyncioTestCase):
    async def test_高相似且同极性的才进候选(self) -> None:
        texts = ["阿漂喜欢吃烤肠", "阿漂讨厌吃烤肠", "阿漂爱吃烤肠", "用户养了两只猫"]
        glue = _glue(FakeEmbedder({
            texts[0]: [1.0, 0.0],
            texts[1]: [1.0, 0.01],   # 与「喜欢」余弦≈0.999，但极性相反
            texts[2]: [0.99, 0.02],
            texts[3]: [0.0, 1.0],
        }))
        pairs = await glue.similar_pairs(texts, threshold=0.9)
        self.assertEqual(pairs, [(0, 2)], "反义对被否定词粗筛挡掉，无关对不成立")

    async def test_否定句即使余弦极高也不配对(self) -> None:
        """实测「过敏 / 不过敏」余弦 0.965，只按动词表收窄会漏掉。"""
        texts = ["用户对花生过敏", "用户对花生不过敏"]
        glue = _glue(FakeEmbedder({texts[0]: [1.0, 0.0], texts[1]: [0.999, 0.01]}))
        self.assertEqual(await glue.similar_pairs(texts, threshold=0.9), [])

    async def test_低于阈值的不进候选(self) -> None:
        texts = ["甲喜欢乌龙茶", "乙喜欢龙井"]
        glue = _glue(FakeEmbedder({texts[0]: [1.0, 0.0], texts[1]: [0.6, 0.8]}))
        self.assertEqual(await glue.similar_pairs(texts, threshold=0.9), [])

    async def test_同一批内容第二次走缓存(self) -> None:
        texts = ["用户喜欢喝乌龙茶", "用户爱喝乌龙茶"]
        embedder = FakeEmbedder({texts[0]: [1.0, 0.0], texts[1]: [0.99, 0.01]})
        glue = _glue(embedder)
        await glue.similar_pairs(texts, threshold=0.9)
        await glue.similar_pairs(texts, threshold=0.9)
        self.assertEqual(embedder.calls, 1, "同一批内容不该重复向量化")

    async def test_模型报错时返回空表而不是抛异常(self) -> None:
        glue = _glue(BrokenEmbedder())
        self.assertEqual(await glue.similar_pairs(["甲", "乙"]), [])

    async def test_未启用时直接返回空表(self) -> None:
        glue = VectorGlue(None, VectorSettings(provider="off"), embedder=FakeEmbedder({}))
        self.assertEqual(await glue.similar_pairs(["甲", "乙"]), [])


class TestConflictPairs(unittest.IsolatedAsyncioTestCase):
    async def test_不反义的事实更新也要进候选(self) -> None:
        """「住杭州 → 搬去上海」没有否定词，不能被极性门槛挡掉。"""
        texts = ["阿漂住在杭州", "阿漂喜欢吃烤肠", "阿漂讨厌吃烤肠"]
        glue = _glue(FakeEmbedder({
            texts[0]: [1.0, 0.0],
            texts[1]: [0.99, 0.02],
            texts[2]: [0.999, 0.01],
        }))
        pairs = await glue.conflict_pairs(texts, threshold=0.9)
        self.assertIn((0, 1), pairs, "没有否定词的高相似对也必须是候选")

    async def test_反义对排在候选最前(self) -> None:
        texts = ["阿漂喜欢猫", "阿漂讨厌猫", "阿漂养了两只猫"]
        glue = _glue(FakeEmbedder({
            texts[0]: [1.0, 0.0],
            texts[1]: [0.999, 0.01],
            texts[2]: [0.99, 0.02],
        }))
        pairs = await glue.conflict_pairs(texts, threshold=0.9)
        self.assertEqual(pairs[0], (0, 1), "最可能是更新的反义对优先给模型看")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
