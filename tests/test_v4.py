"""v4 改动的最小单元测试：实体扩展选词 / 首跳候选环境变量 / 批量裁判接口。

不依赖 tantivy 扩展与本地模型：只测纯函数与接口契约。
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import sag2zh  # noqa: E402
import sag_core  # noqa: E402


def _seeds():
    return [
        {"id": 1, "jev": 0.9,
         "text": "Lionel Messi won the Copa del Rey. The 2004 census recorded residents."},
        {"id": 2, "jev": 0.4, "text": "Barcelona signed the player in 2005 after Messi."},
    ]


def test_entity_terms_returns_capitalized_phrases_only():
    df = {"lionel": 5, "messi": 5, "copa": 30, "rey": 30, "del": 900, "barcelona": 200}
    terms = sag2zh.entity_expansion_terms(_seeds(), df, n_docs=1000, query_tokens=["copa"])
    names = [t["term"] for t in terms]
    assert any("Messi" in n for n in names), names
    # 句首功能词必须被过滤
    assert all(n != "The" for n in names), names
    # 问题已含词排除
    assert all(n.lower() != "copa" for n in names), names


def test_entity_terms_multiword_df_uses_min_component():
    # 短语 df 组合词都存在时才可用；任一组成词缺失则整条丢弃
    df = {"lionel": 5, "barcelona": 50}
    terms = sag2zh.entity_expansion_terms(_seeds(), df, n_docs=1000, query_tokens=[])
    names = [t["term"] for t in terms]
    assert "Lionel Messi" not in names  # messi 不在 df 表 → 丢弃
    assert "Barcelona" in names


def test_entity_terms_respects_df_cap():
    df = {"lionel": 400, "messi": 400}
    terms = sag2zh.entity_expansion_terms(_seeds(), df, n_docs=1000, query_tokens=[])
    assert terms == []


def test_initial_top_k_env_override():
    out = subprocess.run(
        [sys.executable, "-c", "import sag2zh; print(sag2zh.INITIAL_TOP_K)"],
        cwd=str(ROOT), capture_output=True, text=True,
        env={**os.environ, "SAG2ZH_INITIAL_TOP_K": "100"})
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "100"


def test_score_many_default_maps_ids():
    class FakeJudge(sag_core.Judge):
        def __init__(self):
            self.calls = self.errors = 0
            self.latencies = []

        def score(self, question, passage, context=""):
            self.calls += 1
            return 0.5, "0.5", None

    j = FakeJudge()
    out = j.score_many("q", [{"id": 7, "text": "a"}, {"id": 9, "text": "b"}], "")
    assert [r["id"] for r in out] == [7, 9]
    assert all(r["jev"] == 0.5 for r in out)
    assert j.calls == 2


def test_score_pool_uses_batch_when_available():
    class BatchFake(sag_core.Judge):
        batch = True

        def __init__(self):
            self.calls = self.errors = 0
            self.latencies = []
            self.batch_calls = 0

        def score(self, question, passage, context=""):
            raise AssertionError("batch judge must not fall back to score()")

        def score_many(self, question, items, context=""):
            self.batch_calls += 1
            return [{"id": it["id"], "jev": 0.25, "raw": "0.25", "err": None} for it in items]

    j = BatchFake()
    out = sag_core.score_pool(j, "q", [{"id": 1}, {"id": 2}, {"id": 3}],
                              {1: "x", 2: "y", 3: "z"}, "", "hop0",
                              emit_jev=lambda stage, res: None)
    assert j.batch_calls == 1
    assert [r["id"] for r in out] == [1, 2, 3]
    assert all(r["jev"] == 0.25 for r in out)


def test_expand_mode_env_switch_exists():
    # 只在实体模式才走 entity_expansion_terms；默认路径保持 expansion_terms
    src = (ROOT / "sag2zh.py").read_text(encoding="utf-8")
    assert 'SAG2ZH_EXPAND_MODE' in src
    assert 'SAG2ZH_RERANK_JUDGE' in src


def test_parse_listwise_scores_and_needed():
    raw = '{"needed":[3,7],"scores":{"3":1.0,"7":0.8}}'
    out = sag2zh._parse_listwise(raw, 10)
    assert out[3] == 1.0 and out[7] == 0.8


def test_parse_listwise_fills_missing_from_needed():
    raw = '{"needed":[2,5],"scores":{}}'
    out = sag2zh._parse_listwise(raw, 10)
    assert out[2] >= out[5] > 0


def test_parse_listwise_rejects_garbage():
    assert sag2zh._parse_listwise("no json here", 10) == {}
    assert sag2zh._parse_listwise('{"scores":{"99":1.0}}', 10) == {}


def test_search_term_swallows_query_syntax_error():
    class Boom:
        def execute(self, *a, **k):
            raise RuntimeError("Syntax Error: invalid query: IN ISO")

    assert sag_core.search_term(Boom(), "sag2zh", "IN ISO", 10) == []
