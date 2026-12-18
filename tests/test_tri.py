"""tri 模式(阶梯 + OR + TurboVec 三路 RRF)单元与 CLI 测试。

纯函数覆盖融合数学; CLI 覆盖 build→embed→search 全链路(假嵌入端点 +
真实 tantivy/turbovec 扩展)、缺向量索引/缺端点/语料漂移的显式报错、
预计算查询向量与在线嵌入的一致性、eval 断点隔离与预算环境变量。
"""
import json
from pathlib import Path

import pytest
from conftest import (
    HAS_EXT,
    HAS_TV,
    audit_records,
    run_cli,
    sag2zh_env,
    write_sag2zh_corpus,
)

import sag2zh as S

QUERY = "zorkmid plumbum nonexistentword"


def _fake_vec(t: str, dim: int = 1024) -> list[float]:
    """复刻 conftest._EmbHandler 的字符哈希向量(确定性)。"""
    vec = [0.0] * dim
    for ch in t.lower():
        vec[ord(ch) % dim] += 1.0
    norm = sum(x * x for x in vec) ** 0.5 or 1.0
    return [x / norm for x in vec]


def _tri_env(tmp_path, judge=False):
    env = sag2zh_env(tmp_path, write_sag2zh_corpus(tmp_path), judge=judge)
    env["SAG2ZH_RETRIEVAL"] = "tri"
    return env


def _build_and_embed(tmp_path, env):
    assert run_cli("sag2zh.py", ["build"], env=env).returncode == 0
    r = run_cli("sag2zh.py", ["embed"], env=env)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "index" / "turbovec.tv").exists()
    assert (tmp_path / "index" / "turbovec_meta.json").exists()
    return r


def _selections(runs_dir):
    out = []
    for f in sorted(Path(runs_dir).rglob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("stage") == "selection":
                    out.append(rec)
    return out


# ---------------------------------------------------------------- 纯函数
def test_fuse_tri_weights_ties_and_bm25_fallback():
    # doc1: 阶梯 rank1 + 向量 rank2 → 最高; doc2/doc3 单路同权 → 同分按 id;
    # doc3 纯向量命中 → BM25 记 0.0(裁判同分次排序兜底)。
    out = S.fuse_tri([(1, 5.0)], [(2, 3.0)], [3, 1], 3)
    assert out == [(1, 5.0), (2, 3.0), (3, 0.0)]


def test_fuse_tri_duplicate_hits_dedup():
    # 阶梯重复 doc 只计首个名次; 向量重复同理(与 dict 序语义一致)。
    out = S.fuse_tri([(4, 1.0), (4, 1.0), (5, 0.5)], [(4, 2.0)], [5, 4, 4], 3)
    ids = [d for d, _ in out]
    assert ids == [4, 5] and dict(out)[4] == 1.0


def test_fuse_tri_limit_and_empty_vector():
    assert S.fuse_tri([(7, 1.0)], [(8, 2.0)], [], 1) == [(7, 1.0)]


# ---------------------------------------------------------------- CLI 全链路
@pytest.mark.skipif(not (HAS_EXT and HAS_TV), reason="requires Tantivy + TurboVec")
def test_tri_search_cli(tmp_path):
    env = _tri_env(tmp_path, judge=False)
    _build_and_embed(tmp_path, env)
    r = run_cli("sag2zh.py", ["search", QUERY], env=env)
    assert r.returncode == 0, r.stderr
    s = _selections(tmp_path / "runs")[-1]
    assert s["mode"] == "tri" and s["query"] == "zorkmid OR plumbum OR nonexistentword"
    assert s["vector"] and len(s["vector"]) <= 100
    assert 0 < s["budget"] <= 10
    assert len(s["selected"]) == s["budget"]
    assert len(set(s["selected"])) == s["budget"]
    assert set(s["selected"]) <= (set(s["original"]) | set(s["other"])
                                  | set(s["vector"]))
    # 降级路径(无裁判): tri 与 or/rrf 同语义, 直接取融合前五
    rows = audit_records(tmp_path / "runs")
    assert any(x["stage"] == "degraded" and x["mode"] == "tri" for x in rows)


@pytest.mark.skipif(not (HAS_EXT and HAS_TV), reason="requires Tantivy + TurboVec")
def test_tri_query_vectors_file_matches_endpoint(tmp_path):
    import numpy
    env = _tri_env(tmp_path, judge=False)
    _build_and_embed(tmp_path, env)
    # eval 走在线嵌入端点(语料问题 C1: "SEED 记载")
    r1 = run_cli("eval.py", ["--quick", "--fresh"], env=env)
    assert r1.returncode == 0, r1.stderr
    # 再跑一次: 预计算查询向量(SAG2ZH_QUERY_VECTORS, 行序=questions 顺序)
    # 且关闭在线嵌入端点 → 首轮选择须与端点路径完全一致
    qv = tmp_path / "qvectors.npy"
    numpy.save(qv, numpy.asarray([_fake_vec("SEED 记载")], dtype="float32"))
    env2 = dict(env)
    env2["EMB_BASE_URL"] = ""
    env2["SAG2ZH_QUERY_VECTORS"] = str(qv)
    r2 = run_cli("eval.py", ["--quick", "--fresh"], env=env2)
    assert r2.returncode == 0, r2.stderr
    sels = _selections(tmp_path / "runs")
    assert len(sels) == 2
    assert sels[0]["selected"] == sels[1]["selected"]
    assert sels[0]["mode"] == sels[1]["mode"] == "tri"


@pytest.mark.skipif(not HAS_EXT, reason="requires Tantivy")
def test_tri_without_vector_index_fails_loudly(tmp_path):
    env = _tri_env(tmp_path, judge=False)
    assert run_cli("sag2zh.py", ["build"], env=env).returncode == 0
    r = run_cli("sag2zh.py", ["search", QUERY], env=env)
    assert r.returncode != 0
    assert "向量索引" in r.stderr


@pytest.mark.skipif(not (HAS_EXT and HAS_TV), reason="requires Tantivy + TurboVec")
def test_tri_without_emb_fails_loudly(tmp_path):
    env = _tri_env(tmp_path, judge=False)
    _build_and_embed(tmp_path, env)
    env2 = dict(env)
    env2["EMB_BASE_URL"] = ""
    r = run_cli("sag2zh.py", ["search", QUERY], env=env2)
    assert r.returncode != 0
    assert "EMB_BASE_URL" in r.stderr


@pytest.mark.skipif(not (HAS_EXT and HAS_TV), reason="requires Tantivy + TurboVec")
def test_tri_stale_corpus_rejected(tmp_path):
    env = _tri_env(tmp_path, judge=False)
    _build_and_embed(tmp_path, env)
    corpus = json.loads((tmp_path / "corpus.json").read_text(encoding="utf-8"))
    corpus["docs"][50]["text"] += " 追加内容"
    (tmp_path / "corpus.json").write_text(
        json.dumps(corpus, ensure_ascii=False), encoding="utf-8")
    r = run_cli("sag2zh.py", ["search", QUERY], env=env)
    assert r.returncode != 0
    assert "不一致" in r.stderr


@pytest.mark.skipif(not (HAS_EXT and HAS_TV), reason="requires Tantivy + TurboVec")
def test_embed_vectors_file_row_mismatch(tmp_path):
    import numpy
    env = _tri_env(tmp_path, judge=False)
    assert run_cli("sag2zh.py", ["build"], env=env).returncode == 0
    bad = tmp_path / "bad.npy"
    numpy.save(bad, numpy.zeros((3, 8), dtype="float32"))
    r = run_cli("sag2zh.py", ["embed", "--vectors", str(bad)], env=env)
    assert r.returncode != 0
    assert "不一致" in r.stderr


@pytest.mark.skipif(not (HAS_EXT and HAS_TV), reason="requires Tantivy + TurboVec")
def test_eval_tri_runs_isolated(tmp_path):
    env = _tri_env(tmp_path, judge=False)
    _build_and_embed(tmp_path, env)
    r = run_cli("eval.py", ["--quick"], env=env)
    assert r.returncode == 0, r.stderr
    res = next((tmp_path / "runs" / "tri").rglob("results.json"))
    assert json.loads(res.read_text())["summary"]["retrieval"] == "tri"


# ---------------------------------------------------------------- 预算环境变量
@pytest.mark.skipif(not HAS_EXT, reason="requires Tantivy")
def test_initial_top_k_env_caps_budget(tmp_path):
    env = sag2zh_env(tmp_path, write_sag2zh_corpus(tmp_path), judge=False)
    env["SAG2ZH_RETRIEVAL"] = "rrf"
    env["SAG2ZH_INITIAL_TOP_K"] = "3"
    assert run_cli("sag2zh.py", ["build"], env=env).returncode == 0
    r = run_cli("sag2zh.py", ["search", QUERY], env=env)
    assert r.returncode == 0, r.stderr
    s = _selections(tmp_path / "runs")[-1]
    assert s["budget"] <= 3 and len(s["selected"]) == s["budget"]


@pytest.mark.skipif(not HAS_EXT, reason="requires Tantivy")
def test_initial_top_k_env_rejects_non_integer(tmp_path):
    env = sag2zh_env(tmp_path, write_sag2zh_corpus(tmp_path), judge=False)
    env["SAG2ZH_INITIAL_TOP_K"] = "abc"
    # 常量在 import 时求值 → 任意子命令都会在启动阶段显式报错
    r = run_cli("sag2zh.py", ["search", QUERY], env=env)
    assert r.returncode != 0
    assert "SAG2ZH_INITIAL_TOP_K" in r.stderr
