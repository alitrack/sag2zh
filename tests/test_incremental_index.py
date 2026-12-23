"""sagwiki 增量索引 build(P0)端到端测试(子进程隔离, 同 test_sagwiki_cli 架构约束)。

背景: build 原先每次 tantivy_create_index 全量重建(O(corpus)); 现在走
tantivy_load_index + tantivy_remove_index(失效块) + tantivy_upsert_index(新块),
O(delta), 未变 chunk_id 稳定。覆盖:

- 增量模式判定与报告(index_mode), 未变文件 chunk_id 稳定;
- 增量结果与全新全量重建等价: 命中集合与排序一致、BM25 分数在 tombstone
  统计残留级偏差内(见 test_incremental_equivalence 注释)、terms df 表逐位等价;
- 索引-库漂移(索引 docs != chunks 行数)自动回退全量自愈;
- --full 强制全量;
- 临时表(_docs/_del_paths/_del_ids)不残留(F7 纪律);
- 增量索引阶段耗时 < 全量(120 文件小语料下的方向性断言)。

扩展要求 duckdb-tantivy v0.4.1+(tantivy_upsert_index/tantivy_remove_index);
更旧的扩展在 upsert 处 binder 报错 → build 回退 full-fallback → 探针
_inc_supported 返回 False → 本文件整体 skip(全量行为由既有测试覆盖)。
"""
import json

import duckdb
import pytest

from conftest import HAS_EXT, run_cli, write_sagwiki_src

pytestmark = pytest.mark.skipif(not HAS_EXT,
                                reason="TANTIVY_EXT_PATH 未设置或扩展不存在")


@pytest.fixture()
def kb(tmp_path):
    src = write_sagwiki_src(tmp_path / "src")
    kbd = tmp_path / "kb"
    r = run_cli("sagwiki.py", ["build", str(kbd), str(src)])
    assert r.returncode == 0, r.stderr
    return kbd


def _build(kb, *extra):
    src = kb.parent / "src"
    r = run_cli("sagwiki.py", ["build", str(kb), str(src), *extra])
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout), r


def _inc_supported(kb):
    """探针: 加探针文件走一次真实增量 upsert, 删掉再走一次 remove。
    旧扩展(无 upsert/remove API)会回退 full-fallback → False → skip 本文件。"""
    src = kb.parent / "src"
    (src / "_probe.md").write_text("# probe\n\n" + "增量探针独特内容 " * 10,
                                   encoding="utf-8")
    _build(kb)
    (src / "_probe.md").unlink()
    out, _ = _build(kb)
    return out["index_mode"] == "incremental"


def _search(kb, q, k=10):
    r = run_cli("sagwiki.py", ["search", str(kb), q, "--k", str(k), "--json"])
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _chunks(kb):
    con = duckdb.connect(str(kb / "wiki.duckdb"), read_only=True)
    try:
        rows = con.execute(
            "SELECT path, list(chunk_id) FROM chunks GROUP BY path").fetchall()
        return {p: sorted(ids) for p, ids in rows}
    finally:
        con.close()


def _terms(kb):
    con = duckdb.connect(str(kb / "wiki.duckdb"), read_only=True)
    try:
        return set(con.execute("SELECT term, df FROM terms").fetchall())
    finally:
        con.close()


# ---------------------------------------------------------------- 等价性
def test_incremental_equivalence(kb, tmp_path):
    if not _inc_supported(kb):
        pytest.skip("扩展无 tantivy_upsert_index(v0.4.1 前), 全量行为由既有测试覆盖")
    src = kb.parent / "src"
    # add + change + remove 各一(三类 delta 一次全覆盖)
    (src / "new.md").write_text("# new\n\n" + "全新文件独特内容 检索验证 " * 8,
                                encoding="utf-8")
    (src / "doc050.md").write_text("# doc050\n\n" + "修改文件独特内容 检索验证 " * 8,
                                   encoding="utf-8")
    (src / "doc060.md").unlink()
    out, r = _build(kb)
    assert out["index_mode"] == "incremental", r.stderr
    assert (out["added"], out["changed"], out["removed"]) == (1, 1, 1)
    assert out["n_chunks"] == 120
    assert "doc060.md" not in _chunks(kb)
    # 参照: 同一最终 src 在全新目录全量重建
    ref = tmp_path / "kb_ref"
    rr = run_cli("sagwiki.py", ["build", str(ref), str(src)])
    assert rr.returncode == 0, rr.stderr
    assert json.loads(rr.stdout)["index_mode"] == "full"
    for q in ("zorkmid", "plumbum", "SEED 记载", "修改文件独特内容",
              "全新文件独特内容", "城市 数据 系统"):
        a, b = _search(kb, q), _search(ref, q)
        # 排序语义等价: 命中文档与顺序必须一致; BM25 分数允许 tombstone 统计
        # 残留级偏差(实测 ~4%, 合并清掉死文档前 tantivy fieldnorm 统计含 tombstone,
        # 逐位精确分数用 --full)
        assert [h["path"] for h in a["results"]] == [h["path"] for h in b["results"]], \
            f"排序不等价: {q}"
        for ha, hb in zip(a["results"], b["results"]):
            assert abs(ha["score"] - hb["score"]) <= 0.05 * max(ha["score"], hb["score"]), \
                f"分数漂移超界: {q} {ha} vs {hb}"
    # df 表逐条等价(增量重算不得漂移; df 是 python-jieba 侧精确计算)
    assert _terms(kb) == _terms(ref)


# ---------------------------------------------------------------- id 稳定性
def test_incremental_keeps_chunk_ids(kb):
    if not _inc_supported(kb):
        pytest.skip("扩展无增量 API")
    src = kb.parent / "src"
    before = _chunks(kb)
    (src / "doc050.md").write_text("# doc050\n\n" + "修改文件独特内容 " * 10,
                                   encoding="utf-8")
    out, _ = _build(kb)
    assert out["index_mode"] == "incremental"
    after = _chunks(kb)
    for p, ids in before.items():
        if p == "doc050.md":
            assert after[p] != ids       # 改动文件换新 id(旧块已删)
        else:
            assert after[p] == ids       # 未变文件 id 稳定(emb/审计引用不失效)


# ---------------------------------------------------------------- 漂移自愈
def test_incremental_self_heal_on_drift(kb):
    if not _inc_supported(kb):
        pytest.skip("扩展无增量 API")
    # 裸 duckdb 删一行 chunks(模拟崩溃窗口: 索引新于 DB) → 增量对账
    # docs(120) != n_chunks(119) → 回退全量自愈, 告警不静默
    con = duckdb.connect(str(kb / "wiki.duckdb"))
    con.execute("DELETE FROM chunks WHERE path = 'doc070.md'")
    con.close()
    out, r = _build(kb)
    assert out["index_mode"] == "full-fallback", (out["index_mode"], r.stderr)
    assert "增量索引失败" in r.stderr
    assert out["n_chunks"] == 119
    # 自愈后索引与库一致: 无 delta 的下一次 build 应走增量且对账通过
    out2, _ = _build(kb)
    assert out2["index_mode"] == "incremental"
    assert _search(kb, "zorkmid")["results"]


# ---------------------------------------------------------------- 显式控制
def test_build_full_flag_forces_full(kb):
    if not _inc_supported(kb):
        pytest.skip("扩展无增量 API")
    out, _ = _build(kb, "--full")
    assert out["index_mode"] == "full"
    assert _search(kb, "zorkmid")["results"]


def test_no_change_build_is_noop(kb):
    # del_paths 为空的 no-op build: 只 load+对账, 不触发 remove/upsert
    if not _inc_supported(kb):
        pytest.skip("扩展无增量 API")
    out, _ = _build(kb)
    assert out["index_mode"] == "incremental"
    assert (out["added"], out["changed"], out["removed"]) == (0, 0, 0)
    assert _search(kb, "zorkmid")["results"]


def test_incremental_all_removed_to_empty(kb):
    # 全删→空库: del_paths 覆盖全部路径, remove 清空索引, docs==0==n_chunks,
    # terms 清空, 检索空手而归; 仍走增量不回退(review 双审补的用例)
    if not _inc_supported(kb):
        pytest.skip("扩展无增量 API")
    src = kb.parent / "src"
    for f in src.glob("*.md"):
        f.unlink()
    out, r = _build(kb)
    assert out["index_mode"] == "incremental", r.stderr
    assert out["n_chunks"] == 0 and out["removed"] == 120
    assert _terms(kb) == set()
    res = _search(kb, "zorkmid")
    assert res["results"] == []
    # 空库之后再全量重建回来(增量判定对空库依然成立)
    write_sagwiki_src(src)
    out2, _ = _build(kb)
    assert out2["index_mode"] == "incremental"
    assert out2["n_chunks"] == 120
    assert _search(kb, "zorkmid")["results"]


# ---------------------------------------------------------------- 纪律
def test_build_drops_helper_tables(kb):
    if not _inc_supported(kb):
        pytest.skip("扩展无增量 API")
    src = kb.parent / "src"
    (src / "doc050.md").write_text("# doc050\n\n" + "再次修改内容 " * 10,
                                   encoding="utf-8")
    out, _ = _build(kb)
    assert out["index_mode"] == "incremental"
    con = duckdb.connect(str(kb / "wiki.duckdb"), read_only=True)
    try:
        names = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    finally:
        con.close()
    assert not ({"_docs", "_del_paths", "_del_ids"} & names)


def test_incremental_index_phase_faster(kb):
    if not _inc_supported(kb):
        pytest.skip("扩展无增量 API")
    src = kb.parent / "src"
    (src / "doc051.md").write_text("# doc051\n\n" + "计时修改内容 " * 10,
                                   encoding="utf-8")
    out_inc, _ = _build(kb)
    assert out_inc["index_mode"] == "incremental"
    out_full, _ = _build(kb, "--full")
    assert out_full["index_mode"] == "full"
    assert out_inc["build_ms"] < out_full["build_ms"], \
        (out_inc["build_ms"], out_full["build_ms"])
