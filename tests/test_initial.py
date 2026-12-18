import json

import pytest
from conftest import HAS_EXT, audit_records, run_cli, sag2zh_env, write_sag2zh_corpus

import sag2zh as S


def test_fuse_duplicate_and_ties():
    # 3 is shared. 1 and 2 tie on rank, not BM25 magnitude.
    assert S.fuse_initial([(2, 50), (3, 7), (2, 50)], [(1, 1), (3, 8)], 3) == [
        (3, 7), (1, 1), (2, 50)]

@pytest.mark.parametrize("mode", ["or", "rrf"])
def test_search_mode(tmp_path, mode):
    if not HAS_EXT:
        pytest.skip("requires Tantivy")
    env = sag2zh_env(tmp_path, write_sag2zh_corpus(tmp_path), judge=False)
    env["SAG2ZH_RETRIEVAL"] = mode
    assert run_cli("sag2zh.py", ["build"], env=env).returncode == 0
    r = run_cli("sag2zh.py", ["search", "zorkmid plumbum nonexistentword"], env=env)
    assert r.returncode == 0, r.stderr
    rows = audit_records(tmp_path / "runs")
    s = next(x for x in rows if x["stage"] == "selection")
    assert s["mode"] == mode and len(s["selected"]) == 10
    assert s["query"] == "zorkmid OR plumbum OR nonexistentword"
    assert len(set(s["selected"])) == 10


def test_invalid_mode(monkeypatch):
    monkeypatch.setenv("SAG2ZH_RETRIEVAL", "typo")
    with pytest.raises(ValueError, match="SAG2ZH_RETRIEVAL"):
        S.retrieval_mode()


@pytest.mark.skipif(not HAS_EXT, reason="requires Tantivy")
def test_resume_isolated(tmp_path):
    env = sag2zh_env(tmp_path, write_sag2zh_corpus(tmp_path), judge=False)
    assert run_cli("sag2zh.py", ["build"], env=env).returncode == 0
    for mode in ("ladder", "rrf", "or"):
        env["SAG2ZH_RETRIEVAL"] = mode
        r = run_cli("eval.py", ["--quick"], env=env)
        assert r.returncode == 0 and "续跑" not in r.stderr, r.stderr
    results = list((tmp_path / "runs").rglob("results.json"))
    assert {json.loads(f.read_text())["summary"]["retrieval"] for f in results} == {
        "ladder", "rrf", "or"}
