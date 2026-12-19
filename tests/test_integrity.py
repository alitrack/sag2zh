import json
from unittest.mock import patch

import pytest
from conftest import HAS_EXT, HAS_TV, run_cli, sag2zh_env, write_sag2zh_corpus

import sag2zh as s
import sagwiki as w


native = pytest.mark.skipif(not HAS_EXT, reason="requires Tantivy")


def cli(script, *args, env=None):
    p = run_cli(script, list(map(str, args)), env=env)
    assert p.returncode == 0, p.stderr
    return p


def test_unowned(tmp_path):
    (tmp_path / "meta.json").write_text("{}")
    (tmp_path / "notes").touch()
    with patch("shutil.rmtree") as delete:
        with pytest.raises(SystemExit):
            s._safe_rmtree(tmp_path)
        delete.assert_not_called()


@native
def test_recovery(tmp_path):
    kb, src = tmp_path / "kb", tmp_path / "src"
    src.mkdir()
    a = src / "a.md"
    a.write_text("火箭发动机设计。" * 15)
    cli("sagwiki.py", "build", kb, src)
    a.unlink()
    (src / "b.md").write_text("黄河水资源保护。" * 15)
    (kb / "manifest.json").write_text("{")
    cli("sagwiki.py", "build", kb, src)
    assert not w.fast_search(kb, "火箭")["results"]


@native
def test_vector_identity(tmp_path):
    kb, src = tmp_path / "kb", tmp_path / "src"
    src.mkdir()
    for text in ("苹果种植", "火箭发动机"):
        (src / "a.md").write_text(text * 20)
        cli("sagwiki.py", "build", kb, src)
        if text.startswith("火箭"):
            with pytest.raises(w.KBError, match="emb"):
                w.hybrid_search(kb, "苹果")
        assert w.build_emb(kb)["embedded_new"] == 1
        assert w.build_emb(kb)["embedded_new"] == 0
    assert w.hybrid_search(kb, "火箭")["results"]


@native
@pytest.mark.skipif(not HAS_TV, reason="requires TurboVec")
def test_online_model(tmp_path):
    env = sag2zh_env(tmp_path, write_sag2zh_corpus(tmp_path))
    env["EMB_MODEL"] = "online-model"
    cli("sag2zh.py", "build", env=env)
    cli("sag2zh.py", "embed", env=env)
    assert (
        json.loads((tmp_path / "index/turbovec_meta.json").read_text())["model"]
        == "online-model"
    )


@native
def test_resume_scope(tmp_path):
    path = write_sag2zh_corpus(tmp_path)
    data = json.loads(path.read_text())
    data["questions"].append(dict(data["questions"][0], qid="C2"))
    path.write_text(json.dumps(data))
    env = sag2zh_env(tmp_path, path, judge=False)
    cli("sag2zh.py", "build", env=env)
    cli("eval.py", env=env)
    quick = cli("eval.py", "--quick", env=env)
    assert "续跑" not in quick.stderr
    assert sorted(
        json.loads(p.read_text())["summary"]["n_questions"]
        for p in (tmp_path / "runs").glob("*/results.json")
    ) == [1, 2]
    env["SAG2ZH_INITIAL_TOP_K"] = "15"
    assert "续跑" not in cli("eval.py", "--quick", env=env).stderr
    data["questions"][0]["question"] = "改题"
    path.write_text(json.dumps(data))
    assert "续跑" not in cli("eval.py", "--quick", env=env).stderr


@native
def test_eval_rerank(tmp_path):
    env = sag2zh_env(tmp_path, write_sag2zh_corpus(tmp_path), judge=False)
    cli("sag2zh.py", "build", env=env)
    env.update(SAG2ZH_RERANK_JUDGE="1", SAG2ZH_RERANK_MODEL="")
    result = run_cli("eval.py", ["--quick"], env=env)
    assert result.returncode and "SAG2ZH_RERANK_MODEL" in result.stderr


@pytest.mark.parametrize(
    "raw,expected",
    [("第2段，相关性0.1", None), ("-0.2", None), ("1e-3", 0.001), ("1.1", None)],
)
def test_score(raw, expected):
    with patch("requests.post") as post:
        post.return_value.json.return_value = {
            "choices": [{"message": {"content": raw}}]
        }
        assert s.Judge().score("q", "p")[0] == expected


def test_search_error():
    with s.duckdb.connect() as con:
        with pytest.raises(s.duckdb.Error):
            s.search_term(con, "missing", "苹果")


def test_empty_answer():
    hit = dict(doc_id=1, path="x", offset=0, text="hello")
    with (
        patch.object(
            w, "fast_search", return_value=dict(results=[hit], n_hits=1, mode="fast")
        ),
        patch("requests.post") as post,
    ):
        post.return_value.json.return_value = {"choices": []}
        with pytest.raises(w.KBError, match="作答"):
            w.ask("kb", "q")


def test_duplicate_embedding():
    with patch("requests.post") as post:
        post.return_value.json.return_value = {
            "data": [{"index": 0, "embedding": [1]}] * 2
        }
        with pytest.raises(ValueError, match="index"):
            s._embed(["a", "b"])
        with pytest.raises(w.KBError, match="index"):
            w._embed(["a", "b"])


@native
def test_publish_failure(tmp_path, monkeypatch):
    env = sag2zh_env(tmp_path, write_sag2zh_corpus(tmp_path))
    cli("sag2zh.py", "build", env=env)
    target = tmp_path / "index"
    original = (target / "meta.json").read_bytes()
    monkeypatch.setattr(s, "INDEX_DIR", target)
    new = tmp_path / "new"
    new.mkdir()
    replace = s.os.replace

    def fail_publish(src, dst):
        if src.name == "new":
            raise OSError("publish failed")
        return replace(src, dst)

    monkeypatch.setattr(s.os, "replace", fail_publish)
    with pytest.raises(OSError, match="publish failed"):
        s._publish_index(new)
    assert (target / "meta.json").read_bytes() == original


@native
def test_interrupted_revert(tmp_path):
    kb, src = tmp_path / "kb", tmp_path / "src"
    src.mkdir()
    doc = src / "a.md"
    doc.write_text("苹果种植技术。" * 15)
    cli("sagwiki.py", "build", kb, src)
    old = (kb / "manifest.json").read_bytes()
    doc.write_text("火箭发动机。" * 15)
    cli("sagwiki.py", "build", kb, src)
    (kb / "BUILDING").touch()
    (kb / "manifest.json").write_bytes(old)
    doc.write_text("苹果种植技术。" * 15)
    cli("sagwiki.py", "build", kb, src)
    assert not w.fast_search(kb, "火箭")["results"]
