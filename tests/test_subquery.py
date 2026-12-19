import json
from unittest.mock import Mock

import pytest
import requests

import sag2zh as s


def test_two_rounds(monkeypatch):
    monkeypatch.setenv("SAG2ZH_RETRIEVAL", "subquery")
    assert s.retrieval_mode() == "subquery"
    monkeypatch.setenv("SAG2ZH_SUBQUERY_TOP_K", "10")
    audit = Mock()
    gen = Mock(side_effect=["first bridge", "next bridge"])
    lookup = Mock(side_effect=[list(range(15)), list(range(20))])
    texts = {i: str(i) for i in range(25)}
    judge = Mock(batch=True)
    judge.score_many.side_effect = lambda q, items, ctx: [
        dict(id=i["id"], jev=i["id"] / 25, raw="", err=None) for i in items]
    result = s.run_subquery("original", "k", texts, audit, judge,
                             list(range(10)), gen, lookup, 2)
    assert result["final_top5"] == [19, 18, 17, 16, 15]
    assert result["final_topk"] == list(range(19, 9, -1))
    assert not result["degraded"] and result["new_candidates"] == 10
    assert gen.call_args_list[1].args == ("original", ["10", "11"], "first bridge")
    assert judge.score_many.call_count == 1
    assert judge.score_many.call_args.args[::2] == ("original", "")
    assert len(result["pool"]) == 20 and result["subquery_calls"] == 2


@pytest.mark.parametrize("failure", ["duplicate", "timeout", "empty", "judge"])
def test_stop(failure):
    judge = Mock(batch=True)
    judge.score_many.side_effect = lambda q, items, ctx: [
        dict(id=i["id"], jev=None if failure == "judge" else .5, raw="", err=None)
        for i in items]
    gen = Mock(side_effect=["new", requests.Timeout("secret") if failure == "timeout" else " NEW "])
    lookup = Mock(return_value=[] if failure == "empty" else [8, 8, 99])
    audit = Mock()
    res = s.run_subquery("q", "id", {i: str(i) for i in range(9)}, audit,
                          judge, [7, 6, 5, 4, 3], gen, lookup, 2)
    assert lookup.call_count == 1 and gen.call_count == (1 if failure == "empty" else 2)
    assert res["degraded"] == (failure in ("timeout", "judge"))
    assert res["expansion_skipped"]
    assert res["new_candidates"] == (0 if failure == "empty" else 1)
    assert "secret" not in str(audit.mock_calls)
    if failure == "judge":
        assert res["final_top5"] == [7, 6, 5, 4, 3]


@pytest.mark.parametrize("content", ["", "{}", '{"query":""}', '{"query":42}', '[]'])
def test_bad_response(monkeypatch, content):
    post = Mock()
    post.return_value.status_code = 200
    post.return_value.json.return_value = {"choices": [{"finish_reason": "stop",
                                            "message": {"content": content}}]}
    monkeypatch.setattr(requests, "post", post)
    with pytest.raises(s.InvalidResponse):
        s.generate_subquery("http://local", "model", "q", ["doc"], "")
    assert post.call_count == 1 and not post.call_args.kwargs["allow_redirects"]


def test_cli(tmp_path):
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from conftest import HAS_EXT, HAS_TV, run_cli, sag2zh_env, write_sag2zh_corpus
    if not (HAS_EXT and HAS_TV):
        pytest.skip("native extensions required")
    prompts = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            prompts.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            q = "zorkmid" if len(prompts) % 2 else "plumbum"
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [{"finish_reason": "stop",
                "message": {"content": json.dumps({"query": q})}}]}).encode())

    env = sag2zh_env(tmp_path, write_sag2zh_corpus(tmp_path, False))
    with HTTPServer(("127.0.0.1", 0), Handler) as srv:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        env.update(SAG2ZH_RETRIEVAL="subquery", SAG2ZH_SUBQUERY_TOP_K="10", SAG2ZH_SUBQUERY_MODEL="test",
                   SAG2ZH_SUBQUERY_BASE_URL=f"http://127.0.0.1:{srv.server_port}/v1")
        try:
            for script, args in [("sag2zh.py", ["build"]), ("sag2zh.py", ["embed"]),
                                 ("sag2zh.py", ["search", "SEED 记载"]),
                                 ("eval.py", ["--quick"]), ("eval.py", ["--quick"])]:
                p = run_cli(script, args, env=env)
                assert p.returncode == 0, p.stderr
            assert len(prompts) == 4
            record = next((tmp_path / "runs/subquery").glob("*/results.json"))
            row = json.loads(record.read_text())["per_question"][0]
            assert row["new_candidates"] == 10 and row["subquery_calls"] == 2
            assert not row["sag2_degraded"]
            assert len(row["sag2_topk"]) == 10
            assert row["sag2_topk"][:5] == row["sag2_top5"]
        finally:
            srv.shutdown()


@pytest.mark.parametrize("budget", ["-1", "3", "1.5"])
def test_budget(monkeypatch, budget):
    monkeypatch.setenv("SAG2ZH_SUBQUERY_ROUNDS", budget)
    with pytest.raises(SystemExit, match="SUBQUERY_ROUNDS"):
        s._subquery_search(None, "q", "k", {}, {}, Mock(), Mock(), None)


def test_no_judge():
    gen = Mock()
    res = s.run_subquery("q", "k", {1: "x"}, Mock(), None, [1], gen, Mock(), 2)
    assert res["degraded"] and res["final_top5"] == [1]
    gen.assert_not_called()


def test_bad_expansion_vector(monkeypatch):
    monkeypatch.setenv("SAG2ZH_SUBQUERY_BASE_URL", "http://local")
    monkeypatch.setenv("SAG2ZH_SUBQUERY_MODEL", "test")
    monkeypatch.setattr(s, "ensure_turbovec", lambda *_: dict(dim=2, doc_ids=[1]))
    monkeypatch.setattr(s, "generate_subquery", lambda *_: "another query")
    monkeypatch.setattr(s, "embed_query", lambda q: [0, float("nan")])
    monkeypatch.setattr(s, "vector_search", lambda *_: [1])
    judge = Mock(batch=True)
    judge.score_many.return_value = [dict(id=1, jev=.9, err=None)]
    res = s._subquery_search(None, "q", "k", {}, {1: "x"}, Mock(), judge, [1, 0])
    assert res["expansion_skipped"] == "embedding_failed" and res["degraded"]
    assert res["final_top5"] == [1]


def test_duplicate_then_misaligned_judge():
    judge = Mock(batch=True)
    judge.score_many.return_value = [dict(id=2, jev=.5, err=None)]
    audit = Mock()
    out = s.run_subquery("q", "k", {1: "one"}, audit, judge, [1],
                         lambda *_: "q", Mock(), 2)
    assert out["degraded"] and out["expansion_skipped"] == "duplicate_query"
    assert out["final_top5"] == [1]
    audit.emit.assert_any_call("degraded", reason="judge_down", mode="retrieval_order")


def test_http_error(monkeypatch):
    post = Mock()
    post.return_value.status_code = 429
    monkeypatch.setattr(requests, "post", post)
    with pytest.raises(s.InvalidResponse):
        s.generate_subquery("http://local", "model", "q", ["doc"], "")
    assert post.call_count == 1
    post.return_value.json.assert_not_called()

@pytest.mark.parametrize("status", [413, 429])
def test_embedding_batches(monkeypatch, status):
    sizes = []

    def post(url, json, **kwargs):
        items = json["input"]
        sizes.append(len(items))
        response = Mock(status_code=200)
        if len(items) > 2:
            response.status_code = status
            response.raise_for_status.side_effect = requests.HTTPError(str(status))
        response.json.return_value = {"data": [dict(index=i, embedding=[int(items[i])])
                                             for i in reversed(range(len(items)))]}
        return response

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setenv("SAG2ZH_EMB_BATCH", "5")
    texts = list("01234567")
    if status == 413:
        assert s._embed(texts) == [[i] for i in range(8)]
        assert sizes == [5, 2, 2, 2, 2]
    else:
        with pytest.raises(requests.HTTPError):
            s._embed(texts)
        assert sizes == [5]


def test_single_413(monkeypatch):
    post = Mock()
    post.return_value.status_code = 413
    post.return_value.raise_for_status.side_effect = requests.HTTPError("413")
    monkeypatch.setattr(requests, "post", post)
    with pytest.raises(requests.HTTPError):
        s._embed(["too long"])
    assert post.call_count == 1
    monkeypatch.setenv("SAG2ZH_EMB_BATCH", "0")
    with pytest.raises(ValueError, match="SAG2ZH_EMB_BATCH"):
        s._embed(["bad"])
    assert post.call_count == 1


@pytest.mark.parametrize("value", ["-1", "0", "21", "3.5", ""])
def test_invalid_depth(monkeypatch, value):
    monkeypatch.setenv("SAG2ZH_SUBQUERY_TOP_K", value)
    monkeypatch.setenv("SAG2ZH_RETRIEVAL", "subquery")
    with pytest.raises(ValueError, match="SAG2ZH_SUBQUERY_TOP_K"):
        s.retrieval_mode()
