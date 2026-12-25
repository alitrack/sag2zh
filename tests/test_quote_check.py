import json
import pytest
import sagwiki as wiki


def test_unique_wrong_source():
    result = wiki.locate_quote(
        1, "每块 1000 字", ["关键词最多 384 字节", "每块 1000 字。"]
    )
    assert result == {
        "id": 1,
        "quote": "每块 1000 字",
        "ref": "c2",
        "status": "relocated",
    }


@pytest.mark.parametrize(
    "quote,status",
    [("相同", "ambiguous"), ("不存在", "missing"), ("末尾开头", "missing")],
)
def test_no_guess(quote, status):
    row = wiki.locate_quote(1, quote, ["末尾", "开头相同", "相同"])
    assert row["ref"] is None and row["status"] == status
    assert wiki.locate_quote(2, "相同", ["相同", "相同"])["ref"] == "c2"


@pytest.mark.parametrize("n,q", [(True, "a"), (0, "a"), (2, "a"), (1, " "), (1, None)])
def test_invalid(n, q):
    with pytest.raises(wiki.KBError):
        wiki.locate_quote(n, q, ["a"])


def test_ask(monkeypatch):
    monkeypatch.setenv("SAGWIKI_VERIFY_QUOTES", "1")
    monkeypatch.setattr(wiki, "ASK_URL", "http://local.test")
    docs = [
        dict(path="p", offset=i, doc_id=i, text=t)
        for i, t in enumerate(["甲" * 1500 + "隐藏", "正文乙"])
    ]
    monkeypatch.setattr(
        wiki, "fast_search", lambda *a, **kw: dict(results=docs, mode="fast", n_hits=2)
    )
    data: dict = dict(answer="乙", refs=[dict(id=1, quote="正文乙")])

    class Response:
        headers = {}

        def raise_for_status(self):
            pass

        def close(self):
            pass

        def json(self):
            return {
                "choices": [
                    {"finish_reason": "stop", "message": {"content": json.dumps(data)}}
                ]
            }

    monkeypatch.setattr(wiki.requests, "post", lambda *a, **kw: Response())
    events = list(wiki.ask_stream(".", "问"))
    assert [x["event"] for x in events] == ["references", "answer", "complete"]
    result = wiki.ask(".", "问")
    assert result["answer"] == events[1]["delta"] == events[2]["answer"] == "乙 [c2]"
    assert result["quote_check"] == events[2]["quote_check"]
    assert result["quote_check"]["passages"] == {"c2": "正文乙"}
    for q in ["隐藏", "假引文"]:
        data["refs"].append(dict(id=1, quote=q))
        result = wiki.ask(".", "问")
        assert result["quote_check"]["status"] == "unverified"
        assert "passages" not in result["quote_check"]
        assert "乙" not in result["answer"] and "[c" not in result["answer"]
    data.update(answer="", refs=[])
    assert wiki.ask(".", "问")["quote_check"]["status"] == "insufficient"
    data.update(answer="乙 [c1]", refs=[dict(id=1, quote="正文乙")])
    with pytest.raises(wiki.KBError):
        list(wiki.ask_stream(".", "问"))
