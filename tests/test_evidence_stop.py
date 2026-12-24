import pytest
import sag2zh as S


class Audit:
    def __init__(self):
        self.events = []

    def emit(self, stage, **fields):
        self.events.append((stage, fields))


def check(monkeypatch, value, n=5, flag="1", score=1):
    monkeypatch.setenv("SAG2ZH_EVIDENCE_STOP", flag)
    judge = S.Judge()
    calls = []
    def decide(self, question, passage, context=""):
        calls.append(self.build_user(question, passage, context))
        assert "fact" in calls[-1]
        self.calls += 1
        self.latencies.append(0.1)
        if value == "down":
            self.errors += 1
            raise S.JudgeDown("down")
        return value, str(value), None
    monkeypatch.setattr(S._CoreJudge, "score", decide)
    pool = {1: dict(id=1, text="fact", bm25=2, jev=score)}
    audit = Audit()
    stop = S.evidence_stop(judge, "question", pool, n, 1, audit)
    assert judge.calls == len(calls) == len(judge.latencies)
    assert judge.errors == int(value == "down")
    if calls:
        assert audit.events[-1][1]["stop"] == stop
    return stop, len(calls)


@pytest.mark.parametrize("value", [0, 0.99, None, "down", 1])
def test_verdict(monkeypatch, value):
    assert check(monkeypatch, value) == (value == 1, 1)


@pytest.mark.parametrize("args", [dict(n=4), dict(flag="0"), dict(score=0), dict(score=None)])
def test_skip(monkeypatch, args):
    assert check(monkeypatch, 1, **args) == (False, 0)


def test_prefix():
    strong = list(enumerate([7, 6, 5, 4, 4]))
    assert S._clear_prefix("or_adaptive", strong)
    for mode in ("ladder", "or", "tri", "rrf"):
        assert not S._clear_prefix(mode, strong)
    for rows in (strong * 2, strong[:4], [], list(enumerate([6, 6, 5, 4, 4]))):
        assert not S._clear_prefix("or_adaptive", rows)


def test_reject_batch_partial_or_late(monkeypatch):
    monkeypatch.setenv("SAG2ZH_EVIDENCE_STOP", "1")
    monkeypatch.setattr(S._CoreJudge, "score", lambda *args: pytest.fail("unexpected probe"))
    pool: dict[int, dict] = {1: dict(id=1, text="fact", bm25=2, jev=1)}
    assert not S.evidence_stop(object(), "q", pool, 5, 1, Audit())
    assert not S.evidence_stop(S.Judge(), "q", pool, 5, 2, Audit())
    pool[2] = dict(id=2, text="other", bm25=2, jev=None)
    assert not S.evidence_stop(S.Judge(), "q", pool, 5, 1, Audit())
