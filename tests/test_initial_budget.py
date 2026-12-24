"""Candidate count must not depend on a short ladder."""
import pytest
import sag2zh as S


class Fake:
    def __init__(self):
        self.log = []

    def emit(self, event, **details):
        self.log.append((event, details))

    def execute(self, sql, params):
        self.depth = params[-1]
        return self

    def fetchall(self):
        return [(999, 5), (2, 4), (2, 3), (1, 2), (3, 1)]


@pytest.mark.parametrize('mode', ['or', 'rrf', 'tri'])
@pytest.mark.parametrize('limit', [1, 3, 101])
@pytest.mark.parametrize('hits', [[], [(1, 8)]])
def test_budget(monkeypatch, mode, limit, hits):
    db = Fake()
    monkeypatch.setattr(S, 'jieba_tokens', lambda _: ['x'])
    monkeypatch.setattr(S, 'vector_search', lambda *a, **kw: [3, 2])
    result = S.select_initial(db, 'x', hits, {1:'a', 2:'b', 3:'c'}, db,
                              mode, limit, qvec=[1], tv_doc_ids=[1,2,3])
    assert db.depth == max(100, limit)
    ids = [i for i, _ in result]
    assert len(ids) == len(set(ids)) == min(3, limit)
    assert set(ids) <= {1, 2, 3}
    assert db.log[-1][1]['budget'] == limit
    if mode == 'or':
        assert result == [(2, 4), (1, 2), (3, 1)][:limit]


def test_default_unchanged():
    hits = [(1, 2), (2, 1)]
    assert S.select_initial(None, 'x', hits, {}, None, 'ladder', 1) is hits
