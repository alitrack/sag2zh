"""Opt-in OR budget. Only the ranked, valid OR scores may influence it."""
import pytest
import sag2zh as S


@pytest.mark.parametrize('first,sixth,n', [(7, 4, 5), (6.99, 4, 10), (8, 4, 5),
                                         (7, 0, 10), (float('inf'), 4, 10)])
def test_adaptive(monkeypatch, first, sixth, n):
    monkeypatch.setenv('SAG2ZH_RETRIEVAL', 'or_adaptive')
    monkeypatch.setattr(S, 'INITIAL_TOP_K', 10)
    monkeypatch.setattr(S, 'jieba_tokens', lambda _: ['term'])
    assert S.retrieval_mode() == 'or_adaptive'
    rows = [(i, sc) for i, sc in enumerate([first, 6, 6, 6, 6, sixth, 0, 0, 0, 0])]
    events = []

    class Trace:
        def execute(self, sql, params):
            assert params == ['term', 100]
            return self

        def fetchall(self):
            return [(99, 100), rows[0]] + rows

        def emit(self, kind, **fields):
            events.append((kind, fields))

    db = Trace()
    for hits in ([], [(9, 100)]):
        result = S.select_initial(db, 'q', hits, range(10), db, 'or_adaptive', 10)
        assert result == rows[:n]
        assert events[-1][1]['budget'] == n
        assert events[-1][1]['selected'] == list(range(n))
    assert S.select_initial(db, 'q', [], range(10), db, 'or', 10) == rows
    assert S.select_initial(db, 'q', [], range(4), db, 'or_adaptive', 10) == rows[:4]


def test_wrong_limit(monkeypatch):
    monkeypatch.setenv('SAG2ZH_RETRIEVAL', 'or_adaptive')
    monkeypatch.setattr(S, 'INITIAL_TOP_K', 8)
    with pytest.raises(ValueError, match='INITIAL_TOP_K'):
        S.retrieval_mode()
