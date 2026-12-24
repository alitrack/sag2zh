from unittest.mock import Mock

import pytest
import sag2zh as S


def test_options(monkeypatch):
    for key in ('SAG2ZH_CHAIN_RANK', 'SAG2ZH_TITLE_BUDGET'):
        monkeypatch.delenv(key, raising=False)
    assert S.title_options(False) == (False, False)
    monkeypatch.setenv('SAG2ZH_CHAIN_RANK', '1')
    with pytest.raises(ValueError):
        S.title_options(False)
    monkeypatch.setenv('SAG2ZH_TITLE_BUDGET', 'adaptive')
    assert S.title_options(True) == (True, True)
    monkeypatch.setenv('SAG2ZH_TITLE_BUDGET', 'typo')
    with pytest.raises(ValueError):
        S.title_options(True)


def test_keep_chain():
    pool: dict[int, dict] = {i: dict(id=i, jev=p, hop=0, bm25=1) for i, p in enumerate([0, 1, .8, .7, .6, .5])}
    pool[6] = dict(id=6, parent=0, hop=1, jev=0, bm25=0)
    pool[7] = dict(id=7, parent=6, hop=2, jev=0, bm25=0)
    ranked = sorted(pool.values(), key=S._rank_key)
    order = S.chain_order(ranked, pool)
    assert [x['id'] for x in order[:5]] == [1, 0, 6, 7, 2]
    assert sorted(x['id'] for x in order) == list(pool)
    pool[6]['jev'] = None
    assert S.chain_order(ranked, pool) == ranked
    assert S.chain_order([], {}) == []


def test_parent_backfill_and_admission_order():
    pool = {i: dict(id=i, jev=0, hop=0, bm25=0) for i in (8, 4, 2)}
    for i, parent, prob in [(7, 8, .1), (6, 8, .7), (3, 8, .7), (1, 4, .9)]:
        pool[i] = dict(id=i, jev=prob, hop=1, bm25=0, parent=parent)
    ranked = sorted(pool.values(), key=S._rank_key)
    assert [c['id'] for c in S.chain_order(ranked, pool)][:5] == [1, 8, 6, 4, 3]


@pytest.mark.parametrize('positive, expected', [(False, 10), (True, 5)])
def test_budget(monkeypatch, positive, expected):
    monkeypatch.setenv('SAG2ZH_EXPAND_MODE', 'title')
    monkeypatch.setenv('SAG2ZH_TITLE_BUDGET', 'adaptive')
    monkeypatch.setenv('SAG2ZH_CHAIN_RANK', '1')
    monkeypatch.setenv('SAG2ZH_RETRIEVAL', 'ladder')
    monkeypatch.delenv('SAG2ZH_EVIDENCE_STOP', raising=False)
    monkeypatch.setattr(S, 'connect_db', Mock)
    monkeypatch.setattr(S, 'ladder_search', lambda *a: ([(0, 3)], []))
    texts = ['起点\n中间', '中间\n' + ' '.join('终点'+str(i) for i in range(10))]
    texts.extend('终点'+str(i)+'\n结束' for i in range(10))
    corpus = {'docs': [dict(id=i, text=t) for i, t in enumerate(texts)]}
    judge = Mock(batch=False)
    judge.score.return_value = (int(positive), 'ok', None)
    out = S.run_sag2('q', 'id', corpus, {}, Mock(), judge)
    assert out['new_candidates'] == 1 + expected
    assert judge.score.call_count == 2 + expected
    assert out['final_top5'][:3] == [0, 1, 2]
