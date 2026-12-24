from unittest.mock import Mock

import pytest
import sag2zh as S


def test_mode(monkeypatch):
    monkeypatch.setenv('SAG2ZH_EXPAND_MODE', 'gap')
    monkeypatch.delenv('SAG2ZH_EVIDENCE_STOP', raising=False)
    assert S.gap_mode('ladder')
    with pytest.raises(ValueError):
        S.gap_mode('subquery')
    monkeypatch.setenv('SAG2ZH_EVIDENCE_STOP', '1')
    with pytest.raises(ValueError):
        S.gap_mode('or_adaptive')


@pytest.mark.parametrize('result', ['南京 人口', '南京 地址', S.InvalidResponse('bad')])
def test_gap(monkeypatch, result):
    gen = Mock(side_effect=[result])
    monkeypatch.setattr(S, 'generate_subquery', gen)
    con, audit = Mock(), Mock()
    con.execute.return_value.fetchall.return_value = [(i, 1) for i in [99, 0, 1, 1, 2, 3, 4, 5, 6]]
    hits, previous = S.gap_hits(con, ('url', 'model'), '原问题', [{'id': 0, 'text': '南京'}],
                                '南京 地址', set(range(7)), {0}, audit, 2)
    assert audit.emit.called
    if result == '南京 人口':
        assert [i for i, _ in hits] == [1, 2, 3, 4, 5]
        assert previous == result
    else:
        assert not hits and previous == '南京 地址'
        con.execute.assert_not_called()


@pytest.mark.parametrize('failed', [False, True])
def test_run_gap(monkeypatch, failed):
    monkeypatch.setenv('SAG2ZH_RETRIEVAL', 'ladder')
    monkeypatch.setenv('SAG2ZH_EXPAND_MODE', 'gap')
    monkeypatch.setenv('SAG2ZH_SUBQUERY_MODEL', 'test')
    monkeypatch.delenv('SAG2ZH_EVIDENCE_STOP', raising=False)
    monkeypatch.delenv('SAG2ZH_SUBQUERY_BASE_URL', raising=False)
    con = Mock()
    monkeypatch.setattr(S, 'connect_db', lambda: con)
    corpus = {'docs': [dict(id=i, text=str(i)) for i in range(40)]}
    judge = Mock(batch=False)
    judge.score.return_value = (1, '1', None)
    with pytest.raises(ValueError, match='BASE_URL'):
        S.run_sag2('原问题', 'id', corpus, {}, Mock(), judge)
    monkeypatch.setenv('SAG2ZH_SUBQUERY_BASE_URL', 'http://localhost')
    monkeypatch.setattr(S, 'ladder_search', lambda *args: ([(0, 1)], []))
    monkeypatch.setattr(S, 'expansion_terms', lambda *args: [
        dict(term='城市', score=1, tf=1, df=1, seed_id=args[1][0]['id'])])
    monkeypatch.setattr(S, 'build_query_terms', lambda terms: [('城市', False)])
    monkeypatch.setattr(S, 'search_term', lambda *args: [(i, 1) for i in range(6, 40)])
    gen = Mock(side_effect=[S.InvalidResponse('bad')] * 2 if failed else ['南京 人口', '南京 面积'])
    monkeypatch.setattr(S, 'generate_subquery', gen)
    con.execute.return_value.fetchall.return_value = [(i, 1) for i in range(1, 40)]
    out = S.run_sag2('原问题', 'id', corpus, {}, Mock(), judge)
    assert out['new_candidates'] == 20 and len(out['pool']) == 21
    assert gen.call_count == 2 and judge.score.call_count == 21
    assert gen.call_args.args[-1] == ('' if failed else '南京 人口')
    assert (1 in out['pool']) == (not failed)
    monkeypatch.delenv('SAG2ZH_EXPAND_MODE')
    baseline = S.run_sag2('原问题', 'id', corpus, {}, Mock(), judge)
    assert gen.call_count == 2
    if failed:
        assert baseline == out


def test_options(monkeypatch):
    monkeypatch.setenv('SAG2ZH_GAP_RESCUE', '1')
    monkeypatch.setenv('SAG2ZH_GAP_BUDGET', 'adaptive')
    assert S.gap_options(True) == (True, True)
    with pytest.raises(ValueError):
        S.gap_options(False)
    monkeypatch.setenv('SAG2ZH_GAP_RESCUE', 'true')
    with pytest.raises(ValueError):
        S.gap_options(True)


@pytest.mark.parametrize('query,limit', [('南京 人口', 2), ('南京 は 人口 调查', 2), ('南京 城市', 5)])
def test_budget(monkeypatch, query, limit):
    monkeypatch.setattr(S, 'generate_subquery', Mock(return_value=query))
    con = Mock()
    con.execute.return_value.fetchall.return_value = [(i, 1) for i in range(8)]
    hits, _ = S.gap_hits(con, ('url', 'model'), '南京 人口 统计', [{'id': 9, 'text': '南京'}],
                         '', set(range(8)), set(), Mock(), 1, adaptive=True)
    assert len(hits) == limit


@pytest.mark.parametrize('enabled,partial,fail', [(False, False, False), (True, True, False),
                                                  (True, False, True), (True, False, False)])
def test_rescue(monkeypatch, enabled, partial, fail):
    for key, value in dict(RETRIEVAL='ladder', EXPAND_MODE='gap', GAP_RESCUE=str(int(enabled)),
                           SUBQUERY_MODEL='test', SUBQUERY_BASE_URL='url', EVIDENCE_STOP='0').items():
        monkeypatch.setenv('SAG2ZH_' + key, value)
    con = Mock()
    con.execute.return_value.fetchall.return_value = [(i, 1) for i in range(14)]
    monkeypatch.setattr(S, 'connect_db', lambda: con)
    monkeypatch.setattr(S, 'ladder_search', lambda *args: ([(0, 2), (1, 1)], []))
    gen = Mock(side_effect=[S.InvalidResponse('bad')] if fail else ['南京 城市', '南京 人口'])
    monkeypatch.setattr(S, 'generate_subquery', gen)
    judge = Mock(batch=False)
    judge.score.side_effect = [(None if partial else 0, '', None), (0, '', None)] + [(1, '1', None)] * 10
    corpus = {'docs': [dict(id=i, text=str(i)) for i in range(14)]}
    out = S.run_sag2('原题', 'id', corpus, {}, Mock(), judge)
    if not enabled or partial:
        gen.assert_not_called()
        assert not out['new_candidates']
    else:
        assert gen.call_args_list[0].args[-2:] == ([], '')
        assert out['new_candidates'] == (0 if fail else 10)
        assert gen.call_count == (1 if fail else 2)
