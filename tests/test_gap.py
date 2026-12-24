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
