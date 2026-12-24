from unittest.mock import Mock

from conftest import HAS_EXT, run_cli, sag2zh_env, write_sag2zh_corpus
import pytest
import sag2zh as S


def test_links():
    texts = {0: '起点\n起点长名称重复重复短名', 1: '长名\nx', 2: '长名称\nx',
             3: '重复\na', 4: '重复\nb', 5: '短名\nx', 6: '次点\n终点短名',
             7: '终点\nx', 8: '无分隔', 9: '点\nx'}
    index = S.TitleLinks(texts)
    assert index.take([0, 6], {0, 6}, 10) == [(0, 2), (6, 7), (0, 5)]
    assert index.take([0, 6], {0, 6}, 2) == [(0, 2), (6, 7)]
    assert index.take([0], {0, 2, 5}, 10) == []
    assert index.take([8], set(), 10) == []


@pytest.mark.parametrize('down', [False, True])
def test_chain(monkeypatch, down):
    monkeypatch.setenv('SAG2ZH_RETRIEVAL', 'ladder')
    monkeypatch.setenv('SAG2ZH_EXPAND_MODE', 'title')
    monkeypatch.delenv('SAG2ZH_EVIDENCE_STOP', raising=False)
    monkeypatch.setattr(S, 'connect_db', Mock)
    monkeypatch.setattr(S, 'ladder_search', lambda *a: ([(0, 3)], []))
    texts = ['起点\n中间', '中间\n起点终点', '终点\n起点']
    corpus = {'docs': [dict(id=i, text=t) for i, t in enumerate(texts)]}
    judge = Mock(batch=False)
    judge.score.side_effect = [(0, '0', None), (1, '1', None),
                               S.JudgeDown('down') if down else (1, '1', None)]
    out = S.run_sag2('q', 'id', corpus, {}, Mock(), judge)
    assert out['expansion_rounds'] == 2 and out['new_candidates'] == 2
    assert out['degraded'] == down and judge.score.call_count == 3
    assert out['pool'][2]['parent'] == 1 and out['pool'][1]['parent'] == 0
    assert out['final_top5'][0] == 1


def test_conflict(monkeypatch):
    monkeypatch.setenv('SAG2ZH_EXPAND_MODE', 'title')
    with pytest.raises(ValueError):
        S.title_mode('subquery')
    monkeypatch.setenv('SAG2ZH_EVIDENCE_STOP', '1')
    with pytest.raises(ValueError):
        S.title_mode('or_adaptive')


@pytest.mark.skipif(not HAS_EXT, reason="requires Tantivy")
def test_title_resume(tmp_path):
    env = sag2zh_env(tmp_path, write_sag2zh_corpus(tmp_path), judge=False)
    env['SAG2ZH_RETRIEVAL'] = 'ladder'
    env['SAG2ZH_EVIDENCE_STOP'] = '0'
    assert run_cli('sag2zh.py', ['build'], env=env).returncode == 0
    for expand in ('', 'title'):
        env['SAG2ZH_EXPAND_MODE'] = expand
        result = run_cli('eval.py', ['--quick'], env=env)
        assert result.returncode == 0 and '续跑' not in result.stderr, result.stderr
    assert len(list((tmp_path / 'runs' / 'ladder-title').glob('*/results.json'))) == 1
