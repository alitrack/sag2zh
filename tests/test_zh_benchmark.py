import pytest
import make_zh_benchmark as M


@pytest.mark.parametrize('title,body', [
    ('圣德大学', '圣德大学位于日本千叶县松户市。'),
    ('九连山', '九连山主峰位于江西省龙南县。'),
    ('东南礁', '东南礁隶属于舟山市嵊泗县。'),
    ('辽宁省', '辽宁省，省会位于沈阳市。'),
    ('沈北新区', '沈北新区是辽宁省沈阳市下辖的区。'),
    ('友誼大橋', '亚洲\n澳門友誼大橋位于澳門。'),
    ('甲市', '甲市是中华人民共和国黑龙江省下辖的地级市。'),
])
def test_no_suffix(title, body):
    assert M.province(title, body, {'叶县', '南县', '泗县', '沈阳市', '龙江省'}) is None


def fixture():
    return dict(甲市='甲市是中华人民共和国甲乙省下辖的地级市。',
                甲乙省='甲乙省，简称东，省会为丙市。', 丙市='丙市，别称北城，位于甲乙省。',
                丁市='丁市是中华人民共和国乙丙省下辖的地级市。',
                乙丙省='乙丙省，简称南，省会为戊市。', 戊市='戊市，别称西城，位于乙丙省。')


def test_direction_and_shortcut():
    docs = fixture()
    rows = list(M.paths(docs))
    assert len(rows) == 4
    assert (('甲市', '甲乙省', '丙市'), '北城') in rows
    docs['甲市'] += '邻丙市。'
    assert not any(len(p) == 3 and p[0] == '甲市' for p, _ in M.paths(docs))


def test_disjoint():
    left, right = M.build(fixture())
    M.check(left, right)
    right['docs'].append(dict(left['docs'][0], id=len(right['docs'])))
    with pytest.raises(ValueError):
        M.check(left, right)


@pytest.mark.parametrize('field,value', [('answer', '错'), ('gold', [-1, 1]),
                                         ('second_hop_gold', []), ('hops', 4)])
def test_reject_corruption(field, value):
    left, right = M.build(fixture())
    left['questions'][0][field] = value
    with pytest.raises(ValueError):
        M.check(left, right)
