"""纯函数与 Judge 单元测试(进程内, 不触库)。

sagwiki 文件库的进程内二次连接会挂起(扩展 bug, 见 conftest 头注), 故凡触库
的测试都在 CLI 子进程模块里; 本模块只测无 DB 依赖的函数。
"""
import threading

import pytest

import sag2zh
import sagwiki


# ---------------------------------------------------------------- 分词/切块
def test_jieba_tokens_basic():
    toks = sag2zh.jieba_tokens("你好, World! 123。")
    assert "你好" in toks
    assert "world" in toks          # 小写化
    assert all(t.strip() == t for t in toks)


def test_chunks_min_filter_and_offsets():
    long1 = "甲" * 50
    text = f"{long1}\n\n短。\n\n{long1[::-1]}\n"
    chunks = sagwiki._chunks_with_offsets(text)
    assert len(chunks) == 2          # "短。" < CHUNK_MIN(40) 被过滤
    for c, off in chunks:
        assert text[off:off + len(c)] == c   # 偏移指向提取正文中的块起点(引文定位)


# ---------------------------------------------------------------- scan_source
def test_scan_source_hidden_ancestor_included(tmp_path):
    # review S2: 源目录位于 "." 开头祖先目录下时, 旧实现按全路径判断把全库静默跳过
    src = tmp_path / ".hidden_src" / "docs"
    src.mkdir(parents=True)
    (src / "a.md").write_text("# t\n\n" + "内容" * 30, encoding="utf-8")
    files = sagwiki.scan_source(src, [".md"])
    assert list(files) == ["a.md"]


def test_scan_source_relative_hidden_excluded(tmp_path):
    src = tmp_path / "docs"
    (src / ".secret").mkdir(parents=True)
    (src / ".secret" / "b.md").write_text("x", encoding="utf-8")
    (src / "c.md").write_text("y", encoding="utf-8")
    files = sagwiki.scan_source(src, [".md"])
    assert list(files) == ["c.md"]    # 相对路径段含隐藏目录 → 排除(原语义保留)


# ---------------------------------------------------------------- 扩展词过滤
def test_expansion_terms_df_cap():
    # df > n*DF_CAP_RATIO 或 df == n_docs → 排除; 查询词/停用词/单字 → 排除
    seeds = [{"id": 1, "text": "zorkmid plumbum 城市 的 x", "jev": 1.0}]
    df = {"zorkmid": 5, "plumbum": 101, "城市": 1000, "x": 1}
    terms = {t["term"] for t in
             sag2zh.expansion_terms(["query"], seeds, df, 1000)}
    assert "zorkmid" in terms         # df=5 ≤ 100 通过
    assert "plumbum" not in terms     # df=101 > 1000*0.1
    assert "城市" not in terms         # df == n_docs
    assert "x" not in terms           # 单字
    assert "的" not in terms          # 停用词


# ---------------------------------------------------------------- Judge(假端点)
def _make_judge(mod):
    # 两模块 Judge 构造签名不同: sag2zh 读模块常量, sagwiki 显式传 url/model
    if mod is sagwiki:
        return mod.Judge(mod.JUDGE_URL, mod.JUDGE_MODEL)
    return mod.Judge()


@pytest.mark.parametrize("mod", [sag2zh, sagwiki], ids=["sag2zh", "sagwiki"])
def test_judge_seed_scores_one(mod):
    j = _make_judge(mod)
    p, raw, err = j.score("问题", "SEED 段落")
    assert p == 1.0 and err is None


@pytest.mark.parametrize("mod", [sag2zh, sagwiki], ids=["sag2zh", "sagwiki"])
def test_judge_parse_failure_returns_none(mod):
    # review B3: 解析失败返回 None(终排沉底), 不再伪装 0.5 污染排序
    j = _make_judge(mod)
    p, raw, err = j.score("问题", "GARBAGE 段落")
    assert p is None
    assert err and "unparseable" in err


@pytest.mark.parametrize("mod", [sag2zh, sagwiki], ids=["sag2zh", "sagwiki"])
def test_judge_counter_threadsafe(mod):
    # review C7: calls/errors/latencies 经 ThreadPoolExecutor 并发 += 非原子 → 锁;
    # 4 线程 × 10 次后计数必须精确(少计即竞态回归)
    j = _make_judge(mod)

    def worker():
        for _ in range(10):
            j.score("问题", "SEED 段落")

    ts = [threading.Thread(target=worker) for _ in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert j.calls == 40
    assert j.errors == 0
    assert len(j.latencies) == 40