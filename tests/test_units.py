"""纯函数与 Judge 单元测试(进程内, 不触库)。

sagwiki 文件库的进程内二次连接会挂起(扩展 bug, 见 conftest 头注), 故凡触库
的测试都在 CLI 子进程模块里; 本模块只测无 DB 依赖的函数。
"""
import threading

import pytest
import requests

import sag2zh
import sag_core
import sagwiki


# ---------------------------------------------------------------- 分词/切块
def test_jieba_tokens_basic():
    toks = sag2zh.jieba_tokens("你好, World! 123。")
    assert "你好" in toks
    assert "world" in toks          # 小写化
    assert all(t.strip() == t for t in toks)


def test_chunks_merge_short_and_offsets():
    # F3: 短段落不能再被静默丢弃。long(50) + 短(2) + long(50) 合计 <CHUNK_TARGET,
    # 合并为一块; offset 仍指向输入 text 的起点(抽取正文坐标)。
    long1 = "甲" * 50
    text = f"{long1}\n\n短。\n\n{long1[::-1]}\n"
    chunks = sagwiki._chunks_with_offsets(text)
    assert len(chunks) == 1
    c, off = chunks[0]
    assert "短。" in c                 # 短段被保留, 不是过滤
    assert text[off:off + len(c)] == c  # 偏移指向抽取正文中的块起点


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


# ---------------------------------------------------------------- 共享内核纯函数
# N-P1-2: 两集成测试模块 skipif(not HAS_EXT), 无扩展环境退化为纯函数测试;
# 以下原语必须在此独立钉死, 不依赖 TANTIVY_EXT_PATH。
def test_interleave_new_round_robin():
    # review #1: 旧实现按词序塞 dict 再截断 → 首词 ≥max_new 命中时后续词饿死;
    # 现按「各词第 rank 名」交错。首词 12 命中、次词 3 命中、max_new=5:
    # 旧实现 new_list 全被首词占满; 现必须两侧都有贡献。
    per_term = [("w1", [(1, 9.0), (2, 8.0), (3, 7.0), (4, 6.0), (5, 5.0),
                        (6, 4.0), (7, 3.0), (8, 2.0), (9, 1.0), (10, 0.5),
                        (11, 0.4), (12, 0.3)]),
                ("w2", [(20, 9.0), (21, 8.0), (22, 7.0)])]
    out = sag_core.interleave_new(per_term, 5)
    ids = [did for _, did, _ in out]
    assert len(out) == 5
    assert 20 in ids and 21 in ids    # 次词候选必须进额(旧实现饿死)
    # rank0: w1#1, w2#20 → rank1: w1#2, w2#21 → rank2: w1#3 (满 5 停)
    assert ids == [1, 20, 2, 21, 3]


def test_interleave_new_short_lists():
    # 某词命中少于 max_new 时不报错, 只出实际有的
    per_term = [("w1", [(1, 1.0)]), ("w2", [])]
    assert sag_core.interleave_new(per_term, 5) == [("w1", 1, 1.0)]
    assert sag_core.interleave_new([], 5) == []


def test_frontier_ids_none_sinks_and_filters():
    # review B3/IR#7: jev=None(解析失败)沉底不进 frontier; p>0 过滤; 分数降序
    scored = [{"id": 1, "jev": 0.9}, {"id": 2, "jev": None},
              {"id": 3, "jev": 0.0}, {"id": 4, "jev": 0.5},
              {"id": 5, "jev": None}, {"id": 6, "jev": 0.9}]
    assert sag_core.frontier_ids(scored, 2) == [1, 6]   # None 沉底, 0 被滤
    assert sag_core.frontier_ids(scored, 10) == [1, 6, 4]
    assert sag_core.frontier_ids([], 2) == []


def test_new_run_tag_unique():
    # review C5: 秒级时间戳同秒碰撞 → 微秒+随机后缀必须唯一
    tags = {sag2zh._new_run_tag() for _ in range(200)}
    assert len(tags) == 200
    # 格式: 秒级前缀仍可按字典序=时间序排序(审计目录排序依赖)
    assert all(t[:15].replace("-", "").isdigit() for t in tags)


def test_build_query_terms_variants():
    # 省市区县州后缀剥离 + 3 字全中文词 2 字前缀变体(修 jieba 粒度失配)
    terms = [{"term": "杭州市"}, {"term": "陈默于"}, {"term": "山水"}]
    out = sag_core.build_query_terms(terms)
    assert ("杭州市", False) in out and ("杭州", True) in out   # 后缀剥离
    assert ("陈默于", False) in out and ("陈默", True) in out   # 前缀变体
    assert ("山水", False) in out                                # 2 字不触发


def test_score_pool_all_unscored_raises():
    # F2: 全候选 None(空 content/不可解析)必须走降级, 不能以 degraded=False 返回。
    class _J:
        def score(self, *a, **k):
            return None, "", "unparseable:'x'"

    with pytest.raises(sag_core.JudgeDown):
        sag_core.score_pool(_J(), "q", [{"id": 1}, {"id": 2}],
                            {1: "a", 2: "b"}, "", "hop0", lambda *a, **k: None)


def test_score_pool_partial_unscored_ok():
    # 部分失败仍应隔离, 不拖垮整轮(review #10)
    class _J:
        def score(self, q, text, context=""):
            return (None, "", "unparseable:'x'") if text == "b" else (0.5, "0.5", None)

    out = sag_core.score_pool(_J(), "q", [{"id": 1}, {"id": 2}],
                              {1: "a", 2: "b"}, "", "hop0", lambda *a, **k: None)
    assert [r["jev"] for r in out] == [0.5, None]


def test_extract_text_preserves_identifiers(tmp_path):
    # F4: 不能把 duckdb_tantivy / SAGWIKI_TOKEN 的词内下划线删掉; 强调/链接要收窄。
    p = tmp_path / "a.md"
    p.write_text("# T\n\nduckdb_tantivy 与 SAGWIKI_TOKEN **粗体** "
                 "[链接](https://example.com/a_b) `code_x`\n",
                 encoding="utf-8")
    txt = sagwiki.extract_text(p, ".md")
    assert "duckdb_tantivy" in txt
    assert "SAGWIKI_TOKEN" in txt
    assert "code_x" in txt
    assert "**" not in txt and "[链接]" not in txt and "粗体" in txt


def test_embed_sends_bearer_key(monkeypatch):
    # F8: 需要鉴权的 embeddings 端点(gpt-load 类)必须带 Bearer。
    from conftest import EMB_AUTH_URL

    monkeypatch.setattr(sagwiki, "EMB_API_KEY", "test-emb-key")
    vecs = sagwiki._embed(["测试"], url=EMB_AUTH_URL)
    assert len(vecs) == 1 and len(vecs[0]) == 1024

    monkeypatch.setattr(sagwiki, "EMB_API_KEY", "wrong-key")
    with pytest.raises(requests.HTTPError):   # 401
        sagwiki._embed(["测试"], url=EMB_AUTH_URL)


def test_judge_down_is_shared_exception():
    # 两侧 JudgeDown 必须是同一类(sag_core 共享), 否则 except 捕获失效
    assert sag2zh.JudgeDown is sag_core.JudgeDown
    assert sagwiki.JudgeDown is sag_core.JudgeDown


def test_load_index_safely_tolerates_only_registration_conflict():
    # N-P1-3: conflict/already-registered(本进程已建索引, 良性)容忍;
    # 其余错误(索引目录不存在/损坏)必须抛出, 不再静默 warn 后带病继续。
    # 旧实现两侧各自字符串匹配且策略不一致(sagwiki raise / sag2zh warn)。
    def fake_execute(sql, params=None):
        return []

    class _Con:
        def execute(self, sql, params=None):
            return fake_execute(sql, params)

    # 良性: 名字冲突 → 容忍, 不抛
    class _ConflictCon(_Con):
        def execute(self, sql, params=None):
            raise RuntimeError("Catalog Error: Conflict on registration")

    sag_core.load_index_safely(_ConflictCon(), "sag2zh", "/nonexistent")

    # 良性: already registered → 容忍
    class _RegisteredCon(_Con):
        def execute(self, sql, params=None):
            raise RuntimeError("Index already registered in this session")

    sag_core.load_index_safely(_RegisteredCon(), "sag2zh", "/nonexistent")

    # 真错误: 目录不存在 → 必须抛(旧 sag2zh 实现只 warn 后 return con,
    # 后续 tantivy_search_index 才 traceback, 错误信息丢失)
    class _BrokenCon(_Con):
        def execute(self, sql, params=None):
            raise RuntimeError("IO Error: index directory not found")

    with pytest.raises(RuntimeError):
        sag_core.load_index_safely(_BrokenCon(), "sag2zh", "/nonexistent")

    # F10: "Conflicting lock" 不是良性注册冲突, 不能吞
    class _LockCon(_Con):
        def execute(self, sql, params=None):
            raise RuntimeError("IO Error: Could not set lock on file; "
                               "Conflicting lock is held in PID 123")

    with pytest.raises(RuntimeError):
        sag_core.load_index_safely(_LockCon(), "sag2zh", "/nonexistent")

    # 正常路径: 无异常 → 直接通过
    sag_core.load_index_safely(_Con(), "sag2zh", "/nonexistent")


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


def test_judge_empty_content_returns_none():
    # F2: 思考模型吃满 max_tokens → content='' + finish_reason=length;
    # 必须给出空内容错误(而不是被当成 0 分), 让 score_pool 能按全 None 降级。
    from conftest import JUDGE_EMPTY_URL

    j = sag_core.Judge(f"{JUDGE_EMPTY_URL}/chat/completions", "empty",
                       "sys", lambda q, p, c: p, max_tokens=8)
    p, raw, err = j.score("问题", "段落")
    assert p is None
    assert raw == ""
    assert err and "empty_content" in err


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