#!/usr/bin/env python3
"""SAG2 式中文多跳检索 PoC — DuckDB + duckdb-tantivy(持久, chinese/jieba, AND) + 远程裁判。

流程(对齐 SAG-Benchmark/sag2/scripts/sag2.py 的 search_sag2 结构, 单候选判分简化版):
  hop0  : tantivy 全文查询(0 命中→回退阶梯 L0..L3) top10 → JEV 裁判打分(上下文空)
  hop1  : 从 JEV 高分种子抽扩展词(TF-IDF 加权, 排除查询词/停用词/零df)
          逐词 tantivy 查询 → 排除已见 → round-robin ≤10 新候选 → JEV(上下文=上轮 top2 文本)
  hop2  : 同 hop1(最多 2 轮扩展)
  终排  : 全池按 (-jev, -bm25, doc_id) 取 top5; 全程审计落盘

用法:
  export TANTIVY_EXT_PATH=/path/to/tantivy.duckdb_extension   # 本地构建的扩展(必设)
  python3 sag2zh.py build                 # 建持久 tantivy 索引(并生成 data/df_table.json)
  export JUDGE_BASE_URL=http://<host>:<port>/v1               # OpenAI 兼容端点 base(可空)
  export JUDGE_MODEL=<model>                             # 裁判模型名(可空)
  python3 sag2zh.py baseline "<问题>"      # 纯 BM25 top5(回退阶梯)
  python3 sag2zh.py search "<问题>"        # 完整 SAG2 管道(未设裁判环境变量→自动降级纯 BM25)
"""
import json
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import duckdb

BASE = Path(__file__).resolve().parent
# 本地构建的 duckdb-tantivy 扩展路径(开源环境不设默认, 必须显式 export)
EXT_PATH = os.environ.get("TANTIVY_EXT_PATH", "").strip()
# 语料与词 df 表: 默认仓库 data/ 目录(make_corpus.py / build 可重生成), 可用环境变量覆盖
CORPUS_PATH = Path(os.environ.get("SAG2ZH_CORPUS", str(BASE / "data" / "corpus.json")))
DF_PATH = Path(os.environ.get("SAG2ZH_DF", str(BASE / "data" / "df_table.json")))
# 索引与审计输出目录: 默认相对当前工作目录 ./index ./runs, 可用环境变量覆盖
INDEX_DIR = Path(os.environ.get("SAG2ZH_INDEX_DIR", "index"))
RUNS_DIR = Path(os.environ.get("SAG2ZH_RUNS_DIR", "runs"))

# 裁判(JEV): OpenAI 兼容端点, 全部来自环境变量, 默认留空。
#   JUDGE_BASE_URL  形如 http://<host>:<port>/v1, 自动拼接 /chat/completions
#   JUDGE_MODEL     端点接受的任何模型名
#   LLM_API_KEY     端点需要鉴权时(如 gpt-load :3001); 未设则不带 Authorization 头
# 两者任一为空时 search 自动降级为纯 BM25(=baseline), 并在审计中如实记录。
JUDGE_BASE_URL = os.environ.get("JUDGE_BASE_URL", "").strip()
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "").strip()
LLM_API_KEY = os.environ.get("LLM_API_KEY", "").strip()
JUDGE_URL = f"{JUDGE_BASE_URL.rstrip('/')}/chat/completions" if JUDGE_BASE_URL else ""
# JEV prompt(本侧 A/B 对照实验选定, 见 examples/abtest_prompt_v*.py)——
# 与 sagwiki 的语义分叉点, 刻意不统一(sag_core 头注 #2); 机制在 sag_core.Judge。
JUDGE_SYS = ("你是证据判决器。只输出一个 0 到 1 之间的概率数字,"
             "表示候选段落是否为回答问题所必需的证据。不要输出其他任何文字。")

# 算法常量/停用词/分词/Judge 机制/扩展词/round-robin/frontier/判分池: sag_core 共享
from sag_core import (  # noqa: E402
    INITIAL_TOP_K, EXPAND_MAX_NEW, EXPAND_ROUNDS, SEED_K, JUDGE_TIMEOUT,
    STOP, jieba_tokens, JudgeDown, search_term, expansion_terms,
    build_query_terms, interleave_new, frontier_ids as pick_frontier,
    score_pool, load_index_safely,
)
from sag_core import Judge as _CoreJudge  # noqa: E402


# ---------------------------------------------------------------- 基础设施
def connect_db():
    """新进程需重新把持久目录注册进进程内 registry: tantivy_load_index。
    若本进程已建过(名字冲突)则容忍 —— 两种情况都可用。"""
    if not EXT_PATH:
        raise SystemExit(
            "TANTIVY_EXT_PATH 未设置: 请先 export 指向本地构建的 tantivy.duckdb_extension "
            "(例如 export TANTIVY_EXT_PATH=/path/to/tantivy.duckdb_extension)")
    con = duckdb.connect(config={"allow_unsigned_extensions": "true"})
    con.execute(f"LOAD '{EXT_PATH}'")
    # N-P1-3: 统一走 sag_core.load_index_safely(与 sagwiki 同策略)。
    # 旧实现非 conflict 错误只 warn 后带病继续 → 后续 tantivy_search_index
    # 才 traceback 且错误信息丢失; 现转 SystemExit(与缺 EXT_PATH 同语义,
    # CLI 友好提示, 不打裸 traceback)。
    try:
        load_index_safely(con, "sag2zh", INDEX_DIR)
    except Exception as e:
        raise SystemExit(
            f"tantivy_load_index 失败(先 build?): {e}") from e
    return con


def _new_run_tag() -> str:
    """审计 runs 目录唯一名: 秒级时间戳同秒碰撞会互相截断 audit.jsonl(review C5,
    与 sagwiki 同一修复), 加微秒+随机后缀。"""
    return (datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            + "-" + os.urandom(3).hex())


def load_corpus() -> dict:
    return json.loads(CORPUS_PATH.read_text(encoding="utf-8"))


def corpus_df(corpus: dict) -> dict[str, int]:
    """语料级词文档频率(用 python jieba 分词; 扩展侧同词查询时由 jieba-rs 重切)。"""
    df: dict[str, int] = {}
    for d in corpus["docs"]:
        for t in set(jieba_tokens(d["text"])):
            df[t] = df.get(t, 0) + 1
    return df


def doc_by_id(corpus: dict) -> dict[int, str]:
    return {d["id"]: d["text"] for d in corpus["docs"]}


# ---------------------------------------------------------------- 回退阶梯
def ladder_search(con, query: str, df: dict[str, int], n_docs: int,
                  audit) -> tuple[list[tuple[int, float]], list[dict]]:
    """tantivy AND 查询回退阶梯; 返回 (hits[(doc_id, score)], levels_used)。"""
    tokens = jieba_tokens(query)
    attempts = []

    def q(tokens_seq) -> list[tuple[int, float]]:
        s = " ".join(tokens_seq)
        return con.execute(
            "SELECT doc_id, score FROM tantivy_search_index('sag2zh', ?, top_k:=?)",
            [s, 1000]).fetchall()

    def level(label, toks, multi=False):
        if multi:
            merged: dict[int, float] = {}
            per = []
            for t in toks:
                hits = q([t])
                per.append({"term": t, "hits": len(hits),
                            "ids": [h[0] for h in hits]})
                for did, sc in hits:
                    if did not in merged or sc > merged[did]:
                        merged[did] = sc
            hits = sorted(merged.items(), key=lambda x: (-x[1], x[0]))
        else:
            hits = q(toks)
            per = [{"term": " ".join(toks), "hits": len(hits),
                    "ids": [h[0] for h in hits]}]
        attempts.append({"level": label, "query": " ".join(toks), "per_term": per})
        audit.emit("ladder", level=label, query=" ".join(toks), hits=len(hits),
                   hit_ids=[h[0] for h in hits[:20]])
        return hits

    # L0: 原文直传(AND)。tantivy 解析器遇反引号/括号等特殊字符会抛 Syntax Error
    # 整查询崩溃——解析失败时回退 jieba token(只含中英文/数字, 解析器安全;
    # BM25 本是 token 级, 语义等价)。与 sagwiki b4c5ec4 同一修复, 回灌(review C3)
    try:
        hits = con.execute(
            "SELECT doc_id, score FROM tantivy_search_index('sag2zh', ?, top_k:=?)",
            [query, 1000]).fetchall()
        l0_query = query
    except Exception:
        hits = q(tokens) if tokens else []
        l0_query = " ".join(tokens) or query
    attempts.append({"level": "L0", "query": l0_query, "per_term": [
        {"term": "(原文)" if l0_query == query else "(jieba回退)",
         "hits": len(hits), "ids": [h[0] for h in hits]}]})
    audit.emit("ladder", level="L0", query=l0_query, hits=len(hits),
               hit_ids=[h[0] for h in hits[:20]])
    if hits:
        return hits, attempts

    # L1: 去停用词 + 单字(单字在查询侧多为功能词, 见报告)
    l1 = [t for t in tokens if t not in STOP and len(t) > 1]
    if l1 and l1 != tokens:
        hits = level("L1", l1)
        if hits:
            return hits, attempts

    # L2: df>0 最稀有 top2, 各自单词查询合并
    withdf = [t for t in (l1 or tokens)
              if len(t) > 1 and 0 < df.get(t, 0) < n_docs]
    withdf.sort(key=lambda t: (df[t], tokens.index(t)))
    if len(withdf) >= 2:
        hits = level("L2", withdf[:2], multi=True)
        if hits:
            return hits, attempts

    # L3: 最稀有 1 词
    if withdf:
        hits = level("L3", withdf[:1], multi=True)
        if hits:
            return hits, attempts

    # L4: 次稀有 2 词
    if len(withdf) >= 3:
        hits = level("L4", withdf[1:3], multi=True)
        if hits:
            return hits, attempts
    return [], attempts


# ---------------------------------------------------------------- 裁判
def _build_user(question: str, passage: str, context: str) -> str:
    """本侧 JEV user 模板(A/B 对照实验选定, 见 examples/abtest_prompt_v*.py;
    与 sagwiki 模板语义分叉, 刻意不统一 — sag_core 头注 #2)。"""
    user = (
        f"问题:{question}\n\n"
        "本题是多跳问题:回答需要把多个段落依次串联(例如“A在X市”+“X市在Y省”+“Y省在Z区域”)。"
        "候选段落只要提供了问题本身尚未包含的新实体或新关系(即使它与问题用词重叠),"
        "就是对推理链必需的。\n\n"
        f"候选段落:{passage}"
    )
    if context:
        user += f"\n\n已选上下文:{context}"
    user += ("\n\n请判断:候选段落是否为回答该问题不可或缺的一环"
             "(包括“不能单独回答问题,但是衔接上下跳所必需”的情况)。")
    return user


class Judge(_CoreJudge):
    """薄壳: 绑定本侧端点配置 + prompt; 机制(重试/解析/clamp/计数锁/JudgeDown)
    在 sag_core.Judge(review P2-10)。"""

    def __init__(self):
        super().__init__(JUDGE_URL, JUDGE_MODEL, JUDGE_SYS, _build_user,
                         timeout=JUDGE_TIMEOUT, api_key=LLM_API_KEY)


# ---------------------------------------------------------------- 审计
class Audit:
    def __init__(self, path: Path, meta: dict):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "w", encoding="utf-8")
        self.emit("meta", **meta)

    def emit(self, stage: str, **kw):
        rec = {"ts": datetime.now().isoformat(timespec="milliseconds"),
               "stage": stage, **kw}
        self.f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


# ---------------------------------------------------------------- 主流程
def run_sag2(question: str, qid: str, corpus: dict, df: dict, audit: Audit,
             judge: Judge | None) -> dict:
    texts = doc_by_id(corpus)
    n_docs = len(corpus["docs"])
    con = connect_db()
    degraded = False
    try:
        hits, ladder = ladder_search(con, question, df, n_docs, audit)
        audit.emit("initial", n_hits=len(hits),
                   ladder=[a["level"] for a in ladder],
                   top=[{"id": h[0], "score": round(h[1], 4)} for h in hits[:10]])
        initial_top10 = [h[0] for h in hits[:INITIAL_TOP_K]]

        pool: dict[int, dict] = {}   # id -> {text, bm25, jev, hop, seen}
        for i, (did, sc) in enumerate(hits[:INITIAL_TOP_K]):
            pool[did] = {"id": did, "text": texts[did], "bm25": sc, "jev": None,
                         "hop": 0, "exp_term": None}
        seen = set(pool)

        if judge is None or degraded:
            final = sorted(hits[:INITIAL_TOP_K], key=lambda h: (-h[1], h[0]))[:5]
            audit.emit("degraded", reason="judge_unavailable", mode="pure_bm25")
            return {"qid": qid, "final_top5": [h[0] for h in final],
                    "initial_top10": initial_top10, "degraded": True,
                    "pool": {}}

        def emit_jev(stage, results):
            audit.emit("jev", n=len(results), round=stage,
                       scores=[{"id": r["id"], "p": r["jev"], "raw": r["raw"],
                                "err": r["err"]} for r in results])

        # hop0 JEV(上下文空); 逐候选失败隔离 + 全败 JudgeDown 在 sag_core.score_pool
        scored = score_pool(judge, question, list(pool.values()), texts,
                            "", "hop0", emit_jev)
        for c in scored:
            pool[c["id"]]["jev"] = c["jev"]

        # 只从裁判标记为“必需证据”(p>0) 的段落抽扩展词(SAG2 frontier 的 PoC 变体)
        frontier_ids = pick_frontier(scored, SEED_K)
        if not frontier_ids:
            audit.emit("expand_skip", hop=0, reason="no_evidence_seed")
        expanded = set()
        context_texts = [pool[i]["text"] for i in frontier_ids]

        for hop in range(1, EXPAND_ROUNDS + 1):
            frontier = [pool[i] for i in frontier_ids if i not in expanded]
            if not frontier:
                audit.emit("expand_skip", hop=hop, reason="no_frontier")
                break
            expanded.update(i for i in frontier_ids)
            terms = expansion_terms(jieba_tokens(question), frontier, df, n_docs)
            audit.emit("expand_terms", hop=hop,
                       terms=[{"term": t["term"], "score": round(t["score"], 3),
                               "tf": t["tf"], "df": t["df"],
                               "seed_id": t["seed_id"]} for t in terms])
            if not terms:
                audit.emit("expand_skip", hop=hop, reason="no_terms")
                break

            query_terms = build_query_terms(terms)
            # 逐词检索 + attributed 过滤(首词优先) + 真 round-robin 交错(sag_core)
            per_term = []
            per_term_hits: list[tuple[str, list[tuple[int, float]]]] = []
            attributed: set[int] = set()
            for s, is_variant in query_terms:
                t0 = time.time()
                hits_t = search_term(con, "sag2zh", s)
                new_here = [(did, sc) for did, sc in hits_t
                            if did not in seen and did not in attributed]
                attributed.update(did for did, _ in new_here)
                per_term.append({"term": s, "variant": is_variant,
                                 "hits": len(hits_t),
                                 "new": [did for did, _ in new_here]})
                audit.emit("expand_search", hop=hop, term=s,
                           variant=is_variant,
                           hits=len(hits_t), new=[did for did, _ in new_here],
                           ms=round((time.time() - t0) * 1000, 1))
                per_term_hits.append((s, new_here))
            new_list: list[dict] = [
                {"id": did, "text": texts[did], "bm25": sc,
                 "jev": None, "hop": hop, "exp_term": s}
                for (s, did, sc) in interleave_new(per_term_hits, EXPAND_MAX_NEW)]
            for c in new_list:
                pool[c["id"]] = c
                seen.add(c["id"])
            audit.emit("expand_new", hop=hop, per_term=per_term,
                       new_ids=[c["id"] for c in new_list])
            if not new_list:
                break

            context = "\n".join(context_texts)
            scored = score_pool(judge, question, new_list, texts, context,
                                f"hop{hop}", emit_jev)
            for c in scored:
                pool[c["id"]]["jev"] = c["jev"]
            frontier_ids = pick_frontier(scored, SEED_K)
            if not frontier_ids:
                audit.emit("expand_skip", hop=hop + 1, reason="no_evidence_seed")
                break
            context_texts = [pool[i]["text"] for i in frontier_ids]

        # 终排
        allc = list(pool.values())
        allc.sort(key=lambda c: (-(c["jev"] if c["jev"] is not None else -1),
                                 -(c["bm25"] or 0), c["id"]))
        final5 = [c["id"] for c in allc[:5]]
        audit.emit("final", top5=final5,
                   ranked=[{"id": c["id"], "jev": c["jev"],
                            "bm25": round(c["bm25"], 4) if c["bm25"] else None,
                            "hop": c["hop"], "exp_term": c["exp_term"]}
                           for c in allc])
        return {"qid": qid, "final_top5": final5,
                "initial_top10": initial_top10, "degraded": False,
                "pool": {k: {kk: vv for kk, vv in v.items() if kk != "text"}
                         for k, v in pool.items()}}
    except JudgeDown as e:
        audit.emit("degraded", reason=f"judge_down:{e}", mode="pure_bm25")
        hits_fallback, _ = ladder_search(con, question, df, n_docs, audit)
        final = [h[0] for h in hits_fallback[:5]]
        return {"qid": qid, "final_top5": final,
                "initial_top10": [h[0] for h in hits_fallback[:INITIAL_TOP_K]],
                "degraded": True, "pool": {}}
    finally:
        con.close()


# ---------------------------------------------------------------- CLI
def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    cmd = sys.argv[1]
    corpus = load_corpus()
    if cmd == "build":
        # 无条件重算 df: tantivy 索引是全量重建的, 复用旧 df 会让 L2/L3 选词与
        # 扩展词过滤同新语料错位(review IR#6; 100 docs 成本可忽略)
        df = corpus_df(corpus)
        DF_PATH.write_text(json.dumps(df, ensure_ascii=False, indent=0))
        if INDEX_DIR.exists():
            shutil.rmtree(INDEX_DIR)
        con = duckdb.connect(config={"allow_unsigned_extensions": "true"})
        con.execute(f"LOAD '{EXT_PATH}'")
        con.execute("CREATE TABLE docs(doc_id INTEGER, body VARCHAR)")
        con.executemany("INSERT INTO docs VALUES (?,?)",
                        [(d["id"], d["text"]) for d in corpus["docs"]])
        t0 = time.time()
        r = con.execute(
            "SELECT * FROM tantivy_create_index('sag2zh','docs',"
            " id_column:='doc_id', text_column:='body', language:='chinese',"
            f" path:='{INDEX_DIR}')").fetchall()
        print(f"index: {r} build_ms={round((time.time()-t0)*1000,1)} "
              f"df_terms={len(df)}")
        return
    if cmd in ("baseline", "search"):
        question = sys.argv[2]
        df = json.loads(DF_PATH.read_text())
        n_docs = len(corpus["docs"])
        tag = _new_run_tag()
        audit = Audit(RUNS_DIR / tag / f"audit_{cmd}.jsonl",
                      {"mode": cmd, "question": question})
        judge = None
        if cmd == "search":
            if JUDGE_BASE_URL and JUDGE_MODEL:
                judge = Judge()
            else:
                print("[warn] JUDGE_BASE_URL/JUDGE_MODEL 未设置: search 降级为纯 BM25(无扩展)。",
                      file=sys.stderr)
            res = run_sag2(question, "adhoc", corpus, df, audit, judge)
        else:
            con = connect_db()
            hits, ladder = ladder_search(con, question, df, n_docs, audit)
            con.close()
            res = {"qid": "adhoc",
                   "final_top5": [h[0] for h in hits[:5]],
                   "initial_top10": [h[0] for h in hits[:10]],
                   "degraded": False, "pool": {}}
        audit.emit("judge_usage", calls=judge.calls if judge else 0,
                   errors=judge.errors if judge else 0,
                   avg_latency_s=round(sum(judge.latencies) / max(1, len(judge.latencies)), 3) if judge else None)
        audit.close()
        texts = doc_by_id(corpus)
        print(f"mode={cmd} degraded={res['degraded']}")
        for i, did in enumerate(res["final_top5"], 1):
            print(f"  {i}. [{did}] {texts[did]}")
        if judge:
            print(f"judge: calls={judge.calls} errors={judge.errors} "
                  f"avg_latency={round(sum(judge.latencies)/max(1,len(judge.latencies)),2)}s")
        print(f"audit: {audit.path}")
        return
    print("unknown cmd:", cmd)


if __name__ == "__main__":
    main()
