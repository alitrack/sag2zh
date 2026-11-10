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
import re
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import duckdb
import jieba
import requests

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
# 两者任一为空时 search 自动降级为纯 BM25(=baseline), 并在审计中如实记录。
JUDGE_BASE_URL = os.environ.get("JUDGE_BASE_URL", "").strip()
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "").strip()
JUDGE_URL = f"{JUDGE_BASE_URL.rstrip('/')}/chat/completions" if JUDGE_BASE_URL else ""
JUDGE_SYS = ("你是证据判决器。只输出一个 0 到 1 之间的概率数字,"
             "表示候选段落是否为回答问题所必需的证据。不要输出其他任何文字。")
JUDGE_TIMEOUT = 30
JUDGE_WORKERS = 4

INITIAL_TOP_K = 10
EXPAND_MAX_TERMS = 5
EXPAND_MAX_NEW = 10
EXPAND_ROUNDS = 2
SEED_K = 2            # 每轮取 JEV 最高的 K 个未扩展种子
CONTEXT_K = 2         # 裁判上下文携带上一轮 top K 段落

# 停用词:查询回退阶梯 L1 与扩展词抽取共用
STOP = set("""
的 了 是 在 和 与 及 或 等 为 被 把 从 到 向 对 着 就 都 而 也 很 太 最 吗 呢 吧 啊 哦 嗯
哪 哪些 哪个 哪种 什么 哪里 哪儿 怎么 怎样 如何 为什么 为何 啥 由于 关于 作为 通过 按照
根据 位于 属于 所在 开 由 于 内 中 里 旁 上 下 有 没有 可以 能够 将 这 那 这个 那个
一个 一种 一座 一家 哪类 哪届 我国 哪条 所以 如果 虽然 但是 然后 因为 目前 现在 最近
曾经 已经 一直 非常 比较 更加 更多 其他 一些 以及 人 所 届 类 条 种 名 位 张 支 块 边 外
""".split())
DF_CAP_RATIO = 0.1      # 扩展词: df > N*0.1 视为过频, 丢弃
PREFIX_VARIANT = True   # 扩展词: 3 字全中文词追加 2 字前缀变体(修“陈默于”失配)


# ---------------------------------------------------------------- 基础设施
def connect_db():
    """新进程需重新把持久目录注册进进程内 registry: tantivy_load_index。
    若本进程已建过(名字冲突)则吞掉 —— 两种情况都可用。"""
    if not EXT_PATH:
        raise SystemExit(
            "TANTIVY_EXT_PATH 未设置: 请先 export 指向本地构建的 tantivy.duckdb_extension "
            "(例如 export TANTIVY_EXT_PATH=/path/to/tantivy.duckdb_extension)")
    con = duckdb.connect(config={"allow_unsigned_extensions": "true"})
    con.execute(f"LOAD '{EXT_PATH}'")
    try:
        # 注: 现版扩展(≥c719377) tantivy_load_index 的 path 为必填命名参数
        con.execute("SELECT * FROM tantivy_load_index('sag2zh', path := ?)", [str(INDEX_DIR)])
    except Exception as e:  # noqa: BLE001 — 名字冲突(本进程已建)或目录不存在
        msg = str(e).lower()
        if "conflict" not in msg and "already registered" not in msg:
            print(f"[warn] tantivy_load_index: {e}", file=sys.stderr)
    return con


def jieba_tokens(s: str) -> list[str]:
    """python jieba 分词(与扩展内 jieba-rs 词表略有差异, 属已知限制); 去标点/空白, 小写。"""
    out = []
    for t in jieba.cut(s):
        t = t.strip().lower()
        if t and re.search(r"[\w\u4e00-\u9fff]", t):
            out.append(t)
    return out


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

    # L0: 原文直传(AND)
    hits = con.execute(
        "SELECT doc_id, score FROM tantivy_search_index('sag2zh', ?, top_k:=?)",
        [query, 1000]).fetchall()
    attempts.append({"level": "L0", "query": query, "per_term": [
        {"term": "(原文)", "hits": len(hits), "ids": [h[0] for h in hits]}]})
    audit.emit("ladder", level="L0", query=query, hits=len(hits),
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
class Judge:
    def __init__(self):
        self.session_ok = True
        self.calls = 0
        self.errors = 0
        self.latencies = []

    def _post(self, user: str) -> str:
        r = requests.post(
            JUDGE_URL,
            json={"model": JUDGE_MODEL,
                  "messages": [{"role": "system", "content": JUDGE_SYS},
                               {"role": "user", "content": user}],
                  "temperature": 0, "max_tokens": 8},
            timeout=JUDGE_TIMEOUT, proxies={"http": None, "https": None})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    def score(self, question: str, passage: str, context: str = ""):
        """返回 (p, raw, err); 解析失败重试1次记 0.5; 网络挂→抛 JudgeDown。
        用户内容 = 问题+候选段落+上下文(任务规范); 多跳说明经对照实验选定(见报告)。"""
        # 用户内容 = 问题+候选段落+上下文(任务规范); 多跳判定说明经 A/B 对照实验选定(见报告)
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
        last_err = ""
        raw = ""
        for attempt in (1, 2):
            t0 = time.time()
            try:
                raw = self._post(user)
                dt = time.time() - t0
                self.calls += 1
                self.latencies.append(dt)
                m = re.search(r"0*(\d+(?:\.\d+)?|\.\d+)", raw.strip())
                if m:
                    p = float(m.group(1))
                    return (min(max(p, 0.0), 1.0), raw, None)
                last_err = f"unparseable:{raw!r}"
            except Exception as e:  # noqa: BLE001
                self.errors += 1
                last_err = f"{type(e).__name__}:{e}"
                if attempt == 2:
                    raise JudgeDown(last_err) from e
            if attempt == 2:
                self.errors += 1
                return (0.5, raw, last_err)
        return (0.5, raw, last_err)


class JudgeDown(Exception):
    pass


# ---------------------------------------------------------------- 扩展词
def expansion_terms(query_tokens: list[str], seeds: list[dict],
                    df: dict[str, int], n_docs: int) -> list[dict]:
    """SAG2 expansion_terms 简化: TF·IDF × (0.5+0.5·seed_jev/max_jev)。"""
    import math
    max_jev = max([0.0, *(s["jev"] for s in seeds)])
    qset = set(query_tokens)
    ranked = {}
    for s in seeds:
        weight = 0.5 + 0.5 * (s["jev"] / max_jev if max_jev > 0 else 0.0)
        toks = jieba_tokens(s["text"])
        tf_map = {}
        for t in toks:
            tf_map[t] = tf_map.get(t, 0) + 1
        for term, tf in tf_map.items():
            if term in qset or term in STOP or len(term) == 1:
                continue
            d = df.get(term, 0)
            if d == 0 or d == n_docs or d > n_docs * DF_CAP_RATIO:
                continue
            idf = math.log(1 + (n_docs - d + 0.5) / (d + 0.5))
            score = (1 + math.log(tf)) * idf * weight
            if term not in ranked or score > ranked[term]["score"]:
                ranked[term] = {"term": term, "score": score, "tf": tf,
                                "df": d, "seed_id": s["id"]}
    return sorted(ranked.values(), key=lambda x: -x["score"])[:EXPAND_MAX_TERMS]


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

        # hop0 JEV(上下文空)
        scored = _score_pool(judge, question, list(pool.values()), "", audit, "hop0")
        for c in scored:
            pool[c["id"]]["jev"] = c["jev"]

        # 只从裁判标记为“必需证据”(p>0) 的段落抽扩展词(SAG2 frontier 的 PoC 变体)
        frontier_ids = [c["id"] for c in
                        sorted(scored, key=lambda x: (-x["jev"], x["id"]))
                        if c["jev"] > 0][:SEED_K]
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

            # 扩展查询: 原词 + 变体
            #  (a) 省市区后缀词去后缀(修 jieba 粒度失配: 杭州市→杭州)
            #  (b) 3 字全中文词加 2 字前缀(修“陈默于”类分词失配: 陈默于→陈默)
            query_terms: list[tuple[str, bool]] = []
            for t in terms:
                term = t["term"]
                query_terms.append((term, False))
                if len(term) >= 3 and term[-1] in "市区省县州" and term[:-1] not in STOP:
                    query_terms.append((term[:-1], True))
                elif (PREFIX_VARIANT and len(term) == 3
                      and all("\u4e00" <= c <= "\u9fff" for c in term)
                      and term[:2] not in STOP):
                    query_terms.append((term[:2], True))

            new: dict[int, dict] = {}
            per_term = []
            # round-robin: 按词轮次取各词检索结果
            for s, is_variant in query_terms:
                t0 = time.time()
                hits_t = con.execute(
                    "SELECT doc_id, score FROM tantivy_search_index('sag2zh', ?, top_k:=10)",
                    [s]).fetchall()
                new_here = [h for h in hits_t if h[0] not in seen]
                per_term.append({"term": s, "variant": is_variant,
                                 "hits": len(hits_t),
                                 "new": [h[0] for h in new_here]})
                audit.emit("expand_search", hop=hop, term=s,
                           variant=is_variant,
                           hits=len(hits_t), new=[h[0] for h in new_here],
                           ms=round((time.time() - t0) * 1000, 1))
                for i, (did, sc) in enumerate(new_here):
                    if did in new:
                        continue
                    new[did] = {"id": did, "text": texts[did], "bm25": sc,
                                "jev": None, "hop": hop, "exp_term": s}
            new_list = list(new.values())[:EXPAND_MAX_NEW]
            for c in new_list:
                pool[c["id"]] = c
                seen.add(c["id"])
            audit.emit("expand_new", hop=hop, per_term=per_term,
                       new_ids=[c["id"] for c in new_list])
            if not new_list:
                break

            context = "\n".join(context_texts)
            scored = _score_pool(judge, question, new_list, context, audit,
                                 f"hop{hop}")
            for c in scored:
                pool[c["id"]]["jev"] = c["jev"]
            frontier_ids = [c["id"] for c in
                            sorted(scored, key=lambda x: (-x["jev"], x["id"]))
                            if c["jev"] > 0][:SEED_K]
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


def _score_pool(judge: Judge, question: str, candidates: list[dict],
                context: str, audit: Audit, stage: str) -> list[dict]:
    def one(c):
        p, raw, err = judge.score(question, c["text"], context)
        return {"id": c["id"], "jev": p, "raw": raw, "err": err}

    out = []
    with ThreadPoolExecutor(max_workers=JUDGE_WORKERS) as ex:
        for r in ex.map(one, candidates):
            out.append(r)
    audit.emit("jev", n=len(out), round=stage,
               scores=[{"id": r["id"], "p": r["jev"], "raw": r["raw"],
                        "err": r["err"]} for r in out])
    return out


# ---------------------------------------------------------------- CLI
def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    cmd = sys.argv[1]
    corpus = load_corpus()
    if cmd == "build":
        if DF_PATH.exists():
            df = json.loads(DF_PATH.read_text())
        else:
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
        tag = datetime.now().strftime("%Y%m%d-%H%M%S")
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
