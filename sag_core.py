"""sag_core — sag2zh / sagwiki 共享的检索算法内核(review P2-10, C3 双实现分叉偿还)。

# 为什么存在

C3: 两文件各自维护 ~130 行多跳主循环 + Judge + 扩展词 + 回退阶梯, 已兑现为真实
bug——sagwiki b4c5ec4 修的 L0 反引号容错, sag2zh 忘了修(含反引号查询直接
traceback)。本模块把**算法层**收敛到单一实现; 两个 CLI 做薄壳。

# 共享什么(行为保持, 49 个测试为回归契约)

- 常量: INITIAL_TOP_K / EXPAND_MAX_TERMS / EXPAND_MAX_NEW / EXPAND_ROUNDS /
  SEED_K / CONTEXT_K / JUDGE_WORKERS / DF_CAP_RATIO / PREFIX_VARIANT / JUDGE_TIMEOUT
- STOP 停用词表、jieba_tokens 分词
- Judge: 重试/解析/范围校验/计数器锁(C7)/解析失败→None(B3)/网络挂→JudgeDown 机制;
  **prompt(sys + user 模板)由两侧子类绑定**——语义分叉点, 刻意不统一(见下)
- expansion_terms(TF·IDF×seed_jev 加权, df 上限过滤)
- build_query_terms(省市区县州后缀剥离 + PREFIX_VARIANT 前缀变体)
- search_term(单词 tantivy 查询)
- interleave_new(真 round-robin: 各词第 rank 名交错, review #1)
- frontier_ids(jev=None 沉底 + p>0 过滤, review B3/IR#7)
- score_pool(逐候选失败隔离 #10 + 全败 JudgeDown; 审计 schema 经 emit_jev 回调注入)

# 刻意不共享(两侧语义分叉, 各自保留)

1. **回退阶梯**: sag2zh L2=最稀有 top2 逐词合并; sagwiki L2=全部非停用词
   sumBM25+RRF(踩坑 #4 重设计, 未回灌——算法变更需评测验证, 不是重构范围)。
2. **JEV prompt**: 两侧 JUDGE_SYS + user 模板经 A/B 对照实验各自选定
   (sag2zh 见 examples/abtest_prompt_v*.py), 统一 prompt = 算法变更, 需评测。
3. **审计 schema**: sag2zh 富记录(expand_search/expand_new/expand_skip/jev 带
   raw/err 列表); sagwiki 精简(jev 带 n_err/err_sample)。测试已钉死两侧 schema,
   经 emit 回调保持各自格式。
4. **降级语义**: sag2zh JudgeDown→重跑阶梯返回纯 BM25; sagwiki→保留部分池
   继续终排(partial_bm25)。
5. **返回形状**: qid/final_top5/pool vs query/results(引文)/judge 用量。

统一 1/2/4 属算法决策(P3 评测可信度项), 不在重构范围; 届时改 sag_core 一处生效。
"""
import json
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import jieba
import requests

# ---------------------------------------------------------------- 常量(两侧原值相同, 已核对)
def _env_int(name: str, default: int) -> int:
    """环境变量整数配置: 空值用默认; 非整数显式报错(不静默回退)。"""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise SystemExit(f"{name} 必须是整数, 当前值: {raw!r}")


# 首轮候选预算: 默认 10; 1,000 题 MuSiQue 实验用 100 复现口径(见 README tri 节)
INITIAL_TOP_K = _env_int("SAG2ZH_INITIAL_TOP_K", 10)
EXPAND_MAX_TERMS = 5
EXPAND_MAX_NEW = 10
EXPAND_ROUNDS = 2
SEED_K = 2
CONTEXT_K = 2
JUDGE_WORKERS = 4
DF_CAP_RATIO = 0.1      # 扩展词: df > N*0.1 视为过频, 丢弃
PREFIX_VARIANT = True   # 3 字全中文词追加 2 字前缀变体(修"陈默于"失配)
JUDGE_TIMEOUT = 30
# 裁判 max_tokens: 8 在 reasoning 模型上会被 reasoning 全部吃掉(content=''),
# 导致全候选 None 却仍报 degraded=False(F2, 2026-12-10 复审)。默认 64;
# 端点若仍返回空, 用 JUDGE_EXTRA_JSON 透传关闭思考的参数。
JUDGE_MAX_TOKENS = int(os.environ.get("JUDGE_MAX_TOKENS", "64"))


def _judge_extra_body() -> dict:
    """JUDGE_EXTRA_JSON: 透传到裁判请求体的 JSON 对象(如
    {"chat_template_kwargs":{"enable_thinking":false}} 或 {"reasoning_effort":"none"}).
    解析失败直接报错, 不静默忽略配置。"""
    raw = os.environ.get("JUDGE_EXTRA_JSON", "").strip()
    if not raw:
        return {}
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"JUDGE_EXTRA_JSON 不是合法 JSON: {e}") from e
    if not isinstance(obj, dict):
        raise ValueError("JUDGE_EXTRA_JSON 必须是 JSON 对象(键值对)")
    return obj

STOP = set("""
的 了 是 在 和 与 及 或 等 为 被 把 从 到 向 对 着 就 都 而 也 很 太 最 吗 呢 吧 啊 哦 嗯
哪 哪些 哪个 哪种 什么 哪里 哪儿 怎么 怎样 如何 为什么 为何 啥 由于 关于 作为 通过 按照
根据 位于 属于 所在 开 由 于 内 中 里 旁 上 下 有 没有 可以 能够 将 这 那 这个 那个
一个 一种 一座 一家 哪类 哪届 我国 哪条 所以 如果 虽然 但是 然后 因为 目前 现在 最近
曾经 已经 一直 非常 比较 更加 更多 其他 一些 以及 人 所 届 类 条 种 名 位 张 支 块 边 外
""".split())


def jieba_tokens(s: str) -> list[str]:
    """python jieba 分词(与扩展内 jieba-rs 词表略有差异, 属已知限制); 去标点/空白, 小写。"""
    out = []
    for t in jieba.cut(s):
        t = t.strip().lower()
        if t and re.search(r"[\w一-鿿]", t):
            out.append(t)
    return out


def query_token_string(tokens: list[str]) -> str:
    """L0 查询串: 空格连接 jieba token(去空)。

    duckdb-tantivy v0.4.1+ 会把无空格的 CJK 连续串预切成
    ``(t1 OR t2 ...)``;只有空格分隔的词之间才是 AND。L0 若直接传原文,
    长中文问题会变成 OR 全库召回, ``if hits: return`` 让回退阶梯永不触发。
    用 token-AND 查询才符合 README 的 L0 语义(v0.3.0 的 phrase 行为也
    是 0 命中;token-AND 在两个版本上一致)。
    """
    return " ".join(t for t in tokens if t)


class JudgeDown(Exception):
    pass


class Judge:
    """JEV 裁判共享机制。prompt(sys_prompt + build_user)由两侧子类绑定——
    语义分叉点刻意不统一(模块头注 #2)。"""

    def __init__(self, url: str, model: str, sys_prompt: str, build_user,
                 timeout: int = JUDGE_TIMEOUT, api_key: str = "",
                 max_tokens: int | None = None, extra_body: dict | None = None):
        self.url, self.model = url, model
        self.sys_prompt = sys_prompt
        self.build_user = build_user
        self.timeout = timeout
        self.api_key = api_key
        # F2: 默认 64; 构造参数优先于 env, 便于测试与调用侧覆盖。
        self.max_tokens = max_tokens if max_tokens is not None else JUDGE_MAX_TOKENS
        self.extra_body = extra_body if extra_body is not None else _judge_extra_body()
        # calls/errors/latencies 经 ThreadPoolExecutor(JUDGE_WORKERS) 并发更新,
        # += 非原子, 加锁防少计(review C7)
        self._lock = threading.Lock()
        self.calls = self.errors = 0
        self.latencies = []

    def _headers(self):
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def score_many(self, question: str, items: list[dict], context: str = "") -> list[dict]:
        """逐条调用 score()。子类可覆盖成批量裁判(如本地 cross-encoder)。"""
        out = []
        for it in items:
            p, raw, err = self.score(question, it["text"], context)
            out.append({"id": it["id"], "jev": p, "raw": raw, "err": err})
        return out

    def score(self, question: str, passage: str, context: str = ""):
        """返回 (p, raw, err); 解析失败重试1次后返回 None(终排沉底, 不再伪装
        0.5 污染排序 — review B3); 网络挂(2 次重试后)→抛 JudgeDown。"""
        user = self.build_user(question, passage, context)
        last_err = ""
        raw = ""
        for attempt in (1, 2):
            t0 = time.time()
            try:
                payload = {"model": self.model,
                           "messages": [{"role": "system", "content": self.sys_prompt},
                                        {"role": "user", "content": user}],
                           "temperature": 0, "max_tokens": self.max_tokens}
                payload.update(self.extra_body)
                r = requests.post(
                    self.url, json=payload,
                    headers=self._headers(),
                    timeout=self.timeout, proxies={"http": None, "https": None})
                r.raise_for_status()
                choice = r.json()["choices"][0]
                raw = choice["message"].get("content") or ""
                finish = choice.get("finish_reason")
                dt = time.time() - t0
                with self._lock:
                    self.calls += 1
                    self.latencies.append(dt)
                if not raw.strip():
                    # 空 content 是协议级失败(常见于 reasoning 吃满 max_tokens):
                    # 返回 None 会让 score_pool 判"全 None"并降级, 不伪装成 0 分。
                    last_err = f"empty_content(finish={finish})"
                else:
                    if re.fullmatch(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", raw.strip()):
                        value = float(raw)
                        if 0 <= value <= 1:
                            return value, raw, None
                    last_err = (f"truncated(finish={finish}):unparseable:{raw!r}"
                                if finish == "length" else f"unparseable:{raw!r}")
            except Exception as e:  # noqa: BLE001
                with self._lock:
                    self.errors += 1
                last_err = f"{type(e).__name__}:{e}"
                if attempt == 2:
                    raise JudgeDown(last_err) from e
            if attempt == 2:
                with self._lock:
                    self.errors += 1
                return None, raw, last_err
        return None, raw, last_err


# ---------------------------------------------------------------- 扩展词
def expansion_terms(query_tokens: list[str], seeds: list[dict],
                    df: dict[str, int], n_docs: int) -> list[dict]:
    """SAG2 expansion_terms 简化: TF·IDF × (0.5+0.5·seed_jev/max_jev)。"""
    max_jev = max([0.0, *(s["jev"] for s in seeds)])
    qset = set(query_tokens)
    ranked = {}
    for s in seeds:
        weight = 0.5 + 0.5 * (s["jev"] / max_jev if max_jev > 0 else 0.0)
        tf_map = {}
        for t in jieba_tokens(s["text"]):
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


def build_query_terms(terms: list[dict]) -> list[tuple[str, bool]]:
    """扩展词 → 查询词(含变体): (a) 省市区县州后缀剥离(修 jieba 粒度失配:
    杭州市→杭州); (b) 3 字全中文词加 2 字前缀(修"陈默于"类分词失配)。
    返回 [(term, is_variant)]; is_variant 仅审计用, sagwiki 侧忽略。"""
    out: list[tuple[str, bool]] = []
    for t in terms:
        term = t["term"]
        out.append((term, False))
        if len(term) >= 3 and term[-1] in "市区省县州" and term[:-1] not in STOP:
            out.append((term[:-1], True))
        elif (PREFIX_VARIANT and len(term) == 3
              and all("一" <= c <= "鿿" for c in term)
              and term[:2] not in STOP):
            out.append((term[:2], True))
    return out


def search_term(con, index_name: str, term: str, top_k: int = 10):
    """单词 tantivy 查询(扩展检索用; index_name 为自控常量, 非用户输入)。

    实体扩展词可能撞上查询语法保留字(IN/AND/OR/NOT/TO...)触发 Syntax Error——
    此时返回空而不是让整轮检索崩掉(调用方把它当零命中处理)。
    """
    try:
        return con.execute(
            f"SELECT doc_id, score FROM tantivy_search_index('{index_name}', ?, "
            f"top_k:=?)", [term, top_k]).fetchall()
    except Exception as exc:
        if "syntax error" in str(exc).lower() and "query" in str(exc).lower():
            return []
        raise


def ordered_embeddings(data, count):
    if (not isinstance(data, list) or len(data) != count
            or not all(isinstance(row, dict) and type(row.get("index")) is int
                       and "embedding" in row for row in data)
            or {row["index"] for row in data} != set(range(count))):
        raise ValueError("embeddings 响应 index 必须完整且唯一")
    return [row["embedding"] for row in sorted(data, key=lambda row: row["index"])]


def load_index_safely(con, index_name: str, index_path):
    """tantivy_load_index 的统一容错(N-P1-3, 两侧共用)。

    只容忍「本进程已注册同名索引」的良性冲突(名字冲突/already registered);
    其余错误(索引目录不存在/损坏/扩展措辞变化)一律抛出——旧实现 sag2zh 侧
    只 warn 后带病继续, 后续 tantivy_search_index 才 traceback 且错误信息
    丢失; sagwiki 侧 raise 但两侧匹配逻辑各写一份。措辞匹配仍是字符串级
    (扩展无结构化已注册判断), 集中到此处便于扩展提供结构化接口后单点替换。
    """
    try:
        con.execute(
            f"SELECT * FROM tantivy_load_index('{index_name}', path := ?)",
            [str(index_path)])
    except Exception as e:  # noqa: BLE001 — 良性冲突容忍, 其余抛出
        msg = str(e).lower()
        # F10: 不能把任意含 "conflict" 的错误都当良性——DuckDB 的
        # "Conflicting lock" 也含 conflict, 被吞掉会变成后续查询的裸错。
        benign = ("already registered" in msg
                  or "conflict on registration" in msg
                  or "registration conflict" in msg
                  or "conflict when registering" in msg
                  or "index conflict" in msg
                  or "catalog conflict" in msg)
        if not benign:
            raise


# ---------------------------------------------------------------- 多跳核心原语
def interleave_new(per_term_hits: list[tuple[str, list[tuple[int, float]]]],
                   max_new: int) -> list[tuple[str, int, float]]:
    """真 round-robin(review #1): 原实现按词序顺序塞 dict 再截断, 首词
    ≥max_new 命中时后续词候选全部饿死。现按词序过滤各词新命中(归属不变:
    首词优先, attributed 由调用方在 search 阶段完成), 再按「各词第 rank 名」
    交错选取至满额。返回 [(term, doc_id, bm25)]。"""
    out: list[tuple[str, int, float]] = []
    for rank in range(max((len(h) for _, h in per_term_hits), default=0)):
        for term, hits_s in per_term_hits:
            if rank < len(hits_s):
                did, sc = hits_s[rank]
                out.append((term, did, sc))
                if len(out) >= max_new:
                    return out
    return out


def frontier_ids(scored: list[dict], k: int) -> list[int]:
    """jev=None(解析失败/单点失败)沉底, 不参与 frontier(review B3/IR#7);
    p>0 过滤后按分数降序取 top-k。scored: [{"id":..., "jev":...}]"""
    return [c["id"] for c in
            sorted(scored,
                   key=lambda x: (-(x["jev"] if x["jev"] is not None else -1),
                                  x["id"]))
            if c["jev"] is not None and c["jev"] > 0][:k]


def score_pool(judge: "Judge", question: str, candidates: list[dict],
               texts: dict[int, str], context: str, stage: str,
               emit_jev) -> list[dict]:
    """逐候选判分(review #10): 单候选失败记 jev=None 继续, 不拖垮整轮;
    全部失败才抛 JudgeDown(降级语义由调用方决定)。
    candidates: [{"id":...}]; 返回 [{"id","jev","raw","err"}];
    emit_jev(stage, results): 调用方按各自审计 schema 落盘。"""
    def one(c):
        try:
            p, raw, err = judge.score(question, texts[c["id"]], context)
            return {"id": c["id"], "jev": p, "raw": raw, "err": err}
        except JudgeDown as e:
            return {"id": c["id"], "jev": None, "raw": "",
                    "err": f"judge_down:{e}"}
        except Exception as e:  # noqa: BLE001
            return {"id": c["id"], "jev": None, "raw": "",
                    "err": f"{type(e).__name__}:{e}"}

    if getattr(judge, "batch", False):
        try:
            out = judge.score_many(
                question,
                [{"id": c["id"], "text": texts[c["id"]]} for c in candidates],
                context)
        except JudgeDown as e:
            out = [{"id": c["id"], "jev": None, "raw": "",
                    "err": f"judge_down:{e}"} for c in candidates]
        except Exception as e:  # noqa: BLE001
            out = [{"id": c["id"], "jev": None, "raw": "",
                    "err": f"{type(e).__name__}:{e}"} for c in candidates]
    else:
        out = []
        with ThreadPoolExecutor(max_workers=JUDGE_WORKERS) as ex:
            for r in ex.map(one, candidates):
                out.append(r)
    emit_jev(stage, out)
    # F2: 不只"全 judge_down"才算失败。全候选 jev 为 None(空 content/不可解析)
    # 同样说明这一轮没有任何有效判分, 必须走降级语义; 否则调用侧会以
    # degraded=False 返回纯 BM25, 用户无法区分"SAG2 生效但没收益"与"裁判没工作"。
    if out and all(r["jev"] is None for r in out):
        first = next((r["err"] for r in out if r["err"]), "")
        raise JudgeDown(f"all {len(out)} candidates unscored: {first[:120]}")
    return out