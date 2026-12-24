# sag2zh — SAG2 式中文多跳检索 PoC

**embedding-free 的中文多跳证据检索**:BM25(全文倒排)+ 大模型裁判(JEV)+
「段落 → 扩展词 → 新段落」在线扩展循环,默认全程**不训练、不建向量库、不做离线 embedding**,
裁判用你自己的任意 OpenAI 兼容端点(本地化),检索侧全自托管在 DuckDB + duckdb-tantivy 持久索引上。
可选 `tri` 模式在此之上叠加 TurboVec 量化向量召回做三路融合(显式开启,不改默认行为,见下文)。

## 项目是什么 / 为什么

SAG2 论文([arXiv:2610.22588](https://arxiv.org/abs/2610.22588), *SAG2: Embedding-Free
Multi-Hop Retrieval with BM25 and JEV*, Wu et al., Zleap AI)提出:多跳检索不一定要 embedding——
用**词法索引(BM25)+ 裁判(JEV)在查询期做 passage→term→passage 关联扩展**,就能在
MuSiQue / 2WikiMultiHopQA / HotpotQA 上拿到 R@10 86.62 / 97.43 / 99.00,且建索引零模型调用。
官方实现基于 SQLite FTS5,面向英文语料。

本仓库是它的**中文本地化 PoC**,回答一个问题:

> 这套"无 embedding 多跳"配方,搬到中文(分词 + AND 语义 + 持久 DuckDB 索引)上还成立吗?

与 SAG2 原版的对应与差异:

| | SAG2 原版 | 本 PoC |
|---|---|---|
| 词法索引 | SQLite FTS5(内存/文件库) | DuckDB + duckdb-tantivy **持久 mmap 索引**(chinese/jieba;L0 用 token-AND) |
| 裁判 JEV | 论文托管的 hosted JEV 端点 | **本地化:任意 OpenAI 兼容端点**(`JUDGE_BASE_URL` + `JUDGE_MODEL` 环境变量,默认留空) |
| 扩展循环 | BM25→expansion_terms→retrieve→JEV,判分含 evidence 配对语义 | 结构相同;**判分简化为单候选 0~1 概率**(PoC 级简化) |
| 语料 | MuSiQue 等英文基准 | 100 段合成中文语料(10 条多跳链 × 2-3 段 + 76 干扰段,10 个问题) |
| 查询语义 | OR 合并(至多 80 token) | **token-AND**(jieba 分词后用空格连接,空格分隔的词须同时出现;无空格 CJK 串在 duckdb-tantivy v0.4.1+ 会被扩展 OR 预切分,所以 L0 必须先分词)→ 必须配回退阶梯 |

## 架构

```
data/corpus.json ── make_corpus.py 生成(100 docs:10 多跳链×2-3段 + 76 干扰)
        │
        ▼
sag2zh.py build
   duckdb: CREATE TABLE docs(doc_id, body)
   tantivy_create_index('sag2zh','docs', id_column:='doc_id', text_column:='body',
                        language:='chinese', path:='index/')
   → 持久 mmap 索引(100 段重建 ~0.1s,查询 ~1ms),跨进程 tantivy_load_index 复用
   → data/df_table.json(python-jieba 词 df,回退阶梯/TF-IDF 用)
        │
        ▼
sag2zh.py search "<问题>"
  hop0  回退阶梯 L0(token-AND:jieba 分词后空格连接)→L1(去停用词/单字)→L2(最稀有2词各查)→L3/L4
        → tantivy AND top10 → JEV 裁判逐段判分(上下文空)
  hop1  种子 = JEV>0 的 top2 未扩展段
        扩展词 = 种子 jieba 分词 TF·IDF × (0.5+0.5·jev/max_jev)
                 排除:查询词/停用词/单字/零df/df>N·10%
        每词 tantivy 查询(变体:省市区去后缀、3字词加2字前缀)
        → 排除已见 → round-robin ≤10 新候选 → JEV(上下文=上轮 top2 段)
  hop2  同 hop1(最多 2 轮扩展)
  终排  全池按 (-jev, -bm25, doc_id) → top5; 全程审计落盘 runs/<ts>/audit_*.jsonl
        │
        ▼
eval.py [--quick]
  每题 × {纯 BM25 top5 基线(同一回退阶梯), SAG2}
  → Recall@5(证据级)/ 二跳找回率 / 裁判用量 / 降级标记
  → runs/<ts>/results.{json,md}(断点续跑)
```

## 兼容性与升级

- `requirements-test.txt` 固定 Linux x86_64、CPython 3.14 的测试依赖。用独立环境运行 `python -m pip install -r requirements-test.txt`。本地 Reranker 另需与平台匹配的 `torch`、`transformers` 和本地模型，设备优先级为 CUDA、MPS、CPU。评测和搜索共用裁判选择逻辑，优先 listwise，其次本地 Reranker，再次普通远程裁判。
- DuckDB 2.0.1 的本地测试扩展分别为 Tantivy v0.3.0 和 TurboVec v0.3.3。请使用与 DuckDB 和平台匹配的可信二进制。复现实验时核对 `sha256sum`，测试所用文件摘要如下。
  - Tantivy `c4337b07bafc36f7ba3ea52500313978be58e8aa3ddc9070560d262fa3135aa3`
  - TurboVec `c5ecb1536790523ad80261e45a2116255f90237fb50e119b2f1d11495833eae5`
- 旧索引缺少 `.sag2zh-owner`。升级时将 `SAG2ZH_INDEX_DIR` 指向新空目录并运行 `build`，tri 模式再运行 `embed`。请保留原目录，验证后再自行归档。索引目录仅供本程序使用，避免并发构建。
- `sagwiki` 旧库先执行 `build`，使用混合检索时再执行 `emb`。正文变动后需重新运行 `emb`，未变的块可复用向量。更换模型时请同步修改 `EMB_MODEL`，同名替换权重时应先移走旧向量库。
- `eval.py` 按题集、语料、DF、索引元数据、扩展文件、代码与配置的摘要续跑。`--quick` 与全量结果分开保存。远程服务或本地模型路径不变而权重变化时，使用 `--fresh`。

## 快速开始

依赖:Python ≥ 3.10,`pip install duckdb jieba requests`;一个本地构建好的
[tantivy](https://github.com/duckdb/duckdb-tantivy) 扩展(`tantivy.duckdb_extension`)。

```bash
cd sag2zh-release

# 1) 生成语料(已有 data/corpus.json,可随时重生成)
python3 make_corpus.py

# 2) 配置检索侧:本地 tantivy 扩展路径(必设)
export TANTIVY_EXT_PATH=/path/to/tantivy.duckdb_extension
python3 sag2zh.py build            # 建 index/ 持久索引 + data/df_table.json

# 3) 配置裁判(可选;不配置则 search 使用所选首轮检索,不扩展)
export JUDGE_BASE_URL=http://<your-openai-compatible-endpoint>/v1   # 自动拼接 /chat/completions
export JUDGE_MODEL=<model-name>                                     # 端点接受的任意模型
python3 examples/smoke_judge.py    # 裁判冒烟:应打印 raw='0..1' 的数字

# 4) 跑
python3 sag2zh.py baseline "星澜科技总部所在省份位于我国哪个区域?"  # 纯 BM25 top5
python3 sag2zh.py search   "星澜科技总部所在省份位于我国哪个区域?"  # 完整管道 + 审计
# search 现在打印 expand: rounds/seeds/new; rounds=0 = 本次没有扩展(结果≈纯 BM25)
python3 eval.py            # 全量 10 题(可断点续跑)
python3 eval.py --quick    # 只跑第一题 C1(端到端冒烟)
```

环境变量一览(默认值均为空/本地相对路径):

| 变量 | 默认 | 说明 |
|---|---|---|
| `TANTIVY_EXT_PATH` | 无(必设) | 本地构建的 `tantivy.duckdb_extension` 路径 |
| `JUDGE_BASE_URL` | 空 | OpenAI 兼容 base(如 `http://host:port/v1`);空→裁判不可用,search 返回首轮检索结果 |
| `JUDGE_MODEL` | 空 | 裁判模型名;空→同上 |
| `JUDGE_MAX_TOKENS` | `64` | 裁判 `max_tokens`;reasoning 模型会先吃 reasoning token,8 会返回空 content |
| `JUDGE_EXTRA_JSON` | 空 | 透传到裁判请求体的 JSON 对象,如 `{"chat_template_kwargs":{"enable_thinking":false}}`;空 content 会按失败降级,不再静默 |
| `SAG2ZH_INDEX_DIR` | `./index` | tantivy 持久索引目录(相对当前工作目录) |
| `SAG2ZH_RUNS_DIR` | `./runs` | 审计/结果输出目录(相对当前工作目录) |
| `SAG2ZH_CORPUS` | `data/corpus.json` | 语料路径 |
| `SAG2ZH_DF` | `data/df_table.json` | 词 df 表路径 |
| `SAG2ZH_RERANK_JUDGE` | 空 | `=1` 时用本地 cross-encoder 裁判（`SAG2ZH_RERANK_MODEL` 指向 Qwen3-Reranker 目录），无需 JUDGE_BASE_URL |
| `SAG2ZH_INITIAL_TOP_K` | `10` | 首跳候选数；官方 SAG2 为 100，放宽可提升召回（本机 MuSiQue 1,000 题 R@5 44.55→52.80） |
| `SAG2ZH_EXPAND_MODE` | 空 | `=title` 启用下述中文标题关联。`=entity` 时扩展词改用大写实体短语（对齐 SAG2 capitalized-names 配方；同基准 52.80→55.36）。⚠️ entity 正则只认大写英文短语，**中文语料必须留空走默认 jieba TF-IDF 扩展**——中文 zh-wiki 留出集 597 题实测：entity 模式恒 no_terms（扩展全灭），默认模式下扩展正常触发（578/597 题满 2 轮），最终 R@5 61.78%→70.07% |
| `SAG2ZH_RETRIEVAL` | `ladder` | 首轮检索模式: `ladder` / `or` / `rrf` / `tri` / `subquery` |
| `TURBOVEC_EXT_PATH` | 空 | 本地构建的 `turbovec.duckdb_extension`;`tri` 和 `subquery` 使用 |
| `EMB_BASE_URL` | 空 | 完整 embeddings 端点(如 `http://host:port/v1/embeddings`);`tri` 和 `subquery` 使用 |
| `EMB_MODEL` | `bge-m3` | 嵌入模型名 |
| `EMB_API_KEY` | 复用 `LLM_API_KEY` | embeddings 端点 Bearer |
| `SAG2ZH_QUERY_VECTORS` | 空 | 预计算查询向量 `.npy`(行序=语料 questions 顺序;eval 复现用,需 numpy) |

`data/corpus.json` 可由 `make_corpus.py` 一键重生成;`data/df_table.json` 是
`sag2zh.py build` 的副产物(缺失时自动从语料重算),两者都是生成物,改动语料后重跑
`make_corpus.py && sag2zh.py build` 即可。

其他例子:`examples/sanity_ext.py`(扩展 sanity:建索引/AND 查询/跨进程持久)、
`examples/abtest_prompt_v1.py` / `v2.py`(裁判 prompt A/B 对照实验,选型的依据)。

### 首轮候选选择

`SAG2ZH_RETRIEVAL` 默认 `ladder`，沿用 L0–L4 回退。`baseline` 始终走原阶梯。
`search` 和 `eval.py` 的 SAG2 侧可选以下模式，修改后无需重建索引。

```bash
SAG2ZH_RETRIEVAL=or python3 sag2zh.py search '供应商 合同 返利'
SAG2ZH_RETRIEVAL=rrf python3 eval.py --quick --fresh
```

单跳中文问答可试 `SAG2ZH_RETRIEVAL=or_adaptive python3 eval.py --fresh`，只支持 `SAG2ZH_INITIAL_TOP_K=10`。OR 过滤悬空 ID 和重复项后，若第一名和第六名分数均有限、第六名大于零且第一名至少是它的 1.75 倍，首轮只留前 5 条，否则最多留 10 条。`or_budget` 记录决策，评测写入 `runs/or_adaptive/`。该规则按 CMRC2018 单跳段落召回选取，可能丢失多跳证据，也会影响无裁判时的首轮列表。批量裁判的请求数未必下降。默认仍用 `ladder`。

多跳实验可设置 `SAG2ZH_EXPAND_MODE=title`。适用于每篇文档按「标题、换行、正文」组织的语料。每次查询从当前语料建立前缀树，忽略无换行、标题不足两字或同名歧义的目标。在正文每个起点取最长标题，按来源轮流选未见文档。第一轮从全部首轮文档出发，第二轮从上一轮新增文档出发，每轮最多 10 条。此模式替代关键词扩展。没有链接时停止，不回退到关键词。零分文档也可提供链接，只有正分种子进入裁判上下文。新增文档的 BM25 记为 0，终排仍按 JEV、BM25 和 ID。审计 `title_links` 保留来源和目标 ID。无裁判时只返回首轮。不能与 `subquery` 或证据早停同用。`eval.py` 在 `runs/<检索模式>-title/` 独立续跑。逐查询建树会增加内存和延迟，完整扩展可能增加裁判费用。该开关只作用于 SAG2ZH。

标题模式另有两个独立实验选项，均默认关闭。`SAG2ZH_CHAIN_RANK=1` 保留原 JEV 第一名，从首轮检索第一篇起沿评分最高的子节点最多走两步（同分按入池顺序，允许零分），再补原前两名及其父链，最后按原顺序填充，全程去重。缺评分时保持原排序。链接只表明标题出现，不保证文档能支持答案。`SAG2ZH_TITLE_BUDGET=adaptive` 在第一轮扩展有正分且全部已有评分有效时，把第二轮新增上限从 10 减至 5，可能漏掉后续证据。默认值分别为 `0` 和 `full`。启用时要求 `SAG2ZH_EXPAND_MODE=title`。审计见 `chain_rank` 和 `title_budget`。评测目录依次追加 `-chain` 和 `-adaptive` 以隔离结果。

仅对单跳场景试用 `SAG2ZH_RETRIEVAL=or_adaptive SAG2ZH_EVIDENCE_STOP=1`。默认关闭。只在逐条裁判、首轮恰好 5 条且第一名至少是第五名的 1.75 倍、第五名为正、评分完整、首轮有正分证据、第一次扩展至少新增 5 条时，额外询问一次现有裁判（协议失败可重试）。严格返回 `1` 才停止并按首轮结果终排。失败或不确定则继续，最大扩展轮数不变。审计见 `evidence_check` 和 `sufficient_evidence`。这会增加一次判断的开销，不能保证多跳证据完整。混合或多跳场景建议保持关闭。

先跑阶梯。`or`、`rrf` 和 `tri` 独立使用首轮上限 K（默认 10）。阶梯只命中一条时，其他来源仍可补足 K 条，裁判的调用量可能增加。候选不足时只返回有效结果，审计中的 `budget` 表示上限。
`or` 将 jieba 词项用显式 OR 连接，取前 `max(100, K)` 条，过滤悬空 ID，按首次出现去重后取前 K 条。
`rrf` 将阶梯预算内的排名和 OR 前 `max(100, K)` 名按文档 ID 融合，每路贡献 `1 / (60 + 名次)`，名次从 1 开始，同分按 ID 升序。
融合只决定首轮选择。后续裁判同分时仍使用 BM25，双路命中优先取阶梯分值。
审计中的 `selection` 记录两路 ID 和最终选择。评测续跑分别使用 `runs/`、`runs/or/`、`runs/rrf/`，更换语料或裁判请加 `--fresh`。

首轮预算可用 `SAG2ZH_INITIAL_TOP_K` 覆盖(默认 10;非整数会在启动时报错)。
1,000 题实验口径为 100，见下节。

### tri 模式(可选向量路: 阶梯 + OR + TurboVec)

`SAG2ZH_RETRIEVAL=tri` 在 `rrf` 基础上加入第三路向量召回: 语料经
`embed` 子命令嵌入并写入 TurboVec 4bit 量化索引(存放在索引目录内)，
查询时嵌入问题向量,阶梯取前 K 名，OR 和向量各取前 `max(100, K)` 名做等权 RRF,预算与融合规则同上。
默认 `ladder` 模式**不引入任何 embedding 依赖**,仓库主线仍是
embedding-free;向量路是显式开启的可选项。

```bash
export TURBOVEC_EXT_PATH=/path/to/turbovec.duckdb_extension   # 本地构建的 turbovec 扩展
export EMB_BASE_URL=http://<host>:<port>/v1/embeddings        # OpenAI 兼容 embeddings 端点
export EMB_MODEL=bge-m3                                       # 可选, 端点接受的模型名
python3 sag2zh.py build        # 先建 tantivy 索引(embed 产物存放在索引目录内)
python3 sag2zh.py embed        # 全语料嵌入 + TurboVec 4bit 量化索引(原子替换)
SAG2ZH_RETRIEVAL=tri python3 sag2zh.py search '供应商 合同 返利'
```

约束与行为:

- `embed` 之后 `build` 会整目录重建,向量索引一并作废,须重新 `embed`;
  tri 搜索时会校验 meta(语料 sha256 + doc_id 序),语料漂移显式报错,不静默用过期向量。
- tri 查询向量来自 `EMB_BASE_URL`;评测复现可用 `SAG2ZH_QUERY_VECTORS=<.npy>`
  提供预计算查询向量(行序 = 语料 questions 顺序),该路径需 numpy,核心链路零 numpy 依赖。
- `embed --vectors <.npy>` 可直接采用预计算文档向量(行序 = doc_id 升序), 用于实验复现。
- 纯向量命中的段落无 BM25 分,融合输出按 0.0 参与裁判同分次排序(与实验口径一致)。
- 评测续跑目录为 `runs/tri/`。

实验数据(1,000 道 MuSiQue Full 问题,同题同预算,`SAG2ZH_INITIAL_TOP_K=100`,
BGE-M3 + TurboVec 4bit + Qwen3-Reranker-8B 裁判, 2026-12-17):

| 首轮配置 | Recall@5 | 集齐题数 |
|---|---:|---:|
| 阶梯(原版) | 60.45% | 328 |
| 阶梯 + OR (`rrf`) | 66.83% | 386 |
| 阶梯 + OR + TurboVec (`tri`) | **70.66%** | **422** |

tri 相对 rrf: +3.83 个百分点(逐题配对 Bootstrap 95% CI [+2.71, +4.99])。
该实验语料为英文(标题+正文),参与过策略设计;中文留出集验证未做,
数字不外推,详见实验记录。TurboVec 扩展是
[duckdb_turbovec](https://github.com/alitrack) 的 4bit 量化向量检索。


### 在线嵌入的批量大小

`sag2zh.py embed` 默认每批 64 篇，可用 `SAG2ZH_EMB_BATCH` 指定正整数。服务返回 HTTP 413 时，客户端从当前偏移将本批减半，打印警告并重试，本次嵌入的后续批次沿用缩小后的大小。单篇仍超限或其他 HTTP 错误会直接报错。程序不会截短文档。预计算 `--vectors` 和 `sagwiki.py` 的独立嵌入路径不受此设置影响。

## 可选的迭代检索 subquery

`search` 和 `eval.py` 支持实验模式 `subquery`。默认仍为 `ladder`。先按上文配置两个扩展、`EMB_BASE_URL`、`EMB_MODEL` 和裁判。以下示例使用本地兼容服务，请替换地址和模型名。

```bash
python3 sag2zh.py build
python3 sag2zh.py embed
export SAG2ZH_RETRIEVAL=subquery
export SAG2ZH_SUBQUERY_BASE_URL=http://127.0.0.1:8019/v1
export SAG2ZH_SUBQUERY_MODEL=qwen4-35b-a3b
export SAG2ZH_SUBQUERY_ROUNDS=2
python3 sag2zh.py search '温县所在的市所在的省，简称是什么？'
python3 eval.py --quick --fresh
```

- 起点固定取向量前 10，不使用 `SAG2ZH_INITIAL_TOP_K`。每轮取最近一批的前两段和原问题生成一个子问题，第二轮附上一条查询。Tantivy OR 与 TurboVec 各取至多 100 条，等权 RRF（k=60）合并，最多追加 5 个未见文档。最终以原问题一次性重排至多 20 段，按分数降序、文档 ID 升序返回结果。批量裁判可拆成多个推理批次。`SAG2ZH_EXPAND_MODE` 不参与该路径。
- `SAG2ZH_SUBQUERY_TOP_K` 控制 `subquery` 的输出数量，默认 5，范围 1 到 20。候选不足时返回现有全部。设置为 10 后，`search` 最多展示 10 段，Python 结果使用 `final_topk`，`eval.py` 在 `results.json` 中增加 `sag2_topk`、`sag2_topk_texts` 和 `recall_at_k`，汇总提供 `top_k`、`recall_at_k`、`complete_at_k`。原有 `final_top5`、Recall@5 和二跳统计保留前五口径。此设置不会增加候选预算或模型调用。
- 轮数只接受 `0`、`1`、`2`（默认）。每轮最多一次生成请求，连接和读取超时分别为 5 秒和 60 秒，不重试、不跟随生成重定向。0 轮只重排初始向量结果。`SAG2ZH_QUERY_VECTORS` 仅供 eval 的原问题使用，生成后的查询仍需在线嵌入。
- 生成端点需支持 `/chat/completions`、JSON Schema 和 `chat_template_kwargs.enable_thinking=false`。可选 `SAG2ZH_SUBQUERY_API_KEY` 独立鉴权。问题和证据正文会发往生成端点，子问题发往嵌入端点。仅配置获准接收这些数据的服务。审计文件含问题、子问题和候选 ID，请限制访问。
- 重复查询或没有新文档时提前停止。生成或后续嵌入请求失败时标记降级并重排已有候选。未启用裁判时跳过生成，裁判全败时保留召回顺序。初始向量不可用、配置错误和原生检索错误直接报错。审计查看 `subquery_usage`、`subquery_search`、`degraded` 和 `final`，评测逐题记录 `subquery_calls`。服务恢复后用 `--fresh` 重测，避免复用已完成的降级题目。

## 评测结果

开发机上 10 题全量真跑(run `20261110-205235`,2026-11-10;裁判 109 次调用 / 0 错误 /
无降级)。逐题审计 jsonl 与 `results.{json,md}` 属运行产物,本仓库不提交(`.gitignore`)。

| qid | 问题 | 跳 | 基线 Recall@5 | SAG2 Recall@5 | SAG2 找回路径 |
|---|---|---|---|---|---|
| C1 | 星澜科技总部所在省份位于我国哪个区域? | 3 | 0.33 | **1.00** | 首跳→「杭州市→杭州」变体→「浙江省」 |
| C2 | 云帆生物公司的创始人毕业于哪所大学? | 2 | 0.50 | **1.00** | 首跳→「陈默于→陈默」前缀变体 |
| C3 | 青崖山所在的市有什么别称? | 2 | 1.00 | 1.00 | 初始直中 |
| C4 | 银河轨道交通公司的创始人是哪里人? | 3 | 0.33 | **1.00** | 首跳→「刘毅于→刘毅」→「银川市/银川」 |
| C5 | 青山新能源的主力车型在哪届车展上首次亮相? | 2 | 0.50 | **1.00** | 首跳→「山水/电动车」 |
| C6 | 白塔食品集团的工厂所在城市以哪种名酒著称? | 2 | 0.50 | **1.00** | 首跳→「宜宾市→宜宾」 |
| C7 | 蓝川药业研发中心所在的市位于哪个湖的南岸? | 2 | 0.50 | **1.00** | 首跳→「苏州市→苏州」 |
| C8 | 乌镇影业的摄影棚基地所在地是哪类著名城市? | 2 | 0.50 | **1.00** | 首跳→「绍兴市/水乡」 |
| C9 | 云梦互联网公司的数据中心位于哪个自治区? | 2 | 0.50 | **1.00** | 首跳→「乌鲁木齐市/新疆」 |
| C10 | 天阙酒店旗舰店所在区旁的河流,是哪个省最大的河流? | 3 | 0.67 | 0.67 | 二跳段被裁判判 0(见边界③) |

**汇总**:
- Recall@5(证据级):基线 **0.533** → SAG2 **0.967**(增量 **+0.433**)
- 二跳 gold 全体召回:基线 0.1538 → SAG2 **0.9231**
- 二跳找回率(首跳∈初始 top10 的问题中):10/13 = **0.769**(仅算「∉初始 top10」的对:10/11 = **0.909**)
- 裁判:109 calls,0 errors,avg 1.74s

> 复现说明:裁判是**你配置的任何 OpenAI 兼容端点**,模型不同判分会有差异;
> 上表数字来自开发机上的一个私有内网端点(不随仓库发布)。结论方向(扩展能找回
> 纯 BM25 丢掉的二跳段)在 PoC 级语料上是稳健的,数字本身不要外推。
> 环境指纹缺失时不要引用数字:2026-12-10 复审在 duckdb-tantivy v0.4.3 上复现,
> 纯 BM25 基线也是 0.533;换 qwen4-35b 作裁判时扩展不触发(裁判给桥接段 0),
> SAG2 与基线同为 0.533 —— 收益依赖裁判判分,不是无条件成立。

## 诚实边界

1. **token-AND 召回窄**:中文长查询用 jieba token 空格连接后几乎必 0 命中(实测 10/10),
   全靠回退阶梯(L2=最稀有 2 词各查是启发式);查询词极多时阶梯也可能失败。
   ⚠️ 不要把无空格原文直接交给 duckdb-tantivy v0.4.1+ ——扩展会把 CJK 连续串预切成
   `(t1 OR t2 ...)`,L0 变成 OR 全库召回、阶梯永不触发(2026-12-10 复审 F1)。
2. **分词器不对齐**:索引侧 jieba-rs 与 Python 侧 jieba 词表不同(如 `陈默于` 粘连),
   省市区去后缀 / 2 字前缀变体是**补丁不是根治**;根治需两侧统一分词器。
3. **单候选裁判的冗余误判**:C10 的二跳段(滨江区→钱塘江)在上下文已含其余 gold 段时被判 0
   ——单候选 JEV 没有 SAG2 原版的 evidence 配对语义,无法纠正"看似冗余实则必需"的桥段。
4. **合成语料**:100 docs / 10 题,结论是 PoC 级(循环跑通 + 方向性收益),无统计显著性;
   在真实中文基准(如 SAG-Benchmark 的数据集)上未验证。
5. **裁判是运行时依赖**:端点挂 / 未配置 → 首轮无可用判分时返回所选词法结果,审计如实记录。
   reasoning 型端点需设 `JUDGE_EXTRA_JSON='{"chat_template_kwargs":{"enable_thinking":false}}'`
   (或等价参数);否则 `max_tokens` 会被 reasoning 吃空,所有候选无有效判分 → 现在会标
   `degraded`(空 content/全 None),不再静默。
6. **扩展未覆盖 SAG2 全部细节**:判分简化、OR→AND、frontier 取 JEV>0 的 top2 等均为 PoC 选择。

## 仓库布局

```
sag2zh-release/
  sag2zh.py               管道(build / baseline / search)+ 回退阶梯 + JEV 裁判 + Audit
  sag_core.py             共享算法内核(与 sagwiki 共用): 常量/停用词/分词/Judge 机制/
                          扩展词/round-robin/frontier/判分池; 回退阶梯与 prompt 留各侧
  make_corpus.py          语料生成(10 链手造 + 76 干扰)→ data/corpus.json
  eval.py                 全量评测(断点续跑;--quick 单题冒烟)
  tests/                  pytest 套件(假裁判/假嵌入端点 + 合成语料;运行方式见下)
  data/
    corpus.json           100 docs + 10 问题(gold/首跳/二跳标注)[生成物]
    df_table.json         语料词 df 表 [build 副产物]
  examples/
    smoke_judge.py        裁判冒烟
    sanity_ext.py         扩展 sanity(AND/持久/跨进程)
    abtest_prompt_v1.py   多跳说明 vs 朴素(3 例)
    abtest_prompt_v2.py   最终 prompt vs v1(6 例,含干扰)
  LICENSE                 MIT (alitrack)
  .gitignore              __pycache__/ runs/ index/ *.duckdb
```

## 测试

```bash
export TANTIVY_EXT_PATH=/path/to/tantivy.duckdb_extension  # 未设置时触库测试自动 skip
python -m pytest tests/ -q
```

覆盖: build 幂等/增量、df 重算、L0 特殊字符容错、round-robin 交错、裁判失败
隔离、审计 tag 唯一性、emb 陈旧向量清理、serve token 鉴权、eval 降级冒烟/断点
续跑。触库测试为何走子进程隔离(duckdb-tantivy 扩展同进程二次连接挂起 bug)
见 `tests/conftest.py` 头注。

tri 模式: `fuse_tri` 融合数学为纯函数测试(无扩展依赖, 始终运行); CLI/eval 的
tri 触库测试需要额外 `export TURBOVEC_EXT_PATH=...`(未设时自动 skip),
`tests/test_tri.py` 覆盖 build→embed→search 全链路、缺索引/缺端点/语料漂移
报错、预计算与在线向量一致性。

## 致谢与引用

- SAG2 论文:Wu, Y. et al. *SAG2: Embedding-Free Multi-Hop Retrieval with BM25 and JEV*.
  arXiv:2610.22588, 2026.
- 官方实现与基准仓库:[SAG-Benchmark](https://github.com/Zleap-AI/SAG-Benchmark)
  (本 PoC 的 `search_sag2` 结构对齐其 `sag2/scripts/sag2.py`)。
- 检索基础设施:duckdb + [duckdb-tantivy](https://github.com/alitrack/duckdb-tantivy)
  (中文分词 jieba-rs)、[jieba](https://github.com/fxsjy/jieba)(Python 侧)。

## 缺失证据查询扩展（实验）

在 `run_sag2` 中设置 `SAG2ZH_EXPAND_MODE=gap`，配置支持 JSON Schema 的 `SAG2ZH_SUBQUERY_BASE_URL`（含 `/v1`）及 `SAG2ZH_SUBQUERY_MODEL`，按需设置 `SAG2ZH_SUBQUERY_API_KEY`。仅使用获准接收问题与证据原文的服务。配合 `ladder` 或 `or_adaptive` 使用无需向量。与 `subquery` 首轮模式、标题专用选项及 `SAG2ZH_EVIDENCE_STOP=1` 互斥。无裁判时保留原降级行为。

每轮有新正分种子时，用原问题、这些段落和上次有效查询生成一个子问题。用去重后的字母数字词（含汉字，剔除布尔运算符）做 OR 检索，取前 100 中未见且有效的至多 5 篇。原 TF-IDF 候选按原交错顺序补足每轮最多 10 篇，最多两轮，仍按原规则终排。网络错误、生成响应无效、空词、与原问题或上次查询词集重复、没有新文档时使用关键词路径。查看 `gap_query` 的 `reason` 和 `seeds`，有效检索另记查询、有效未见 ID 及入选 ID。生成请求在裁判计数之外，最多额外两次。`eval.py` 使用 `<首轮模式>-gap` 子目录，更换模型或语料请用 `--fresh`。不影响 sagwiki 服务。

`gap` 支持两个独立实验开关。默认 `SAG2ZH_GAP_RESCUE=0`、`SAG2ZH_GAP_BUDGET=fixed`，非默认值仅适用于 `gap`。`eval.py` 按顺序追加 `-rescue`、`-adaptive` 区分目录。

- `SAG2ZH_GAP_RESCUE=1` 在首轮非空且所有评分均为有效零分时，使用原题和空证据生成一次查询，最多补入 5 篇并评分。失败或无新文档就停止。新文档有正分时可进入第二轮，仍受两轮上限约束。审计事件为 `gap_rescue`。可能增加生成和评分开销。
- `SAG2ZH_GAP_BUDGET=adaptive` 在有 TF-IDF 扩展词时，若生成词集为原题词集的真子集，或原题含汉字且无假名而子问题出现平假名或片假名（`ぁ-ん`、`ァ-ン`），则将生成侧上限从 5 降至 2。其余位置由关键词候选补充，数量不足时留空。查看 `gap_budget` 的 `limit`、`drift`、`subset`。这是字面启发式，不能可靠识别语言。空证据补检不缩配。

## 中文地理多跳回归集

`python make_zh_benchmark.py source.json new-directory` 从本地 SAG2ZH `docs` 重建 `dev.json` 和 `test.json`，忽略输入问题。每篇 `text` 须为唯一标题、换行和正文。输出目录必须不存在。脚本仅覆盖明确的「中华人民共和国某省下辖的地级市」及省会表述。两跳取省条目首句简称，三跳取省会首句别称或又称。过滤答案提前出现、首篇直接点名省会等情况。每侧都须有两种题型，数量不足或跨集标题、正文规范化后完全相同会报错。按省分组，干扰文档按标题散列分配。修改源库可能改变分组，比较时应固定输出摘要。

每侧独立设置 `SAG2ZH_CORPUS`、`SAG2ZH_DF`、`SAG2ZH_INDEX_DIR` 和 `SAG2ZH_RUNS_DIR` 后分别建索引。这个小型回归集依赖标题关系，题目可能共用省份和答案，不能据此推断开放域问答效果。分集不检查近似改写或历史使用情况。语料许可由输入来源决定。

## License

MIT,见 [LICENSE](LICENSE)。