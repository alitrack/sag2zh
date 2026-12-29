# sagwiki — 本地知识库引擎（SAG-Wiki 复刻，DuckDB + tantivy，零 embedding）

## 可选的问答引文定位

启动 `serve` 或运行 `ask` 前设置 `SAGWIKI_VERIFY_QUOTES=1`，取消变量即可恢复原行为。答案端点须支持 `response_format=json_object` 和 `finish_reason=stop`。校验模式只发送问题与编号正文，每段最多取前 1500 个字符。`quote_check.clipped_refs` 列出裁短的段落。仅在 `located` 时，`quote_check.passages` 按最终编号返回引用段的模型可见正文，供客户端就地高亮。开启前请确认客户端可读取这些段落。SSE 先发 `references`，再等待完整响应，校验后一次发送答案。空检索直接完成。模型输出截断或格式错误会报错。

`/ask` 的 JSON 和 SSE 的 `complete` 都提供 `quote_check`。`citations` 仍列出全部检索候选。`items` 保留原编号 `id` 和连续引文 `quote`，按 `ref` 关联实际段落。原段能找到原文就保留（`matched`），原段不匹配且仅一个其他段落命中才纠正（`relocated`）。原段不匹配且多段命中（`ambiguous`）或无命中（`missing`）时暂缓展示整条答案（`unverified`）。缺证空答标记 `insufficient`。`located` 只表示所给引文均能定位，无法保证每个结论都有引文支持，也无法判定同文异义或主体归属。

对标 SAG-Wiki（Zleap）的产品形态，引擎内核来自 **sag2zh**（SAG2 多跳检索中文 PoC，
Recall@5 0.967 已验证）。一个命令把任意文件夹变成可搜索的知识库，三种检索深度：

| 模式 | 命令 | 说明 | LLM |
|---|---|---|---|
| 快速搜索 | `search` | BM25 回退阶梯（L0 token-AND → L1 去停用 → L2 逐词 sumBM25+RRF → L3 最稀有词），毫秒级 | 无 |
| 深度搜索 | `deep` | SAG2 多跳：阶梯检索 → JEV 裁判判分 → TF-IDF 扩展词 → 新候选 → 再判分（最多 2 跳） | 裁判 |
| Q&A | `ask` | 检索 top-k 证据段 → LLM 只依据证据段作答，**[cN] 引用别名**（citations 表 `ref` 锚 + path@字符偏移；path@offset 不进模型上下文，未知 [cN] 从正文剥除） | 答案 |
| 服务 | `serve` | HTTP API（/health /search /deep /ask），agent 与远端共享同一索引 | 视端点 |
| 瘦客户端 | `remote` | 本机无 tantivy 扩展时，访问远端 serve | — |

**零 embedding**：不生成向量、不起嵌入服务；语义层全部由 BM25（tantivy）+ 词扩展 + JEV 裁判承担。
库是便携的：`<kb_dir>/wiki.duckdb` + `<kb_dir>/index/wiki/` 一起拷走即可（tantivy 索引 mmap 目录）。

多跳内核（常量/停用词/分词/Judge 机制/扩展词/round-robin/frontier/判分池）在共享模块
`sag_core.py`（与 sag2zh 同一份，review P2-10）；回退阶梯、JEV prompt、审计 schema、
降级语义为本侧刻意分叉，留在 `sagwiki.py`（分叉理由见 `sag_core.py` 头注）。

## 依赖
- Python venv（uv 建）：`duckdb` + `requests`（**分词统一后 sagwiki 不再调用 python-jieba**
  ——见「分词统一」；`jieba` 仅 sag2zh 翻译管线仍用，`import sag_core` 链会加载它）
- **duckdb-tantivy 扩展 v0.4.1+**（当前发版 **v0.8.0**；未签名，`allow_unsigned_extensions` 加载）
  - 发版下载：[duckdb-tantivy v0.8.0 Release](https://github.com/alitrack/duckdb-tantivy/releases/tag/v0.8.0)
    → 取对应平台资产（如 `tantivy-linux_amd64.duckdb_extension`），**改名为
    `tantivy.duckdb_extension`** 再指向 `TANTIVY_EXT_PATH`（init 符号取自文件名，见下）
    - v0.8.0 资产 sha256（与 GitHub Release 页面 digest 一致，`sha256sum` 核对）：
      - `tantivy-linux_amd64.duckdb_extension` `150f19d8890d5e190e2686abedf0a89f1007d2af5ade748ee54a253fdd1009da`
      - `tantivy-osx_amd64.duckdb_extension` `aceb463db3119e264ca3cfd0db55e432955e8fc9e6bd81fc0462af02ff712636`
      - `tantivy-osx_arm64.duckdb_extension` `b6491281f8cfc41df0ec82cd8e7ad7ab2fa18bcf1be0953be1e61415d52db078`
      - `tantivy-windows_amd64.duckdb_extension` `9bf7979da9f962f811b5de0ea3f7c1d3a54dda4892edbaa1c4ef5f6f2a63a4ac`
      - `tantivy-wasm_eh.duckdb_extension.wasm` `20c1b1241098d270ab3f045e68820e3c49b6baa984342b3d0d4eacbe43e0a235`
      - `tantivy-wasm_mvp.duckdb_extension.wasm` `7c29c9999293db6232593e68c74a5f8848c74b842cf5faa25406bdf8b3060a14`
  - **v0.8.0 破坏性 SQL 变更**：`stem(word, language)` 改名 `tantivy_stem`（与 DuckDB `fts`
    扩展共存，两种加载顺序都安全）；旧版本用 `stem`。sagwiki/sag2zh 自身不调用 stem，
    无需迁移；自定义 SQL 宏/视图引用过 `stem(..., 'zh')` 的需迁移（迁移指南见
    duckdb-tantivy README）。
  - 源码：`https://github.com/alitrack/duckdb-tantivy`（tag `v0.8.0`）
  - **v0.4.1+ 改了 CJK 查询语义**：无空格中文串会被预切成 `(t1 OR t2 ...)`，v0.3.0 是 phrase。
    本仓库的 L0 现在用 jieba token 空格连接（token-AND），两个版本语义一致；
    不要用原文直传测试（v0.4.3 会 OR 命中全库、回退阶梯失效）。
  - 构建/验证：`bash scripts/run_chinese_e2e.sh`（离线 rebuild + stamp + 全测试）
  - 注意：`.so/.dylib` 必须从**当前源码**构建——仓库里若残留旧 v0.2 二进制只有
    `bm25_search`（临时索引），没有 `tantivy_create_index/search_index/load_index`。
    扩展的 C-API init 符号名取自**文件名**（`tantivy.duckdb_extension` → `tantivy_init_c_api`），
    stamp 输出文件必须命名为 `tantivy.duckdb_extension`。

## 用法
```bash
export TANTIVY_EXT_PATH=/Users/sa/ws/ext_v030/tantivy.duckdb_extension
# 可选 LLM 端点（OpenAI 兼容；不设置时 deep 自动降级纯 BM25，ask 不可用）
export JUDGE_BASE_URL=http://127.0.0.1:12345/v1
export JUDGE_MODEL=Qwen3.8-Flash-Next-Sushi-2.6bpw
# reasoning 端点: 关思考, 否则 max_tokens 会被 reasoning 吃空(content='') → 降级
export JUDGE_MAX_TOKENS=64
export JUDGE_EXTRA_JSON='{"chat_template_kwargs":{"enable_thinking":false}}'
# ask 可另指: export ASK_BASE_URL=... ASK_MODEL=...
# 嵌入端点需要鉴权时(如 gpt-load): export EMB_API_KEY=... (默认复用 LLM_API_KEY)

python3 sagwiki.py build <kb_dir> <source_folder> [--ext .md,.txt,.html,.htm] [--full]
python3 sagwiki.py info <kb_dir>
python3 sagwiki.py search <kb_dir> "查询" [--k 5] [--json]
python3 sagwiki.py deep   <kb_dir> "多跳问题" [--k 5]
python3 sagwiki.py ask    <kb_dir> "问题" [--k 6]
python3 sagwiki.py serve  <kb_dir> --port 8770 [--host 127.0.0.1]
python3 sagwiki.py remote http://host:port search|deep|ask "查询" [--k 5]
```

**serve 安全**：默认仅绑 `127.0.0.1`；对局域网暴露用 `--host 0.0.0.0` 并设
`SAGWIKI_TOKEN`（Bearer 鉴权，`remote` 客户端自动携带同环境变量 token；未设 token
对外绑定会打告警）。响应不再带通配 CORS 头。

## /ask 流式（SSE，F4）

`GET /ask?stream=1&q=...&k=6`（其余参数同非流式）→ `text/event-stream`，事件序：

```text
event: references   证据先行: citations + retrieval, 生成开始前即达
event: answer       ×N, 增量 delta
event: complete     完整回执: answer/citations/retrieval(与非流式返回同字段)
```

空检索：`references`（空 citations）→ `complete`（兜底话术），无 answer 事件。
错误：头未发时 400 JSON（既有语义）；已发头后补 `error` 事件收流。客户端断开
→ 服务端关闭生成器并释放上游连接。端点不支持 SSE（Content-Type 非
text/event-stream）时自动回退为单增量（答案一次性）。
传输语义：SSE 响应走 HTTP/1.0 + `Connection: close`——连接随流关闭，客户端
不应期望 Keep-Alive，以 `complete` 事件为逻辑终点、EOF 为传输终点。

**引用别名（P1，cN fail-closed）**：citations 每条带 `ref`（c1..cN）锚；提示词
里证据块只有 `[cN] (basename)`——**path@offset 不进模型上下文**；答案正文的
未知 `[cN]` 剥除（fail-closed），已知保留为前端角标锚点；正文里的 path/offset
字样只是普通文本，权威定位只在服务端 citations 表。
**单库单写连接**：serve 运行时持有 `wiki.duckdb` 写锁，本地 `search/info/emb/build`
会报“库被其他进程占用”。此时用 `remote`/HTTP 接口，或先停 serve；这是 DuckDB
文件锁语义，不是 bug。

摄入支持 `.md .txt .html .htm`（默认），自动跳过隐藏目录/`__pycache__`/>2MB 文件；
HTML 去 script/style/nav 与标签、md 去 fence/链接语法/标题井号。
**增量索引（chunk 行 + tantivy 段，需扩展 v0.4.1+）**：manifest.json 按 sha1 追踪，
`chunks` 表只重写 added/changed/removed 的文件（块级幂等）；tantivy 索引走
`tantivy_remove_index`/`tantivy_upsert_index` 只动受影响块（O(delta)），未变
chunk_id 稳定（emb 向量/审计引用不失效），terms df 同步增量重算。任何增量失败
（旧版扩展/坏索引/索引-库对账不符）自动回退全量重建并告警，不静默。`--full`
强制全量。`_docs`/`_del_*` 是建索引用的临时表，成功后即删，
不会在 `wiki.duckdb` 里留第二份正文。
已知边界：增量后 BM25 分数与全量重建存在 **tombstone 统计残留级偏差**（实测
~4%：tantivy 合并清掉死文档前 fieldnorm 统计含 tombstone；排序语义等价），
需要逐位精确分数时 `--full`。全量重建遇到增量残留目录被扩展守卫拒绝时，会
删除自有索引目录后重试一次（扩展 v0.6.0 起守卫已认 `.del` 墓碑文件，该
兜底主要服务旧版扩展二进制）。

## 分词统一（P1，2026-12-23）
df 表/查询分词/扩展词原走 python-jieba，索引侧一直是扩展内 jieba-rs——两侧
词表"略有差异"是旧已知限制。现在三者全部改走扩展内 SQL `tokenize`（与索引
**同一分析器**），一致性由构造保证：
- **查询侧**：回退阶梯 L0/L1/L2 的 token 与 deep 扩展词 TF-IDF 都来自
  `tokenize(text, 'chinese')`（`sql_tokens`，走既有 DB 连接/锁代理）。
- **df 侧**：`terms` 表由一条 SQL 批算（`unnest(tokenize(body))` + GROUP BY），
  全量重算从逐块 Python 循环变成单查询。
- **迁移**：`meta['df_tokenizer']` 记录分词器标识；旧库（python-jieba 时代的
  df）下次增量构建自动全量重算 df（不动索引，秒级）。
- 实测两侧词表在常规语料逐词一致（32 组对照零分歧；jieba-rs 输出已小写/去
  标点，L0 token-AND 语义不变，139 测试全绿）。
- 已知边界：df 批算一次过全表，极端库（大量 >1000 字符连续 CJK 块）可能触发
  扩展 tokenize 的单批百万元素上限——报错原文
  `tokenize: total output exceeds 1,000,000 elements per call; process smaller batches`
  （与 src/lib.rs:2867 逐字一致；响亮失败，扩展测试
  tokenize_overflow_is_error_not_silent_null 钉死），此类语料属 CHUNK_MAX 硬切的罕见形态。
- `sagwiki.py` 不再 import jieba；依赖彻底瘦身待 sag_core 惰性化（sag2zh
  翻译管线仍用 python-jieba）。

## listwise 批判（P2，2026-12-23）
deep 的 JEV 裁判原为逐候选一次 HTTP（线程池并发，但请求条数 = 候选数）；现在
wiki 侧 Judge 覆写 `score_many` 为批量批判——`JUDGE_BATCH`（默认 8）个候选
一次调用，请求条数 ≈ ceil(N/B)：
- **收益**：一次 prefill 摊薄 N 次的问题重写；小推理池（如 5-slot vLLM）上
  请求数是 503/排队的直接来源，批量把每 stage 的请求从 ~10 条压到 1-2 条。
- **fail-closed**：批调用任何失败（网络/5xx/JSON 数组不可解析/长度不符）→
  **整批回退逐条**，不部分信任数组里的个别项；逐条回退带 review #10 的单候选
  隔离（毒候选只毒死自己，jev=None 沉底），全败才走降级语义（F2 不变）。
- **审计/用量口径不变**：jev 记录仍是候选级（n/n_err/scores）；judge.calls
  是请求级——200 的批调用计 1（含解析失败的批），异常计 errors。**失败批的
  瞬时放大**：一批失败会计 1（批量）+ 至多 B（逐条回退）次请求——对比
  pointwise 基线的"请求条数下降"度量时须把失败批排除（干净批才是收益项）。
- 环境变量：`JUDGE_LISTWISE=0` 整体关闭回旧逐条口径；`JUDGE_BATCH` 调批大小。
- 边界：合成假裁判（毫秒级）上只能验证请求数下降（实测 hop0+hop1 共 11 候选
  3 次请求 vs 逐条 11 次）；真实端点的端到端延迟收益需真实裁判端点实测，
  属 P2 真实语料基准的范围。

## MCP 包装（P2，2026-12-23）
`sagwiki_mcp.py`（stdlib 零依赖，stdio JSON-RPC 2.0）把 serve 包装成标准 MCP
server——任意 MCP 客户端（Claude Desktop / Cursor / mcporter / 自研 agent，
含 WeKnora 式工具编排）可直接调用本地知识库：

- **工具**：`sagwiki_health`（存活/规模探测）｜`sagwiki_search`（零模型快速
  检索）｜`sagwiki_deep`（SAG2 多跳深检索）｜`sagwiki_ask`（RAG 问答，答案带
  `[cN]` 引用表）｜`sagwiki_get`（会话内回读完整命中段）。
- 同一 stdio 进程中调用 `sagwiki_search` 或 `sagwiki_deep`，取 `structuredContent.results` 里的 `evidence_id`，向 `sagwiki_get` 传 `{"evidence_id":"返回的 ID"}`。摘录最多 120 字符。回读的 `text` 保留抽取正文，`offset` 按抽取后的字符计算。`sha256` 对应段落 UTF-8 内容。旧协议客户端可从文本读取 ID。
- 客户端为每个授权范围独占进程，权限变更时由客户端关闭进程，适配器无法自动感知撤权。最近 128 个命中缓存在内存中，重新初始化或退出会清空。回读返回检索时的快照。服务开启 `SAGWIKI_VERIFY_QUOTES=1` 后，问答附 `quote_check`，仅 `located` 可附被引正文。详见[证据回读约定](docs/mcp-evidence.md)。
- **环境变量**：`SAGWIKI_URL`（默认 `http://127.0.0.1:8770`）、
  `SAGWIKI_TOKEN`（serve 鉴权时）。HTTP 直连不走环境代理。
- **协议**：initialize 能力协商（tools）+ 版本回显（未知版本回 2025-06-18）；
  工具级失败走 in-band `isError`（如 serve 不可达，附启动指引）；协议级错误
  -32601/-32602/-32700；通知无响应；stdin EOF 即退出。
- 客户端配置（mcpServers）：
  `{"sagwiki": {"command": "python3", "args": ["/path/sagwiki_mcp.py"],
  "env": {"SAGWIKI_URL": "http://127.0.0.1:8770",
  "SAGWIKI_TOKEN": "<serve 鉴权时才需要>"}}}`
- 冒烟（真实第三方客户端）：`npx -y mcporter list --stdio "python3
  sagwiki_mcp.py" --name sagwiki`；`npx -y mcporter call --stdio "python3
  sagwiki_mcp.py" sagwiki_search --args '{"query": "...", "k": 3}'`
  （2026-12-24 实测：握手/工具枚举/调用全通）。

## 库结构（<kb_dir>/）
- `wiki.duckdb` — `chunks(chunk_id, path, "offset", "length", body)` + `terms(term, df)` + `meta`
- `index/wiki/` — tantivy 持久索引（mmap 目录，中文 jieba-rs 分词）
- `manifest.json` — 文件 sha1 增量追踪
- `BUILDING` — build 脏标记（存在 = 上次 build 未完成成功；成功即删，检索/serve 入口会告警）
- `runs/` — deep 模式审计（JSONL：每跳扩展词/候选/JEV 分）

## 实测（2026-11-18，Mac M4 / DuckDB 1.5.6 / tantivy v0.3.0）
- 8 个 DuckDB 生态报告（md+html，~4 万字符）→ 337 块，索引 209ms，总 build 1.9s
- `search "DuckDB 向量检索 HNSW 怎么持久化"` → top-4 全部命中替换评审的 HNSW 持久化段落
- `deep "DuckDB 替换 PostgreSQL 做知识图谱存储, 结论和风险是什么"` → 32s，JEV 裁判 0.9 判分，
  hop1 扩展词 `ml`/`edges` 把 GraphRAG 段落带进 top5
- `ask` → 带 [cN] 引用别名作答（citations 的 `ref` 锚，path@offset 服务端持有；
  未知 [cN] 剥除）；证据不足时如实说"证据段未提及"，不臆造
- serve 8770：/search 2ms，/ask 15s（含 LLM 生成），连续请求稳定

## 真实端点实测（2026-12-24，A3 门）
- 语料：真实中文技术文档 7 篇（SAGWIKI_README/裁判选型表/PRD 等）→ 114 块；
  作答端点：qwen4-35b-a3b（vLLM，10.10.10.115:8019，无鉴权）。
- **引用可定位（A3）**：**定向** 20 问（覆盖各文档主题，非随机抽样）× 每问
  4 引用 = 80/80 = **100% (path,offset) 机械命中**（对账 chunks 表，经库文件+
  WAL 重放副本——serve 持锁时数据未 checkpoint）；平均 **2.4s/问**（含 LLM
  生成）；抽检答案数字逐字落地。此为本单次样本实测值，非统计断言。
- 拾页真浏览器 E2E（拾页反代 → sagwiki SSE → 角标渲染）：单问全程 **3.1s**，
  6 条引用全部命中正确文档，12 个内联 [cN] 角标（含对同一引用的复引）。
- 边界：a3b 级快端点上 references 首达与 answer 首字无肉眼时序差（协议序仍保证
  证据先行）；慢端点（如 27B 级）才会显现「先看证据再看生成」的体验差。

## 增量索引实测（2026-12-23，WSL / DuckDB 2.0.1 / tantivy v0.6.0-dev / 合成语料）
- 12,500 段（2,500 文件）改 1 文件：全程 12.8s→**0.9s**（12.7%），索引阶段 264ms→142ms
- 25,000 段（5,000 文件）改 1 文件：全程 27.2s 首建；改 1 文件增量 **1.36s** vs 全量
  重算 14.0s = **9.7%**；残余为与 delta 无关的固定开销（全量扫描+hash+扩展加载），
  随库规模继续增大单调下降（地板 ~7-8%）
- 等价性：增量 vs 全新全量重建——命中集合与排序一致，BM25 分数偏差 ≤4%
  （tombstone 统计残留），terms df 表逐位相等；未变文件 chunk_id 不变
- 漂移自愈：DB 直删 1 块后 build → 索引 docs(120)≠chunks(119) 对账失败 →
  自动回退全量，stderr 告警，下一次 build 恢复增量
- serve 并发（2026-12-23，WSL，慢裁判 0.3s/判）：**4 并发 /deep 墙钟 1.26s ≈
  单发 1.25s（4.0× 线性加速，DB 锁只罩毫秒级查询）**；deep 判分期 /search
  不被阻塞（<2s 硬门，旧单线程 serve 会排队等整轮判分）

## 踩坑（全部实测）
1. **`offset`/`length` 是 DuckDB 保留字**，建表/查询必须 `"offset"` 引号。
2. **tantivy_load_index 会写 mmap 锁文件** → 连接不能 `read_only`，否则 serve 挂起。
3. **DB 并发纪律（2026-12-23 P0#2 更新）**：serve 已是多线程（ThreadingHTTPServer，
   deep/ask 的秒级 judge/LLM HTTP 调用在锁外真并发），但所有 DuckDB 访问经
   `_DB_LOCK` 串行 + 共享单连接的锁代理（`_LockedCon`——duckdb 的 execute 返回
   连接自身，pending result 会被并发 execute 覆盖，fetch* 必须在锁内物化成快照）。
   依旧**绝不 per-request 重连主库连接**（指带扩展加载的 wiki.duckdb 连接）：
   同进程 connect+LOAD+close 后对同一文件库二次 connect 100% CPU 挂起（conftest
   头注）。hybrid 每请求对 emb.duckdb 开两次只读短连接——不同文件、不加载扩展，
   不在雷区；锁内串行（emb 重建的跨进程窗口为已知接受）。
4. **"最稀有 top2 词" 启发在小语料失效**（df=5 的"主要"盖过 df=160/337 的 "duckdb"）
   → L2 改为全部非停用内容词逐词检索 + sumBM25 主排序 + RRF tie-break。
5. **jieba 的 "Prefix dict" 提示打到 stdout** 污染 `--json` 输出 → `jieba.setLogLevel(ERROR)`（现仅
   sag2zh 需要；sagwiki 已不 import jieba，分词在扩展内完成）。
6. **build 幂等**：中途失败（如 LOAD 挂）会留半数据；重跑时必须先删 added/changed 的旧块，
   否则 3× 重复块（1011 vs 337 的教训）。另（review #12）：build 跨 DB/索引目录/manifest
   三个存储无法跨存储事务——DB 阶段（chunks/terms/meta）整体一个事务（崩溃回滚，DB 与
   旧索引保持一致），manifest 原子写（tmp+replace）+ 损坏读取容错（按空清单全量重建自愈），
   `BUILDING` 脏标记让半完成状态可见（检索/serve 入口 stderr 告警，不静默），
   deep 过滤悬空 doc_id（索引新于 chunks 的崩溃窗口不再 KeyError）。
7. **扩展 init 符号名取自文件名**：stamp 产物必须叫 `tantivy.duckdb_extension`。
8. 引文定位用**提取后正文的字符偏移**（非原文件行号）；md/html 有 markup 时偏移对提取文本有效。
9. **库函数抛 `KBError`，绝不抛 `SystemExit`**：`SystemExit` 继承 `BaseException`，
   serve handler 的 `except Exception` 捕获不到，会穿透 `serve_forever()` 杀死整个服务
   （2026-12-10 review C2）。CLI 的 `main()` 统一把 `KBError` 转退出码 1。
10. **serve 默认只绑 127.0.0.1**（review C1：原 0.0.0.0 + 零认证 + 通配 CORS 对局域网
    和浏览器网页同时敞开）；对外暴露必须 `--host` 显式 opt-in + `SAGWIKI_TOKEN` 鉴权。

## 测试

```bash
export TANTIVY_EXT_PATH=/path/to/tantivy.duckdb_extension  # 未设置时触库测试自动 skip
python -m pytest tests/ -q
```

sagwiki 触库测试全部走 CLI 子进程隔离——duckdb-tantivy 扩展存在「同进程
connect+LOAD+close 后对同一文件库二次 connect 挂起」的 bug（踩坑 #3 同源，
最小复现见 REVIEW 报告第五节），子进程天然规避；测试进程内只做裸 duckdb 只读。
