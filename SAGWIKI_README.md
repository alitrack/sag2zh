# sagwiki — 本地知识库引擎（SAG-Wiki 复刻，DuckDB + tantivy，零 embedding）

对标 SAG-Wiki（Zleap）的产品形态，引擎内核来自 **sag2zh**（SAG2 多跳检索中文 PoC，
Recall@5 0.967 已验证）。一个命令把任意文件夹变成可搜索的知识库，三种检索深度：

| 模式 | 命令 | 说明 | LLM |
|---|---|---|---|
| 快速搜索 | `search` | BM25 回退阶梯（L0 AND 原文 → L1 去停用 → L2 逐词 sumBM25+RRF → L3 最稀有词），毫秒级 | 无 |
| 深度搜索 | `deep` | SAG2 多跳：阶梯检索 → JEV 裁判判分 → TF-IDF 扩展词 → 新候选 → 再判分（最多 2 跳） | 裁判 |
| Q&A | `ask` | 检索 top-k 证据段 → LLM 只依据证据段作答，[n] 引文 = path@字符偏移（可定位原文） | 答案 |
| 服务 | `serve` | HTTP API（/health /search /deep /ask），agent 与远端共享同一索引 | 视端点 |
| 瘦客户端 | `remote` | 本机无 tantivy 扩展时，访问远端 serve | — |

**零 embedding**：不生成向量、不起嵌入服务；语义层全部由 BM25（tantivy）+ 词扩展 + JEV 裁判承担。
库是便携的：`<kb_dir>/wiki.duckdb` + `<kb_dir>/index/wiki/` 一起拷走即可（tantivy 索引 mmap 目录）。

## 依赖
- Python venv（uv 建）：`duckdb==1.5.6` + `jieba` + `requests`
- **duckdb-tantivy 扩展 v0.3.0**（本地构建，未签名，`allow_unsigned_extensions` 加载）
  - 源码：`~/ws/duckdb-tantivy`（v0.3.0 持久命名索引）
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
# ask 可另指: export ASK_BASE_URL=... ASK_MODEL=...

python3 sagwiki.py build <kb_dir> <source_folder> [--ext .md,.txt,.html,.htm]
python3 sagwiki.py info <kb_dir>
python3 sagwiki.py search <kb_dir> "查询" [--k 5] [--json]
python3 sagwiki.py deep   <kb_dir> "多跳问题" [--k 5]
python3 sagwiki.py ask    <kb_dir> "问题" [--k 6]
python3 sagwiki.py serve  <kb_dir> --port 8770
python3 sagwiki.py remote http://host:port search|deep|ask "查询" [--k 5]
```

摄入支持 `.md .txt .html .htm`（默认），自动跳过隐藏目录/`__pycache__`/>2MB 文件；
HTML 去 script/style/nav 与标签、md 去 fence/链接语法/标题井号。
**增量**：manifest.json 按 sha1 追踪，只重建 added/changed/removed 的文件（块级幂等，
重复 build 不产生重复块）。

## 库结构（<kb_dir>/）
- `wiki.duckdb` — `chunks(chunk_id, path, "offset", "length", body)` + `terms(term, df)` + `meta`
- `index/wiki/` — tantivy 持久索引（mmap 目录，中文 jieba-rs 分词）
- `manifest.json` — 文件 sha1 增量追踪
- `runs/` — deep 模式审计（JSONL：每跳扩展词/候选/JEV 分）

## 实测（2026-11-18，Mac M4 / DuckDB 1.5.6 / tantivy v0.3.0）
- 8 个 DuckDB 生态报告（md+html，~4 万字符）→ 337 块，索引 209ms，总 build 1.9s
- `search "DuckDB 向量检索 HNSW 怎么持久化"` → top-4 全部命中替换评审的 HNSW 持久化段落
- `deep "DuckDB 替换 PostgreSQL 做知识图谱存储, 结论和风险是什么"` → 32s，JEV 裁判 0.9 判分，
  hop1 扩展词 `ml`/`edges` 把 GraphRAG 段落带进 top5
- `ask` → 带 [n] 引文（path@offset）作答；证据不足时如实说"证据段未提及"，不臆造
- serve 8770：/search 2ms，/ask 15s（含 LLM 生成），连续请求稳定

## 踩坑（全部实测）
1. **`offset`/`length` 是 DuckDB 保留字**，建表/查询必须 `"offset"` 引号。
2. **tantivy_load_index 会写 mmap 锁文件** → 连接不能 `read_only`，否则 serve 挂起。
3. **DuckDB 连接非线程安全 + tantivy 进程级 registry 禁并发 load** → serve 必须
   单线程 + 单连接复用；每请求新开连接会锁死整个服务。
4. **"最稀有 top2 词" 启发在小语料失效**（df=5 的"主要"盖过 df=160/337 的 "duckdb"）
   → L2 改为全部非停用内容词逐词检索 + sumBM25 主排序 + RRF tie-break。
5. **jieba 的 "Prefix dict" 提示打到 stdout** 污染 `--json` 输出 → `jieba.setLogLevel(ERROR)`。
6. **build 幂等**：中途失败（如 LOAD 挂）会留半数据；重跑时必须先删 added/changed 的旧块，
   否则 3× 重复块（1011 vs 337 的教训）。
7. **扩展 init 符号名取自文件名**：stamp 产物必须叫 `tantivy.duckdb_extension`。
8. 引文定位用**提取后正文的字符偏移**（非原文件行号）；md/html 有 markup 时偏移对提取文本有效。
