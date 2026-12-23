# 裁判选型表（2026-12-24）

把「SAG2 收益依赖裁判」这条边界变成可查的表：同一语料、同一索引、同一金标，
只换裁判配置。**结论先说：本语料下 token 预算效应远大于范式效应——
qwen4-35b（thinking 模型）在 64 token 预算下 35% 请求空手而归；给到 512 后
pointwise 拿满 Recall@5=1.000，listwise 用约 1/4 的请求拿到同档质量
（两配置点估计排序，n=10 单跑不具统计显著性）。**

## 数据

- 语料：`data/corpus.json`（10 条中文多跳事实链 + 干扰段，100 docs，gold 标注）
- 索引：tantivy（`sag2zh.py build`，ladder 检索模式，无 TurboVec）
- 评测：`eval.py --fresh`（每题内建「纯 BM25 基线」与「SAG2」双臂对比）
- 真实裁判端点：`10.10.10.115:8019` vLLM `qwen4-35b-a3b`（无鉴权，1M ctx）
- 恒定裁判：本机假端点，任何请求回 `0.5`（「无信息裁判」对照）
- 证据：`docs/eval-runs-20261224/<arm>.json`（五臂 results.json 原样入库）

## 表

| 裁判配置 | Recall@5 基线→SAG2（Δ） | 二跳找回率 | 二跳总召回 | 裁判请求数 | 单次均延迟 | 裁判错误 | 降级题 |
|---|---|---|---|---|---|---|---|
| 无裁判（BM25 降级） | 0.533→0.533（+0.000） | 0.0% | 0.154 | 0 | — | 0 | 10/10 |
| 恒定 0.5（无信息） | 0.533→0.600（+0.067） | 23.1% | 0.385 | 81 | 0.002s | 0 | 0/10 |
| qwen4-35b pointwise, max_tokens=64 | 0.533→0.767（+0.233） | 38.5% | 0.538 | 121 | 0.253s | **42** | **5/10** |
| qwen4-35b pointwise, max_tokens=512 | 0.533→**1.000**（**+0.467**） | **84.6%** | **1.000** | 112 | 0.369s | 0 | 0/10 |
| qwen4-35b listwise（512） | 0.533→0.967（+0.433） | 76.9% | 0.923 | **30** | **0.128s** | 1 | 0/10 |

墙钟（整评测 10 题，来自终端 `time`；results.json 内有 per-question
`elapsed_s` 与裁判均延迟，**无总墙钟字段**）：无裁判 2.9s｜恒定 3.1s｜
pointwise@64 14.6s｜pointwise@512 19.4s｜listwise 19.0s。pointwise 走
4 并发线程池，listwise 批调用串行——**端到端墙钟差距（≈1.0×）远小于
请求数差距（≈3.7×）与单请求延迟差距（≈2.9×）**，注意三者口径不同。

## 读法（四条）

1. **预算效应远大于范式效应（本语料）**。pointwise@64 的 42 个错误全部是
   `empty_content(finish=length)`（错误明细见
   `docs/eval-runs-20261224/audits-point64/` 的 audit jsonl，可逐条复核）——
   qwen4-35b 是 thinking 模型，64 token 被 reasoning 吃光，5/10 题整轮降级。
   同一模型同一范式换 512 token 后 +0.233→+0.467；而同为 512 档时
   pointwise 与 listwise 的 Δ 仅差 0.034。这不是模型不行，是预算配置不行。
2. **质量王（点估计）：pointwise@512**（Recall@5=1.000，二跳总召回 1.000），
   代价 112 请求 × 0.369s（4 并发下裁判墙钟 ~10s）。
3. **成本王（点估计）：listwise**。30 请求 = pointwise@512 的 **1/3.7**，
   单次 0.128s = **1/2.9**（联合判分一次 prefill、输出短 JSON）。
   质量 +0.433 与 pointwise@512 同档（Δ 差 0.034，n=10 单跑不分辨两者；
   排名为点估计非统计显著）。小推理池/流量敏感场景的默认选择。
4. **扩展机制有地板**：恒定 0.5 也拿 +0.067（约为真裁判增益的 1/7）——
   部分二跳找回是扩展词机制本身的功劳，评估裁判收益时应以恒定裁判为
   对照基线，而不是「无裁判」。

## 选型建议

- 推理模型当裁判：**`JUDGE_MAX_TOKENS ≥ 512`**（或端点支持时关闭 thinking）。
- 并发池小 / 请求贵：**`SAG2ZH_LISTWISE_JUDGE=1`**（请求 ~1/4，质量同档，
  sagwiki 侧等价实现见 sagwiki Judge 的 listwise 覆写）。
- 无裁判端点：降级语义兜底（纯 BM25，零静默——本表第一行）。
- 评估裁判增量时：加恒定裁判对照臂，剔除扩展机制的贡献。

## 复现

```bash
# 公共(一次):
export TANTIVY_EXT_PATH=/path/to/tantivy.duckdb_extension
export SAG2ZH_INDEX_DIR=<ws>/index SAG2ZH_DF=<ws>/df_table.json
python3 sag2zh.py build

# 臂 1 无裁判:  JUDGE_BASE_URL= JUDGE_MODEL= python3 eval.py --fresh
# 臂 2 恒定 0.5: python3 docs/eval-runs-20261224/const_judge.py 8931 &
#   JUDGE_BASE_URL=http://127.0.0.1:8931/v1 JUDGE_MODEL=const-05 \
#   SAG2ZH_RUNS_DIR=<ws>/runs-const python3 eval.py --fresh
# 臂 3 pointwise@64(默认): JUDGE_MAX_TOKENS 缺省=64
#   JUDGE_BASE_URL=http://10.10.10.115:8019/v1 JUDGE_MODEL=qwen4-35b-a3b \
#   SAG2ZH_RUNS_DIR=<ws>/runs-qwen-point python3 eval.py --fresh
# 臂 4 pointwise@512: 同臂 3 + JUDGE_MAX_TOKENS=512,
#   SAG2ZH_RUNS_DIR=<ws>/runs-qwen-point512
# 臂 5 listwise@512: 同臂 3 + SAG2ZH_LISTWISE_JUDGE=1
#   (ListwiseJudge 内部 max_tokens=512),
#   SAG2ZH_RUNS_DIR=<ws>/runs-qwen-listwise
# (每臂换独立 SAG2ZH_RUNS_DIR; eval.py 指纹含环境变量, 天然防混跑)
```

## 边界

- n=10 单跑、温度 0（确定性为主但 vLLM 仍非逐位保证）；两配置 Δ 差 <0.05
  时不应下优劣结论（pointwise@512 vs listwise 即属此档）。
- 「预算效应 > 范式效应」的范式侧证据仅覆盖 pointwise@64（ListwiseJudge 的
  max_tokens 硬编码 512，未测 listwise@64 低预算档）；结论表述已限定
  「本语料」且以 512 档内对比（Δ 差 0.034）为隔离论据。
- 语料是设计型多跳合成语料（带 gold 标注），非有机真实文本——裁判间差异
  的绝对值不能外推到任意语料，但「token 预算陷阱」「listwise 省请求」两条
  是机制性结论，不依赖语料分布。
- 端点快照：2026-12-24 的 115:8019（vLLM qwen4-35b-a3b FP8）；换端点/换模型
  需重跑（`eval.py` 的指纹含环境变量与索引哈希，天然防混跑）。
