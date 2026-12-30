"""sag2zh CLI 端到端测试(子进程, 每测试独立 env/路径)。

覆盖 review 路线 P1 项在 sag2zh 侧的行为: #1 round-robin、C3 L0 容错、
#8 df 重算、#10 裁判失败隔离、C6 eval 降级冒烟/断点续跑。
"""
import json

import pytest

from conftest import (HAS_EXT, JUDGE_ALLFAIL_URL, JUDGE_EMPTY_URL,
                      audit_records, run_cli, sag2zh_env,
                      write_sag2zh_corpus)

pytestmark = pytest.mark.skipif(not HAS_EXT,
                                reason="TANTIVY_EXT_PATH 未设置或扩展不存在")


@pytest.fixture()
def built(tmp_path):
    """120-doc 语料 + 索引(含 FAILME 标记文档), 返回该测试专属 env。"""
    corpus = write_sag2zh_corpus(tmp_path)
    env = sag2zh_env(tmp_path, corpus)
    r = run_cli("sag2zh.py", ["build"], env=env)
    assert r.returncode == 0, r.stderr
    return env


# ---------------------------------------------------------------- build / df
def test_build_writes_df(tmp_path, built):
    df = json.loads((tmp_path / "df.json").read_text(encoding="utf-8"))
    assert df.get("zorkmid") == 12
    assert df.get("plumbum") == 12


def test_build_recomputes_df(tmp_path, built):
    # review #9: 旧实现重建索引时复用陈旧 df 文件 → 新词语料错位; 现无条件重算
    corpus_path = tmp_path / "corpus.json"
    c = json.loads(corpus_path.read_text(encoding="utf-8"))
    c["docs"].append({"id": 120, "text": "qqxyzzy 稀有词 新文档"})
    corpus_path.write_text(json.dumps(c, ensure_ascii=False), encoding="utf-8")
    r = run_cli("sag2zh.py", ["build"], env=built)
    assert r.returncode == 0, r.stderr
    df = json.loads((tmp_path / "df.json").read_text(encoding="utf-8"))
    assert df.get("qqxyzzy") == 1


# ---------------------------------------------------------------- L0 容错
def test_l0_backtick_fallback(tmp_path, built):
    # C3 + F1: L0 现在一律 token-AND;jieba 过滤掉反引号, 含反引号的查询不再
    # 触发 tantivy Syntax Error, 且仍命中标识文档。
    r = run_cli("sag2zh.py", ["baseline", "`zorkmid` 记载"], env=built)
    assert r.returncode == 0, r.stderr
    recs = audit_records(tmp_path / "runs")
    l0 = [x for x in recs if x["stage"] == "ladder" and x["level"] == "L0"][0]
    assert "`" not in l0["query"]     # 已回退为 jieba token 查询
    assert 0 in l0["hit_ids"]         # 语义等价: 仍命中标识文档


def test_l0_token_and_falls_through(tmp_path, built):
    # F1: L0 必须是 token-AND(空格连接), 不能把无空格中文串交给扩展做 OR 展开;
    # 长问题 L0 应为 0/极少命中并继续走 L1/L2, 而不是 64-72/100 命中后短路。
    q = "SEED 记载 的 城市 数据 系统 报告 分析 记录 编号 补充说明"
    r = run_cli("sag2zh.py", ["baseline", q], env=built)
    assert r.returncode == 0, r.stderr
    recs = audit_records(tmp_path / "runs")
    ladders = [x for x in recs if x["stage"] == "ladder"]
    assert ladders[0]["level"] == "L0"
    assert ladders[0]["query"].startswith("seed ")      # token-AND 串
    assert ladders[0]["hits"] < 20                      # 不是 OR 全库
    assert any(x["level"] in ("L1", "L2", "L3", "L4") for x in ladders)


def test_l2_reserves_each_slot_for_a_distinct_term(tmp_path, built):
    # An absent term forces AND to miss. Only plumbum can reach docs 12–22.
    r = run_cli("sag2zh.py", ["baseline", "SEED seed plumbum absentword"], env=built)
    assert r.returncode == 0, r.stderr
    levels = [x for x in audit_records(tmp_path / "runs") if x["stage"] == "ladder"]
    assert levels[0]["hits"] == 0
    assert levels[-1]["level"] == "L2"
    assert levels[-1]["query"] == "seed plumbum"
    assert set(levels[-1]["hit_ids"]) == {0, *range(12, 23)}


# ---------------------------------------------------------------- 多跳管道
def test_search_reports_no_expansion(tmp_path, built):
    # F9: 裁判全判 0/无种子时, CLI 显示 rounds=0, 不能只报 degraded=False
    r = run_cli("sag2zh.py", ["search", "补充说明"], env=built)
    assert r.returncode == 0, r.stderr
    assert "expand: rounds=0" in r.stdout


def test_round_robin_interleave(tmp_path, built):
    # review #1: 旧实现按词序塞 dict 再截断 → 首词 ≥10 命中时后续词全部饿死;
    # 现按「各词第 rank 名」交错。查询 "SEED 记载" 不含桥接词(否则被 qset 排除)。
    r = run_cli("sag2zh.py", ["search", "SEED 记载"], env=built)
    assert r.returncode == 0, r.stderr
    recs = audit_records(tmp_path / "runs")
    en = [x for x in recs if x["stage"] == "expand_new" and x["hop"] == 1][0]
    per_term_new = {pt["term"]: set(pt["new"]) for pt in en["per_term"]}
    new_ids = set(en["new_ids"])
    assert len(new_ids) == 10
    # 两个桥接词的候选都必须进判分池(旧实现: plumbum 侧贡献 0)
    assert new_ids & per_term_new["zorkmid"]
    assert new_ids & per_term_new["plumbum"]


def test_judge_failure_isolation(tmp_path, built):
    # review #10: 单候选裁判 500(FAILME 文档)→ 旧实现整轮降级;
    # 新实现逐候选记 jev=None 沉底, run 完整结束
    r = run_cli("sag2zh.py", ["search", "SEED 记载"], env=built)
    assert r.returncode == 0, r.stderr
    assert "degraded=False" in r.stdout
    recs = audit_records(tmp_path / "runs")
    jev = [x for x in recs if x["stage"] == "jev" and x["round"] == "hop1"][0]
    failed = [s for s in jev["scores"] if s["p"] is None]
    ok = [s for s in jev["scores"] if s["p"] is not None]
    assert len(failed) >= 1 and len(ok) >= 1
    assert all((s["err"] or "").startswith("judge_down") for s in failed)


def test_judge_full_down_degrades(tmp_path, built):
    # N-P1-2b: 裁判全败(端点全 500)→ score_pool 全败抛 JudgeDown →
    # run_sag2 except 分支重跑 ladder 返回纯 BM25(degraded=True)。
    # 旧实现无此路径测试; 若 except 分支被破坏(如改 raise 未重跑)会静默吞错。
    env = {**built, "JUDGE_BASE_URL": JUDGE_ALLFAIL_URL}
    r = run_cli("sag2zh.py", ["search", "SEED 记载"], env=env)
    assert r.returncode == 0, r.stderr
    assert "degraded=True" in r.stdout
    recs = audit_records(tmp_path / "runs")
    deg = [x for x in recs if x["stage"] == "degraded"]
    assert deg and deg[0]["mode"] == "pure_bm25"
    # 降级后返回的 top5 必须等于纯 BM25 阶梯结果(重跑 ladder 的语义)
    import re
    r2 = run_cli("sag2zh.py", ["baseline", "SEED 记载"], env=built)
    assert r2.returncode == 0, r2.stderr
    def top_ids(out, mode):
        seg = out.split(f"mode={mode}")[1]
        return [int(m.group(1)) for m in
                re.finditer(r"^\s*\d+\.\s*\[(\d+)\]", seg, re.M)][:5]
    assert top_ids(r.stdout, "search") == top_ids(r2.stdout, "baseline")


def test_judge_empty_content_degrades(tmp_path, built):
    # F2: 端点 200 但 content='' (reasoning 吃满 max_tokens) 时, 全候选 None
    # 必须降级, 不能以 degraded=False 返回纯 BM25。
    env = {**built, "JUDGE_BASE_URL": JUDGE_EMPTY_URL}
    r = run_cli("sag2zh.py", ["search", "SEED 记载"], env=env)
    assert r.returncode == 0, r.stderr
    assert "degraded=True" in r.stdout
    recs = audit_records(tmp_path / "runs")
    deg = [x for x in recs if x["stage"] == "degraded"]
    assert deg and "unscored" in deg[0]["reason"]


# ---------------------------------------------------------------- build 安全
def test_build_without_ext_keeps_index(tmp_path, built):
    # F5: 未设 EXT_PATH 时 build 必须先失败, 不能先 rmtree 旧索引再崩。
    idx = tmp_path / "index"
    assert (idx / "meta.json").exists()
    env = {**built, "TANTIVY_EXT_PATH": ""}
    r = run_cli("sag2zh.py", ["build"], env=env)
    assert r.returncode != 0
    assert "TANTIVY_EXT_PATH" in r.stderr
    assert idx.exists() and (idx / "meta.json").exists()


def test_search_tolerates_stale_corpus(tmp_path, built):
    # F5: 索引比语料新(手删 doc 0)时, search 不得 KeyError; 悬空 id 应被过滤。
    corpus_path = tmp_path / "corpus.json"
    c = json.loads(corpus_path.read_text(encoding="utf-8"))
    c["docs"] = [d for d in c["docs"] if d["id"] != 0]
    corpus_path.write_text(json.dumps(c, ensure_ascii=False), encoding="utf-8")
    r = run_cli("sag2zh.py", ["search", "SEED 记载"], env=built)
    assert r.returncode == 0, r.stderr
    assert "KeyError" not in r.stderr


# ---------------------------------------------------------------- eval.py
def test_eval_quick_no_judge(tmp_path):
    # review C6/B1: 裁判未配置 → --quick 降级冒烟必须跑通(judge=None 四处守卫)
    corpus = write_sag2zh_corpus(tmp_path)
    env = sag2zh_env(tmp_path, corpus, judge=False)
    r0 = run_cli("sag2zh.py", ["build"], env=env)
    assert r0.returncode == 0, r0.stderr
    r = run_cli("eval.py", ["--quick"], env=env)
    assert r.returncode == 0, r.stderr
    results = list((tmp_path / "runs").glob("*/results.json"))
    assert len(results) == 1
    rec = json.loads(results[0].read_text(encoding="utf-8"))["per_question"][0]
    assert rec["qid"] == "C1"
    assert rec["judge_calls"] == 0
    assert rec["sag2_degraded"] is True


def test_eval_resume_reuses_run_dir(tmp_path):
    # review B2: 旧实现 ts 每次重新生成 → 跨进程 results.exists() 永假, 续跑死代码;
    # 现默认复用 runs/ 下最近含 results.json 的目录
    corpus = write_sag2zh_corpus(tmp_path)
    env = sag2zh_env(tmp_path, corpus, judge=False)
    r0 = run_cli("sag2zh.py", ["build"], env=env)
    assert r0.returncode == 0, r0.stderr
    r1 = run_cli("eval.py", ["--quick"], env=env)
    assert r1.returncode == 0, r1.stderr
    r2 = run_cli("eval.py", ["--quick"], env=env)
    assert r2.returncode == 0, r2.stderr
    assert "(续跑)" in r2.stderr
    dirs = [d for d in (tmp_path / "runs").iterdir() if d.is_dir()]
    assert len(dirs) == 1          # 第二次运行复用同一目录, 未新建