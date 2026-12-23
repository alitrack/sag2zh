"""P2 listwise 批判端到端测试。

背景: deep 的裁判调用原为逐条(每候选一次 HTTP); 现在 wiki 侧 Judge.score_many
覆写为批量——JUDGE_BATCH(默认 8)个候选一批一次调用, 请求数 ≈ ceil(N/B);
任何失败(网络/5xx/不可解析/长度不符)整批回退父类逐条, 毒候选隔离与
JudgeDown 降级语义不变。JUDGE_LISTWISE=0 回旧逐条口径(该口径的跨子问累加
不变量由 test_sagwiki_cli.test_deep_subq_judge_stats_accumulated 锁定)。

覆盖:
- 干净语料: calls 精确 == Σ ceil(n/B), 显著少于逐条口径;
- JUDGE_BATCH 环境变量生效;
- 毒候选(FAILME): 批 500 → 整批回退逐条 → n_err 隔离语义与既有测试一致;
- 畸形数组(长度少一/超范围/非裸 JSON) → 整批回退, 分数仍正确, 计数含
  「失败的 200 批 + 逐条兜底」;
- 行为连续: top 命中 doc000(SEED 段) 不变。

计数口径: audit jev 记录是候选级(n/n_err); judge.calls 是请求级——
200 的批调用计 1(即使解析失败), 逐条回退按次计; 从审计可精确重建两种口径。
"""
import json
import math
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from conftest import HAS_EXT, run_cli, write_sagwiki_src

pytestmark = pytest.mark.skipif(not HAS_EXT,
                                reason="TANTIVY_EXT_PATH 未设置或扩展不存在")

BATCH = 8


def _kb(tmp_path, failme):
    src = tmp_path / "src"
    write_sagwiki_src(src, failme=failme)
    kbd = tmp_path / "kb"
    r = run_cli("sagwiki.py", ["build", str(kbd), str(src)])
    assert r.returncode == 0, r.stderr
    return kbd


@pytest.fixture()
def kb_clean(tmp_path):
    # failme=False: 无 FAILME 段 → 无批失败 → 计数确定性
    return _kb(tmp_path, failme=False)


@pytest.fixture()
def kb_poison(tmp_path):
    # 默认语料: doc001-003 带 FAILME 前缀(hop1 扩展词 zorkmid 会带进候选)
    return _kb(tmp_path, failme=True)


def _jev_records(kb):
    out = []
    for d in (kb / "runs").iterdir():
        if not d.is_dir():
            continue
        for line in (d / "audit.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("stage") == "jev":
                    out.append(rec)
    return out


def _pointwise_calls(kb):
    return sum(rec["n"] - rec.get("n_err", 0) for rec in _jev_records(kb))


def test_listwise_call_accounting(kb_clean):
    # 干净语料: 批全成功 → calls == Σ ceil(n/8) < 逐条口径
    r = run_cli("sagwiki.py", ["deep", str(kb_clean), "SEED 记载", "--json"])
    assert r.returncode == 0, r.stderr
    res = json.loads(r.stdout)
    recs = _jev_records(kb_clean)
    assert recs, "无 jev 审计, 测试前提不成立"
    expected = sum(math.ceil(rec["n"] / BATCH) for rec in recs)
    assert res["judge"]["calls"] == expected
    assert expected < _pointwise_calls(kb_clean), "listwise 请求数应少于逐条"
    # 行为连续: SEED 段(doc000, chunk_id=1) 仍排首
    assert res["results"][0]["doc_id"] == 1


def test_listwise_batch_size_env(tmp_path):
    # JUDGE_BATCH=2: 批切分生效, 计数随批大小变化
    kbd = _kb(tmp_path, failme=False)
    r = run_cli("sagwiki.py", ["deep", str(kbd), "SEED 记载", "--json"],
                env={"JUDGE_BATCH": "2"})
    assert r.returncode == 0, r.stderr
    res = json.loads(r.stdout)
    recs = _jev_records(kbd)
    expected = sum(math.ceil(rec["n"] / 2) for rec in recs)
    assert res["judge"]["calls"] == expected


def test_poison_candidate_batch_fallback(kb_poison):
    # FAILME 段: 所在批 500 → 整批回退逐条 → 该候选 jev=None(隔离),
    # 整轮非降级, top 命中不变(与 test_deep_failure_isolation 同语义)
    r = run_cli("sagwiki.py", ["deep", str(kb_poison), "SEED 记载", "--json"])
    assert r.returncode == 0, r.stderr
    res = json.loads(r.stdout)
    assert res["mode"] == "deep(sag2)"
    recs = _jev_records(kb_poison)
    assert any(rec.get("n_err", 0) >= 1 for rec in recs)
    assert res["results"][0]["doc_id"] == 1
    # 批失败计入 errors(请求级), 至少 1
    assert res["judge"]["errors"] >= 1


class _RogueListwiseHandler(BaseHTTPRequestHandler):
    """listwise 请求回畸形数组; pointwise 请求正常打分(SEED→1, 其余→0)——
    专门钉死「整批回退后分数仍由逐条兜底正确产生」。"""

    mode = "short"   # short=长度少一 | range=超范围 | strnum=字符串数字 | wrap=非裸 JSON

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n))
        sys_prompt = body["messages"][0].get("content", "")
        content = body["messages"][-1]["content"]
        if "JSON 数组" in sys_prompt:
            segs = re.split(r"(?m)^\[\d+\] ", content)[1:]
            segs = [re.split(r"\n\n(已选上下文:|共 \d+ 个候选段落)", s)[0]
                    for s in segs]
            scores = [1 if "SEED" in p else 0 for p in segs]
            if _RogueListwiseHandler.mode == "short":
                ans = json.dumps(scores[:-1])
            elif _RogueListwiseHandler.mode == "range":
                ans = json.dumps([1.5] + scores[1:])
            elif _RogueListwiseHandler.mode == "strnum":
                ans = json.dumps([str(s) for s in scores])   # 字符串数字→非裸数字
            else:
                ans = "判断结果: " + json.dumps(scores)
        else:
            passage = content.split("候选段落:", 1)[1]
            for marker in ("\n\n已选上下文:", "\n\n请输出"):
                if marker in passage:
                    passage = passage.split(marker, 1)[0]
                    break
            ans = "1" if "SEED" in passage else "0"
        out = json.dumps({"choices": [{"message": {"content": ans}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


@pytest.mark.parametrize("rogue_mode", ["short", "range", "strnum", "wrap"])
def test_malformed_listwise_falls_back(tmp_path, kb_clean, rogue_mode):
    # 畸形数组 → 整批回退逐条; 分数仍正确; 计数 = 失败的 200 批 + 逐条成功
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _RogueListwiseHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        _RogueListwiseHandler.mode = rogue_mode
        r = run_cli(
            "sagwiki.py", ["deep", str(kb_clean), "SEED 记载", "--json"],
            env={"JUDGE_BASE_URL":
                 f"http://127.0.0.1:{srv.server_address[1]}/v1"})
        assert r.returncode == 0, r.stderr
        res = json.loads(r.stdout)
        # 逐条兜底产出的分数照常驱动终排: SEED 段排首
        assert res["results"][0]["doc_id"] == 1
        # 计数: 每批先 200(计 1)再回退逐条(成功各计 1)
        recs = _jev_records(kb_clean)
        expected = (sum(math.ceil(rec["n"] / BATCH) for rec in recs)
                    + _pointwise_calls(kb_clean))
        assert res["judge"]["calls"] == expected
    finally:
        srv.shutdown()


def test_listwise_subq_accumulation(kb_clean):
    # N-P1-1 不变量在 listwise 模式下的等价覆盖(pointwise 口径由
    # test_sagwiki_cli.test_deep_subq_judge_stats_accumulated 锁定):
    # 4 子问各建独立 Judge → 顶层 calls 必须累加全体子问的批调用量
    # (≥ 子问数; 若只取首子问则 calls 会停在 1-2)。
    q = "SEED 记载，zorkmid，plumbum，补充说明"   # split_subquestions → 4 子问
    r = run_cli("sagwiki.py", ["deep", str(kb_clean), q, "--k", "5", "--json"])
    assert r.returncode == 0, r.stderr
    res = json.loads(r.stdout)
    assert res["mode"].startswith("deep(sag2,subq")
    assert len(res["sub_questions"]) == 4
    assert res["judge"]["calls"] >= 4, \
        f"judge.calls={res['judge']['calls']} < 4 子问, 疑似只累加了首子问"


def test_interfering_markers_stay_correct(tmp_path):
    # 候选正文含行首 "[N] " 引用样式行 → 假裁判切段多切出干扰段 →
    # 数组长度不符 → 整批回退逐条 → 分数仍由 pointwise 兜底正确(fail-closed)。
    # (真实模型没有此解析面, 这里钉的是防御性行为: 干扰不导致错分。)
    src = tmp_path / "src"
    write_sagwiki_src(src, failme=False)
    (src / "doc900.md").write_text(
        "# doc900\n\nSEED 记载 补充段。\n[2] 引用样式行, 干扰切段。\n",
        encoding="utf-8")
    kbd = tmp_path / "kb"
    r = run_cli("sagwiki.py", ["build", str(kbd), str(src)])
    assert r.returncode == 0, r.stderr
    r = run_cli("sagwiki.py", ["deep", str(kbd), "SEED 记载", "--json"])
    assert r.returncode == 0, r.stderr
    res = json.loads(r.stdout)
    # doc900 自身含 "SEED 记载"(BM25 可高于 doc000): 断言钉的是「干扰行
    # 不导致错分」——居首者必须是含 SEED 的正常文档, 而非任何垃圾块
    assert res["results"][0]["doc_id"] in (1, 121)   # doc000 或 doc900
    assert _jev_records(kbd), "无 jev 审计, 测试前提不成立"
