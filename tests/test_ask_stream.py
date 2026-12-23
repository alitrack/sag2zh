"""F4(P1): /ask SSE 流式协议测试。

契约:
- 事件序 references(证据先行) → answer×N(增量) → complete(完整回执);
- references 在生成开始前到达(慢端点实测: 首事件 <1.2s, 首增量 ≥1.4s);
- 增量拼接 == complete.answer;
- 空检索: references(空) → complete(兜底话术), 无 answer 事件;
- 端点不支持 SSE(纯 JSON)时回退单增量;
- 非流式 /ask JSON 字段兼容(question/answer/citations/retrieval)。
"""
import json
import os
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from conftest import EXT, HAS_EXT, JUDGE_URL, PY, REPO, free_port, run_cli, write_sagwiki_src

pytestmark = pytest.mark.skipif(not HAS_EXT,
                                reason="TANTIVY_EXT_PATH 未设置或扩展不存在")

ANSWER_CHUNKS = ["根据《doc000》", "的相关内容，", "答案是这个。"]
FULL_ANSWER = "".join(ANSWER_CHUNKS)


class _SSEAskHandler(BaseHTTPRequestHandler):
    """OpenAI 兼容 SSE ask 端点: 逐 delta 输出 + [DONE]。
    class 属性 delay 控制"生成开始前"的延迟(证据先行断言用)。"""

    delay = 0.0

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        self.rfile.read(n)
        if self.delay:
            time.sleep(self.delay)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        for c in ANSWER_CHUNKS:
            data = json.dumps({"choices": [{"delta": {"content": c}}]})
            self.wfile.write(f"data: {data}\n\n".encode())
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def log_message(self, *a):
        pass


class _SlowSSEAskHandler(_SSEAskHandler):
    delay = 1.5


class _MessySSEAskHandler(BaseHTTPRequestHandler):
    """协议健壮性: 非 JSON data: 行、role chunk(delta 无 content)、
    EOF 不发 [DONE]——解析器应全部容忍并照常 complete。"""

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        self.rfile.read(n)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(b"data: ping\n\n")                        # 非 JSON 行
        role = json.dumps({"choices": [{"delta": {"role": "assistant"}}]})
        self.wfile.write(f"data: {role}\n\n".encode())             # role chunk
        for c in ANSWER_CHUNKS:
            data = json.dumps({"choices": [{"delta": {"content": c}}]})
            self.wfile.write(f"data: {data}\n\n".encode())
            self.wfile.flush()
        self.wfile.flush()
        # 不发 [DONE], 直接结束 → 连接关闭(EOF)终止

    def log_message(self, *a):
        pass


class _CapturingSSEAskHandler(BaseHTTPRequestHandler):
    """引用别名取证: 记录收到的 user 消息(提示词), 回一段含已知 [c1] 与
    未知 [c9] 引用的答案——一次请求同时钉死提示词侧与答案侧契约。"""

    last_prompt = None

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n))
        _CapturingSSEAskHandler.last_prompt = body["messages"][-1]["content"]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        for c in ["依据 [c1] 回答", "，另提 [c9]。"]:
            data = json.dumps({"choices": [{"delta": {"content": c}}]})
            self.wfile.write(f"data: {data}\n\n".encode())
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def log_message(self, *a):
        pass


@pytest.fixture()
def kb(tmp_path):
    src = write_sagwiki_src(tmp_path / "src")
    kbd = tmp_path / "kb"
    r = run_cli("sagwiki.py", ["build", str(kbd), str(src)])
    assert r.returncode == 0, r.stderr
    return kbd


def _start_serve(kb, port, ask_base):
    env = {**os.environ, "ASK_BASE_URL": ask_base, "ASK_MODEL": "fake-ask"}
    if HAS_EXT:
        env["TANTIVY_EXT_PATH"] = EXT
    return subprocess.Popen(
        [PY, str(REPO / "sagwiki.py"), "serve", str(kb), "--port", str(port)],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _wait_health(base, timeout_s=20):
    for _ in range(int(timeout_s / 0.25)):
        try:
            with urllib.request.urlopen(f"{base}/health", timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.25)
    pytest.fail("serve 20s 内未启动")


def _read_sse(resp):
    """解析 SSE 流为事件列表; 记录每个事件的首行到达时刻(秒, 相对流开始)。"""
    events = []
    t0 = time.time()
    cur = None
    for raw in resp:
        line = raw.decode("utf-8").rstrip("\r\n")
        if line.startswith("event: "):
            cur = {"event": line[7:], "t": time.time() - t0}
        elif line.startswith("data: ") and cur is not None:
            cur.update(json.loads(line[6:]))
            events.append(cur)
            cur = None
    return events


@pytest.fixture()
def sse_ask():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _SSEAskHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    srv.shutdown()


@pytest.fixture()
def slow_sse_ask():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _SlowSSEAskHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    srv.shutdown()


# ---------------------------------------------------------------- 协议
def test_stream_protocol(kb, sse_ask):
    port = free_port()
    proc = _start_serve(kb, port, sse_ask)
    base = f"http://127.0.0.1:{port}"
    try:
        _wait_health(base)
        q = urllib.parse.quote("SEED 记载")
        with urllib.request.urlopen(f"{base}/ask?stream=1&q={q}&k=3",
                                    timeout=60) as resp:
            assert resp.status == 200
            assert "text/event-stream" in resp.headers.get("Content-Type", "")
            events = _read_sse(resp)
        kinds = [e["event"] for e in events]
        # 事件序: references 先行 → answer×N → complete 收尾
        assert kinds[0] == "references", kinds
        assert kinds[-1] == "complete", kinds
        assert kinds.count("answer") == len(ANSWER_CHUNKS)
        first_answer = kinds.index("answer")
        assert first_answer == 1            # references 与 complete 之间全是 answer
        # references 载荷: 证据列表在生成前就完整可渲染
        refs = events[0]
        assert refs["citations"] and all(
            set(c) >= {"n", "path", "offset", "doc_id"} for c in refs["citations"])
        # 引用别名(P1): 每条 citation 带 ref 锚(c1..cN)且唯一
        assert all(c["ref"] == f"c{c['n']}" for c in refs["citations"])
        assert len({c["ref"] for c in refs["citations"]}) == len(refs["citations"])
        assert refs["retrieval"]["mode"].startswith("fast(")
        # 增量拼接 == complete.answer
        deltas = "".join(e["delta"] for e in events if e["event"] == "answer")
        assert deltas == FULL_ANSWER
        final = events[-1]
        assert final["answer"] == FULL_ANSWER
        assert final["citations"] == refs["citations"]
        assert final["retrieval"] == refs["retrieval"]
        # review(sigil) 回归: 同一 serve 连续第二个流式请求不得挂起
        # (曾漏传共享代理连接 → 每请求自开连接+LOAD → 二次 connect 雷区)
        with urllib.request.urlopen(f"{base}/ask?stream=1&q={q}&k=3",
                                    timeout=30) as resp:
            events2 = _read_sse(resp)
        assert [e["event"] for e in events2][0] == "references"
        assert events2[-1]["event"] == "complete"
        assert events2[-1]["answer"] == FULL_ANSWER
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_references_arrive_before_slow_generation(kb, slow_sse_ask):
    # F4 体验分水岭: 生成端点 1.5s 后才吐首个 delta, references 事件必须
    # 在那之前到达(检索毫秒级, 证据先行)。
    port = free_port()
    proc = _start_serve(kb, port, slow_sse_ask)
    base = f"http://127.0.0.1:{port}"
    try:
        _wait_health(base)
        q = urllib.parse.quote("SEED 记载")
        with urllib.request.urlopen(f"{base}/ask?stream=1&q={q}&k=3",
                                    timeout=60) as resp:
            events = _read_sse(resp)
        refs = [e for e in events if e["event"] == "references"][0]
        first_ans = [e for e in events if e["event"] == "answer"][0]
        assert refs["t"] < 1.2, f"references 迟到: {refs['t']:.2f}s"
        assert first_ans["t"] >= 1.4, f"首增量早于慢端点延迟: {first_ans['t']:.2f}s"
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_stream_empty_retrieval(kb, sse_ask):
    port = free_port()
    proc = _start_serve(kb, port, sse_ask)
    base = f"http://127.0.0.1:{port}"
    try:
        _wait_health(base)
        q = urllib.parse.quote("qwertyuiop zxcvbnm")
        with urllib.request.urlopen(f"{base}/ask?stream=1&q={q}&k=3",
                                    timeout=60) as resp:
            events = _read_sse(resp)
        kinds = [e["event"] for e in events]
        assert kinds == ["references", "complete"], kinds
        assert events[0]["citations"] == []
        assert events[-1]["answer"] == "知识库中没有检索到相关证据。"
        assert events[-1]["citations"] == []
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_stream_non_sse_endpoint_fallback(kb):
    # conftest 假裁判是纯 JSON 端点(无 SSE)→ 回退: 单个 answer 增量 + complete
    port = free_port()
    proc = _start_serve(kb, port, JUDGE_URL)
    base = f"http://127.0.0.1:{port}"
    try:
        _wait_health(base)
        q = urllib.parse.quote("SEED 记载")
        with urllib.request.urlopen(f"{base}/ask?stream=1&q={q}&k=3",
                                    timeout=60) as resp:
            events = _read_sse(resp)
        kinds = [e["event"] for e in events]
        assert kinds == ["references", "answer", "complete"], kinds
        final = events[-1]
        # conftest 假裁判对 ask 请求(无"候选段落:")回 "0"
        assert final["answer"] == "0"
        assert events[1]["delta"] == "0"
        assert final["citations"]
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_stream_protocol_robustness(kb):
    # role chunk(无 content)/非 JSON data: 行/EOF 无 [DONE] 全部容忍,
    # 拼接不受污染, complete 照常(EOF 即终止的语义由此钉死)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MessySSEAskHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    ask_base = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    try:
        port = free_port()
        proc = _start_serve(kb, port, ask_base)
        base = f"http://127.0.0.1:{port}"
        try:
            _wait_health(base)
            q = urllib.parse.quote("SEED 记载")
            with urllib.request.urlopen(f"{base}/ask?stream=1&q={q}&k=3",
                                        timeout=60) as resp:
                events = _read_sse(resp)
            kinds = [e["event"] for e in events]
            assert kinds == ["references"] + ["answer"] * len(ANSWER_CHUNKS) + ["complete"], kinds
            deltas = "".join(e["delta"] for e in events if e["event"] == "answer")
            assert deltas == FULL_ANSWER
            assert events[-1]["answer"] == FULL_ANSWER
        finally:
            proc.terminate()
            proc.wait(timeout=10)
    finally:
        srv.shutdown()


def test_alias_protocol(kb):
    # 引用别名(P1)两侧契约, 一次请求钉死:
    # - 提示词侧: 证据块头是 [cN] + basename, path@offset 不进模型上下文;
    # - 答案侧: 未知 [cN] 剥除(fail-closed), 已知保留为锚点;
    # - citations 侧: 每条带 ref 锚。
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _CapturingSSEAskHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    ask_base = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    try:
        port = free_port()
        proc = _start_serve(kb, port, ask_base)
        base = f"http://127.0.0.1:{port}"
        try:
            _wait_health(base)
            q = urllib.parse.quote("SEED 记载")
            with urllib.request.urlopen(f"{base}/ask?stream=1&q={q}&k=3",
                                        timeout=60) as resp:
                events = _read_sse(resp)
            prompt = _CapturingSSEAskHandler.last_prompt
            assert prompt is not None
            assert "[c1]" in prompt and "doc000.md" in prompt
            # 取证硬断言(语料无关): 偏移定位串/嵌套全路径/绝对路径前缀
            # 不进模型上下文——不依赖语料里是否含 @
            for c in events[0]["citations"]:
                assert f"@{c['offset']}" not in prompt
                if c["path"] != Path(c["path"]).name:
                    assert c["path"] not in prompt
            assert str(kb.parent) not in prompt
            final = events[-1]
            assert "[c1]" in final["answer"]         # 已知引用保留
            assert "[c9]" not in final["answer"]     # 未知引用剥除(fail-closed)
            assert final["stripped_refs"] == 1       # 剥除计数可观测
            assert events[0]["citations"][0]["ref"] == "c1"
        finally:
            proc.terminate()
            proc.wait(timeout=10)
    finally:
        srv.shutdown()


def test_nonstream_ask_unchanged(kb, sse_ask):
    # 非流式 /ask: JSON 字段兼容(question/answer/citations/retrieval)
    port = free_port()
    proc = _start_serve(kb, port, sse_ask)
    base = f"http://127.0.0.1:{port}"
    try:
        _wait_health(base)
        q = urllib.parse.quote("SEED 记载")
        with urllib.request.urlopen(f"{base}/ask?q={q}&k=3", timeout=60) as resp:
            assert resp.status == 200
            res = json.loads(resp.read())
        assert set(res) >= {"question", "answer", "citations", "retrieval"}
        assert res["answer"] == FULL_ANSWER
        assert res["question"] == "SEED 记载"
        assert res["citations"] and res["retrieval"]["n_hits"] >= 1
    finally:
        proc.terminate()
        proc.wait(timeout=10)
