"""serve 并发(P0#2)端到端测试。

ThreadingHTTPServer + _LockedCon(每次 execute 持 _DB_LOCK 且把结果物化成快照)
之后的行为契约:
- 4 并发 /deep(慢裁判 0.3s/判)墙钟 ≈ 单发——判分 HTTP 在锁外, 请求间真并发,
  不互相饿死(PRD A2);
- 慢 /deep 进行中, /search 毫秒级返回不被阻塞(旧单线程 HTTPServer 下 search
  要排队等 deep 整轮判分——这是本改动的核心回归断言);
- 既有 serve 行为(token 鉴权/400/锁报错)不回归, 由 test_sagwiki_cli 覆盖。
"""
import json
import os
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from conftest import EXT, HAS_EXT, PY, REPO, free_port, run_cli, write_sagwiki_src

pytestmark = pytest.mark.skipif(not HAS_EXT,
                                reason="TANTIVY_EXT_PATH 未设置或扩展不存在")


class _SlowJudgeHandler(BaseHTTPRequestHandler):
    """conftest 假裁判语义(SEED→1 其余→0, 只解析「候选段落:」段) + 每请求
    0.3s 延迟, 用于把 deep 的判分期拉长到可观测的秒级。"""

    delay = 0.3

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n))
        content = body["messages"][-1]["content"]
        passage = ""
        if "候选段落:" in content:
            passage = content.split("候选段落:", 1)[1]
            for marker in ("\n\n已选上下文:", "\n\n请判断", "\n\n请输出"):
                if marker in passage:
                    passage = passage.split(marker, 1)[0]
                    break
        time.sleep(self.delay)
        ans = "1" if "SEED" in passage else "0"
        out = json.dumps({"choices": [{"message": {"content": ans}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


@pytest.fixture()
def kb(tmp_path):
    src = write_sagwiki_src(tmp_path / "src")
    kbd = tmp_path / "kb"
    r = run_cli("sagwiki.py", ["build", str(kbd), str(src)])
    assert r.returncode == 0, r.stderr
    return kbd


@pytest.fixture()
def slow_judge():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _SlowJudgeHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    srv.shutdown()


def _start_serve(kb, port, judge_url):
    env = {**os.environ, "JUDGE_BASE_URL": judge_url, "JUDGE_MODEL": "slow-judge"}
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


def _get(base, path, timeout=120):
    with urllib.request.urlopen(f"{base}{path}", timeout=timeout) as resp:
        return resp.status, json.loads(resp.read())


# ---------------------------------------------------------------- A2 并发
def test_concurrent_deeps_are_parallel(kb, slow_judge):
    # PRD A2: 4 并发 deep 全部完成且不互相饿死——判分 HTTP 在 DB 锁外,
    # 墙钟应远小于 4×单发(被串行时 t4 ≈ 4*t1)
    port = free_port()
    proc = _start_serve(kb, port, slow_judge)
    base = f"http://127.0.0.1:{port}"
    try:
        _wait_health(base)
        q = urllib.parse.quote("SEED 记载")
        t0 = time.time()
        status, res = _get(base, f"/deep?q={q}&k=3")
        t1 = time.time() - t0
        assert status == 200 and res["results"], res

        out = {}
        def one(i):
            out[i] = _get(base, f"/deep?q={q}&k=3")
        t0 = time.time()
        ts = [threading.Thread(target=one, args=(i,)) for i in range(4)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        t4 = time.time() - t0
        print(f"\n[a2] single={t1:.2f}s  4-way={t4:.2f}s  "
              f"speedup={4 * t1 / t4:.1f}x (serial would be 4x)")
        assert all(out[i][0] == 200 and out[i][1]["results"] for i in out), out
        assert t4 < 2.5 * t1, f"4 并发未真并发: 单发 {t1:.1f}s, 4 发 {t4:.1f}s"
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_search_fast_while_deep_in_flight(kb, slow_judge):
    # 核心 UX 断言: 慢 deep 判分期, fast search 毫秒级返回。
    # 旧单线程 HTTPServer: search 排在 deep 后面, 要等整轮判分(秒级)。
    port = free_port()
    proc = _start_serve(kb, port, slow_judge)
    base = f"http://127.0.0.1:{port}"
    try:
        _wait_health(base)
        done = threading.Event()
        def run_deep():
            try:
                _get(base, f"/deep?q={urllib.parse.quote('SEED 记载')}&k=3")
            finally:
                done.set()
        threading.Thread(target=run_deep, daemon=True).start()
        time.sleep(1.0)          # deep 已进入判分期(HTTP 阶段)
        lat = []
        for _ in range(3):
            t0 = time.time()
            s, r = _get(base, "/search?q=zorkmid&k=3", timeout=5)
            lat.append(time.time() - t0)
            assert s == 200 and r["results"]
        assert max(lat) < 3.0, f"search 被 deep 饿死: {lat}"
        assert done.wait(timeout=120)
    finally:
        proc.terminate()
        proc.wait(timeout=10)
