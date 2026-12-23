"""P2 MCP 包装端到端测试: sagwiki_mcp.py(stdio JSON-RPC 2.0) → sagwiki serve。

覆盖:
- initialize 握手: 能力协商(tools)、serverInfo、协议版本回显/未知版本回最新;
- tools/list: 4 工具 + inputSchema(search/ask 必填参数);
- tools/call 三条真实链路: search(零模型)/deep(裁判)/ask(作答端点) 全部
  打到真实 serve 进程;
- 工具级失败 in-band isError(serve 不可达); 未知工具 -32602;
  未知方法 -32601; 畸形 JSON -32700; 通知无响应;
- stdin EOF → 进程退出(stdio 关机语义)。

MCP stdio 传输 = 换行分隔 JSON-RPC; 子进程驱动与 conftest 架构约束一致。
"""
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from conftest import HAS_EXT, EXT, free_port, run_cli, write_sagwiki_src

pytestmark = pytest.mark.skipif(not HAS_EXT,
                                reason="TANTIVY_EXT_PATH 未设置或扩展不存在")

PY = sys.executable
REPO = Path(__file__).resolve().parent.parent
MCP = REPO / "sagwiki_mcp.py"


class _AskJSONHandler(BaseHTTPRequestHandler):
    """OpenAI 兼容 JSON 作答端点(非 SSE——serve 会回退单增量)。"""

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        self.rfile.read(n)
        out = json.dumps({"choices": [{"message": {
            "content": "依据 [c1] 回答: SEED 记载 zorkmid。"}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


@pytest.fixture()
def kb(tmp_path):
    src = tmp_path / "src"
    write_sagwiki_src(src)
    kbd = tmp_path / "kb"
    r = run_cli("sagwiki.py", ["build", str(kbd), str(src)])
    assert r.returncode == 0, r.stderr
    return kbd


@pytest.fixture()
def serve_env(kb):
    ask_srv = ThreadingHTTPServer(("127.0.0.1", 0), _AskJSONHandler)
    threading.Thread(target=ask_srv.serve_forever, daemon=True).start()
    port = free_port()
    env = {**os.environ,
           "TANTIVY_EXT_PATH": EXT,
           "ASK_BASE_URL": f"http://127.0.0.1:{ask_srv.server_address[1]}/v1",
           "ASK_MODEL": "fake-ask"}
    proc = subprocess.Popen(
        [PY, str(REPO / "sagwiki.py"), "serve", str(kb), "--port", str(port)],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    for _ in range(80):
        try:
            with urllib.request.urlopen(f"{base}/health", timeout=2) as resp:
                if resp.status == 200:
                    break
        except Exception:
            time.sleep(0.25)
    else:
        pytest.fail("serve 20s 内未启动")
    try:
        yield {**env, "SAGWIKI_URL": base}
    finally:
        proc.terminate()
        proc.wait(timeout=10)
        ask_srv.shutdown()


def _mcp(env, lines):
    """跑一遍 MCP 子进程: 逐行喂 JSON-RPC, 关 stdin(EOF), 收全部输出行。"""
    p = subprocess.Popen([PY, str(MCP)], env=env,
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True)
    out, err = p.communicate("\n".join(lines) + "\n", timeout=120)
    assert p.returncode == 0, err
    return [json.loads(x) for x in out.splitlines() if x.strip()]


def _req(msg_id, method, params=None):
    m = {"jsonrpc": "2.0", "id": msg_id, "method": method}
    if params is not None:
        m["params"] = params
    return json.dumps(m)


def test_initialize_handshake(serve_env):
    for ver, expect in [("2024-11-05", "2024-11-05"),
                        ("2025-06-18", "2025-06-18"),
                        ("1999-01-01", "2025-06-18")]:
        rs = _mcp(serve_env, [_req(1, "initialize", {
            "protocolVersion": ver,
            "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}),
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})])
        assert len(rs) == 1, "通知不应产生响应"
        r = rs[0]["result"]
        assert r["protocolVersion"] == expect
        assert "tools" in r["capabilities"]
        assert r["serverInfo"]["name"] == "sagwiki"


def test_tools_list(serve_env):
    rs = _mcp(serve_env, [_req(2, "tools/list")])
    tools = rs[0]["result"]["tools"]
    names = {t["name"] for t in tools}
    assert names == {"sagwiki_health", "sagwiki_search", "sagwiki_deep",
                     "sagwiki_ask"}
    for t in tools:
        assert t["inputSchema"]["type"] == "object"
    by = {t["name"]: t for t in tools}
    assert by["sagwiki_search"]["inputSchema"]["required"] == ["query"]
    assert by["sagwiki_ask"]["inputSchema"]["required"] == ["question"]


def test_call_search_and_health(serve_env):
    rs = _mcp(serve_env, [
        _req(3, "tools/call", {"name": "sagwiki_health", "arguments": {}}),
        _req(4, "tools/call", {"name": "sagwiki_search",
                               "arguments": {"query": "SEED 记载", "k": 3}})])
    assert rs[0]["result"]["isError"] is False
    assert "n_chunks" in rs[0]["result"]["content"][0]["text"]
    assert "doc000" in rs[1]["result"]["content"][0]["text"]
    assert "score=" in rs[1]["result"]["content"][0]["text"]


def test_call_deep(serve_env):
    rs = _mcp(serve_env, [_req(5, "tools/call", {
        "name": "sagwiki_deep", "arguments": {"query": "SEED 记载", "k": 3}})])
    text = rs[0]["result"]["content"][0]["text"]
    assert rs[0]["result"]["isError"] is False
    assert "doc000" in text


def test_call_ask(serve_env):
    rs = _mcp(serve_env, [_req(6, "tools/call", {
        "name": "sagwiki_ask", "arguments": {"question": "SEED 记载", "k": 3}})])
    text = rs[0]["result"]["content"][0]["text"]
    assert rs[0]["result"]["isError"] is False
    assert "[c1]" in text
    assert "doc000.md@" in text            # 引用表可定位


def test_tool_unreachable_is_inband_error(kb):
    # serve 未启动 → 工具级失败走 in-band isError(非协议错误)
    rs = _mcp({"SAGWIKI_URL": "http://127.0.0.1:1", "PATH": os.environ["PATH"]},
              [_req(7, "tools/call", {"name": "sagwiki_search",
                                      "arguments": {"query": "x"}})])
    r = rs[0]["result"]
    assert r["isError"] is True
    assert "不可达" in r["content"][0]["text"]


def test_call_missing_args_is_inband(serve_env):
    # inputSchema 缺必填/类型错 → 工具级 in-band isError(不是协议错误),
    # 且 stdio 循环存活(后续请求照常应答)
    rs = _mcp(serve_env, [
        _req(11, "tools/call", {"name": "sagwiki_search", "arguments": {}}),
        _req(12, "tools/call", {"name": "sagwiki_search",
                                "arguments": {"query": "SEED", "k": "abc"}}),
        _req(13, "tools/call", {"name": "sagwiki_search",
                                "params_is_not_dict": True,
                                "arguments": {"query": "SEED 记载", "k": 2}}),
    ])
    assert rs[0]["result"]["isError"] is True            # 缺 query → KeyError 捕获
    assert rs[1]["result"]["isError"] is True            # k="abc" → ValueError 捕获
    assert rs[2]["result"]["isError"] is False           # 循环仍活: 正常调用成功
    assert "doc000" in rs[2]["result"]["content"][0]["text"]


def test_params_non_dict_no_crash(serve_env):
    # params 为 list(非法形态) → 当空对象处理而非 AttributeError 打死循环
    rs = _mcp(serve_env, [
        json.dumps({"jsonrpc": "2.0", "id": 14, "method": "tools/list",
                    "params": [1, 2]}),
        _req(15, "ping"),
    ])
    assert "tools" in rs[0]["result"]                    # tools/list 照常应答
    assert rs[1]["result"] == {}


def test_protocol_errors(serve_env):
    rs = _mcp(serve_env, [
        "not json at all",                                   # -32700
        _req(8, "no/such/method"),                            # -32601
        _req(9, "tools/call", {"name": "no_such_tool",
                               "arguments": {}}),             # -32602
    ])
    assert rs[0]["id"] is None and rs[0]["error"]["code"] == -32700
    assert rs[1]["error"]["code"] == -32601
    assert rs[2]["error"]["code"] == -32602
    assert "no_such_tool" in rs[2]["error"]["message"]


def test_ping_and_eof_exit(serve_env):
    rs = _mcp(serve_env, [_req(10, "ping")])
    assert rs[0]["result"] == {}
