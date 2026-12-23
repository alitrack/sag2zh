#!/usr/bin/env python3
"""sagwiki MCP server (P2): 把 sagwiki serve 的 HTTP 接口包装成 stdio MCP 工具。

任意 MCP 客户端(Claude Desktop / Cursor / mcporter / 自研 agent, 含 WeKnora 式
工具编排)可直接调用本地知识库的检索与问答。零第三方依赖(stdlib only)——
MCP stdio 传输 = 换行分隔的 JSON-RPC 2.0; 关闭 stdin(EOF)即退出。

环境变量:
  SAGWIKI_URL    serve 地址(默认 http://127.0.0.1:8770)
  SAGWIKI_TOKEN  可选 Bearer token(serve 以 SAGWIKI_TOKEN 鉴权时必填)

客户端配置示例(mcpServers):
  {"sagwiki": {"command": "python3",
               "args": ["/path/to/sagwiki_mcp.py"],
               "env": {"SAGWIKI_URL": "http://127.0.0.1:8770"}}}

工具:
  sagwiki_health  存活/版本探测(无模型)
  sagwiki_search  快速 BM25 检索(零模型, 毫秒级), 返回 path@offset + 摘录
  sagwiki_deep    SAG2 多跳深检索(JEV 裁判), 返回结果 + 裁判摘要
  sagwiki_ask     RAG 问答(LLM 作答), 返回答案 + [cN] 引用表
"""

import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

SAGWIKI_URL = os.environ.get("SAGWIKI_URL", "http://127.0.0.1:8770").strip("/")
SAGWIKI_TOKEN = os.environ.get("SAGWIKI_TOKEN", "").strip()
VERSION = "0.1.0"

# 协议版本协商: 客户端请求的版本在支持集内则回显, 否则回最新支持版。
# 维护注: MCP 出新协议版本时需人工同步本表(review 备注, 防静默陈旧)。
KNOWN_VERSIONS = ("2024-11-05", "2025-03-26", "2025-06-18")

# 直连不走代理(本机 serve; 环境代理会劫持 127.0.0.1 的极端配置下也稳)
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

_TIMEOUT_SEARCH = 30
_TIMEOUT_DEEP = 300
_TIMEOUT_ASK = 300

TOOLS = [
    {
        "name": "sagwiki_health",
        "description": "探测 sagwiki serve 存活状态与库规模(不调用任何模型)。",
        "inputSchema": {"type": "object", "properties": {},
                        "additionalProperties": False},
    },
    {
        "name": "sagwiki_search",
        "description": ("快速 BM25 检索本地知识库(零模型调用, 毫秒级)。"
                        "适合先看库里有什么再决定是否深检索/问答。"
                        "返回命中列表: rank/path@offset/score/正文摘录。"),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "检索词(中英混合均可)"},
                "k": {"type": "integer", "default": 5,
                      "description": "返回条数(1-20)"},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "sagwiki_deep",
        "description": ("SAG2 多跳深检索: BM25 阶梯 + JEV 裁判逐候选判分 + 扩展词"
                        "多跳。适合复合/多跳问题; 比快速检索慢(需要裁判模型)。"
                        "返回终排结果与裁判/扩展摘要。"),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "问题(可为复合多跳)"},
                "k": {"type": "integer", "default": 5,
                      "description": "返回条数(1-20)"},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "sagwiki_ask",
        "description": ("RAG 问答: 检索证据段后由 LLM 只依据证据作答, 答案带 [cN] "
                        "引用别名, 引用表给出 path@offset 可定位原文。"
                        "证据不足时如实说明, 不臆造。"),
        "inputSchema": {
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "问题"},
                "k": {"type": "integer", "default": 6,
                      "description": "证据段条数(1-12)"},
            },
            "required": ["question"],
            "additionalProperties": False,
        },
    },
]


def _http(path: str, timeout: int) -> dict:
    headers = {"Accept": "application/json"}
    if SAGWIKI_TOKEN:
        headers["Authorization"] = f"Bearer {SAGWIKI_TOKEN}"
    req = urllib.request.Request(SAGWIKI_URL + path, headers=headers)
    with _OPENER.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _clip(s: str, n: int = 120) -> str:
    s = " ".join(s.split())
    return s if len(s) <= n else s[:n] + "…"


def _tool_health(_args) -> str:
    h = _http("/health", _TIMEOUT_SEARCH)
    return (f"status=ok kb={h.get('kb')} n_chunks={h.get('n_chunks')} "
            f"index_mode={h.get('index_mode')} built_at={h.get('built_at')}")


def _tool_search(args) -> str:
    q = urllib.parse.quote(args["query"])
    k = max(1, min(20, int(args.get("k", 5) or 5)))
    r = _http(f"/search?q={q}&k={k}", _TIMEOUT_SEARCH)
    mode = r.get("mode", "")
    lines = [f"[{mode}] hits={len(r.get('results', []))}"]
    for i, h in enumerate(r.get("results", []), 1):
        lines.append(f"{i}. {h['path']}@{h['offset']} score={h.get('score'):.3f} "
                     f"{_clip(h.get('text', ''))}")
    return "\n".join(lines) if len(lines) > 1 else f"[{mode}] 0 hits"


def _tool_deep(args) -> str:
    q = urllib.parse.quote(args["query"])
    k = max(1, min(20, int(args.get("k", 5) or 5)))
    r = _http(f"/deep?q={q}&k={k}", _TIMEOUT_DEEP)
    j = r.get("judge") or {}
    lines = [f"[{r.get('mode', '')}] degraded={r.get('degraded')} "
             f"expansion_rounds={r.get('expansion_rounds')} "
             f"judge_calls={j.get('calls', '-')}/err={j.get('errors', '-')}"]
    for i, h in enumerate(r.get("results", []), 1):
        jev = h.get("jev")
        jev_s = f"jev={jev}" if jev is not None else "jev=None"
        lines.append(f"{i}. {h['path']}@{h['offset']} {jev_s} {_clip(h.get('text', ''))}")
    return "\n".join(lines) if len(lines) > 1 else f"[{r.get('mode', '')}] 0 results"


def _tool_ask(args) -> str:
    q = urllib.parse.quote(args["question"])
    k = max(1, min(12, int(args.get("k", 6) or 6)))
    r = _http(f"/ask?q={q}&k={k}", _TIMEOUT_ASK)
    lines = [r.get("answer", "")]
    cites = r.get("citations") or []
    if cites:
        lines.append("引用:")
        for c in cites:
            lines.append(f"  [c{c.get('n')}] {c['path']}@{c['offset']}")
    return "\n".join(lines)


_TOOL_FUNCS = {
    "sagwiki_health": _tool_health,
    "sagwiki_search": _tool_search,
    "sagwiki_deep": _tool_deep,
    "sagwiki_ask": _tool_ask,
}


def _result(msg_id, result):
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def _error(msg_id, code, message):
    return {"jsonrpc": "2.0", "id": msg_id,
            "error": {"code": code, "message": message}}


def _handle(msg) -> dict | None:
    method = msg.get("method")
    msg_id = msg.get("id")
    if method is None:
        return None  # 对我方(从不发起)请求的响应 — 忽略
    if msg_id is None:
        return None  # 通知(如 notifications/initialized) — 无响应
    params = msg.get("params")
    if not isinstance(params, dict):
        params = {}   # 非法 params(list/str)一律当空对象, 不让 .get 裸抛
    if method == "initialize":
        ver = params.get("protocolVersion", "")
        return _result(msg_id, {
            "protocolVersion": ver if ver in KNOWN_VERSIONS else KNOWN_VERSIONS[-1],
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "sagwiki", "title": "sagwiki 本地知识库",
                           "version": VERSION},
            "instructions": "本地知识库(DuckDB+tantivy)检索与问答: "
                            "先 sagwiki_search 探库(毫秒级), 复合问题用 "
                            "sagwiki_deep, 要答案用 sagwiki_ask(带可定位引用)。",
        })
    if method == "ping":
        return _result(msg_id, {})
    if method == "tools/list":
        return _result(msg_id, {"tools": TOOLS})
    if method == "tools/call":
        name = params.get("name", "")
        fn = _TOOL_FUNCS.get(name)
        if fn is None:
            return _error(msg_id, -32602, f"unknown tool: {name}")
        args = params.get("arguments") or {}
        try:
            text = fn(args)
            return _result(msg_id, {"content": [{"type": "text", "text": text}],
                                    "isError": False})
        except urllib.error.URLError as e:
            reason = getattr(e, "reason", e)
            return _result(msg_id, {
                "content": [{"type": "text",
                             "text": f"sagwiki serve 不可达({SAGWIKI_URL}): {reason}。"
                                     "先启动: python3 sagwiki.py serve <kb>"}],
                "isError": True})
        except Exception as e:  # noqa: BLE001 — 工具级失败走 in-band isError
            return _result(msg_id, {
                "content": [{"type": "text",
                             "text": f"{type(e).__name__}: {e}"}],
                "isError": True})
    return _error(msg_id, -32601, f"method not found: {method}")


def main() -> int:
    # stdout 只走协议输出; 意外 traceback 不污染流(stderr 保留给排查)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            out = _error(None, -32700, "parse error")
        else:
            try:
                out = _handle(msg) if isinstance(msg, dict) else \
                    _error(None, -32600, "invalid request")
            except Exception as e:  # noqa: BLE001 — 兜底: 任何意外异常都
                # 转成协议错误而不是让 traceback 打死 stdio 循环(帧被破坏)
                out = _error(msg.get("id") if isinstance(msg, dict) else None,
                             -32603, f"internal error: {type(e).__name__}")
        if out is not None:
            sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    return 0            # stdin 关闭(EOF) = 客户端要求的关机语义


if __name__ == "__main__":
    sys.exit(main())
