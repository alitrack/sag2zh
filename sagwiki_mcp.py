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
  sagwiki_get     按会话 ID 回读命中段落
  sagwiki_health  存活/版本探测(无模型)
  sagwiki_search  快速 BM25 检索(零模型, 毫秒级), 返回 path@offset + 摘录
  sagwiki_deep    SAG2 多跳深检索(JEV 裁判), 返回结果 + 裁判摘要
  sagwiki_ask     RAG 问答(LLM 作答), 返回答案 + [cN] 引用表
"""

import hashlib
import json
import os
import secrets
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict

SAGWIKI_URL = os.environ.get("SAGWIKI_URL", "http://127.0.0.1:8770").strip("/")
SAGWIKI_TOKEN = os.environ.get("SAGWIKI_TOKEN", "").strip()
VERSION = "0.2.0"

# 协议版本协商: 客户端请求的版本在支持集内则回显, 否则回最新支持版。
# 维护注: MCP 出新协议版本时需人工同步本表(review 备注, 防静默陈旧)。
KNOWN_VERSIONS = ("2024-11-05", "2025-03-26", "2025-06-18")

# 直连不走代理(本机 serve; 环境代理会劫持 127.0.0.1 的极端配置下也稳)
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

_TIMEOUT_SEARCH = 30
_TIMEOUT_DEEP = 300
_TIMEOUT_ASK = 300

_snapshots = OrderedDict()

TOOLS = [
    {
        "name": "sagwiki_get",
        "description": "用同会话 search/deep 的 evidence_id 回读命中时完整抽取段，偏移基于抽取正文。",
        "inputSchema": {"type": "object", "additionalProperties": False,
                        "properties": {"evidence_id": {"type": "string"}},
                        "required": ["evidence_id"]},
    },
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


def _tool_get(args):
    if not isinstance(args, dict) or set(args) != {"evidence_id"}:
        raise ValueError("仅接受 evidence_id")
    key = args["evidence_id"]
    if not isinstance(key, str) or key not in _snapshots:
        raise ValueError("证据 ID 无效或已过期，请在当前会话重新检索")
    data = _snapshots[key]
    return json.dumps(data, ensure_ascii=False), data


def _tool_health(_args) -> str:
    h = _http("/health", _TIMEOUT_SEARCH)
    return (f"status=ok kb={h.get('kb')} n_chunks={h.get('n_chunks')} "
            f"index_mode={h.get('index_mode')} built_at={h.get('built_at')}")


def _retrieve(args, deep=False):
    query = args["query"]
    k = max(1, min(20, int(args.get("k", 5) or 5)))
    endpoint = "/deep" if deep else "/search"
    r = _http(f"{endpoint}?q={urllib.parse.quote(query)}&k={k}",
              _TIMEOUT_DEEP if deep else _TIMEOUT_SEARCH)
    rows = r["results"]
    if len(rows) > k:
        raise ValueError("上游返回条数超出请求范围")
    summary = {"mode": r.get("mode", ""), "results": []}
    header = f"[{summary['mode']}] hits={len(rows)}"
    if deep:
        j = r.get("judge") or {}
        summary.update(degraded=r.get("degraded"), expansion_rounds=r.get("expansion_rounds"))
        header += (f" degraded={r.get('degraded')} expansion_rounds={r.get('expansion_rounds')} "
                   f"judge_calls={j.get('calls', '-')}/err={j.get('errors', '-')}")
    lines = [header]
    pending = {}
    for i, row in enumerate(rows, 1):
        text = row["text"]
        if not isinstance(text, str) or len(text) > 4096:
            raise ValueError("无效证据或单段超过 4096 字符，整批拒收")
        pos = text.find(query)
        start = max(0, min(pos - max(0, 120 - len(query)) // 2, len(text) - 120))
        excerpt = text[start:start + 120]
        key = secrets.token_urlsafe(24)
        loc = {"evidence_id": key, "path": row["path"], "offset": row["offset"],
               "offset_basis": "extracted_text", "length": len(text)}
        pending[key] = {**loc, "text": text, "sha256": hashlib.sha256(text.encode()).hexdigest()}
        metrics = {f: row[f] for f in ("score", "jev", "bm25", "hop") if f in row}
        clipped = len(text) > len(excerpt)
        summary["results"].append({**loc, **metrics, "excerpt": excerpt,
                                   "excerpt_start": start, "truncated": clipped})
        score = f"jev={row.get('jev')}" if deep else f"score={row['score']:.3f}"
        flag = "[截短] " if clipped else ""
        lines.append(f"{i}. {row['path']}@{row['offset']} {score} evidence_id={key} {flag}{excerpt}")
    _snapshots.update(pending)
    while len(_snapshots) > 128:
        _snapshots.popitem(last=False)
    return "\n".join(lines), summary


def _tool_deep(args):
    return _retrieve(args, deep=True)


def _tool_ask(args):
    q = urllib.parse.quote(args["question"])
    k = max(1, min(12, int(args.get("k", 6) or 6)))
    r = _http(f"/ask?q={q}&k={k}", _TIMEOUT_ASK)
    lines = [r.get("answer", "")]
    cites = r.get("citations") or []
    if cites:
        lines.append("候选引用:")
        for c in cites:
            lines.append(f"  [c{c.get('n')}] {c['path']}@{c['offset']}")
    data = {"answer": r["answer"], "citations": cites}
    if "quote_check" in r:
        check = r["quote_check"]
        status = check["status"]
        if status == "located":
            refs = {item["ref"] for item in check["items"]}
            if (not refs or any(not isinstance(ref, str) or not ref for ref in refs)
                    or not refs <= {c.get("ref") for c in cites}):
                raise ValueError("引文编号无效")
            if "passages" in check:
                passages = check["passages"]
                if not isinstance(passages, dict) or set(passages) != refs:
                    raise ValueError("回执段落与引用编号不符")
                for item in check["items"]:
                    quote, body = item["quote"], passages[item["ref"]]
                    if (not isinstance(quote, str) or not quote.strip()
                            or not isinstance(body, str) or quote not in body):
                        raise ValueError("引文与段落不符")
        elif status not in ("unverified", "insufficient") or "passages" in check:
            raise ValueError("引文状态或段落无效")
        data["quote_check"] = check
        lines.append("quote_check=" + json.dumps(check, ensure_ascii=False))
    return "\n".join(lines), data


_TOOL_FUNCS = {
    "sagwiki_get": _tool_get,
    "sagwiki_health": _tool_health,
    "sagwiki_search": _retrieve,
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
        _snapshots.clear()
        ver = params.get("protocolVersion", "")
        return _result(msg_id, {
            "protocolVersion": ver if ver in KNOWN_VERSIONS else KNOWN_VERSIONS[-1],
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "sagwiki", "title": "sagwiki 本地知识库",
                           "version": VERSION},
            "instructions": "本地知识库(DuckDB+tantivy)检索与问答: "
                            "先 sagwiki_search 探库(毫秒级), 用 sagwiki_get 回读证据，复合问题用 "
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
            output = fn(args)
            text, data = output if isinstance(output, tuple) else (output, None)
            result = {"content": [{"type": "text", "text": text}], "isError": False}
            if data is not None:
                result["structuredContent"] = data
            return _result(msg_id, result)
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
