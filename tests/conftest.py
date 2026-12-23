"""测试基础设施: 假裁判/假嵌入端点 + 合成语料 + CLI 子进程封装。

架构约束(实测确认, 见 REVIEW-2026-12-10.md 第五节):
- duckdb-tantivy 扩展 bug: 同进程 connect(文件库)+LOAD+close 后, 对同一文件库
  第二次 connect 100% CPU 挂起 → 凡触碰 sagwiki 文件库的测试一律走 CLI 子进程
  (每测试独立进程, 天然规避); 测试进程内只对库文件做裸 duckdb 只读(不 LOAD, 安全)。
- sag2zh 用内存库本可进程内测, 但统一走子进程以获得每测试独立 env
  (SAG2ZH_* 路径均为模块级常量, import 时固化)。
- 进程内只测纯函数与 Judge(不触库)。

合成语料设计(与 P1 验证一致, 报告第六节):
- 120 docs: doc0=SEED 种子(含桥接词 zorkmid/plumbum); doc1-11=zorkmid 填充
  (A1-A3 另含 FAILME, tf=20); doc12-22=plumbum 填充; 其余中性。
- df(zorkmid)=df(plumbum)=12=120×0.1, 恰好通过 DF_CAP_RATIO(非 >)。
- 查询用 "SEED 记载"(不能含桥接词本身: expansion 排除查询词)。
- sagwiki 种子段必须用全语料高频词填充(df=n_docs 被排除), 否则 df=1 词的
  IDF 压过桥接词, 扩展词槽位被只命中种子自身的词占满(P1 实测踩坑)。
"""
import json
import os
import re
import socket
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PY = sys.executable
EXT = os.environ.get("TANTIVY_EXT_PATH", "").strip()
HAS_EXT = bool(EXT) and Path(EXT).exists()
TV_EXT = os.environ.get("TURBOVEC_EXT_PATH", "").strip()
HAS_TV = bool(TV_EXT) and Path(TV_EXT).exists()


# ---------------------------------------------------------------- 假端点
class _JudgeHandler(BaseHTTPRequestHandler):
    """FAILME 段→500; GARBAGE 段→不可解析文本; SEED 段→"1"; 其余→"0"。
    只解析「候选段落:」段——hop1 上下文携带含 SEED 的种子文本, 全文匹配会全判 1。
    ALLFAIL 模式(端点级, N-P1-2b): 一切请求都 500 → JudgeDown 全败路径可测。"""

    all_fail = False

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n))
        content = body["messages"][-1]["content"]
        if _JudgeHandler.all_fail:
            self.send_response(500)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        sys_prompt = (body["messages"][0].get("content", "")
                      if body["messages"] else "")
        if "JSON 数组" in sys_prompt:
            # listwise(P2): 按 [i] 编号切候选段——段边界是下一个编号标记或
            # 尾部说明(块文本自身可含 \n\n, 不能在首个空行截断), 逐段同规则
            # 判分, 回 JSON 数组。FAILME 段→整批 500(毒候选触发批回退);
            # GARBAGE 段→非数字项(严格解析失败→整批回退); SEED 段→1, 其余→0。
            segs = re.split(r"(?m)^\[\d+\] ", content)[1:]
            segs = [re.split(r"\n\n(已选上下文:|共 \d+ 个候选段落)", s)[0]
                    for s in segs]
            if any("FAILME" in p for p in segs):
                self.send_response(500)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            ans = json.dumps(
                ["x" if "GARBAGE" in p else (1 if "SEED" in p else 0)
                 for p in segs])
            out = json.dumps({"choices": [{"message": {"content": ans}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
            return
        passage = ""
        if "候选段落:" in content:
            passage = content.split("候选段落:", 1)[1]
            # F3 后一个 chunk 可能含多段(短段合并), 不能只取到第一个空行。
            for marker in ("\n\n已选上下文:", "\n\n请判断", "\n\n请输出"):
                if marker in passage:
                    passage = passage.split(marker, 1)[0]
                    break
        if "FAILME" in passage:
            self.send_response(500)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if "GARBAGE" in passage:
            ans = "我觉得这段不错"  # 无数字 → 解析失败 → None
        else:
            ans = "1" if "SEED" in passage else "0"
        out = json.dumps({"choices": [{"message": {"content": ans}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


class _EmbHandler(BaseHTTPRequestHandler):
    """1024 维字符哈希向量(确定性, 无外部依赖)。"""

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n))
        inp = body.get("input", [])
        if isinstance(inp, str):
            inp = [inp]
        data = []
        for i, t in enumerate(inp):
            vec = [0.0] * 1024
            for ch in t.lower():
                vec[ord(ch) % 1024] += 1.0
            norm = sum(x * x for x in vec) ** 0.5 or 1.0
            data.append({"index": i, "embedding": [x / norm for x in vec]})
        out = json.dumps({"data": data}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


_judge_srv = ThreadingHTTPServer(("127.0.0.1", 0), _JudgeHandler)
threading.Thread(target=_judge_srv.serve_forever, daemon=True).start()
_emb_srv = ThreadingHTTPServer(("127.0.0.1", 0), _EmbHandler)
threading.Thread(target=_emb_srv.serve_forever, daemon=True).start()
JUDGE_URL = f"http://127.0.0.1:{_judge_srv.server_address[1]}/v1"
EMB_URL = f"http://127.0.0.1:{_emb_srv.server_address[1]}/v1/embeddings"


class _EmbAuthHandler(BaseHTTPRequestHandler):
    """F8: 需要 Bearer 的嵌入端点(模拟 gpt-load)。key = test-emb-key。"""

    def do_POST(self):
        if self.headers.get("Authorization") != "Bearer test-emb-key":
            self.send_response(401)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n))
        inp = body.get("input", [])
        if isinstance(inp, str):
            inp = [inp]
        data = []
        for i, t in enumerate(inp):
            vec = [0.0] * 1024
            for ch in t.lower():
                vec[ord(ch) % 1024] += 1.0
            norm = sum(x * x for x in vec) ** 0.5 or 1.0
            data.append({"index": i, "embedding": [x / norm for x in vec]})
        out = json.dumps({"data": data}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


_emb_auth_srv = ThreadingHTTPServer(("127.0.0.1", 0), _EmbAuthHandler)
threading.Thread(target=_emb_auth_srv.serve_forever, daemon=True).start()
EMB_AUTH_URL = f"http://127.0.0.1:{_emb_auth_srv.server_address[1]}/v1/embeddings"


class _EmptyJudgeHandler(BaseHTTPRequestHandler):
    """F2: 空 content + finish_reason=length(reasoning 吃满 max_tokens 的形态)。"""

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        self.rfile.read(n)
        out = json.dumps({"choices": [{"message": {"content": ""},
                                       "finish_reason": "length"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


_empty_srv = ThreadingHTTPServer(("127.0.0.1", 0), _EmptyJudgeHandler)
threading.Thread(target=_empty_srv.serve_forever, daemon=True).start()
JUDGE_EMPTY_URL = f"http://127.0.0.1:{_empty_srv.server_address[1]}/v1"


class _AllFailJudgeHandler(BaseHTTPRequestHandler):
    """N-P1-2b: 一切请求都 500 → Judge 全败(JudgeDown)路径可测。
    独立端口, 不影响主假端点的部分失败语义。"""

    def do_POST(self):
        self.send_response(500)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *a):
        pass


_allfail_srv = ThreadingHTTPServer(("127.0.0.1", 0), _AllFailJudgeHandler)
threading.Thread(target=_allfail_srv.serve_forever, daemon=True).start()
JUDGE_ALLFAIL_URL = f"http://127.0.0.1:{_allfail_srv.server_address[1]}/v1"

# 模块级 env: 必须在 import sag2zh/sagwiki 之前就位(两者 import 时读配置)
os.environ["JUDGE_BASE_URL"] = JUDGE_URL
os.environ["JUDGE_MODEL"] = "fake-judge"
os.environ["EMB_BASE_URL"] = EMB_URL
if HAS_EXT:
    os.environ["TANTIVY_EXT_PATH"] = EXT
if HAS_TV:
    os.environ["TURBOVEC_EXT_PATH"] = TV_EXT

sys.path.insert(0, str(REPO))


# ---------------------------------------------------------------- 合成语料
_PAD = "城市 数据 系统 报告 分析 记录 编号 "


def write_sag2zh_corpus(dirpath, failme=True):
    """写 120-doc JSON 语料(含 eval --quick 所需 C1 问题), 返回 corpus 路径。"""
    dirpath = Path(dirpath)
    docs = [{"id": 0, "text": "SEED 记载:zorkmid plumbum。"}]
    for i in range(1, 12):
        tf = 20 if i <= 3 else 8
        tag = "FAILME " if (failme and i <= 3) else ""
        docs.append({"id": i,
                     "text": f"{tag}{'zorkmid ' * tf}{_PAD}补充说明 {i}"})
    for i in range(12, 23):
        docs.append({"id": i,
                     "text": f"{'plumbum ' * 8}{_PAD}补充说明 {i}"})
    for i in range(23, 120):
        docs.append({"id": i,
                     "text": f"{_PAD}编号 {i} {_PAD}补充 说明"})
    questions = [{"qid": "C1", "question": "SEED 记载", "hops": 2,
                  "gold": [0], "first_hop": [0], "second_hop_gold": [1]}]
    p = dirpath / "corpus.json"
    p.write_text(json.dumps({"docs": docs, "questions": questions},
                            ensure_ascii=False), encoding="utf-8")
    return p


def write_sagwiki_src(dirpath, failme=True):
    """写 120 个 md 文件(段落均 ≥CHUNK_MIN=40), 返回 src 目录。
    全新 build 后 chunk_id=文件排序序: doc000→1, A 填充 doc001-011→2-12,
    B 填充 doc012-022→13-23(round-robin 断言用; 仅对全新 kb 成立)。"""
    dirpath = Path(dirpath)
    dirpath.mkdir(parents=True, exist_ok=True)
    (dirpath / "doc000.md").write_text(
        f"# doc000\n\nSEED 记载 zorkmid plumbum {_PAD}{_PAD}{_PAD}补充说明。\n",
        encoding="utf-8")
    for i in range(1, 12):
        tf = 20 if i <= 3 else 8
        tag = "FAILME " if (failme and i <= 3) else ""
        (dirpath / f"doc{i:03d}.md").write_text(
            f"# doc{i:03d}\n\n{tag}{'zorkmid ' * tf}{_PAD}编号 {i} 的补充说明段落, 用于填充语料库规模。\n",
            encoding="utf-8")
    for i in range(12, 23):
        (dirpath / f"doc{i:03d}.md").write_text(
            f"# doc{i:03d}\n\n{'plumbum ' * 8}{_PAD}编号 {i} 的补充说明段落, 用于填充语料库规模。\n",
            encoding="utf-8")
    for i in range(23, 120):
        (dirpath / f"doc{i:03d}.md").write_text(
            f"# doc{i:03d}\n\n{_PAD}编号 {i} {_PAD}补充 说明。\n",
            encoding="utf-8")
    return dirpath


# ---------------------------------------------------------------- 工具
def run_cli(script, args, env=None, timeout=180):
    """子进程跑仓库脚本; env 为增量覆盖(基础是当前 os.environ, 含 conftest 注入的假端点)。"""
    e = os.environ.copy()
    if env:
        e.update(env)
    return subprocess.run([PY, str(REPO / script), *args], env=e,
                          capture_output=True, text=True, timeout=timeout)


def sag2zh_env(tmp_path, corpus, *, judge=True):
    """sag2zh 每测试独立路径(CORPUS/DF/INDEX/RUNS 均模块级常量, 只能经 env 注入)。"""
    env = {
        "SAG2ZH_CORPUS": str(corpus),
        "SAG2ZH_DF": str(Path(tmp_path) / "df.json"),
        "SAG2ZH_INDEX_DIR": str(Path(tmp_path) / "index"),
        "SAG2ZH_RUNS_DIR": str(Path(tmp_path) / "runs"),
    }
    if HAS_EXT:
        env["TANTIVY_EXT_PATH"] = EXT
    if HAS_TV:
        env["TURBOVEC_EXT_PATH"] = TV_EXT
    if not judge:
        env["JUDGE_BASE_URL"] = ""
        env["JUDGE_MODEL"] = ""
    return env


def audit_records(runs_dir):
    """最近一个 runs/<tag>/ 下全部审计记录(按 tag 名字典序=时间序)。"""
    runs_dir = Path(runs_dir)
    dirs = sorted(d for d in runs_dir.iterdir() if d.is_dir())
    assert dirs, f"no audit dirs under {runs_dir}"
    recs = []
    for f in sorted(dirs[-1].glob("*.jsonl")):
        recs += [json.loads(line)
                 for line in f.read_text(encoding="utf-8").splitlines()
                 if line.strip()]
    return recs


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p