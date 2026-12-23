"""sagwiki CLI 端到端测试(子进程)。

为什么必须子进程: duckdb-tantivy 扩展 bug——同进程 connect(文件库)+LOAD+close
后对同一文件库第二次 connect 100% CPU 挂起(REVIEW 第五节)。每测试独立进程天然
规避; 测试进程内只对库文件做裸 duckdb 只读(不 LOAD 扩展, 安全)。

覆盖: build 幂等/增量/隐藏祖先/全短段落守卫、emb 陈旧清理(#8)、审计 tag 唯一
(C5)、deep round-robin(#1)、裁判失败隔离(#10)、serve token 鉴权(C1)、
build 事务边界/脏标记/悬空 doc_id(#12)。
"""
import json
import os
import subprocess
import time
import urllib.error
import urllib.request

import duckdb
import pytest

from conftest import (EMB_URL, HAS_EXT, PY, REPO, audit_records, free_port,
                      run_cli, write_sagwiki_src)

pytestmark = pytest.mark.skipif(not HAS_EXT,
                                reason="TANTIVY_EXT_PATH 未设置或扩展不存在")


@pytest.fixture()
def kb(tmp_path):
    """120 文件 md 语料 + 已建库(含 FAILME 文档), 返回 kb 目录。"""
    src = write_sagwiki_src(tmp_path / "src")
    kbd = tmp_path / "kb"
    r = run_cli("sagwiki.py", ["build", str(kbd), str(src)])
    assert r.returncode == 0, r.stderr
    return kbd


def _chunks(kb):
    """裸只读读 chunks 表(测试进程从未 LOAD 扩展 → 不触发挂起 bug)。"""
    con = duckdb.connect(str(kb / "wiki.duckdb"), read_only=True)
    try:
        return con.execute("SELECT chunk_id, path FROM chunks").fetchall()
    finally:
        con.close()


# ---------------------------------------------------------------- build
def test_build_idempotent(kb):
    # 重复 build 不产生重复块(块级幂等, README 承诺)
    r = run_cli("sagwiki.py", ["build", str(kb), str(kb.parent / "src")])
    assert r.returncode == 0, r.stderr
    rows = _chunks(kb)
    assert len(rows) == 120
    assert len({p for _, p in rows}) == 120


def test_build_drops_temp_docs_table(kb):
    # F7: _docs 只是建索引临时表, 常驻会让 wiki.duckdb 存两份正文
    con = duckdb.connect(str(kb / "wiki.duckdb"), read_only=True)
    try:
        names = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    finally:
        con.close()
    assert "chunks" in names and "_docs" not in names


def test_build_incremental(kb):
    src = kb.parent / "src"
    # add: 新文件 → 块数 +1
    (src / "new.md").write_text("# new\n\n" + "新增内容段落" * 10, encoding="utf-8")
    r = run_cli("sagwiki.py", ["build", str(kb), str(src)])
    assert r.returncode == 0, r.stderr
    assert len(_chunks(kb)) == 121
    # change: 改文件 → 旧块清掉重插, 不重复
    (src / "doc050.md").write_text("# doc050\n\n" + "修改后的内容段落" * 10,
                                   encoding="utf-8")
    r = run_cli("sagwiki.py", ["build", str(kb), str(src)])
    assert r.returncode == 0, r.stderr
    rows = _chunks(kb)
    assert len(rows) == 121
    assert sum(1 for _, p in rows if p == "doc050.md") == 1
    # remove: 删文件 → 块随之删除
    (src / "doc050.md").unlink()
    r = run_cli("sagwiki.py", ["build", str(kb), str(src)])
    assert r.returncode == 0, r.stderr
    rows = _chunks(kb)
    assert len(rows) == 120
    assert all(p != "doc050.md" for _, p in rows)


def test_build_hidden_ancestor_src(tmp_path):
    # review S2: 源目录位于 "." 开头祖先目录下 → 旧实现静默空库(build "成功"、
    # manifest 记 0 文件、搜索永远无结果)
    src = tmp_path / ".hidden" / "docs"
    src.mkdir(parents=True)
    (src / "a.md").write_text("# a\n\n" + "隐藏祖先目录下的内容" * 10, encoding="utf-8")
    kbd = tmp_path / "kb"
    r = run_cli("sagwiki.py", ["build", str(kbd), str(src)])
    assert r.returncode == 0, r.stderr
    con = duckdb.connect(str(kbd / "wiki.duckdb"), read_only=True)
    n = con.execute("SELECT count(*) FROM chunks").fetchone()[0]
    con.close()
    assert n >= 1


def test_build_short_paragraph_preserved(tmp_path):
    # F3: 全部段落 < CHUNK_MIN(40) 不能再静默变成 0 块空库。短段应保留并可检索。
    src = tmp_path / "short_src"
    src.mkdir()
    (src / "s.md").write_text("# 短\n\n端口是 8770。\n\n默认绑定 127.0.0.1。\n", encoding="utf-8")
    kbd = tmp_path / "kb_short"
    r = run_cli("sagwiki.py", ["build", str(kbd), str(src)])
    assert r.returncode == 0, r.stderr
    con = duckdb.connect(str(kbd / "wiki.duckdb"), read_only=True)
    n = con.execute("SELECT count(*) FROM chunks").fetchone()[0]
    con.close()
    assert n >= 1
    r = run_cli("sagwiki.py", ["search", str(kbd), "端口", "--k", "3"])
    assert r.returncode == 0, r.stderr
    assert "8770" in r.stdout       # 短事实确实入库了


# ---------------------------------------------------------------- #12 build 事务/脏标记
def test_build_building_mark_lifecycle(kb):
    # review #12: BUILDING 脏标记——build 成功即删; 标记存在时检索告警(半状态
    # 不静默, 但不阻断查询); 重跑 build 清除残留标记
    assert not (kb / "BUILDING").exists()
    (kb / "BUILDING").write_text('{"started_at": "fake", "pid": 0}')
    r = run_cli("sagwiki.py", ["search", str(kb), "zorkmid", "--k", "3"])
    assert r.returncode == 0, r.stderr
    assert "BUILDING" in r.stderr          # 告警走 stderr, 不污染 --json stdout
    r = run_cli("sagwiki.py", ["info", str(kb)])
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["building"] is True   # info 暴露脏标记
    r = run_cli("sagwiki.py", ["build", str(kb), str(kb.parent / "src")])
    assert r.returncode == 0, r.stderr
    assert not (kb / "BUILDING").exists()  # 成功 → 清除
    r = run_cli("sagwiki.py", ["search", str(kb), "zorkmid", "--k", "3"])
    assert "BUILDING" not in r.stderr


def test_build_manifest_corrupt_self_heals(kb):
    # review #12: manifest 是崩溃留下的半截 JSON → 旧实现下次 build json.loads
    # 永久崩。现读取容错(按空清单全量重建自愈), 写入原子(tmp+os.replace)
    (kb / "manifest.json").write_text('{"files": {"doc000.md": "abc', encoding="utf-8")
    r = run_cli("sagwiki.py", ["build", str(kb), str(kb.parent / "src")])
    assert r.returncode == 0, r.stderr
    assert "manifest.json 损坏" in r.stderr
    m = json.loads((kb / "manifest.json").read_text())   # 恢复为合法 JSON
    assert m["stats"]["n_chunks"] == 120
    assert len(_chunks(kb)) == 120                        # 全量重建, 无重复块
    r = run_cli("sagwiki.py", ["search", str(kb), "zorkmid", "--k", "3"])
    assert r.returncode == 0 and "doc" in r.stdout


def test_deep_tolerates_stale_index(kb):
    # review #12: 半完成 build 的窗口 = 索引新于 chunks(悬空 doc_id)。手动构造
    # 该状态: 裸 duckdb 写连接直接删块行(测试进程不 LOAD 扩展 → 安全)。
    # 查询直接命中桥接词: L0 返回 ids 1-12(含悬空 2-4); --k 12 保证终排绕不开
    # 它们(无过滤 → docmeta[2] KeyError)。扩展词过滤同模式(did in texts)
    con = duckdb.connect(str(kb / "wiki.duckdb"))
    gone = {r[0] for r in con.execute(
        "SELECT chunk_id FROM chunks WHERE path IN "
        "('doc001.md','doc002.md','doc003.md')").fetchall()}
    con.execute("DELETE FROM chunks WHERE path IN "
                "('doc001.md','doc002.md','doc003.md')")
    con.close()
    assert gone == {2, 3, 4}   # 全新 kb 映射: doc001-003 → chunk 2-4(conftest 头注)
    r = run_cli("sagwiki.py", ["deep", str(kb), "zorkmid", "--k", "12"])
    assert r.returncode == 0, r.stderr
    assert "KeyError" not in r.stderr and "Traceback" not in r.stderr
    recs = audit_records(kb / "runs")
    jev0 = [x for x in recs if x["stage"] == "jev" and x["round"] == "hop0"][0]
    ids = {int(k) for k in jev0["scores"]}
    assert not (ids & gone)     # 悬空 doc_id 被过滤, 不进判分池
    assert len(ids) == 9        # zorkmid 命中 12 块 - 3 悬空
    r = run_cli("sagwiki.py", ["search", str(kb), "zorkmid", "--k", "5"])
    assert r.returncode == 0, r.stderr   # fast_search 侧既有 if r: 守卫兜底


# ---------------------------------------------------------------- emb
def test_emb_stale_cleanup(kb):
    # review #8: 增量 build 删块后, 死 chunk_id 残留 emb 表占据 hybrid top-k 名额
    # → emb 前清理; 进度公式 i+n_new 错误也已修(此处验证 stale_removed 计数)
    src = kb.parent / "src"
    r = run_cli("sagwiki.py", ["emb", str(kb), "--url", EMB_URL])
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout[r.stdout.index("{"):])
    assert out["embedded_new"] == 120 and out["stale_removed"] == 0
    # 删一个文件 → 重建 → 再 emb: 死向量应被清掉
    (src / "doc060.md").unlink()
    r = run_cli("sagwiki.py", ["build", str(kb), str(src)])
    assert r.returncode == 0, r.stderr
    r = run_cli("sagwiki.py", ["emb", str(kb), "--url", EMB_URL])
    assert r.returncode == 0, r.stderr
    out2 = json.loads(r.stdout[r.stdout.index("{"):])
    assert out2["stale_removed"] == 1 and out2["embedded_new"] == 0
    con = duckdb.connect(str(kb / "emb.duckdb"), read_only=True)
    emb_ids = {row[0] for row in con.execute("SELECT chunk_id FROM emb").fetchall()}
    con.close()
    assert emb_ids == {cid for cid, p in _chunks(kb)}   # 无孤儿向量


# ---------------------------------------------------------------- deep
def test_search_basic(kb):
    r = run_cli("sagwiki.py", ["search", str(kb), "zorkmid", "--k", "3"])
    assert r.returncode == 0, r.stderr
    assert "doc" in r.stdout


def test_l0_chinese_token_and_falls_through(kb):
    # F1: 无空格中文问题不能被扩展的 CJK 预切分变成 OR 全库召回;
    # L0 应为 token-AND(空格连接), 长问题继续走 L1/L2。
    q = "zorkmid 记载 的 城市 数据 系统 报告 分析 记录 编号 补充说明"
    r = run_cli("sagwiki.py", ["search", str(kb), q, "--k", "5", "--json"])
    assert r.returncode == 0, r.stderr
    res = json.loads(r.stdout)
    ladder = res["ladder"]
    assert ladder[0]["level"] == "L0"
    assert ladder[0]["hits"] < 20                      # 不是 OR 全库
    assert any(a["level"] in ("L1", "L2", "L3", "L4") for a in ladder)


def test_deep_reports_no_expansion(kb):
    # F9: 裁判全判 0/无种子时, CLI 必须显示 rounds=0, 不能只报 degraded=False
    r = run_cli("sagwiki.py", ["deep", str(kb), "zorkmid", "--k", "3"])
    assert r.returncode == 0, r.stderr
    assert "expand: rounds=0" in r.stdout


def test_deep_reports_expansion(kb):
    # F9: 有种子/扩展时显示真实 rounds
    r = run_cli("sagwiki.py", ["deep", str(kb), "SEED 记载", "--k", "3"])
    assert r.returncode == 0, r.stderr
    assert "expand: rounds=0" not in r.stdout
    assert "expand: rounds=" in r.stdout


def test_deep_audit_tags_unique(kb):
    # review C5: 秒级 tag 同秒碰撞 → 同一 audit.jsonl 以 "w" 打开互相截断;
    # 现 tag 带微秒+随机后缀, 连续两次 deep 必须产生两个独立目录
    for _ in range(2):
        r = run_cli("sagwiki.py", ["deep", str(kb), "SEED 记载", "--k", "3"])
        assert r.returncode == 0, r.stderr
    dirs = [d for d in (kb / "runs").iterdir() if d.is_dir()]
    assert len(dirs) == 2


def test_deep_round_robin(kb):
    # review #1(sagwiki 侧): 旧实现首词独占 10 槽(plumbum 侧 0 候选);
    # 现交错。全新 kb 的 chunk 映射: A 填充 doc001-011→2-12, B 填充 doc012-022→13-23
    r = run_cli("sagwiki.py", ["deep", str(kb), "SEED 记载", "--k", "5"])
    assert r.returncode == 0, r.stderr
    recs = audit_records(kb / "runs")
    jev = [x for x in recs if x["stage"] == "jev" and x["round"] == "hop1"][0]
    ids = {int(k) for k in jev["scores"]}
    a_side = {i for i in ids if 2 <= i <= 12}
    b_side = {i for i in ids if 13 <= i <= 23}
    assert len(a_side) >= 3 and len(b_side) >= 3


def test_deep_failure_isolation(kb):
    # review #10(sagwiki 侧): 单候选裁判 500 → 旧实现整轮降级(partial_bm25);
    # 新实现逐候选 None + n_err 计数, run 完整结束
    r = run_cli("sagwiki.py", ["deep", str(kb), "SEED 记载", "--k", "5"])
    assert r.returncode == 0, r.stderr
    recs = audit_records(kb / "runs")
    assert not any(x["stage"] == "degraded" for x in recs)
    jev = [x for x in recs if x["stage"] == "jev" and x["round"] == "hop1"][0]
    assert jev.get("n_err", 0) >= 1
    assert any(v is None for v in jev["scores"].values())


def test_deep_subq_judge_stats_accumulated(kb):
    # N-P1-1(双路收敛): 复合问题拆子问题后, 每子问各建独立 Judge;
    # 旧实现 res["judge"] 只取首个子问的 calls/errors → 少计 (N-1) 个子问。
    # 复合问题(4 子问, 逗号分隔)必须报累加值, 且 mode 的 partial 判定看全体。
    # (本测试锁 pointwise 计数口径——JUDGE_LISTWISE=0; listwise 口径见
    #  test_listwise_judge.py, 两模式都要保住"跨子问累加"不变量。)
    q = "SEED 记载，zorkmid，plumbum，补充说明"   # split_subquestions → 4 子问
    r = run_cli("sagwiki.py", ["deep", str(kb), q, "--k", "5", "--json"],
                env={"JUDGE_LISTWISE": "0"})
    assert r.returncode == 0, r.stderr
    res = json.loads(r.stdout)
    assert res["mode"].startswith("deep(sag2,subq")
    assert len(res["sub_questions"]) == 4
    judge = res["judge"]
    assert judge is not None
    # 累加语义(精确): 顶层 judge.calls 必须等于各子问题审计 jev 阶段
    # 成功判分数之和(请求级, 可从审计精确重建)。旧实现 next() 只取首个
    # 子问 → 少计。
    # errors 是请求级计数(每候选网络失败重试 2 次 = 2 次), 审计 n_err 是
    # 候选级, 维度不同 → errors 只断言下界(≥ 错误候选数)。
    expected_calls = expected_err_cands = 0
    for d in (kb / "runs").iterdir():
        if not d.is_dir():
            continue
        for line in (d / "audit.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("stage") == "jev":
                expected_calls += rec["n"] - rec.get("n_err", 0)
                expected_err_cands += rec.get("n_err", 0)
    assert judge["calls"] == expected_calls, \
        f"judge.calls={judge['calls']} != 各子问成功判分之和 {expected_calls}"
    assert judge["errors"] >= expected_err_cands, \
        f"judge.errors={judge['errors']} < 错误候选数 {expected_err_cands}"
    assert expected_calls >= 30, "语料/判分规模异常, 测试前提不成立"


# ---------------------------------------------------------------- serve
def test_serve_token_auth(kb):
    # review C1: 默认回环绑定 + SAGWIKI_TOKEN Bearer 鉴权; 无/错 token → 401
    port = free_port()
    env = {**os.environ, "SAGWIKI_TOKEN": "secret123"}
    proc = subprocess.Popen(
        [PY, str(REPO / "sagwiki.py"), "serve", str(kb), "--port", str(port)],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    try:
        # 等待启动(索引加载); 设了 token 时 /health 也回 401 → 同样说明服务已起
        for _ in range(80):
            try:
                urllib.request.urlopen(f"{base}/health", timeout=2)
                break
            except urllib.error.HTTPError:
                break
            except Exception:
                time.sleep(0.25)
        else:
            pytest.fail("serve 15s 内未启动")

        # 无 token → 401
        try:
            urllib.request.urlopen(f"{base}/search?q=zorkmid", timeout=5)
            pytest.fail("无 token 请求应 401")
        except urllib.error.HTTPError as e:
            assert e.code == 401
        # 错 token → 401
        req = urllib.request.Request(f"{base}/search?q=zorkmid",
                                     headers={"Authorization": "Bearer wrong"})
        try:
            urllib.request.urlopen(req, timeout=5)
            pytest.fail("错 token 请求应 401")
        except urllib.error.HTTPError as e:
            assert e.code == 401
        # 正确 token → 200 + JSON
        req = urllib.request.Request(f"{base}/search?q=zorkmid&k=3",
                                     headers={"Authorization": "Bearer secret123"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            assert resp.status == 200
            assert isinstance(json.loads(resp.read()), (dict, list))
        # 响应不带通配 CORS 头(review C1)
        assert resp.headers.get("Access-Control-Allow-Origin") != "*"

        # F10: 非法 k → 400, 不是 500
        req = urllib.request.Request(f"{base}/search?q=zorkmid&k=abc",
                                     headers={"Authorization": "Bearer secret123"})
        try:
            urllib.request.urlopen(req, timeout=5)
            pytest.fail("非法 k 应 400")
        except urllib.error.HTTPError as e:
            assert e.code == 400
        # F10: hybrid 无 emb 库 → 400 (KBError), 不是 500
        req = urllib.request.Request(f"{base}/search?q=zorkmid&hybrid=1",
                                     headers={"Authorization": "Bearer secret123"})
        try:
            urllib.request.urlopen(req, timeout=5)
            pytest.fail("无 emb 库的 hybrid 应 400")
        except urllib.error.HTTPError as e:
            assert e.code == 400
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_cli_lock_error_when_serve_running(kb):
    # F6: serve 持库时本地 CLI 必须是可操作的 KBError(exit 1), 不能裸 traceback
    port = free_port()
    env = {**os.environ, "SAGWIKI_TOKEN": ""}
    proc = subprocess.Popen(
        [PY, str(REPO / "sagwiki.py"), "serve", str(kb), "--port", str(port)],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(80):
            try:
                urllib.request.urlopen(f"{base}/health", timeout=2)
                break
            except Exception:
                time.sleep(0.25)
        else:
            pytest.fail("serve 15s 内未启动")

        r = run_cli("sagwiki.py", ["search", str(kb), "zorkmid", "--k", "3"])
        assert r.returncode == 1
        assert "库被其他进程占用" in r.stderr
        assert "Traceback" not in r.stderr
        r = run_cli("sagwiki.py", ["info", str(kb)])
        assert r.returncode == 1
        assert "库被其他进程占用" in r.stderr
    finally:
        proc.terminate()
        proc.wait(timeout=10)