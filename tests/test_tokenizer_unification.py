"""分词统一(P1)端到端测试: df/查询/扩展词切换到扩展内 jieba-rs(SQL tokenize)。

背景: 索引侧一直是扩展内 jieba-rs, 而 df 表/查询分词/扩展词走 python-jieba,
两侧词表"略有差异"是已知限制。现在 df/查询/扩展词全部改走 SQL tokenize——
与索引同一分析器, 一致性由构造保证; 旧库经 meta['df_tokenizer'] 迁移
(无文件变化的增量构建自动全量重算 df, 不动索引)。

覆盖:
- df 表与「SQL tokenize 重算 chunks」逐位一致(全量与增量两条路径);
- 旧库(python-jieba 时代的 terms, 无迁移键)自动重算;
- tokenize 输出形态(小写/去标点, 与旧 jieba_tokens 行为对齐);
- search 回退阶梯在新分词路径上行为不变。

同进程 connect+LOAD+close 后对同一文件库二次 connect 是雷区(conftest 头注)
——所有需要扩展的核对一律走子进程。
"""
import json
import os
import subprocess
import sys

import duckdb
import pytest

from conftest import HAS_EXT, run_cli, write_sagwiki_src

pytestmark = pytest.mark.skipif(not HAS_EXT,
                                reason="TANTIVY_EXT_PATH 未设置或扩展不存在")

EXT = os.environ.get("TANTIVY_EXT_PATH", "").strip()

RECOMPUTE_DF = (
    "SELECT t, count(*) FROM ("
    "SELECT DISTINCT chunk_id, t FROM ("
    "SELECT chunk_id, unnest(tokenize(body, 'chinese')) AS t FROM chunks)) "
    "GROUP BY t")


@pytest.fixture()
def kb(tmp_path):
    src = tmp_path / "src"
    write_sagwiki_src(src)
    kbd = tmp_path / "kb"
    r = run_cli("sagwiki.py", ["build", str(kbd), str(src)])
    assert r.returncode == 0, r.stderr
    return kbd


def _sql(kb, sql: str):
    """子进程里 LOAD 扩展跑一条 SQL 返回 json 行(雷区规避见模块 docstring)。"""
    code = (
        "import duckdb, json\n"
        f"con = duckdb.connect({json.dumps(str(kb / 'wiki.duckdb'))}, "
        "config={'allow_unsigned_extensions': 'true'})\n"
        f"con.execute(\"LOAD '{EXT}'\")\n"
        f"rows = con.execute({json.dumps(sql)}).fetchall()\n"
        "print(json.dumps(rows))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                         text=True, check=True, timeout=120).stdout
    return json.loads(out)


def _df_table(kb) -> dict:
    con = duckdb.connect(str(kb / "wiki.duckdb"), read_only=True)
    try:
        return dict(con.execute("SELECT term, df FROM terms").fetchall())
    finally:
        con.close()


def _meta(kb) -> dict:
    con = duckdb.connect(str(kb / "wiki.duckdb"), read_only=True)
    try:
        return dict(con.execute("SELECT key, value FROM meta").fetchall())
    finally:
        con.close()


def test_df_matches_sql_recompute(kb):
    # 全量路径: df 表逐位 == SQL tokenize 重算(一致性由构造保证)
    stored = _df_table(kb)
    assert stored, "df 表不应为空"
    expected = dict(_sql(kb, RECOMPUTE_DF))
    assert stored == expected


def test_df_tokenizer_meta_written(kb):
    assert _meta(kb)["df_tokenizer"] == "jieba-rs/sql-tokenize"


def test_migration_from_old_tokenizer(kb):
    # 模拟旧库: 删迁移键 + terms 里躺着 python-jieba 时代的脏词
    con = duckdb.connect(str(kb / "wiki.duckdb"))
    try:
        con.execute("DELETE FROM meta WHERE key='df_tokenizer'")
        con.execute("INSERT OR REPLACE INTO terms VALUES ('jiaba_only_cixin', 3)")
    finally:
        con.close()
    # 无文件变化的增量 build: 分词器换代应触发全量 df 重算(索引不动)
    r = run_cli("sagwiki.py", ["build", str(kb), str(kb.parent / "src")])
    assert r.returncode == 0, r.stderr
    assert "incremental" in r.stdout, r.stdout
    assert "df_tokenizer 不一致" in r.stderr, r.stderr  # 迁移非静默
    stored = _df_table(kb)
    assert "jiaba_only_cixin" not in stored
    assert stored == dict(_sql(kb, RECOMPUTE_DF))
    assert _meta(kb)["df_tokenizer"] == "jieba-rs/sql-tokenize"


def test_incremental_df_delta_sql(kb):
    # 增量路径: 改一个文件 → df 增删走 sql_tokens → 仍与重算逐位一致
    src = kb.parent / "src"
    (src / "doc000.md").write_text("全新内容: 分词统一回归专用块, 替换原 SEED 文本。\n",
                                   encoding="utf-8")
    r = run_cli("sagwiki.py", ["build", str(kb), str(src)])
    assert r.returncode == 0, r.stderr
    stored = _df_table(kb)
    assert "分词" in stored and "统一" in stored
    assert stored == dict(_sql(kb, RECOMPUTE_DF))


def test_sql_tokens_shape(kb):
    # 输出形态: 小写、去标点(与旧 jieba_tokens 行为对齐; L0 token-AND 直接可用)
    rows = _sql(kb, "SELECT tokenize('什么是RAG？2024年', 'chinese')")
    assert rows[0][0] == ["什么", "是", "rag", "2024", "年"]


def test_search_still_finds_corpus(kb):
    # 行为连续性: 回退阶梯(L0 token-AND 用 sql_tokens)在测试语料上命中不变
    r = run_cli("sagwiki.py", ["search", str(kb), "SEED 记载"])
    assert r.returncode == 0, r.stderr
    assert "doc000" in r.stdout
