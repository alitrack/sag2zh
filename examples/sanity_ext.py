"""duckdb-tantivy 扩展 sanity:建中文索引 / AND 查询 / 跨进程持久重开。

环境变量(必填):
  TANTIVY_EXT_PATH  本地构建的 tantivy.duckdb_extension 路径
"""
import duckdb, time, shutil, os
EXT = os.environ.get("TANTIVY_EXT_PATH", "").strip()
if not EXT:
    raise SystemExit("请先 export TANTIVY_EXT_PATH(本地构建的 tantivy.duckdb_extension 路径)。")
d = "/tmp/sag2zh_sanity"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
con = duckdb.connect(config={'allow_unsigned_extensions':'true'})
con.execute(f"LOAD '{EXT}'")
con.execute("CREATE TABLE t(doc_id INTEGER, body VARCHAR)")
rows = [(1,"星澜科技是一家总部位于杭州市的软件企业。"),
        (2,"杭州是浙江省的省会城市。"),
        (3,"浙江省位于我国东部地区。"),
        (4,"南京是江苏省的省会。")]
con.executemany("INSERT INTO t VALUES (?,?)", rows)
t0=time.time()
r = con.execute("SELECT * FROM tantivy_create_index('sag2zh','t', id_column:='doc_id', text_column:='body', language:='chinese', path:='/tmp/sag2zh_sanity/idx')").fetchall()
print("create:", r, f"{(time.time()-t0)*1000:.1f}ms")
for q in ["星澜科技总部所在省份位于我国哪个区域?", "星澜科技", "杭州", "浙江省", "星 澜"]:
    t0=time.time()
    hits = con.execute("SELECT doc_id, score FROM tantivy_search_index('sag2zh', ? , top_k:=10)", [q]).fetchall()
    print(f"q={q!r} -> {hits} ({(time.time()-t0)*1000:.1f}ms)")
print("list:", con.execute("SELECT * FROM tantivy_list()").fetchall())
# 重开进程模拟持久:新连接再查
con2 = duckdb.connect(config={'allow_unsigned_extensions':'true'})
con2.execute(f"LOAD '{EXT}'")
print("reopen-search:", con2.execute("SELECT doc_id, score FROM tantivy_search_index('sag2zh','杭州', top_k:=5)").fetchall())
