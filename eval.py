#!/usr/bin/env python3
"""全量评测:10 个问题 × {纯 BM25 top5 基线, SAG2 PoC}。

选项:
  --quick  只跑第一题 C1(端到端冒烟; 裁判未配置时验证降级路径)

指标:
- Recall@5(证据级) = avg_q |gold_q ∩ top5_q| / |gold_q|
- 二跳找回率 = 在「首跳∈初始top10」的问题中, 二跳 gold 文档
  满足 (∈SAG2终榜top5 且 ∉初始top10) 的对数 / 该集合的二跳 gold 对总数
- 裁判用量/降级计数(如实标注)

产物: runs/<ts>/results.json + results.md
断点续跑: 默认续跑最近一次输入与配置指纹一致的评测(跳过已完成 qid);
  --fresh 强制新建目录(原实现 ts 每次重新生成, 跨进程 results.exists() 永假,
  续跑是死代码 — review 2026-12-10 B2)
"""
import argparse
import hashlib
import os
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sag2zh as S  # noqa: E402


def recall5(gold, top5):
    g = set(gold)
    return len(g & set(top5)) / len(g)


def fingerprint(mode, quick):
    settings = {k: v for k, v in os.environ.items()
                if k.startswith(("SAG2ZH_", "JUDGE_", "EMB_")) and not k.endswith("_KEY")}
    h = hashlib.sha256(json.dumps([mode, quick, settings, S.duckdb.__version__],
                                  sort_keys=True).encode())
    paths = [Path(__file__), Path(S.__file__), Path(S.__file__).with_name("sag_core.py"),
             S.CORPUS_PATH, S.DF_PATH, S.INDEX_DIR / "meta.json", Path(S.EXT_PATH)]
    if mode in ("tri", "subquery"):
        paths.extend([S.TV_META, S.TV_INDEX, Path(S.TURBOVEC_EXT_PATH)])
        if S.QUERY_VECTORS:
            paths.append(Path(S.QUERY_VECTORS))
    for path in paths:
        if not path.is_file():
            raise SystemExit(f"缺少评测依赖文件: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(block)
        h.update(digest.digest())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="只跑第一题 C1(端到端冒烟)")
    ap.add_argument("--fresh", action="store_true",
                    help="不复用最近 run 目录, 强制新建(默认断点续跑)")
    args = ap.parse_args()

    mode = S.retrieval_mode()
    runs = S.RUNS_DIR if mode == "ladder" else S.RUNS_DIR / mode
    gap = S.gap_mode(mode)
    rescue, dynamic = S.gap_options(gap)
    if gap:
        suffix = ("-rescue" if rescue else "") + ("-adaptive" if dynamic else "")
        runs = S.RUNS_DIR / (mode + "-gap" + suffix)
    titles = S.title_mode(mode)
    chain, adaptive = S.title_options(titles)
    if titles:
        suffix = ("-chain" if chain else "") + ("-adaptive" if adaptive else "")
        runs = S.RUNS_DIR / (mode + "-title" + suffix)
    corpus = S.load_corpus()
    df = json.loads(S.DF_PATH.read_text())
    texts = S.doc_by_id(corpus)
    if len({q["qid"] for q in corpus["questions"]}) != len(corpus["questions"]):
        raise SystemExit("语料存在重复 qid")
    # tri 模式预计算查询向量: 行序=语料 questions 顺序(实验复现口径),
    # 免查询期嵌入; 未设置时 run_sag2 内走 EMB_BASE_URL 在线嵌入。
    qvec_map: dict[str, list[float]] = {}
    if mode in ("tri", "subquery") and S.QUERY_VECTORS:
        import numpy  # 仅预计算复现路径需要
        arr = numpy.load(S.QUERY_VECTORS)
        qs = corpus["questions"]
        if arr.ndim != 2 or arr.shape[0] != len(qs):
            raise SystemExit(
                f"SAG2ZH_QUERY_VECTORS 形状({arr.shape})与 questions 数"
                f"({len(qs)})不一致: 行序须与语料问题顺序一致")
        qvec_map = {q["qid"]: arr[i].tolist() for i, q in enumerate(qs)}
        print(f"[qvec] {S.QUERY_VECTORS} rows={arr.shape[0]} "
              f"dim={arr.shape[1]}", file=sys.stderr)
    signature = fingerprint(mode, args.quick)
    cached = None
    run_dir = runs / S._new_run_tag()
    if not args.fresh and runs.exists():
        for candidate in sorted(runs.glob("*/results.json"), key=lambda p: p.stat().st_mtime_ns,
                                reverse=True):
            try:
                record = json.loads(candidate.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                print(f"[warn] 跳过无法读取的评测记录 {candidate}", file=sys.stderr)
                continue
            if isinstance(record, dict) and record.get("fingerprint") == signature:
                cached = record
                run_dir = candidate.parent
                break
    run_dir.mkdir(parents=True, exist_ok=True)
    results = run_dir / "results.json"
    print(f"[run] {run_dir}{'(续跑)' if results.exists() else ''}",
          file=sys.stderr)

    def save(payload):
        tmp = results.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(payload, fingerprint=signature), ensure_ascii=False, indent=1),
                       encoding="utf-8")
        os.replace(tmp, results)

    done = {}
    if cached is not None:  # 断点续跑
        done = {r["qid"]: r for r in cached["per_question"]}

    total_judge_calls = 0
    total_judge_errors = 0
    latencies = []

    judge = S.make_judge()
    backend = type(judge).__name__ if judge else "disabled"
    if not judge:
        print("[warn] JUDGE_BASE_URL/JUDGE_MODEL 未设置: SAG2 侧全部降级首轮检索(无扩展)。",
              file=sys.stderr)
    questions = corpus["questions"]
    if args.quick:
        questions = [q for q in questions if q["qid"] == "C1"]
    for q in questions:
        qid = q["qid"]
        if qid in done:
            r = done[qid]
            total_judge_calls += r["judge_calls"]
            total_judge_errors += r["judge_errors"]
            latencies.extend(r.get("judge_latencies", []))
            continue

        audit = S.Audit(run_dir / f"audit_{qid}.jsonl",
                        {"mode": "eval", "question": q["question"], "qid": qid})

        # ---- 基线: 纯 BM25(同一回退阶梯, 无裁判/扩展)
        con = S.connect_db()
        bhits, bladder = S.ladder_search(con, q["question"], df,
                                         len(corpus["docs"]), audit)
        audit.emit("baseline_final",
                   top5=[h[0] for h in bhits[:5]],
                   top10=[h[0] for h in bhits[:10]])
        con.close()
        b_top5 = [h[0] for h in bhits[:5]]

        # ---- SAG2(未配置裁判 → judge=None → run_sag2 内部自动降级纯 BM25 并记审计)
        if judge:
            judge.calls = judge.errors = 0
            judge.latencies.clear()
        t0 = time.time()
        sres = S.run_sag2(q["question"], qid, corpus, df, audit, judge,
                          qvec=qvec_map.get(qid))
        elapsed = time.time() - t0
        # judge=None(未配置裁判)时全部按 0 计 — 原实现直接解引用 judge.calls,
        # 文档承诺的"降级冒烟"路径一跑就 AttributeError(review C6/B1)
        j_calls = judge.calls if judge else 0
        j_errors = judge.errors if judge else 0
        j_lats = list(judge.latencies) if judge else []
        audit.emit("judge_usage", calls=j_calls, errors=j_errors,
                   avg_latency_s=round(sum(j_lats) / max(1, len(j_lats)), 3),
                   latencies=[round(x, 3) for x in j_lats])
        audit.close()

        total_judge_calls += j_calls
        total_judge_errors += j_errors
        latencies.extend(j_lats)

        rec = {
            "qid": qid, "question": q["question"], "hops": q["hops"],
            "gold": q["gold"], "first_hop": q["first_hop"],
            "second_hop_gold": q["second_hop_gold"],
            "baseline_top5": b_top5,
            "baseline_top5_texts": [texts[i] for i in b_top5],
            "sag2_top5": sres["final_top5"],
            "sag2_top5_texts": [texts[i] for i in sres["final_top5"]],
            "sag2_initial_top10": sres["initial_top10"],
            "sag2_degraded": sres["degraded"],
            "expansion_rounds": sres.get("expansion_rounds", 0),
            **({"subquery_calls": sres["subquery_calls"]} if mode == "subquery" else {}),
            "seed_ids": sres.get("seed_ids", []),
            "new_candidates": sres.get("new_candidates", 0),
            "expansion_skipped": sres.get("expansion_skipped", ""),
            "judge_calls": j_calls, "judge_errors": j_errors,
            "judge_latencies": [round(x, 3) for x in j_lats],
            "recall5_baseline": recall5(q["gold"], b_top5),
            "recall5_sag2": recall5(q["gold"], sres["final_top5"]),
            "elapsed_s": round(elapsed, 1),
            "audit": str(audit.path),
        }
        if mode == "subquery":
            ids = sres["final_topk"]
            rec.update(sag2_topk=ids, sag2_topk_texts=[texts[i] for i in ids],
                       recall_at_k=recall5(q["gold"], ids))
        # 二跳找回(仅首跳命中初始 top10 的问题计入分母)
        first_ok = set(q["first_hop"]) & set(sres["initial_top10"])
        pairs = [(d, d in set(sres["final_top5"]) and d not in set(sres["initial_top10"]))
                 for d in q["second_hop_gold"]]
        rec["first_hop_in_initial_top10"] = bool(first_ok)
        rec["second_hop_pairs"] = pairs
        done[qid] = rec

        save({"as_of": datetime.now().isoformat(), "per_question": list(done.values())})
        print(f"[{qid}] rec base={rec['recall5_baseline']:.2f} "
              f"sag2={rec['recall5_sag2']:.2f} calls={j_calls} "
              f"degraded={rec['sag2_degraded']} {rec['elapsed_s']}s", flush=True)

    # ---------------- 汇总
    ps = [done[q["qid"]] for q in questions]
    n = len(ps)
    if n == 0:
        print("[warn] 没有可评问题(语料 questions 为空或 --quick 未命中 C1)",
              file=sys.stderr)
        return
    avg_rec_base = sum(p["recall5_baseline"] for p in ps) / n
    avg_rec_sag2 = sum(p["recall5_sag2"] for p in ps) / n

    # 二跳找回率
    ok_pairs, ok_rec = [], []
    for p in ps:
        if not p["first_hop_in_initial_top10"]:
            continue
        for d, recovered in p["second_hop_pairs"]:
            ok_pairs.append(d)
            ok_rec.append(recovered)
    hop2_ratio = (sum(ok_rec) / len(ok_pairs)) if ok_pairs else None
    # 参考: 基线对二跳 gold 的召回(全体问题)
    base_hop2_hit, base_hop2_tot = 0, 0
    for p in ps:
        for d in p["second_hop_gold"]:
            base_hop2_tot += 1
            if d in set(p["baseline_top5"]):
                base_hop2_hit += 1
    # SAG2 终榜对二跳 gold 的召回(全体问题)
    sag2_hop2_hit, sag2_hop2_tot = 0, 0
    for p in ps:
        for d in p["second_hop_gold"]:
            sag2_hop2_tot += 1
            if d in set(p["sag2_top5"]):
                sag2_hop2_hit += 1

    summary = {
        "retrieval": mode,
        "chain_rank": chain,
        "adaptive_title_budget": adaptive,
        "expansion": os.environ.get("SAG2ZH_EXPAND_MODE", "").strip() or "tfidf",
        "n_questions": n,
        "recall5_evidence_baseline": round(avg_rec_base, 4),
        "recall5_evidence_sag2": round(avg_rec_sag2, 4),
        "delta": round(avg_rec_sag2 - avg_rec_base, 4),
        "hop2": {
            "first_hop_hit_initial_top10": sum(
                1 for p in ps if p["first_hop_in_initial_top10"]),
            "pairs_total": len(ok_pairs),
            "pairs_recovered_by_expansion": sum(ok_rec),
            "ratio": round(hop2_ratio, 4) if hop2_ratio is not None else None,
            "baseline_top5_second_hop_recall": round(
                base_hop2_hit / base_hop2_tot, 4) if base_hop2_tot else None,
            "sag2_final_second_hop_recall": round(
                sag2_hop2_hit / sag2_hop2_tot, 4) if sag2_hop2_tot else None,
        },
        "judge": {
            "backend": backend,
            "calls": total_judge_calls, "errors": total_judge_errors,
            "avg_latency_s": round(sum(latencies) / max(1, len(latencies)), 3),
            "degraded_questions": [p["qid"] for p in ps if p["sag2_degraded"]],
            "zero_expansion_questions": [p["qid"] for p in ps
                                         if not p.get("expansion_rounds")],
        },
        "run_dir": str(run_dir),
    }
    if mode == "subquery":
        summary.update(top_k=S.subquery_depth(),
                       recall_at_k=round(sum(p["recall_at_k"] for p in ps) / n, 4),
                       complete_at_k=sum(p["recall_at_k"] == 1 for p in ps))
    save({"summary": summary, "per_question": ps})

    # results.md
    lines = ["# 评测结果(SAG2 PoC vs 纯 BM25)", "",
             f"- run: `{run_dir}`", f"- retrieval: `{mode}`",
             f"- 问题数: {n} | 裁判调用: {total_judge_calls} | 裁判错误: {total_judge_errors} | "
             f"平均延迟: {summary['judge']['avg_latency_s']}s | "
             f"降级问题: {summary['judge']['degraded_questions'] or '无'} | "
             f"未扩展: {summary['judge']['zero_expansion_questions'] or '无'}", "",
             "| qid | 问题 | 跳数 | gold | 基线 top5 | 基线 Recall@5 | SAG2 top5 | SAG2 Recall@5 |",
             "|---|---|---|---|---|---|---|---|"]
    for p in ps:
        lines.append(
            f"| {p['qid']} | {p['question']} | {p['hops']} | {p['gold']} "
            f"| {p['baseline_top5']} | {p['recall5_baseline']:.2f} "
            f"| {p['sag2_top5']} | {p['recall5_sag2']:.2f} |")
    lines += ["",
              f"**Recall@5(证据级)**: 基线 {avg_rec_base:.3f} → SAG2 {avg_rec_sag2:.3f}"
              f"(增量 {avg_rec_sag2 - avg_rec_base:+.3f})",
              f"**二跳找回率(首跳命中后)**: {sum(ok_rec)}/{len(ok_pairs)} = "
              f"{summary['hop2']['ratio']}",
              f"二跳 gold 全体召回: 基线 {summary['hop2']['baseline_top5_second_hop_recall']} "
              f"→ SAG2 {summary['hop2']['sag2_final_second_hop_recall']}"]
    if mode == "subquery":
        lines.append(f"Recall@{summary['top_k']} = {summary['recall_at_k']}, "
                     f"集齐 {summary['complete_at_k']}/{n}")
    (run_dir / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines[-4:]))
    print(f"\nresults: {results}")


if __name__ == "__main__":
    main()
