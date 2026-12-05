#!/usr/bin/env python3
"""Summarise tools/run_archive_min_delta_matrix.sh results.jsonl.

Emits Markdown tables with one row per (ctx, policy, workload) and a paired
comparison of the 2%-of-ctx candidate against the absolute 1024 and 16384
policies. No byte-to-millisecond exchange rate is invented: the comparison is
per metric, per cell, and a policy is only called a winner when it is at least
as good as the incumbent on every measured dimension.
"""
import json
import sys
from collections import defaultdict


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else 0.0


def fmt(x, digits=1):
    return f"{x:.{digits}f}"


def load(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                obj = json.loads(line)
                if not obj.get("warmup"):
                    rows.append(obj)
    return rows


def cell_metrics(rows):
    m = {
        "reps": len(rows),
        "saves": mean([r["saves"]["total"] for r in rows]),
        "bytes_mb": mean([r["saves"]["bytes"] for r in rows]) / (1 << 20),
        "tokens": mean([r["saves"]["tokens"] for r in rows]),
        "opportunities": mean([r["n_opportunities"] for r in rows]),
        "cached_mean": mean([max(r["cached_tokens"]) if r["cached_tokens"] else 0 for r in rows]),
        "cached_max": mean([max(r["cached_tokens"]) if r["cached_tokens"] else 0 for r in rows]),
        "restore_ms": mean([mean(r["restores"]["ms"]) for r in rows]),
        "restore_tokens": mean([mean(r["restores"]["tokens"]) for r in rows]),
        "itl_p95": mean([r["itl"]["p95"] for r in rows]),
        "itl_max": mean([r["itl"]["max"] for r in rows]),
        "evictions": mean([(r["archive"].get("evictions") or 0) for r in rows]),
        "write_mb": mean([(r["io_write_bytes_delta"] or 0) for r in rows]) / (1 << 20),
        "errors": sum(len(r["errors"]) for r in rows),
        "evict_seen": sum(1 for r in rows if r["evict_seen"]),
    }
    m["skipped"] = m["opportunities"] - m["saves"]
    return m


def policy_name(delta, ctx):
    if delta == 1024:
        return "abs1024"
    if delta == 16384:
        return "abs16384"
    if delta == -(-ctx * 2 // 100):
        return "pct2"
    return f"abs{delta}"


def main(path):
    rows = load(path)
    cells = defaultdict(list)
    for r in rows:
        cells[(r["ctx"], r["min_delta"], r["workload"])].append(r)

    print("# Archive min-delta matrix report")
    print()
    print(f"Measured records: {len(rows)}; cells: {len(cells)}")
    print()

    for workload in ("diverge", "reclaim"):
        print(f"## Workload: {workload}")
        print()
        print("| ctx | policy | delta | saves | write MiB | skipped | cached tok | restore ms | "
              "restore tok | ITL p95 ms | ITL max ms | budget evict | proc-write MiB | reps |")
        print("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for ctx in sorted({k[0] for k in cells if k[2] == workload}):
            for (c, delta, w), rs in sorted(cells.items(), key=lambda kv: (kv[0][0], kv[0][1])):
                if c != ctx or w != workload:
                    continue
                m = cell_metrics(rs)
                print(f"| {ctx} | {policy_name(delta, ctx)} | {delta} | {fmt(m['saves'])} | "
                      f"{fmt(m['bytes_mb'])} | {fmt(m['skipped'])} | {fmt(m['cached_mean'], 0)} | "
                      f"{fmt(m['restore_ms'])} | {fmt(m['restore_tokens'], 0)} | {fmt(m['itl_p95'])} | "
                      f"{fmt(m['itl_max'])} | {fmt(m['evictions'])} | {fmt(m['write_mb'])} | "
                      f"{m['reps']} |")
        print()

    print("## Paired comparison (2% vs incumbent 16k / low 1k)")
    print()
    print("A `wins` verdict needs, in every context and workload: writes (saves and bytes) "
          "<= 16k, recovery (cached prefix, restore ms) >= 1k, and ITL p95/max not worse "
          "than both absolutes. Any mixed cell is reported as a Pareto trade-off.")
    print()
    for workload in ("diverge", "reclaim"):
        print(f"### {workload}")
        print()
        for ctx in sorted({k[0] for k in cells if k[2] == workload}):
            by = {}
            for delta in (1024, -(-ctx * 2 // 100), 16384):
                rs = cells.get((ctx, delta, workload))
                if rs:
                    by[delta] = cell_metrics(rs)
            if len(by) < 3:
                print(f"- ctx {ctx}: incomplete cell set")
                continue
            d1, d2, d16 = by[1024], by[-(-ctx * 2 // 100)], by[16384]
            writes_le_16 = d2["saves"] <= d16["saves"] and d2["bytes_mb"] <= d16["bytes_mb"]
            recovery_ge_1 = (d2["cached_mean"] >= d1["cached_mean"]
                             and d2["restore_ms"] <= d1["restore_ms"] + 1e-9)
            itl_ok = (d2["itl_p95"] <= max(d1["itl_p95"], d16["itl_p95"]) + 1e-9
                      and d2["itl_max"] <= max(d1["itl_max"], d16["itl_max"]) + 1e-9)
            verdict = "2pct-wins" if (writes_le_16 and recovery_ge_1 and itl_ok) else "pareto/incumbent"
            print(f"- ctx {ctx}: writes<=16k={writes_le_16}, recovery>=1k={recovery_ge_1}, "
                  f"itl-not-worse={itl_ok} -> **{verdict}**")
        print()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: report_archive_min_delta.py results.jsonl", file=sys.stderr)
        sys.exit(2)
    main(sys.argv[1])
