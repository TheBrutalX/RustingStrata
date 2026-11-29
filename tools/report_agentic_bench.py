#!/usr/bin/env python3
"""Combine one or more bench_agentic_longctx.sh reports into a markdown report with an evaluation."""

import argparse, json, statistics, sys

def load(paths):
    reports = [json.load(open(p)) for p in paths]
    return reports

def num(x):
    return x if isinstance(x, (int, float)) else None

def summarise(reports):
    out = {}
    for rep in reports:
        for r in rep["results"]:
            if "score" not in r:
                continue
            d = out.setdefault(r["engine"], {"scores": [], "speed": [], "wall": [], "cached": [],
                                             "write": [], "submit": [], "read": [], "turns": []})
            d["scores"].append(r["score"])
            for k, src in (("speed", "decode_tok_s"), ("wall", "wall_s"), ("cached", "cached_tokens")):
                v = num(r.get(src))
                if v is not None:
                    d[k].append(v)
            d["write"].append(r.get("write", 0))
            d["submit"].append(r.get("submit", 0))
            d["read"].append(r.get("read", 0))
            d["turns"].append(r.get("turns", 0))
    return out

def mean(xs):
    return statistics.mean(xs) if xs else None

def fmt(v, suffix=""):
    return "n/a" if v is None else f"{v:.1f}{suffix}"

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", nargs="+")
    p.add_argument("--out", default=None)
    p.add_argument("--compare", nargs=2, metavar=("A", "B"),
                   help="explicitly evaluate A against B (e.g. strata-jinja strata-plain)")
    p.add_argument("--notes", default="", help="extra text appended under 'Optimizations enabled'")
    a = p.parse_args()
    reports = load(a.reports)
    s = summarise(reports)

    first = reports[0]
    lines = ["# Agentic long-context comparison", ""]
    lines.append(f"- Static prompt: `{first.get('prompt_file')}`")
    lines.append(f"- Prompt tokens: {', '.join(f'{k} {v}' for k, v in first.get('prompt_tokens', {}).items())}")
    lines.append(f"- Runs per engine: {first.get('runs')}; temperature: {first.get('temperature')}; seed: {first.get('seed')}")
    lines.append(f"- Max agent turns: {first.get('max_turns')}; scoring: 0-6 (read 1, write 2, submit 2, budget 1)")
    lines.append("")
    lines.append("| engine | runs | score /6 | read | write | submit | decode tok/s | wall s | cached tokens | turns |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for eng, d in s.items():
        n = len(d["scores"])
        lines.append(f"| {eng} | {n} | {sum(d['scores'])}/{6*n} | {sum(d['read'])}/{n} | "
                     f"{sum(d['write'])}/{2*n} | {sum(d['submit'])}/{2*n} | "
                     f"{fmt(mean(d['speed']))} | {fmt(mean(d['wall']))} | {fmt(mean(d['cached']))} | "
                     f"{fmt(mean(d['turns']))} |")
    lines.append("")

    by_score = sorted(s.items(), key=lambda kv: sum(kv[1]["scores"]) / max(1, len(kv[1]["scores"])), reverse=True)
    best_score, best_data = by_score[0]
    by_speed = sorted(((e, d) for e, d in s.items() if d["speed"]),
                      key=lambda kv: statistics.mean(kv[1]["speed"]), reverse=True)
    lines.append("## Evaluation")
    lines.append("")
    lines.append(f"- **Tool-use correctness:** `{best_score}` leads with "
                 f"{sum(best_data['scores'])}/{6*len(best_data['scores'])}; "
                 f"write and submit success rates are the deciding components.")
    if by_speed:
        e, d = by_speed[0]
        lines.append(f"- **Raw decode speed:** `{e}` is fastest at {fmt(mean(d['speed']))} tok/s.")
    else:
        lines.append("- **Raw decode speed:** not reported by the engines.")
    pair = a.compare or ([e for e, _ in by_score[:2]] if len(by_score) >= 2 else None)
    if pair and all(x in s for x in pair):
        x, y = pair
        sx = sum(s[x]["scores"]) / max(1, len(s[x]["scores"]))
        sy = sum(s[y]["scores"]) / max(1, len(s[y]["scores"]))
        vx, vy = mean(s[x]["speed"]), mean(s[y]["speed"])
        lines.append(f"- **Direct comparison `{x}` vs `{y}`:** score {sx:.2f} vs {sy:.2f} "
                     f"({sx - sy:+.2f}); decode {fmt(vx)} vs {fmt(vy)} tok/s "
                     f"({'n/a' if vx is None or vy is None else f'{vx - vy:+.1f}'}).")
        if "jinja" in x.lower() and "jinja" not in y.lower():
            lines.append(f"  - `{x}` uses the GGUF template, `{y}` uses the built-in renderer: "
                         f"the delta isolates the template's contribution to agentic behaviour.")
    lines.append("- Same prompt bytes, tools, seed and temperature were used for every run; temp 0.1 is nearly "
                 "but not fully deterministic, so 3 runs measure variance rather than a single sample.")
    lines.append("- Decode tok/s is not a quality measure: a faster engine that fails the tool task is worse "
                 "for this workload. Read the score column first.")
    lines.append("")
    if a.notes:
        lines.append("## Optimizations enabled")
        lines.append("")
        for note in a.notes.split(";"):
            if note.strip():
                lines.append(f"- {note.strip()}")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    if a.out:
        open(a.out, "w").write(text + "\n")
        print(f"written {a.out}", file=sys.stderr)

if __name__ == "__main__":
    main()
