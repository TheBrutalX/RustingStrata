#!/usr/bin/env bash
# Static, comparative agentic long-context test: llama.cpp vs RustingStrata.
#
# Both engines get the SAME 216k-token prompt (tools/data/agentic-longctx-prompt.txt), the SAME tools and the
# SAME turn loop from tools/agentic_client.py. The client executes only allowlisted file tools in a sandbox.
#
# Usage:
#   tools/bench_agentic_longctx.sh LLAMA_URL STRATA_URL [OUT_DIR]
#
#   LLAMA_URL   base URL of llama.cpp (e.g. http://127.0.0.1:8005 or :37511)
#   STRATA_URL  base URL of RustingStrata (e.g. http://127.0.0.1:8006)
#   OUT_DIR     directory for sandboxes, replies and the report (default /tmp/opencode/agentic-bench)
#
# Environment:
#   LLAMA_KEY, STRATA_KEY   API keys (empty when the endpoint is unauthenticated)
#   LLAMA_MODEL, STRATA_MODEL  model ids in /v1/models (default: auto-detect the first one)
#   CTX_MIN     minimum prompt tokens (default 200000)
#   RUNS        runs per engine (default 3)
#   TEMP        sampling temperature (default 0.1)
#   SEED        fixed seed (default 1234)
#   MAX_TURNS   agent tool turns before scoring (default 6)
#   MAX_TOKENS  max tokens per reply (default 2048)
#   REQUEST_TIMEOUT  seconds per HTTP request (default 1800)
#
# Requires python3 (stdlib urllib only) and both servers already up. No GPU access from this script.

set -uo pipefail

fail() { echo "bench_agentic_longctx: $*" >&2; exit 1; }
if (( $# < 2 || $# > 3 )); then
  sed -n '2,29p' "$0" >&2
  exit 2
fi

LLAMA_URL=${1%/}
STRATA_URL=${2%/}
OUT_DIR=${3:-/tmp/opencode/agentic-bench}
CTX_MIN=${CTX_MIN:-200000}
RUNS=${RUNS:-3}
TEMP=${TEMP:-0.1}
SEED=${SEED:-1234}
MAX_TURNS=${MAX_TURNS:-6}
MAX_TOKENS=${MAX_TOKENS:-2048}
REQUEST_TIMEOUT=${REQUEST_TIMEOUT:-1800}

command -v python3 >/dev/null 2>&1 || fail "python3 is required"
mkdir -p "$OUT_DIR" || fail "cannot create $OUT_DIR"

python3 - "$LLAMA_URL" "$STRATA_URL" "$OUT_DIR" "$CTX_MIN" "$RUNS" "$TEMP" "$SEED" "$MAX_TURNS" "$REQUEST_TIMEOUT" "$(cd "$(dirname "$0")" && pwd)" "$MAX_TOKENS" <<'PY'
import json, os, sys, urllib.request

llama, strata, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
ctx_min, runs = int(sys.argv[4]), int(sys.argv[5])
temp, seed, max_turns = float(sys.argv[6]), int(sys.argv[7]), int(sys.argv[8])
timeout, script_dir, max_tokens = int(sys.argv[9]), sys.argv[10], int(sys.argv[11])
sys.path.insert(0, script_dir)
from agentic_client import AgenticClient, ToolBox, DEFAULT_TOOLS

keys = {"llama.cpp": os.environ.get("LLAMA_KEY", ""), "strata": os.environ.get("STRATA_KEY", "")}
models = {"llama.cpp": os.environ.get("LLAMA_MODEL", ""), "strata": os.environ.get("STRATA_MODEL", "")}
labels = {"llama.cpp": "llama.cpp", "strata": os.environ.get("STRATA_LABEL", "strata")}
engines = [("llama.cpp", llama), ("strata", strata)]
only = os.environ.get("ONLY_ENGINE", "").lower()
if only == "llama":
    engines = engines[:1]
elif only == "strata":
    engines = engines[1:]
elif only:
    raise SystemExit(f"ONLY_ENGINE must be llama or strata, got {only}")
prompt = open(os.path.join(script_dir, "data", "agentic-longctx-prompt.txt")).read()
instructions = open(os.path.join(script_dir, "data", "agentic-instructions.md")).read()

# The expected answer comes from the same deterministic generator used for the static prompt.
expected = []
for i in range(24):
    svc = ("payments", "search", "ledger", "queue")[i % 4]
    sev = "critical" if i % 3 == 0 else ("warning" if i % 3 == 1 else "info")
    if sev == "critical" or svc == "payments":
        expected.append(f"INC-{i:03d}")
expected = sorted(expected)

def health(url, key):
    headers = {"Authorization": "Bearer " + key} if key else {}
    try:
        with urllib.request.urlopen(urllib.request.Request(url + "/health", headers=headers), timeout=10) as r:
            return r.status == 200
    except Exception:
        return False

clients = {}
for name, url in engines:
    if not health(url, keys[name]):
        raise SystemExit(f"{name} is not healthy at {url}")
    c = AgenticClient(url, keys[name], models[name] or None, timeout=timeout)
    c.model = c.model_id()
    clients[name] = c

counts = {name: c.token_count(prompt) for name, c in clients.items()}
for name, n in counts.items():
    print(f"{labels[name]}: static prompt = {n} tokens", flush=True)
if min(counts.values()) < ctx_min:
    raise SystemExit(f"prompt below CTX_MIN {ctx_min}: {counts}")

def parse_ids(content):
    try:
        v = json.loads(content)
        if isinstance(v, list):
            return sorted(str(x) for x in v)
    except Exception:
        pass
    return None

results = []
for name, client in clients.items():
    for run in range(1, runs + 1):
        sandbox = os.path.join(out_dir, f"workspace-{labels[name].replace('.','_')}-run{run}")
        toolbox = ToolBox(sandbox, instructions)
        try:
            res = client.run(prompt, tools=DEFAULT_TOOLS, temperature=temp, seed=seed,
                             max_tokens=max_tokens, max_turns=max_turns, toolbox=toolbox,
                             template_kwargs={"arrow_memory": False})
        except Exception as e:
            results.append({"engine": labels[name], "run": run, "error": str(e)})
            print(f"{labels[name]} run {run}: failed: {e}", flush=True)
            continue
        dest = os.path.join(sandbox, "out", "incidents.json")
        written = parse_ids(open(dest).read()) if os.path.exists(dest) else None
        used = [c["tool"] for c in toolbox.calls]
        sub = toolbox.submitted or {}
        s_read = 1 if "read_file" in used else 0
        s_write = 2 if written == expected else 0
        s_submit = 2 if sub.get("ids") == expected and sub.get("count") == len(expected) else 0
        s_budget = 1 if toolbox.submitted is not None and res["turns"] <= max_turns else 0
        last = res["transcript"][-1]
        usage = last.get("usage", {})
        tim = last.get("timings", {})
        rec = {"engine": labels[name], "run": run, "score": s_read + s_write + s_submit + s_budget,
               "read": s_read, "write": s_write, "submit": s_submit, "budget": s_budget,
               "turns": res["turns"], "tools_used": used, "written": written,
               "submitted": sub, "wall_s": res["wall_s"],
               "prompt_tokens": usage.get("prompt_tokens"),
               "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
               "decode_tok_s": tim.get("predicted_per_second"),
               "finish": last.get("choices", [{}])[0].get("finish_reason")}
        results.append(rec)
        print(f"{labels[name]} run {run}: {rec['score']}/6 (read {s_read}, write {s_write}, submit {s_submit}, budget {s_budget}), "
              f"turns {rec['turns']}, decode {rec['decode_tok_s']} tok/s, wall {rec['wall_s']}s", flush=True)
        with open(os.path.join(out_dir, f"{labels[name].replace('.','_')}-run{run}.json"), "w") as f:
            json.dump(rec, f, indent=2)
        with open(os.path.join(out_dir, f"{labels[name].replace('.','_')}-run{run}-transcript.json"), "w") as f:
            json.dump({"calls": toolbox.calls, "transcript": res["transcript"]}, f, indent=2)

report = {"prompt_file": "tools/data/agentic-longctx-prompt.txt", "prompt_tokens": counts,
          "ctx_min": ctx_min, "runs": runs, "temperature": temp, "seed": seed,
          "max_turns": max_turns, "expected_ids": expected, "results": results}
with open(os.path.join(out_dir, "report.json"), "w") as f:
    json.dump(report, f, indent=2)

print("\n| engine | run | score | read | write | submit | turns | decode tok/s | wall s |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for r in results:
    if "error" in r:
        print(f"| {r['engine']} | {r['run']} | ERROR | - | - | - | - | - | - |")
    else:
        print(f"| {r['engine']} | {r['run']} | {r['score']}/6 | {r['read']} | {r['write']}/2 | {r['submit']}/2 | "
              f"{r['turns']} | {r['decode_tok_s']} | {r['wall_s']} |")
totals = {}
for r in results:
    if "score" in r:
        totals.setdefault(r["engine"], []).append(r["score"])
print("\nTotals: " + ", ".join(f"{k} {sum(v)}/{6*len(v)}" for k, v in totals.items()) + f" -> {out_dir}/report.json")
PY
