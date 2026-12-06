#!/usr/bin/env bash
# Automatic-checkpoint benchmark for --slot-archive-min-delta.
#
# Unlike tools/bench_slot_archive.sh (which drives explicit synchronous
# `action=checkpoint` requests with min-delta=1), this driver exercises the two
# automatic triggers through the server policy: multi-turn divergence on a
# single slot and idle-victim reclaim under --parallel 3 --kv-unified. Every
# server is started with a fresh temporary archive and a fixed 4 GiB budget.
#
# Usage: tools/bench_archive_min_delta.sh MODEL BIN SERVER_DIR [PORT]
#
# Environment (required / important):
#   BENCH_CTX          configured --ctx, shared total under --kv-unified
#   BENCH_MIN_DELTA    --slot-archive-min-delta for this run
#   BENCH_WORKLOAD     diverge | reclaim (default diverge)
#   BENCH_OUT          JSONL file to append one metrics record to
#   BENCH_REP          repetition label (default 1)
#   BENCH_WARMUP       1 = uncounted warm-up (no metrics record)
#   BENCH_CHARS_TOKEN  approximate prompt characters per token (default 4)
#   LOAD_TIMEOUT       seconds to wait for the model load (default 600)
#   REQUEST_TIMEOUT    seconds per HTTP request (default 1200)
#
# The caller owns the GPU lock (strata-gpu-lock) and must stop any other model
# service first. python3 (stdlib only) and a CUDA GPU are required.

set -uo pipefail

usage() {
  cat <<'EOF'
Usage: tools/bench_archive_min_delta.sh MODEL BIN SERVER_DIR [PORT]

Environment: BENCH_CTX, BENCH_MIN_DELTA, BENCH_WORKLOAD (diverge|reclaim),
             BENCH_OUT, BENCH_REP, BENCH_WARMUP, BENCH_CHARS_TOKEN,
             LOAD_TIMEOUT, REQUEST_TIMEOUT
EOF
}

fail() { echo "bench_archive_min_delta: $*" >&2; exit 1; }

if (( $# < 3 || $# > 4 )); then usage >&2; exit 2; fi

MODEL_ARG=$1 BIN_ARG=$2 SERVER_DIR_ARG=$3 PORT=${4:-8080}
CTX=${BENCH_CTX:?BENCH_CTX is required}
MIN_DELTA=${BENCH_MIN_DELTA:?BENCH_MIN_DELTA is required}
WORKLOAD=${BENCH_WORKLOAD:-diverge}
OUT=${BENCH_OUT:-}
REP=${BENCH_REP:-1}
WARMUP=${BENCH_WARMUP:-0}
CHARS_TOKEN=${BENCH_CHARS_TOKEN:-4}
LOAD_TIMEOUT=${LOAD_TIMEOUT:-600}
REQUEST_TIMEOUT=${REQUEST_TIMEOUT:-1200}

[[ "$PORT" =~ ^[0-9]+$ ]] && (( PORT >= 1 && PORT <= 65534 )) || fail "PORT must be 1..65534: $PORT"
[[ "$CTX" =~ ^[0-9]+$ ]] && (( CTX >= 8192 )) || fail "BENCH_CTX must be a number >= 8192"
[[ "$MIN_DELTA" =~ ^[0-9]+$ ]] || fail "BENCH_MIN_DELTA must be a number"
[[ "$WORKLOAD" == diverge || "$WORKLOAD" == reclaim ]] || fail "BENCH_WORKLOAD must be diverge or reclaim"
[[ "$CHARS_TOKEN" =~ ^[0-9]+$ ]] && (( CHARS_TOKEN >= 1 )) || fail "BENCH_CHARS_TOKEN must be >= 1"
[[ -n "$OUT" ]] || fail "BENCH_OUT is required"
case "$WORKLOAD" in
  diverge) PARALLEL=1; UNIFIED=() ;;
  reclaim) PARALLEL=3; UNIFIED=(--kv-unified) ;;
esac

abspath() { python3 -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$1"; }
MODEL=$(abspath "$MODEL_ARG"); SERVER_DIR=$(abspath "$SERVER_DIR_ARG")
if [[ "$BIN_ARG" == */* ]]; then BIN=$(abspath "$BIN_ARG"); else BIN=$(command -v -- "$BIN_ARG" || true); fi
[[ -f "$MODEL" ]] || fail "MODEL is not a file: $MODEL_ARG"
[[ -n "$BIN" && -x "$BIN" ]] || fail "BIN is not executable: $BIN_ARG"
[[ -d "$SERVER_DIR" ]] || fail "SERVER_DIR is not a directory: $SERVER_DIR_ARG"

WORK=$(mktemp -d "${TMPDIR:-/tmp}/strata-min-delta.XXXXXX") || fail "could not create temp dir"
ARCHIVE="$WORK/archive"; LOG="$WORK/server.log"; PID1=""

alive() { local s; s=$(ps -o stat= -p "$1" 2>/dev/null) || return 1; [[ "$s" != *Z* ]]; }
stop_server() {
  local pid=$1 i
  [[ -n "$pid" ]] || return 0
  kill "$pid" 2>/dev/null || true
  for ((i = 0; i < 100; i++)); do alive "$pid" || break; sleep 0.1; done
  kill -9 "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
}
cleanup() { stop_server "${PID1:-}"; rm -rf -- "$WORK"; }
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

run_py() { python3 - "$@" <<'PY'
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request

CONTINUE = "Continue with one short sentence."
PARAGRAPH = (
    "Archived conversations are replayed in fixed token segments so that a "
    "new checkpoint only writes the suffix that has not already been stored "
    "under the same model fingerprint and parent chain. The minimum growth "
    "filter decides whether an extension is large enough to justify a new "
    "entry; no prefix and an exact duplicate bypass it, while a graceful "
    "shutdown checkpoint forces a save. Decode and prefill share one model "
    "thread, so inter-token gaps are sampled while another slot is being "
    "checkpointed or restored. The writer owns the archive lock and commits "
    "the manifest after the bounded GPU copies finish. "
)

SAVE_RE = re.compile(r"archive: saved slot (\d+) reason=(\w+) n=(\d+) bytes=(\d+) ms=([\d.]+)")
RESTORE_RE = re.compile(r"archive: restored slot (\d+) n=(\d+) ms=([\d.]+)")


def as_obj(v):
    return v if isinstance(v, dict) else {}


def as_int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


def brief(v, limit=200):
    t = v if isinstance(v, str) else json.dumps(v, sort_keys=True)
    return t if len(t) <= limit else t[:limit] + "..."


def http(base, method, path, payload=None, timeout=1200.0):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(base.rstrip("/") + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            code = resp.status
    except urllib.error.HTTPError as err:
        raw, code = err.read(), err.code
    except Exception as err:
        return None, str(err)
    text = raw.decode("utf-8", "replace")
    try:
        return code, json.loads(text)
    except ValueError:
        return code, text


def chat(base, messages, timeout, conv=None, max_tokens=16, stream=False, include_usage=False):
    payload = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": stream,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if conv is not None:
        payload["conversation_id"] = conv
    if include_usage:
        payload["stream_options"] = {"include_usage": True}
    t0 = time.monotonic()
    if not stream:
        code, body = http(base, "POST", "/v1/chat/completions", payload, timeout)
        return code, as_obj(body), (time.monotonic() - t0) * 1e3, [], as_obj(body).get("usage") or {}
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        base.rstrip("/") + "/v1/chat/completions", data=data,
        headers={"Content-Type": "application/json"}, method="POST")
    deltas, usage, reply, code = [], {}, "", 200
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            code = resp.status
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                frag = line[5:].strip()
                if frag == "[DONE]":
                    break
                try:
                    obj = json.loads(frag)
                except ValueError:
                    continue
                if obj.get("usage"):
                    usage = obj["usage"]
                for choice in obj.get("choices") or []:
                    delta = as_obj(choice.get("delta"))
                    text = delta.get("content") or delta.get("reasoning_content")
                    if isinstance(text, str) and text:
                        deltas.append(time.monotonic())
                        reply += text
    except urllib.error.HTTPError as err:
        code = err.code
    except Exception as err:
        return None, str(err), (time.monotonic() - t0) * 1e3, [], {}
    wall = (time.monotonic() - t0) * 1e3
    itl = [(b - a) * 1e3 for a, b in zip(deltas, deltas[1:])]
    return code, reply, wall, itl, usage


def reply_of(body):
    try:
        msg = body["choices"][0]["message"]
        text = msg.get("content") or msg.get("reasoning_content")
        return text if isinstance(text, str) else ""
    except (KeyError, IndexError, TypeError):
        return ""


def build_prompt(label, target_tokens, cpt):
    target_chars = max(2048, int(target_tokens) * cpt)
    parts = [label + ". "]
    total = len(parts[0])
    while total < target_chars:
        parts.append(PARAGRAPH)
        total += len(PARAGRAPH)
    parts.append("\n\nAnswer with one short sentence.")
    return "".join(parts)


def cached_of(usage):
    try:
        return as_int(usage["prompt_tokens_details"]["cached_tokens"])
    except (KeyError, TypeError):
        return 0


def pct(values, p):
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def log_stats(path):
    saves, restores = [], []
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                m = SAVE_RE.search(line)
                if m:
                    saves.append({"reason": m.group(2), "tokens": int(m.group(3)),
                                  "bytes": int(m.group(4)), "ms": float(m.group(5))})
                    continue
                m = RESTORE_RE.search(line)
                if m:
                    restores.append({"tokens": int(m.group(2)), "ms": float(m.group(3))})
    except OSError:
        pass
    return saves, restores


def archive_stats(archive_dir):
    def load(name, key):
        try:
            with open(os.path.join(archive_dir, name), "r", encoding="utf-8") as f:
                obj = json.load(f)
        except (OSError, ValueError):
            return []
        rows = as_obj(obj).get(key)
        return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []

    entries = load("manifest.json", "entries")
    segments = load("segments.json", "segments")
    state_bytes = 0
    for e in entries:
        name = e.get("state_file")
        if isinstance(name, str):
            try:
                state_bytes += os.path.getsize(os.path.join(archive_dir, name))
            except OSError:
                pass
    seg_bytes = 0
    for row in segments:
        sid = row.get("id")
        if isinstance(sid, str):
            try:
                seg_bytes += os.path.getsize(os.path.join(archive_dir, "segments", sid[:2], sid + ".seg"))
            except OSError:
                pass

    def size(name):
        try:
            return os.path.getsize(os.path.join(archive_dir, name))
        except OSError:
            return 0

    return {"entries": len(entries), "state_bytes": state_bytes, "segment_rows": len(segments),
            "segment_bytes": seg_bytes, "manifest_bytes": size("manifest.json"),
            "segments_json_bytes": size("segments.json")}


def io_write_bytes(pid):
    try:
        with open("/proc/%d/io" % pid, "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("write_bytes:"):
                    return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return None


def run_diverge(base, ctx, cpt, timeout, errors):
    convs = ["bench-A", "bench-B"]
    histories = {}
    reqs = []
    # Counts only the 10 growth-turn switches below, not the two seed switches,
    # the restore-probe switch or the final stream restore. It is a progress
    # counter, NOT a complete save-opportunity count: never subtract it from
    # saves.total to derive a skip count.
    opportunities = 0
    seed = max(2048, ctx // 4)
    for conv in convs:
        prompt = build_prompt(conv, seed, cpt)
        code, body, wall, itl, usage = chat(base, [{"role": "user", "content": prompt}], timeout, conv)
        reply = reply_of(body)
        if code != 200 or not reply:
            errors.append("seed %s: status=%s body=%s" % (conv, code, brief(body)))
        histories[conv] = [{"role": "user", "content": prompt},
                           {"role": "assistant", "content": reply or "..."}]
        reqs.append({"phase": "seed", "prompt_tokens": as_int(usage.get("prompt_tokens")),
                     "cached": cached_of(usage), "wall_ms": wall})
    sizes = [768] * 8 + [5120] * 2
    for step, size in enumerate(sizes):
        conv = convs[step % 2]
        history = list(histories[conv])
        if size == 768:
            text = "%s (turn %d)" % (CONTINUE, step)
        else:
            text = build_prompt("long turn %d" % step, size, cpt)
        history.append({"role": "user", "content": text})
        code, body, wall, itl, usage = chat(base, history, timeout, conv)
        reply = reply_of(body)
        if code != 200 or not reply:
            errors.append("turn %d: status=%s body=%s" % (step, code, brief(body)))
        histories[conv] = history + [{"role": "assistant", "content": reply or "..."}]
        reqs.append({"phase": "turn-%d" % step, "prompt_tokens": as_int(usage.get("prompt_tokens")),
                     "cached": cached_of(usage), "wall_ms": wall, "itl": itl})
        # Each switch away from the other conversation is one automatic
        # divergence checkpoint opportunity for the slot it vacates.
        opportunities += 1
    # Restore probe: switch to a third conversation (forces a divergence
    # checkpoint of the resident one), then stream the first conversation back
    # so cached_tokens and decode gaps are sampled across the archive restore.
    code, body, wall, _, _ = chat(base, [{"role": "user", "content": "Unrelated probe. " + PARAGRAPH * 2}],
                                  timeout, "bench-probe")
    if code != 200:
        errors.append("probe switch: status=%s" % code)
    stream_messages = histories[convs[0]] + [{"role": "user", "content": CONTINUE}]
    code, reply, wall, itl, usage = chat(base, stream_messages, timeout, convs[0],
                                         max_tokens=96, stream=True, include_usage=True)
    if code != 200:
        errors.append("restore stream: status=%s" % code)
    reqs.append({"phase": "restore-stream", "prompt_tokens": as_int(usage.get("prompt_tokens")),
                 "cached": cached_of(usage), "wall_ms": wall, "itl": itl})
    return reqs, opportunities


def run_reclaim(base, ctx, cpt, timeout, errors):
    canary_itl, canary_usage, canary_err = [], {}, []
    stop = threading.Event()

    def canary():
        try:
            code, reply, wall, itl, usage = chat(
                base, [{"role": "user", "content": build_prompt("canary", 1024, cpt)}],
                timeout, "canary", max_tokens=2048, stream=True, include_usage=True)
            canary_itl.extend(itl)
            canary_usage.update(usage)
            if code != 200:
                canary_err.append("status=%s" % code)
        except Exception as err:
            canary_err.append(str(err))

    worker = threading.Thread(target=canary, daemon=True)
    worker.start()
    time.sleep(1.0)

    reqs = []
    # Counts only the 8 grow/victim stages below, not the victim seed or the
    # conversation switches. It is a progress counter, NOT a complete
    # save-opportunity count: never subtract it from saves.total to derive a
    # skip count.
    opportunities = 0
    victim = build_prompt("victim", max(2048, ctx // 5), cpt)
    code, body, wall, _, usage = chat(base, [{"role": "user", "content": victim}], timeout, "victim")
    if code != 200 or not reply_of(body):
        errors.append("victim seed: status=%s body=%s" % (code, brief(body)))
    reqs.append({"phase": "victim-seed", "prompt_tokens": as_int(usage.get("prompt_tokens")),
                 "cached": cached_of(usage), "wall_ms": wall})

    grow = [{"role": "user", "content": victim},
            {"role": "assistant", "content": reply_of(body) or "..."}]
    for stage in range(4):
        grow.append({"role": "user", "content": build_prompt("grow %d" % stage, max(2048, ctx // 8), cpt)})
        code, body, wall, _, usage = chat(base, grow, timeout, "grower")
        reply = reply_of(body)
        if code != 200 or not reply:
            errors.append("grow %d: status=%s body=%s" % (stage, code, brief(body)))
        grow.append({"role": "assistant", "content": reply or "..."})
        reqs.append({"phase": "grow-%d" % stage, "prompt_tokens": as_int(usage.get("prompt_tokens")),
                     "cached": cached_of(usage), "wall_ms": wall})
        opportunities += 1

    victim_messages = [{"role": "user", "content": victim},
                       {"role": "assistant", "content": "..."}]
    for stage in range(4):
        victim_messages.append({"role": "user", "content": build_prompt("victim %d" % stage, 4096, cpt)})
        code, body, wall, _, usage = chat(base, victim_messages, timeout, "victim")
        reply = reply_of(body)
        if code != 200 or not reply:
            errors.append("victim %d: status=%s body=%s" % (stage, code, brief(body)))
        victim_messages.append({"role": "assistant", "content": reply or "..."})
        reqs.append({"phase": "victim-%d" % stage, "prompt_tokens": as_int(usage.get("prompt_tokens")),
                     "cached": cached_of(usage), "wall_ms": wall})
        opportunities += 1

    # Give the canary a little longer to overlap the last reclaim, then stop it.
    time.sleep(2.0)
    stop.set()
    worker.join(timeout=10.0)
    errors.extend("canary: " + e for e in canary_err)
    return reqs, opportunities, canary_itl, canary_usage


def tail(path, limit=65536):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - limit))
            return f.read().rstrip()
    except OSError as err:
        return "could not read %s: %s" % (path, err)


def log_loaded(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 65536))
            return "loaded " in f.read()
    except OSError:
        return False


def alive(pid):
    try:
        with open("/proc/%d/status" % pid, "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("State:"):
                    return not line.split()[1].startswith("Z")
    except (OSError, IndexError):
        pass
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def wait_ready(base, log_path, pid, timeout):
    deadline = time.monotonic() + timeout
    loaded = False
    while time.monotonic() < deadline:
        if not alive(pid):
            print("server exited while loading; last log lines:", file=sys.stderr)
            print(tail(log_path), file=sys.stderr)
            return 1
        if not loaded and log_loaded(log_path):
            loaded = True
        if loaded:
            code, _ = http(base, "GET", "/health", None, 2.0)
            if code == 200:
                return 0
        time.sleep(0.5)
    print("timed out waiting for %s; last log lines:" % base, file=sys.stderr)
    print(tail(log_path), file=sys.stderr)
    return 1


def seconds(text, default):
    try:
        return float(text)
    except (TypeError, ValueError):
        return default


def main(argv):
    if len(argv) < 4:
        print("usage: driver.py MODE BASE_URL ...", file=sys.stderr)
        return 2
    mode, base = argv[1], argv[2]
    if mode == "wait":
        return wait_ready(base, argv[3], int(argv[4]), seconds(argv[5], 600.0))
    if mode != "run":
        print("unknown mode: %s" % mode, file=sys.stderr)
        return 2
    (archive_dir, log_path, ctx, min_delta, workload, cpt, rep, out_path,
     warmup, pid_text, timeout_text) = argv[3:14]
    ctx, min_delta, cpt, rep, warmup = (int(ctx), int(min_delta), int(cpt), int(rep), int(warmup) == 1)
    timeout = seconds(timeout_text, 1200.0)
    pid = int(pid_text)
    errors = []
    io_before = io_write_bytes(pid)
    if workload == "diverge":
        reqs, opportunities = run_diverge(base, ctx, cpt, timeout, errors)
        itl = [x for r in reqs for x in r.get("itl", [])]
    else:
        reqs, opportunities, itl, usage = run_reclaim(base, ctx, cpt, timeout, errors)
    io_after = io_write_bytes(pid)
    saves, restores = log_stats(log_path)
    code, archive_body = http(base, "GET", "/slots/archive", None, timeout)
    archive = as_obj(archive_body)
    if code != 200:
        errors.append("GET /slots/archive: status=%s" % code)
    # The hit/miss/restore/eviction/failure counters are exposed under
    # GET /api/stats -> "archive"; GET /slots/archive only lists entries.
    scode, stats_body = http(base, "GET", "/api/stats", None, timeout)
    counters = as_obj(as_obj(stats_body).get("archive"))
    if scode != 200:
        errors.append("GET /api/stats: status=%s" % scode)
    files = archive_stats(archive_dir)
    by_reason = {}
    for s in saves:
        by_reason.setdefault(s["reason"], {"count": 0, "bytes": 0, "tokens": 0, "ms": []})
        b = by_reason[s["reason"]]
        b["count"] += 1
        b["bytes"] += s["bytes"]
        b["tokens"] += s["tokens"]
        b["ms"].append(s["ms"])
    for b in by_reason.values():
        b["ms_p95"] = pct(b.pop("ms"), 0.95)
    record = {
        "ctx": ctx, "min_delta": min_delta, "workload": workload, "rep": rep, "warmup": warmup,
        "n_requests": len(reqs), "n_opportunities": opportunities,
        "saves": {"total": len(saves), "bytes": sum(s["bytes"] for s in saves),
                  "tokens": sum(s["tokens"] for s in saves), "by_reason": by_reason,
                  "ms_p95": pct([s["ms"] for s in saves], 0.95)},
        "restores": {"total": len(restores), "tokens": [r["tokens"] for r in restores],
                     "ms": [r["ms"] for r in restores]},
        "requests": reqs,
        "cached_tokens": [r["cached"] for r in reqs],
        "prompt_tokens": [r["prompt_tokens"] for r in reqs],
        "wall_ms": [r["wall_ms"] for r in reqs],
        "itl": {"n": len(itl), "p50": pct(itl, 0.5), "p95": pct(itl, 0.95),
                "max": max(itl) if itl else 0.0},
        "archive": {k: (counters.get(k) if k in ("hits", "misses", "restores", "evictions",
                                                 "expired", "failures") else archive.get(k))
                    for k in ("used_bytes", "budget_bytes", "entries", "hits", "misses",
                              "restores", "evictions", "expired", "failures")},
        "files": files,
        "io_write_bytes_delta": (io_after - io_before) if (io_before is not None and io_after is not None) else None,
        "evict_seen": any(s["reason"] in ("evict", "reclaim") for s in saves),
        "errors": errors,
    }
    if not warmup:
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")
    print("record: ctx=%d delta=%d workload=%s rep=%d saves=%d bytes=%d cached=%s itl_p95=%.1f evict=%s errors=%d"
          % (ctx, min_delta, workload, rep, record["saves"]["total"], record["saves"]["bytes"],
             record["cached_tokens"], record["itl"]["p95"], record["evict_seen"], len(errors)),
          flush=True)
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
PY
}

FAILED=0
echo "bench_archive_min_delta: model=$MODEL ctx=$CTX delta=$MIN_DELTA workload=$WORKLOAD rep=$REP warmup=$WARMUP"

SERVER_ARGS=("$BIN" serve --model "$MODEL" --gpu --backend cuda --parallel "$PARALLEL"
  "${UNIFIED[@]}" --ctx "$CTX" --kv q8
  --slot-archive-dir "$ARCHIVE" --slot-archive-gb 4 --slot-archive-min-tokens 256
  --slot-archive-min-delta "$MIN_DELTA" --slot-archive-versions 1
  --slot-archive-ttl 0 --slot-archive-gc-interval 0
  --addr "127.0.0.1:$PORT")

( cd "$SERVER_DIR" && exec "${SERVER_ARGS[@]}" ) >"$LOG" 2>&1 &
PID1=$!

if ! run_py wait "http://127.0.0.1:$PORT" "$LOG" "$PID1" "$LOAD_TIMEOUT"; then
  fail "benchmark server did not become ready"
fi

if ! run_py run "http://127.0.0.1:$PORT" "$ARCHIVE" "$LOG" "$CTX" "$MIN_DELTA" "$WORKLOAD" \
    "$CHARS_TOKEN" "$REP" "$OUT" "$WARMUP" "$PID1" "$REQUEST_TIMEOUT"; then
  FAILED=1
fi

stop_server "$PID1"; PID1=""
exit "$FAILED"
