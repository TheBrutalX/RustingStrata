#!/usr/bin/env bash
# 54-cell --slot-archive-min-delta matrix (plus one uncounted warm-up per
# context/workload).
#
#   3 contexts (32768 / 65536 / 131072)
# x 3 policies (absolute 1024, absolute 16384, ceil(2% * ctx) = 656/1311/2622)
# x 2 automatic workloads (multi-turn divergence, unified-KV reclaim)
# x 3 measured repetitions = 54 measured runs + 6 warm-ups = 60 runs total.
#
# Usage: tools/run_archive_min_delta_matrix.sh MODEL BIN SERVER_DIR OUTDIR [BASE_PORT]
# BASE_PORT is an optional preferred starting port (default 18110). Every run
# probes its candidate port and falls back to a free ephemeral port if it is
# already bound, so a fixed system listener (e.g. netdata on 8125) cannot
# masquerade as a transient benchmark failure.
# The caller owns the GPU lock and must have stopped every other model service.
# Each run uses a fresh temporary archive, a fixed 4 GiB budget and identical
# settings; only --ctx, the policy and the workload change.

set -uo pipefail

fail() { echo "run_archive_min_delta_matrix: $*" >&2; exit 1; }
if (( $# < 4 || $# > 5 )); then
  echo "Usage: tools/run_archive_min_delta_matrix.sh MODEL BIN SERVER_DIR OUTDIR [BASE_PORT]" >&2
  exit 2
fi

MODEL=$1 BIN=$2 SERVER_DIR=$3 OUTDIR=$4 BASE_PORT=${5:-18110}
[[ -d "$OUTDIR" ]] || fail "OUTDIR is not a directory: $OUTDIR"
DRIVER=$(cd "$(dirname "$0")" && pwd)/bench_archive_min_delta.sh
[[ -x "$DRIVER" ]] || fail "driver is not executable: $DRIVER"

# Probe a port by binding it and releasing it immediately. This is only a
# pre-flight check; the driver binds the same port when it starts the server.
port_free() {
  python3 - "$1" <<'PY'
import socket
import sys
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
try:
    s.bind(("127.0.0.1", int(sys.argv[1])))
except OSError:
    sys.exit(1)
finally:
    s.close()
PY
}

pick_free_port() {
  python3 - <<'PY'
import socket
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.bind(("127.0.0.1", 0))
print(s.getsockname()[1])
s.close()
PY
}

RESULTS="$OUTDIR/results.jsonl"
: >"$RESULTS"

# ceil(2% of ctx), with no floor and no rounding: the pure percentage candidate.
pct2() { python3 -c 'import math,sys; print(math.ceil(int(sys.argv[1])*0.02))' "$1"; }

CONTEXTS=(32768 65536 131072)
# Policy order is rotated across contexts to reduce ordering bias.
POLICY_1=(pct2 abs1024 abs16384)
POLICY_2=(abs16384 pct2 abs1024)
POLICY_3=(abs1024 abs16384 pct2)
WORKLOADS=(diverge reclaim)

run_cell() {
  local ctx=$1 policy=$2 workload=$3 rep=$4 warmup=$5 want=$6
  local delta
  case "$policy" in
    pct2) delta=$(pct2 "$ctx") ;;
    abs1024) delta=1024 ;;
    abs16384) delta=16384 ;;
    *) fail "unknown policy $policy" ;;
  esac
  local tag="$ctx/${policy}-${delta}/$workload/rep$rep"
  local log="$OUTDIR/run_${ctx}_${policy}-${delta}_${workload}_rep${rep}.log"
  local port=$want
  if ! port_free "$want"; then
    port=$(pick_free_port) || fail "could not pick a free port for $tag"
    echo "matrix: preferred port $want is busy; using free port $port for $tag" \
      | tee -a "$OUTDIR/progress.log"
  fi
  echo "matrix: $tag (warmup=$warmup port=$port)" | tee -a "$OUTDIR/progress.log"
  BENCH_CTX="$ctx" BENCH_MIN_DELTA="$delta" BENCH_WORKLOAD="$workload" \
  BENCH_REP="$rep" BENCH_WARMUP="$warmup" BENCH_OUT="$RESULTS" \
  LOAD_TIMEOUT="${LOAD_TIMEOUT:-600}" REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-1200}" \
    "$DRIVER" "$MODEL" "$BIN" "$SERVER_DIR" "$port" >"$log" 2>&1
  local rc=$?
  if (( rc != 0 )); then
    echo "matrix: FAIL $tag (rc=$rc); tail:" | tee -a "$OUTDIR/progress.log"
    tail -25 "$log" | tee -a "$OUTDIR/progress.log"
  fi
  return "$rc"
}

FAILED=0
PORT=$BASE_PORT
for i in 0 1 2; do
  ctx=${CONTEXTS[$i]}
  case $i in
    0) policies=("${POLICY_1[@]}") ;;
    1) policies=("${POLICY_2[@]}") ;;
    2) policies=("${POLICY_3[@]}") ;;
  esac
  for workload in "${WORKLOADS[@]}"; do
    # One uncounted warm-up per context/workload (the first policy in the
    # rotated order), then three measured reps for every policy of that cell.
    run_cell "$ctx" "${policies[0]}" "$workload" 0 1 "$PORT" || FAILED=$((FAILED + 1))
    PORT=$((PORT + 1))
    for policy in "${policies[@]}"; do
      for rep in 1 2 3; do
        run_cell "$ctx" "$policy" "$workload" "$rep" 0 "$PORT" || FAILED=$((FAILED + 1))
        PORT=$((PORT + 1))
      done
    done
  done
done

echo "matrix: done; failures=$FAILED; records=$(wc -l <"$RESULTS")"
echo "matrix: results=$RESULTS"
exit "$FAILED"
