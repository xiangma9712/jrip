#!/usr/bin/env bash
set -euo pipefail

# Apple Silicon Cold/Hot & Crossover Benchmark Runner for jrip
# Compares: Scalar, Zig SIMD, ARM64 NEON, Metal GPU, plus optional Go / rg / jq baselines.

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
JRIP="${ROOT_DIR}/zig-out/bin/jrip"
WORK_DIR="${WORK_DIR:-/tmp/jrip-bench}"
PATTERN="${PATTERN:-\"input_tokens\"}"
ITERS="${ITERS:-10}"
DO_PURGE="${DO_PURGE:-0}" # Set DO_PURGE=1 with sudo credentials for true macOS NVMe cold purge

if [[ ! -x "$JRIP" ]]; then
  echo "Building jrip (ReleaseFast)..."
  (cd "$ROOT_DIR" && zig build -Doptimize=ReleaseFast)
fi

mkdir -p "$WORK_DIR"

echo "# jrip Apple Silicon Benchmark Report"
echo
echo '```'
"$JRIP" info
sysctl -n machdep.cpu.brand_string hw.memsize 2>/dev/null || uname -a
echo '```'
echo

# 1. Generate synthetic corpus files for crossover sweep (1MB, 4MB, 16MB, 64MB, 256MB)
SIZES=(1 4 16 64 256)
for sz in "${SIZES[@]}"; do
  f="${WORK_DIR}/synth_${sz}mb.jsonl"
  if [[ ! -f "$f" ]]; then
    "$JRIP" gen --out "$f" --size-mb "$sz" >/dev/null
  fi
done

TARGET_FILE="${1:-${WORK_DIR}/synth_64mb.jsonl}"
echo "## 1. Primary Benchmark (Target: \`$TARGET_FILE\`)"
echo

# Hot benchmark (Unified Memory / OS Page Cache)
"$JRIP" bench "$TARGET_FILE" --pattern "$PATTERN" --iters "$ITERS" --markdown

# Optional external baselines (Hot)
if command -v go >/dev/null 2>&1; then
  (cd "$ROOT_DIR/benchmarks/go_baseline" && go run main.go --pattern "$PATTERN" --iters "$ITERS" "$TARGET_FILE")
fi

if command -v rg >/dev/null 2>&1; then
  BYTES=$(stat -f%z "$TARGET_FILE" 2>/dev/null || stat -c%s "$TARGET_FILE")
  # Warmup
  rg -F -c -- "$PATTERN" "$TARGET_FILE" >/dev/null || true
  T0=$(python3 -c 'import time; print(time.perf_counter_ns())')
  MATCHES=$(rg -F -c -- "$PATTERN" "$TARGET_FILE" || echo 0)
  T1=$(python3 -c 'import time; print(time.perf_counter_ns())')
  python3 - "$BYTES" "$T0" "$T1" "$MATCHES" <<'PY'
import sys
b, t0, t1, m = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
ms = (t1 - t0) / 1e6
gbps = (b / 1e9) / ((t1 - t0) / 1e9)
print(f"| `ripgrep (rg -F -c)` | {gbps:.2f} | {gbps:.2f} | {ms:.3f} | - | - | - | {m} | - |")
PY
fi

if command -v jq >/dev/null 2>&1; then
  BYTES=$(stat -f%z "$TARGET_FILE" 2>/dev/null || stat -c%s "$TARGET_FILE")
  if [[ "$BYTES" -le 67108864 ]]; then
    T0=$(python3 -c 'import time; print(time.perf_counter_ns())')
    MATCHES=$(jq -c 'select(.usage.input_tokens != null)' "$TARGET_FILE" | wc -l | tr -d ' ')
    T1=$(python3 -c 'import time; print(time.perf_counter_ns())')
    python3 - "$BYTES" "$T0" "$T1" "$MATCHES" <<'PY'
import sys
b, t0, t1, m = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
ms = (t1 - t0) / 1e6
gbps = (b / 1e9) / ((t1 - t0) / 1e9)
print(f"| `jq (full parse)` | {gbps:.2f} | {gbps:.2f} | {ms:.3f} | - | - | - | {m} | - |")
PY
  fi
fi

echo
# Cold benchmark (NVMe SSD effective bandwidth)
if [[ "$DO_PURGE" == "1" ]] && command -v purge >/dev/null 2>&1; then
  echo "> Running \`sudo purge\` before cold cache measurement..."
  sudo purge
fi
"$JRIP" bench "$TARGET_FILE" --pattern "$PATTERN" --iters 3 --cold --markdown

echo
echo "## 2. CPU (NEON) vs GPU (Metal) Crossover Sweep (Hot Unified Memory)"
echo
for sz in "${SIZES[@]}"; do
  f="${WORK_DIR}/synth_${sz}mb.jsonl"
  echo "#### File Size: ${sz} MiB"
  "$JRIP" bench "$f" --pattern "$PATTERN" --iters "$ITERS" --markdown
  echo
done
