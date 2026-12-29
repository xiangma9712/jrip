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

now_sec() {
  perl -MTime::HiRes=time -e 'printf "%.9f\n", time()'
}

print_ext_row() {
  local label="$1" bytes="$2" t0="$3" t1="$4" matches="$5"
  awk -v label="$label" -v b="$bytes" -v t0="$t0" -v t1="$t1" -v m="$matches" 'BEGIN {
    dt = t1 - t0;
    if (dt <= 0) dt = 1e-9;
    ms = dt * 1000.0;
    gbps = (b / 1e9) / dt;
    printf "| `%s` | %.2f | %.2f | %.3f | - | - | - | %s | - |\n", label, gbps, gbps, ms, m;
  }'
}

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
  rg -F -c -- "$PATTERN" "$TARGET_FILE" >/dev/null || true
  T0=$(now_sec)
  MATCHES=$(rg -F -c -- "$PATTERN" "$TARGET_FILE" || echo 0)
  T1=$(now_sec)
  print_ext_row "ripgrep (rg -F -c)" "$BYTES" "$T0" "$T1" "$MATCHES"
fi

if command -v jq >/dev/null 2>&1; then
  BYTES=$(stat -f%z "$TARGET_FILE" 2>/dev/null || stat -c%s "$TARGET_FILE")
  if [[ "$BYTES" -le 100000000 ]]; then
    T0=$(now_sec)
    MATCHES=$(jq -c 'select(.usage.input_tokens != null)' "$TARGET_FILE" | wc -l | tr -d ' ')
    T1=$(now_sec)
    print_ext_row "jq (full parse)" "$BYTES" "$T0" "$T1" "$MATCHES"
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
