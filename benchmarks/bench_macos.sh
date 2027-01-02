#!/usr/bin/env bash
set -euo pipefail

# Apple Silicon Fair Benchmark Runner for jrip
# Reproduces:
#   1A. Resident UMA Library Microbenchmarks (Phase 1, go-baseline)
#   1B. End-to-End CLI Wall-Clock p50 (jrip count vs rg vs jq)
#   2.  Cold-Mapping (warm UBC soft-faults) vs True NVMe Cold (DO_PURGE=1)
#   3.  Quote-Aware Scan (--outside-strings / --in-strings)
#   4.  9-Rule Multi-Pattern (--patterns)
#   5.  JSONL Structural Index (--index)
#   6.  CPU (NEON-MT) vs GPU (Metal) Crossover Sweep (1 MiB..256 MiB)

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
JRIP="${ROOT_DIR}/zig-out/bin/jrip"
WORK_DIR="${WORK_DIR:-/tmp/jrip-bench}"
PATTERN="${PATTERN:-\"input_tokens\"}"
ITERS="${ITERS:-10}"
CLI_ITERS="${CLI_ITERS:-7}"
CLI_WARMUP="${CLI_WARMUP:-2}"
DO_PURGE="${DO_PURGE:-0}" # Set DO_PURGE=1 with passwordless sudo for true NVMe cold reads
SWEEP="${SWEEP:-1}"

CUSTOM_TARGET=""
if [[ $# -ge 1 ]]; then
  CUSTOM_TARGET="$1"
  if [[ ! -f "$CUSTOM_TARGET" || ! -s "$CUSTOM_TARGET" ]]; then
    echo "error: target file does not exist or is empty: $CUSTOM_TARGET" >&2
    exit 1
  fi
  SWEEP="${SWEEP_CUSTOM:-0}"
fi

now_sec() {
  perl -MTime::HiRes=time -e 'printf "%.9f\n", time()'
}

median_val() {
  sort -n | awk '{a[NR]=$1} END {if (NR==0) print 0; else print a[int((NR+1)/2)]}'
}

bench_cli_p50() {
  local label="$1" bytes="$2"
  shift 2
  local matches="0"
  for ((w=0; w<CLI_WARMUP; w++)); do
    "$@" >/dev/null 2>&1 || true
  done
  local times=""
  for ((i=0; i<CLI_ITERS; i++)); do
    local t0 t1 dt
    t0=$(now_sec)
    matches=$("$@" 2>/dev/null | tail -n 1 | tr -d ' ' || echo "0")
    t1=$(now_sec)
    dt=$(awk -v a="$t0" -v b="$t1" 'BEGIN { d = b - a; if (d <= 0) d = 1e-9; printf "%.9f", d }')
    times="${times}${dt}"$'\n'
  done
  local med
  med=$(printf "%s" "$times" | sed '/^$/d' | median_val)
  awk -v label="$label" -v b="$bytes" -v dt="$med" -v m="$matches" 'BEGIN {
    ms = dt * 1000.0;
    gbps = (b / 1e9) / dt;
    printf "| `%s` | %.2f | %.3f | %s |\n", label, gbps, ms, m;
  }'
}

if [[ ! -x "$JRIP" ]]; then
  echo "Building jrip (ReleaseFast)..."
  (cd "$ROOT_DIR" && zig build -Doptimize=ReleaseFast)
fi

mkdir -p "$WORK_DIR"

# Generate synthetic corpora only when needed
SIZES=(1 4 16 64 256)
if [[ -z "$CUSTOM_TARGET" || "$SWEEP" == "1" ]]; then
  for sz in "${SIZES[@]}"; do
    f="${WORK_DIR}/synth_${sz}mb.jsonl"
    if [[ ! -f "$f" ]]; then
      "$JRIP" gen --out "$f" --size-mb "$sz" >/dev/null
    fi
  done
fi

TARGET_FILE="${CUSTOM_TARGET:-${WORK_DIR}/synth_64mb.jsonl}"
BYTES=$(stat -f%z "$TARGET_FILE" 2>/dev/null || stat -c%s "$TARGET_FILE")

echo "# jrip Apple Silicon Benchmark Report"
echo
echo '```'
"$JRIP" info
sysctl -n machdep.cpu.brand_string hw.memsize 2>/dev/null || uname -a
if command -v rg >/dev/null 2>&1; then rg --version | head -n 1; fi
if command -v jq >/dev/null 2>&1; then jq --version; fi
if command -v go >/dev/null 2>&1; then go version; fi
echo "DO_PURGE=${DO_PURGE}"
echo '```'
echo

echo "## 1A. In-Process Resident UMA Microbenchmark (Target: \`$TARGET_FILE\`)"
echo
"$JRIP" bench "$TARGET_FILE" --pattern "$PATTERN" --iters "$ITERS" --markdown

# Pre-compile Go baseline outside the timed path
if command -v go >/dev/null 2>&1; then
  GO_BIN="${WORK_DIR}/go_baseline"
  (cd "$ROOT_DIR/benchmarks/go_baseline" && go build -o "$GO_BIN" main.go)
  "$GO_BIN" --pattern "$PATTERN" --iters "$ITERS" "$TARGET_FILE"
fi
echo

echo "## 1B. End-to-End CLI Wall-Clock (process spawn + open + scan + exit, p50 of ${CLI_ITERS} runs)"
echo
echo "| Command | p50 GB/s | p50 ms | Last Output |"
echo "|---|---:|---:|---|"
bench_cli_p50 "jrip count --engine neon-mt" "$BYTES" "$JRIP" count --engine neon-mt --pattern "$PATTERN" "$TARGET_FILE"
bench_cli_p50 "jrip count --engine neon" "$BYTES" "$JRIP" count --engine neon --pattern "$PATTERN" "$TARGET_FILE"
if command -v rg >/dev/null 2>&1; then
  bench_cli_p50 "rg -F -c (line count)" "$BYTES" rg -F -c -- "$PATTERN" "$TARGET_FILE"
  bench_cli_p50 "rg -j1 -F -c (1T line count)" "$BYTES" rg -j1 -F -c -- "$PATTERN" "$TARGET_FILE"
fi
if command -v jq >/dev/null 2>&1 && [[ "$BYTES" -le 100000000 && "$PATTERN" == *input_tokens* ]]; then
  echo
  echo "### 1C. Field Extraction Comparison (\`jrip extract\` vs \`jq -r\`)"
  echo
  echo "| Command | p50 (GB/s) | p50 (ms) | Records |"
  echo "|---|---:|---:|---:|"
  bench_cli_p50 "jrip extract usage.input_tokens" "$BYTES" "$JRIP" extract usage.input_tokens "$TARGET_FILE"
  bench_cli_p50 "jq -r '.usage.input_tokens // empty'" "$BYTES" jq -r '.usage.input_tokens // empty' "$TARGET_FILE"
fi
echo

echo "## 2. Cold-Mapping (warm UBC soft-faults) vs True NVMe Cold"
echo
if [[ "$DO_PURGE" == "1" ]] && command -v purge >/dev/null 2>&1; then
  if ! sudo -n purge 2>/dev/null; then
    echo "> WARNING: \`sudo -n purge\` failed (passwordless sudo unavailable). Falling back to Cold-Mapping (warm UBC soft-faults)."
    "$JRIP" bench "$TARGET_FILE" --pattern "$PATTERN" --iters 3 --cold --markdown
  else
    echo "> Executed \`sudo -n purge\` before each engine invocation (true NVMe cold read)."
    echo
    echo "| Engine | Elapsed (ms) | Throughput (GB/s) |"
    echo "|---|---:|---:|"
    for eng in neon neon-mt metal; do
      if ! sudo -n purge 2>/dev/null; then
        echo "> WARNING: \`sudo -n purge\` failed before \`$eng\` run."
      fi
      line=$("$JRIP" count --cold --engine "$eng" --pattern "$PATTERN" "$TARGET_FILE" 2>/dev/null || echo "")
      if [[ -z "$line" ]]; then
        echo "| \`$eng\` | failed | failed |"
      else
        ms=$(printf '%s\n' "$line" | awk '{for (i=1;i<=NF;i++) if ($i ~ /^elapsed=/) {sub(/^elapsed=/,"",$i); sub(/ms$/,"",$i); print $i; exit}}')
        gbs=$(printf '%s\n' "$line" | awk '{for (i=1;i<=NF;i++) if ($i ~ /^throughput=/) {sub(/^throughput=/,"",$i); print $i; exit}}')
        echo "| \`$eng\` | ${ms:-—} | ${gbs:-—} |"
      fi
    done
  fi
else
  echo "> \`DO_PURGE=0\`: measures Cold-Mapping (fresh mmap + soft page faults from warm UBC, NOT NVMe NAND)."
  "$JRIP" bench "$TARGET_FILE" --pattern "$PATTERN" --iters 3 --cold --markdown
fi
echo

echo "## 3. Quote-Aware Scan (\`--outside-strings / --in-strings\`)"
echo
"$JRIP" bench "$TARGET_FILE" --outside-strings --pattern "$PATTERN" --iters "$ITERS" --markdown
echo
"$JRIP" bench "$TARGET_FILE" --in-strings --pattern 'sk-proj-' --iters "$ITERS" --markdown
echo

echo "## 4. 9-Rule Multi-Pattern Scan (2-Byte Teddy NEON vs Metal SWAR)"
echo
RULES='sk-proj-,sk-ant-,AKIA,ghp_,gho_,github_pat_,xoxb-,AIza,-----BEGIN '
"$JRIP" bench "$TARGET_FILE" --patterns "$RULES" --iters "$ITERS" --markdown
echo
"$JRIP" bench "$TARGET_FILE" --patterns "$RULES" --in-strings --iters "$ITERS" --markdown
echo

echo "## 5. JSONL Structural Index"
echo
"$JRIP" bench "$TARGET_FILE" --index --iters "$ITERS" --markdown
echo
"$JRIP" bench "$TARGET_FILE" --index --collect-newlines --iters "$ITERS" --markdown
echo
"$JRIP" bench "$TARGET_FILE" --index --scalars --collect-newlines --iters "$ITERS" --markdown
echo

if [[ "$SWEEP" == "1" ]]; then
  echo "## 6. CPU (NEON-MT) vs GPU (Metal) Crossover Sweep (Hot Unified Memory)"
  echo
  for sz in "${SIZES[@]}"; do
    f="${WORK_DIR}/synth_${sz}mb.jsonl"
    echo "#### File Size: ${sz} MiB"
    "$JRIP" bench "$f" --pattern "$PATTERN" --iters "$ITERS" --markdown
    echo
  done
fi
