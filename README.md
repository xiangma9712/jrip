# jrip

[![CI](https://github.com/xiangma9712/jrip/actions/workflows/ci.yml/badge.svg)](https://github.com/xiangma9712/jrip/actions/workflows/ci.yml)
![Platform](https://img.shields.io/badge/platform-Apple%20Silicon%20(macOS%20ARM64)-black)
![Zig](https://img.shields.io/badge/zig-0.17.1-f7a41d)
![License](https://img.shields.io/badge/license-MIT-blue)

**Apple Silicon-native Unified Memory JSONL scanner** built with Zig, hand-tuned ARM64 NEON (`PMULL` / `vqtbl1q_u8`), and Metal GPU compute shaders.

`jrip` skips runtime GCs, DOM allocations, and full JSON deserialization. It runs **Filter-First** directly over `16 KiB` page-aligned `mmap` buffers in Unified Memory—reaching **56–58 GB/s** on 4 P-cores (out of `68.25 GB/s` nominal DRAM on a Base Apple M1) with bit-for-bit verification against a sequential oracle.

> Looking for the coding-agent log analyzer built on `jrip`? See **[`agentlog`](https://github.com/xiangma9712/agentlog)**.

## Real Apple M1 Base Benchmarks (`64.05 MiB` JSONL)

Measured on **Apple M1 Base** (4 P-core + 4 E-core, 8 GiB UMA, `68.25 GB/s` nominal DRAM, Darwin 24.3.0, Zig `0.17.1` `ReleaseFast`). Full methodology, Cold-Mapping notes, 1–256 MiB crossover sweep, and reproduction script in [docs/benchmarks.md](docs/benchmarks.md).

### In-Process Resident UMA Microbenchmarks (`iters=10`, raw input GB/s)

| Workload | `neon` (1 P-core) | `neon-mt` (4 P-core) | `metal` (GPU zero-copy) | `scalar` oracle | Verify |
|---|---:|---:|---:|---:|---|
| **Phase 1 scan** (`"input_tokens"`) | 21.98 GB/s (`3.06 ms`) | **56.11 GB/s** (`1.20 ms`) | 40.02 GB/s (`1.68 ms`, GPU `1.32 ms`) | 1.39 GB/s | `PASS(zc)` |
| **Phase 2 `--quote outside`** (`PMULL`) | 11.29 GB/s (`5.95 ms`) | **40.15 GB/s** (`1.67 ms`) | 6.88 GB/s (`9.77 ms`, GPU `9.39 ms`) | 0.77 GB/s | `PASS(zc)` |
| **Phase 2 `--quote inside`** (`PMULL`) | 8.51 GB/s (`7.89 ms`) | **31.37 GB/s** (`2.14 ms`) | 8.09 GB/s (`8.30 ms`, GPU `8.05 ms`) | 0.74 GB/s | `PASS(zc)` |
| **9-rule Multi-Pattern (`any`, Teddy)** | 11.89 GB/s (`5.65 ms`) | **42.44 GB/s** (`1.58 ms`) | 14.10 GB/s (`4.77 ms`, GPU `4.47 ms`) | 0.15 GB/s | `PASS(zc)` |
| **9-rule Multi-Pattern (`inside`)** | 7.03 GB/s (`9.55 ms`) | **25.47 GB/s** (`2.64 ms`) | — | 0.13 GB/s | `PASS` |
| **Stage 1 Index** (count-only) | 11.89 GB/s (`5.65 ms`) | **41.97 GB/s** (`1.60 ms`) | — | 0.57 GB/s | `PASS` |
| **Stage 1 Index** (offsets, scalars=yes) | 10.98 GB/s (`6.12 ms`) | **37.19 GB/s** (`1.81 ms`) | — | 0.51 GB/s | `PASS` |

*(For reference, single-core `go-baseline` using `bytes.Index` runs at `2.90 GB/s` (`23.20 ms`) on the same resident `64.05 MiB` buffer.)*

### End-to-End CLI Wall-Clock (`64.05 MiB`, `p50` of 7 runs, includes spawn + I/O + exit)

| Command | p50 (GB/s) | p50 (ms) | Task |
|---|---:|---:|---|
| **`jrip count --engine neon-mt`** | **4.95** | **13.561** | Raw substring + newline count (4 P-cores) |
| `rg -F -c` (default) | 3.81 | 17.642 | Matching-line count |
| `rg -j1 -F -c` (1 thread) | 3.77 | 17.803 | Matching-line count |
| `jrip count --engine neon` | 3.63 | 18.493 | Raw substring + newline count (1 thread) |
| `jq -c 'select(.usage.input_tokens != null)' \| wc -l` | 0.17 | 387.794 | Full JSON parse + filter + pipe (different task) |

*(Cold-Mapping `DO_PURGE=0` warm UBC soft-faults: `neon-mt` `23.15 GB/s` / `2.90 ms`. True NVMe cold reads require `DO_PURGE=1` with passwordless `sudo purge`.)*

## Architecture at a Glance

- **Zero-Copy Unified Memory (`16 KiB` aligned)**: `mmap` (`MAP_PRIVATE` with `PROT_READ | PROT_WRITE` on macOS for CoW Metal writability) + 16-slot LRU persistent `MTLBuffer` cache with overlap-aware pre-`munmap` eviction (`jrip_evict_buffer`).
- **4 Execution Backends + Oracle**:
  - `scalar`: Exact sequential ground-truth oracle for Phase 1, Phase 2, Multi-Pattern, and Stage 1.
  - `neon`: 64B-unrolled ARM64 NEON (`neon_movemask_bulk`, 2-byte prefilter + inline compare, `vmull_p64` `PMULL` branchless quote parity, 2-byte Teddy `vextq_u8` multi-pattern, zero-false-positive `vqtbl1q_u8` Stage 1 classifier).
  - `neon-mt`: Persistent P-core worker pool (`QOS_CLASS_USER_INITIATED` via `hw.perflevel0.physicalcpu`, 128B-aligned slots). Uses `\n`-aligned slices for single-pass Phase 2 & Stage 1 with zero Pass 1 overhead.
  - `metal`: Coalesced 128-bit `uint4` + carry-free SWAR MSL kernels (`2048B` SIMD-group tiles), single-command-buffer 3-pass Phase 2 (`jrip_quote_pass1` → `jrip_quote_prefix_scan` → `jrip_scan_phase2`) with register-resident `uint4` byte extraction, and constant-cached multi-pattern Phase 1.
- **Nesting-Aware On-Demand Cursor (`src/structural.zig`)**: Zero-DOM `StructuralCursor` / `RecordView` / `ArrayView` walking Stage 1 token offsets bounded strictly per line, supporting nested objects, balanced composite slices, `include_scalars = false` fallback, and escape-aware key matching / `unescapeString`.
- **Stage 1 Scope**: Newline-delimited JSONL structural tokenizer inspired by `simdjson` (**no UTF-8 validation**).
- **Dual OSS Packaging**: Zig module (`@import("jrip")`) **and** zero-runtime C11 ABI static library (`libjrip.a` + `include/jrip.h`).

## Quickstart (Apple Silicon macOS)

```bash
# Install Zig 0.17.1 (mise recommended; Homebrew may track an earlier minor)
mise use -g zig@0.17.1

git clone https://github.com/xiangma9712/jrip.git
cd jrip

# Build ReleaseFast binary + libjrip.a (NEON + Metal auto-enabled)
zig build -Doptimize=ReleaseFast

# Run unit tests, formal algebraic proofs, differential fuzzing & C11 ABI test
zig build test --summary all

./zig-out/bin/jrip info
```

## CLI Usage

```bash
# Phase 1 Filter-First scan (clean stdout with --lines / --offsets; stdin pipe supported)
./zig-out/bin/jrip scan '"input_tokens"' session.jsonl --lines --limit 10
cat session.jsonl | ./zig-out/bin/jrip scan '"input_tokens"' --lines

# Phase 2 quote-aware scan (only outside or inside JSON string literals)
./zig-out/bin/jrip scan '"input_tokens"' session.jsonl --quote outside --offsets
./zig-out/bin/jrip scan 'sk-proj-' session.jsonl --quote inside --offsets

# Batch count across many small files via 16 KiB-aligned BatchArena
./zig-out/bin/jrip count logs/*.jsonl --pattern '"tool_use"' --batch

# Generate skewed synthetic Agent JSONL (giant escaped strings + secrets)
./zig-out/bin/jrip gen --out /tmp/synth_64mb.jsonl --size-mb 64

# Head-to-head benchmarks (Wyhash verified over match & newline offsets vs scalar oracle)
./zig-out/bin/jrip bench /tmp/synth_64mb.jsonl --pattern '"input_tokens"' --iters 10
./zig-out/bin/jrip bench /tmp/synth_64mb.jsonl --quote inside --pattern 'sk-proj-'
./zig-out/bin/jrip bench /tmp/synth_64mb.jsonl --patterns 'sk-proj-,sk-ant-,AKIA,ghp_,gho_,github_pat_,xoxb-,AIza,-----BEGIN ' --quote any
./zig-out/bin/jrip bench /tmp/synth_64mb.jsonl --index --scalars --collect-newlines
```

## C11 ABI Example

```c
#include "jrip.h"

jrip_scan_options_t opts = {
    .engine = JRIP_ENGINE_AUTO,
    .quote_mode = JRIP_QUOTE_OUTSIDE_STR,
    .pattern = (const uint8_t *)"\"input_tokens\"",
    .pattern_len = 14,
    .collect_newlines = 1,
    .collect_matches = 1,
};
uint64_t nl[1024], m[1024];
jrip_scan_stats_t stats;
int rc = jrip_scan_buffer(buf, len, mapped_len, &opts, nl, 1024, m, 1024, &stats);
if (rc != JRIP_OK) fprintf(stderr, "jrip error: %s\n", jrip_strerror(rc));

/* If mapped_len > 0 was passed for a caller-owned mmap, evict before munmap(): */
jrip_evict_buffer(buf, mapped_len);
```

See [include/jrip.h](include/jrip.h) for `jrip_scan_file`, `jrip_scan_multi`, `jrip_index_stage1`, `jrip_evict_buffer`, `jrip_metal_clear_cache`, `jrip_metal_device_name`, `jrip_pcore_count`, `jrip_strerror`, and `jrip_version`.

## Quality Assurance & Verification

Every `zig build test` (run across `Debug`, `ReleaseSafe`, and `ReleaseFast` in CI, plus offline `xcrun -sdk macosx metal -Wall` MSL gate) executes:
1. **Finite Monoid Closure & Associativity Proof** for the 4-state `ChunkTransition` table (BFS closure + exhaustive `(a, b, c)` triple proof).
2. **Exhaustive 256-Byte Proof** of the **exported production** `jrip_stage1_lo_cls` / `jrip_stage1_hi_cls` tables and live `jrip_neon_index_stage1` execution on all 256 single-byte and 2-byte inputs.
3. **Exhaustive Carry-Free SWAR Proof** for `swar_eq_exact` (all 256×256 byte/target pairs) and `pack4_msb` (all 16 MSB patterns).
4. **Bijective 64-Byte Boundary Matrix** for `find_escaped_64` (single `\` hitting every residue `0..63 mod 64`, consecutive runs `1..66` straddling 64B boundaries).
5. **Differential Fuzzing** (250+ deterministic adversarial JSONL corpora including exact boundary lengths `0..4097`, `\n`-prefixed patterns, `1.125 MiB` >256-chunk Metal Phase 2 & `neon-mt` corpora, multi-pattern 2-byte / `ufc > 8` / spill branches, and stale worker `nl_buf` regression) verified bit-for-bit across `scalar`, `simd`, `neon`, `neon-mt`, and `metal`.
6. **Pure C11 ABI Integration Test** (`tests/c_abi_test.c`, compiled with `-std=c11 -Wall -Wextra -Werror`, `_Static_assert` layout checks, invalid-arg checks, `mmap` zero-copy + eviction, and 4-thread concurrency).

## Documentation

- [docs/architecture.md](docs/architecture.md) — Deep-dive system architecture, algorithms & performance cliffs
- [docs/benchmarks.md](docs/benchmarks.md) — Full Apple M1 benchmark report & fair methodology
- [CONTRIBUTING.md](CONTRIBUTING.md) — Contributor & testing guide
- [CHANGELOG.md](CHANGELOG.md) — Release notes

## License

MIT
