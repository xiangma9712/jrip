# jrip

[![CI](https://github.com/xiangma9712/jrip/actions/workflows/ci.yml/badge.svg)](https://github.com/xiangma9712/jrip/actions/workflows/ci.yml)
![Platform](https://img.shields.io/badge/platform-Apple%20Silicon%20(macOS%20ARM64)-black)
![Zig](https://img.shields.io/badge/zig-0.17.1-f7a41d)
![License](https://img.shields.io/badge/license-MIT-blue)

**Fast JSONL search, field extraction, and counting for Apple Silicon**, built with Zig, hand-tuned ARM64 NEON (`PMULL` / `vqtbl1q_u8`), and Metal GPU compute shaders.

`jrip` skips runtime GCs, DOM allocations, and full JSON deserialization. It runs directly over `16 KiB` page-aligned `mmap` buffers in Unified Memory—reaching **56–58 GB/s** on 4 P-cores (out of `68.25 GB/s` nominal DRAM on a Base Apple M1) with bit-for-bit verification against a sequential oracle.

## Quickstart (Apple Silicon macOS)

```bash
# Install Zig 0.17.1 (mise recommended; Homebrew may track an earlier minor)
mise use -g zig@0.17.1

git clone https://github.com/xiangma9712/jrip.git
cd jrip

# Build ReleaseFast binary + libjrip.a (NEON + Metal auto-enabled)
zig build -Doptimize=ReleaseFast

# Run unit tests, formal proofs, differential fuzzing & C11 ABI test
zig build test --summary all

# Run ASan+UBSan and TSan across 1.125 MiB NEON-MT, Metal & C11 ABI (macOS)
zig build sanitize -Dwerror=true --summary all

# Run the pure-Zig mutation testing suite (27 mutants, zero Python dependency)
zig build mutate

./zig-out/bin/jrip info
```

## CLI Usage

`jrip` works like `ripgrep` by default—just pass a pattern and files (or pipe stdin):

```bash
# Search JSONL lines (highlights matches on TTY; raw pipe-safe JSONL otherwise)
jrip '"input_tokens"' session.jsonl
cat session.jsonl | jrip '"input_tokens"'

# Quote-aware matching (ignores escaped fakes inside/outside JSON strings)
jrip '"input_tokens"' session.jsonl --outside-strings
jrip 'sk-proj-' logs/*.jsonl --in-strings

# Multi-pattern single-pass search (up to 32 rules)
jrip -e 'sk-proj-' -e 'ghp_' -e 'AKIA' session.jsonl --in-strings
jrip -e 'sk-proj-' -e 'AKIA' session.jsonl --in-strings -c

# Match byte offsets, cap output, or print throughput stats to stderr
jrip '"tool_use"' session.jsonl -o -m 20 --stats

# Extract JSON fields by dotted path using the structural indexer
jrip extract usage.input_tokens session.jsonl
jrip extract -f tool -f usage.input_tokens session.jsonl
jrip extract -f tool -f msg -u --json session.jsonl

# High-speed counting across many small files via a 16 KiB-aligned BatchArena
jrip count logs/*.jsonl -e '"tool_use"' --batch

# Generate synthetic skewed-line-length JSONL for benchmarking
jrip gen --out /tmp/synth_64mb.jsonl --size-mb 64

# Self-verified benchmarks across all available engines
jrip bench /tmp/synth_64mb.jsonl -e '"input_tokens"' --iters 10
jrip bench /tmp/synth_64mb.jsonl --in-strings -e 'sk-proj-'
jrip bench /tmp/synth_64mb.jsonl --patterns 'sk-proj-,sk-ant-,AKIA,ghp_,gho_,github_pat_,xoxb-,AIza,-----BEGIN '
jrip bench /tmp/synth_64mb.jsonl --index --scalars --collect-newlines
```

### Shell Completions

```bash
# zsh
source <(jrip completions zsh)
# (or persist: jrip completions zsh > ~/.zfunc/_jrip)

# bash
eval "$(jrip completions bash)"

# fish
jrip completions fish | source
```

## Real Apple M1 Base Benchmarks (`64.05 MiB` JSONL)

Measured on **Apple M1 Base** (4 P-core + 4 E-core, 8 GiB UMA, `68.25 GB/s` nominal DRAM, Darwin 24.3.0, Zig `0.17.1` `ReleaseFast`). Full methodology, Cold-Mapping notes, 1–256 MiB crossover sweep, and reproduction script in [docs/benchmarks.md](docs/benchmarks.md).

### In-Process Resident UMA Microbenchmarks (`iters=10`, raw input GB/s)

| Workload | `neon` (1 P-core) | `neon-mt` (4 P-core) | `metal` (GPU zero-copy) | `scalar` oracle | Verify |
|---|---:|---:|---:|---:|---|
| **Raw substring scan** (`"input_tokens"`) | 21.98 GB/s (`3.06 ms`) | **56.11 GB/s** (`1.20 ms`) | 40.02 GB/s (`1.68 ms`, GPU `1.32 ms`) | 1.39 GB/s | `PASS(zc)` |
| **Quote-aware `--outside-strings`** | 11.29 GB/s (`5.95 ms`) | **40.15 GB/s** (`1.67 ms`) | 6.88 GB/s (`9.77 ms`, GPU `9.39 ms`) | 0.77 GB/s | `PASS(zc)` |
| **Quote-aware `--in-strings`** | 8.51 GB/s (`7.89 ms`) | **31.37 GB/s** (`2.14 ms`) | 8.09 GB/s (`8.30 ms`, GPU `8.05 ms`) | 0.74 GB/s | `PASS(zc)` |
| **9-rule multi-pattern (raw, Teddy)** | 11.89 GB/s (`5.65 ms`) | **42.44 GB/s** (`1.58 ms`) | 14.10 GB/s (`4.77 ms`, GPU `4.47 ms`) | 0.15 GB/s | `PASS(zc)` |
| **9-rule multi-pattern (`--in-strings`)** | 7.03 GB/s (`9.55 ms`) | **25.47 GB/s** (`2.64 ms`) | — | 0.13 GB/s | `PASS` |
| **Structural index** (count-only) | 11.89 GB/s (`5.65 ms`) | **41.97 GB/s** (`1.60 ms`) | — | 0.57 GB/s | `PASS` |
| **Structural index** (offsets, scalars=yes) | 10.98 GB/s (`6.12 ms`) | **37.19 GB/s** (`1.81 ms`) | — | 0.51 GB/s | `PASS` |

*(For reference, single-core `go-baseline` using `bytes.Index` runs at `2.90 GB/s` (`23.20 ms`) on the same resident `64.05 MiB` buffer.)*

### End-to-End CLI Wall-Clock (`64.05 MiB`, `p50` of 7 runs, includes spawn + I/O + exit)

| Command | p50 (GB/s) | p50 (ms) | Task |
|---|---:|---:|---|
| **`jrip count -E neon-mt`** | **4.95** | **13.561** | Raw substring + newline count (4 P-cores) |
| `rg -F -c` (single file = 1 thread) | 3.81 | 17.642 | Matching-line count |
| `rg -j1 -F -c` (1 thread) | 3.77 | 17.803 | Matching-line count |
| `jrip count -E neon` | 3.63 | 18.493 | Raw substring + newline count (1 thread) |
| **`jrip extract usage.input_tokens`** | **5.77** | **11.63** | Field extraction (1,291 values, matches `jq -r`) |
| `jq -r '.usage.input_tokens // empty'` | 0.18 | 372.16 | Field extraction (1,291 values, **32.0× slower**) |

*(Note: `rg` runs single-threaded on a single file. `jrip extract` vs `jq -r` produces byte-for-byte identical output verified with `diff -u`. See [docs/benchmarks.md](docs/benchmarks.md) for the dense short-line 16 MiB NDJSON stress case and Cold-Mapping notes.)*

## Architecture at a Glance

- **Zero-Copy Unified Memory (`16 KiB` aligned)**: `mmap` (`MAP_PRIVATE` with `PROT_READ | PROT_WRITE` on macOS for CoW Metal writability) + 16-slot LRU persistent `MTLBuffer` cache with overlap-aware pre-`munmap` eviction (`jrip_evict_buffer`).
- **4 Execution Backends + Oracle**:
  - `scalar`: Exact sequential ground-truth oracle for raw scan, quote-aware scan, multi-pattern, and structural indexing.
  - `neon`: 64B-unrolled ARM64 NEON (`neon_movemask_bulk`, 2-byte prefilter + inline compare, `vmull_p64` `PMULL` branchless quote parity, 2-byte Teddy `vextq_u8` multi-pattern, zero-false-positive `vqtbl1q_u8` structural classifier).
  - `neon-mt`: Persistent P-core worker pool (`QOS_CLASS_USER_INITIATED` via `hw.perflevel0.physicalcpu`, 128B-aligned slots). Uses `\n`-aligned slices for single-pass quote-aware and structural scanning.
  - `metal`: Coalesced 128-bit `uint4` + carry-free SWAR MSL kernels (`2048B` SIMD-group tiles), single-command-buffer 3-pass quote-aware pipeline with register-resident `uint4` byte extraction, and constant-cached multi-pattern scanning.
- **Nesting-Aware On-Demand Cursor (`src/structural.zig`)**: Zero-DOM `StructuralCursor` / `RecordView` / `ArrayView` walking structural token offsets bounded strictly per line, supporting nested objects, balanced composite slices, `include_scalars = false` fallback, and escape-aware key matching / `unescapeString`. *(Newline-delimited JSONL; no UTF-8 validation.)*
- **Dual OSS Packaging**: Zig module (`@import("jrip")`) **and** zero-runtime C11 ABI static library (`libjrip.a` + `include/jrip.h`).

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

See [include/jrip.h](include/jrip.h) for `jrip_scan_file`, `jrip_scan_multi`, `jrip_index_structure`, `jrip_evict_buffer`, `jrip_metal_clear_cache`, `jrip_metal_device_name`, `jrip_pcore_count`, `jrip_strerror`, and `jrip_version`.

## Quality Assurance & Verification

Every `zig build test` (run across `Debug`, `ReleaseSafe`, and `ReleaseFast` with `-Dwerror=true` in CI, plus offline `xcrun -sdk macosx metal -Wall` MSL gate) executes **27/27 tests + C11 ABI integration tests**:
1. **Finite Monoid Closure & Associativity Proof** for the 4-state `ChunkTransition` table (BFS closure + exhaustive `(a, b, c)` triple proof).
2. **Exhaustive 256-Byte Proof** of the exported production `jrip_stage1_lo_cls` / `jrip_stage1_hi_cls` tables and live `jrip_neon_index_stage1` execution on all 256 single-byte and 2-byte inputs.
3. **Exhaustive Carry-Free SWAR Proof** for `swar_eq_exact` (all 256×256 byte/target pairs) and `pack4_msb` (all 16 MSB patterns).
4. **Bijective 64-Byte Boundary Matrix** for `find_escaped_64` (fixed `192B` stride with `seen_mod64 == ~0` proving all 64 even and odd residues `0..63 mod 64`, plus runs `1..66` straddling 64B boundaries across `scalar`, `neon`, `neon-mt`, and `metal`).
5. **Differential, Truncation & `std.json` Oracle Fuzzing** (250+ deterministic adversarial JSONL corpora including `1.125 MiB` >256-chunk Metal & `neon-mt` multi-pattern/Stage 1/truncation tests, `O(N+M)` KMP long-pattern DoS parity + `4096B` Metal pattern cap, and `std.json` oracle fuzzing over escaped keys, floats, empty containers, CRLF, and `>512 KiB` `.neon_mt`).
6. **Pure C11 ABI & Safety Verification** (`tests/c_abi_test.c` with `-std=c11 -Wall -Wextra -Werror`, `_Static_assert` layout checks, edge/error-path checks, `1.125 MiB` `mmap` zero-copy + concurrent cache eviction, and `fork()` safety after live MT pool via `pthread_atfork`).
7. **Sanitizers (`zig build sanitize`)**: ASan+UBSan and TSan run against a Zig-only static library (`libjrip_san_zig.a`) + system-Clang-instrumented `neon_arm64.c`, `metal_bridge.m`, and `tests/c_abi_test.c` covering `1.125 MiB` MT/Metal execution.
8. **Pure-Zig Mutation Testing (`zig build mutate`)**: **27/27 semantic mutants killed (100.0%, `test=27, timeout=0, build=0`)** across NEON, Metal MSL, portable SIMD, `quote_state`, `StructuralCursor`, CLI, and C ABI. Zero Python dependency.

## Feedback & Policy

**GitHub Discussions are welcome** for questions, benchmark reports on other Apple Silicon chips, and ideas. **Issues and Pull Requests are not accepted**—this project is MIT-licensed, so feel free to fork it for your own changes. See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md) for details.

## Documentation

- [docs/architecture.md](docs/architecture.md) — System architecture, algorithms & performance cliffs
- [docs/benchmarks.md](docs/benchmarks.md) — Full Apple M1 benchmark report & methodology
- [CONTRIBUTING.md](CONTRIBUTING.md) — Policy & local verification guide
- [SECURITY.md](SECURITY.md) — Security vulnerability reporting policy
- [CHANGELOG.md](CHANGELOG.md) — Release notes

## License

MIT
