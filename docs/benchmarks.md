# jrip Apple Silicon Benchmark Report

## Hardware & Environment
- **Chip**: Apple M1 (Base) — 8 cores (4 P-core + 4 E-core), 8 GiB Unified Memory
- **Nominal DRAM Bandwidth**: `68.25 GB/s`
- **OS**: macOS Darwin 24.3.0 (`arm64`, `vm_page_size = 16,384 bytes`)
- **Toolchain**: Zig `0.17.1` (`-Doptimize=ReleaseFast`), Go `1.26.2`, `ripgrep 16.0.0`, `jq-1.6`
- **Primary Corpus**: `/tmp/jrip-bench/synth_64mb.jsonl` (`64.05 MiB` / `67,165,469` bytes, `16,170` lines, heavy escapes, giant 32–256 KiB lines) and `synth_256mb.jsonl` (`256.04 MiB` / `268,474,104` bytes, `65,386` lines)
- **Purge state**: `DO_PURGE=0` (unpurged OS Unified Buffer Cache unless explicitly noted)

Every `jrip` row verifies exact line count, match count, per-pattern counts (where applicable), and ascending offset `Wyhash` (over both match and newline offsets when collected) against the sequential `scalar` oracle (`PASS`, or `PASS(zc)` confirming Metal `newBufferWithBytesNoCopy` zero-copy).

---

## 1A. In-Process Resident UMA Microbenchmark — Raw Substring Scan (`64.05 MiB`, `"input_tokens"`, `iters=10`)

Measures steady-state scan throughput over already-`mmap`'d, page-faulted resident memory (library embedding scenario). **Do not compare these numbers directly against cold CLI process invocations.**

| Engine | Throughput (GB/s, p50) | Peak (GB/s, min) | p50 (ms) | p99 (ms) | GPU Kernel p50 (ms) | Lines | Matches | Verify |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`neon-mt` (4 P-core)** | **56.11** | **58.54** | **1.197** | **1.410** | - | 16170 | 1291 | `PASS` |
| **`metal` (cached zero-copy)** | **40.02** | **48.35** | **1.678** | **2.881** | **1.322** | 16170 | 1291 | `PASS(zc)` |
| `neon` (1 P-core) | 21.98 | 22.18 | 3.056 | 3.096 | - | 16170 | 1291 | `PASS` |
| `go-baseline` (1C `bytes.Index`) | 2.90 | 2.91 | 23.195 | 23.343 | - | 16170 | 1291 | `PASS` |
| `simd` (Zig `@Vector(32)`) | 1.66 | 1.67 | 40.413 | 40.551 | - | 16170 | 1291 | `PASS` |
| `scalar` | 1.39 | 1.40 | 48.491 | 48.993 | - | 16170 | 1291 | `PASS` |

*(On `64.05 MiB`, `neon-mt` reaches **82–86%** of M1 Base nominal `68.25 GB/s` DRAM bandwidth; single-core `neon` reaches `21.98 GB/s`, **7.6×** faster than single-core `go-baseline` `2.90 GB/s`.)*

---

## 1B. End-to-End CLI Wall-Clock (`64.05 MiB`, `p50` of 7 runs, 2 warmups)

Includes full process spawn, dynamic linker startup, `open`, `mmap`/read, scan, stdout output, and exit. Note semantic differences: `jrip count` counts total substring occurrences + total newlines; `rg -F -c` counts matching lines (and runs single-threaded on a single file).

| Command | p50 (GB/s) | p50 (ms) | Notes |
|---|---:|---:|---|
| **`jrip count --engine neon-mt`** | **4.95** | **13.561** | Raw byte scan + newline count (4 P-cores) |
| `rg -F -c` (single file = 1 thread) | 3.81 | 17.642 | Matching-line count |
| `rg -j1 -F -c` (1 thread) | 3.77 | 17.803 | Matching-line count (1 thread) |
| `jrip count --engine neon` | 3.63 | 18.493 | Raw byte scan + newline count (1 thread) |

### 1C. Apples-to-Apples Field Extraction (`jrip extract` vs `jq -r`, `64.05 MiB`, `p50` of 5 runs)

Both commands emit **byte-for-byte identical output** (`1,291` extracted integers, verified with `diff -u`).

| Command | p50 (GB/s) | p50 (ms) | Min (ms) | Speedup |
|---|---:|---:|---:|---:|
| **`jrip extract usage.input_tokens`** | **5.77** | **11.63** | **11.29** | **32.0×** |
| `jq -r '.usage.input_tokens // empty'` | 0.18 | 372.16 | 371.01 | 1.0× |

---

## 2. Cold-Mapping (`DO_PURGE=0`, warm UBC soft-faults) (`64.05 MiB`, `iters=3`)

> **Important methodological note**: On macOS, `F_NOCACHE` and `MADV_DONTNEED` do **not** evict clean pages from the Unified Buffer Cache (UBC). Thus `DO_PURGE=0` measures **Cold-Mapping** (fresh `open` + `mmap` + soft page faults from warm RAM, NOT physical NVMe NAND reads). For true NVMe SSD cold reads (~2.9–3.3 GB/s hardware limit on M1 Base), run `DO_PURGE=1 ./benchmarks/bench_macos.sh` with passwordless `sudo purge`.

| Engine | Throughput (GB/s, p50) | Peak (GB/s, min) | p50 (ms) | GPU Kernel p50 (ms) | Verify |
|---|---:|---:|---:|---:|---|
| **`neon-mt` (4 P-core)** | **23.15** | **23.24** | **2.901** | - | `PASS` |
| `neon` (1 P-core) | 8.45 | 8.82 | 7.945 | - | `PASS` |
| `metal` (map+wire+scan) | 4.68 | 5.57 | 14.346 | 3.375 | `PASS(zc)` |
| `simd` | 1.49 | 1.49 | 45.169 | - | `PASS` |
| `scalar` | 1.27 | 1.27 | 52.986 | - | `PASS` |

---

## 3. Quote-Aware Scan (`--outside-strings` / `--in-strings`, `64.05 MiB`, Hot UMA, `iters=10`)

Uses single-pass `\n`-aligned `PMULL` (`vmull_p64`) on CPU (`neon` / `neon-mt`) and a single-`MTLCommandBuffer` 3-pass pipeline with register-resident `uint4` byte extraction on Metal GPU.

| Workload | `scalar` | `simd` (2-pass) | `neon` (1C `PMULL`) | **`neon-mt` (4 P-core)** | `metal` (3-pass GPU) |
|---|---:|---:|---:|---:|---:|
| **`--outside-strings`** (`"input_tokens"`) | 0.77 GB/s (86.85 ms) | 0.35 GB/s (191.64 ms) | 11.29 GB/s (5.95 ms) | **40.15 GB/s (1.67 ms)** | 6.88 GB/s (9.77 ms, GPU 9.39 ms) `PASS(zc)` |
| **`--in-strings`** (`sk-proj-`) | 0.74 GB/s (90.94 ms) | 0.35 GB/s (192.02 ms) | 8.51 GB/s (7.89 ms) | **31.37 GB/s (2.14 ms)** | 8.09 GB/s (8.30 ms, GPU 8.05 ms) `PASS(zc)` |

*(Extracting bytes directly from loaded `uint4` registers in `jrip_quote_pass1` and `jrip_scan_phase2` improved Metal quote-aware throughput **2.2×** for `--outside-strings` and **3.1×** for `--in-strings` vs prior device-memory re-reads.)*

---

## 4. Multi-Pattern 1-Pass Scan (9 Rules, `64.05 MiB`, Hot UMA, `iters=10`)

Patterns: `sk-proj-,sk-ant-,AKIA,ghp_,gho_,github_pat_,xoxb-,AIza,-----BEGIN `

Reported in **true raw input bytes scanned per second** across all 9 simultaneous rules (no N× multiplication).

| Workload | `scalar` | `neon` (1C 2B Teddy) | **`neon-mt` (4 P-core 2B Teddy)** | `metal` (SWAR) | Verify |
|---|---:|---:|---:|---:|---|
| **`--quote any` (9 rules)** | 0.15 GB/s (452.03 ms) | 11.89 GB/s (5.65 ms) | **42.44 GB/s (1.58 ms)** | 14.10 GB/s (4.77 ms, GPU 4.47 ms) | `PASS` / `PASS(zc)` |
| **`--quote inside` (9 rules)** | 0.13 GB/s (511.26 ms) | 7.03 GB/s (9.55 ms) | **25.47 GB/s (2.64 ms)** | — | `PASS` |

*(Note: `metal` falls back to brute-force byte checks when `unique_first_count > 8`—these 9 rules have 5 unique first bytes: `s, A, g, x, -`—and caps total pattern bytes at `2048`.)*

---

## 5. JSONL Structural Index (`64.05 MiB`, Hot UMA, `iters=10`)

Newline-delimited structural tokenizer inspired by `simdjson` (marks `{ } [ ] : ,`, opening `"`, `\n`, and optional scalar starts; **no UTF-8 validation**).

| Mode | `scalar` | `neon` (1C) | **`neon-mt` (4 P-core)** | Tokens | Verify |
|---|---:|---:|---:|---:|---|
| Count-only (`scalars=no`, `offsets=no`) | 0.57 GB/s (118.18 ms) | 11.89 GB/s (5.65 ms) | **41.97 GB/s (1.60 ms)** | 396,487 | `PASS` |
| Offsets (`scalars=no`, `offsets=yes`) | 0.51 GB/s (132.06 ms) | 11.29 GB/s (5.95 ms) | **37.84 GB/s (1.78 ms)** | 396,487 | `PASS` |
| Offsets (`scalars=yes`, `offsets=yes`) | 0.51 GB/s (131.95 ms) | **10.98 GB/s (6.12 ms)** | **37.19 GB/s (1.81 ms)** | 430,748 | `PASS` |

*(Skipping `vqtbl1q_u8` LUT classification on 64B blocks wholly inside string literals when `include_scalars=true` boosted `scalars=yes` from `23.90 GB/s` → **`37.19 GB/s` (+55.6%)** on `neon-mt` and `6.85 GB/s` → **`10.98 GB/s` (+60.3%)** on 1-core `neon`.)*

### 5B. Dense Short-Line NDJSON Stress Case (`16.14 MiB`, `120,000` lines × 141B, 100% match selectivity, `4.56M` tokens, `iters=7`)

Reported alongside the skewed `64.05 MiB` corpus to honestly expose worst-case dense output / offset-materialization bandwidth (4.56M `u64` offsets ≈ 36 MiB tape written for a 16.14 MiB file):

| Workload | `scalar` | `neon` (1C) | **`neon-mt` (4 P-core)** | `metal` | Verify |
|---|---:|---:|---:|---:|---|
| Raw scan (`"input_tokens"`, 120k hits) | 1.25 GB/s (13.55 ms) | 6.53 GB/s (2.59 ms) | **21.44 GB/s (0.79 ms)** | 1.63 GB/s (10.39 ms) | `PASS` / `PASS(zc)` |
| Structural index (`scalars=yes`, `offsets=yes`) | 0.43 GB/s (39.24 ms) | 2.90 GB/s (5.84 ms) | **3.62 GB/s (4.67 ms)** | — | `PASS` |

---

## 6. CPU (`neon-mt`) vs GPU (`metal`) Crossover Sweep (`1 MiB` → `256 MiB`, Hot UMA)

| File Size | `neon` (1C) | **`neon-mt` (4 P-core)** | `metal` Total | `metal` GPU-only | `metal` Host Overhead |
|---|---:|---:|---:|---:|---:|
| 1 MiB | 20.66 GB/s (0.054 ms) | **29.19 GB/s (0.038 ms)** | 3.44 GB/s (0.323 ms) | 0.083 ms | 0.240 ms |
| 4 MiB | 22.92 GB/s (0.188 ms) | **45.70 GB/s (0.094 ms)** | 8.96 GB/s (0.480 ms) | 0.240 ms | 0.240 ms |
| 16 MiB | 21.78 GB/s (0.771 ms) | **57.31 GB/s (0.293 ms)** | 18.65 GB/s (0.900 ms) | 0.645 ms | 0.255 ms |
| 64 MiB | 21.75 GB/s (3.088 ms) | **57.60 GB/s (1.166 ms)** | 45.25 GB/s (1.484 ms) | 1.240 ms | 0.244 ms |
| **256 MiB** | 21.36 GB/s (12.568 ms) | **56.45 GB/s (4.756 ms)** | **50.46 GB/s (5.321 ms)** | **4.857 ms (55.28 GB/s)** | **0.464 ms** |

*(In earlier runs on 256 MiB, the 16-slot persistent LRU `MTLBuffer` cache reduced Metal host overhead from `36.202 ms` down to `~0.39–0.46 ms`, a ~90× reduction.)*

---

## 7. Hardware Scope Note

Only **Apple M1 Base (`68.25 GB/s` nominal DRAM, 4 P-cores)** has been measured directly. On M1 Base, 4 P-core `neon-mt` matches or beats Metal GPU total latency up through `256 MiB`, so `default_gpu_threshold_bytes` is set conservatively to `256 MiB`. Higher-bandwidth Apple Silicon tiers (M Pro / Max / Ultra) have not been measured in this repo; users on those machines should benchmark and tune `--gpu-threshold` locally.

## Reproducing

```bash
zig build -Doptimize=ReleaseFast
./benchmarks/bench_macos.sh

# True NVMe cold read (requires passwordless sudo purge):
DO_PURGE=1 ./benchmarks/bench_macos.sh
```
