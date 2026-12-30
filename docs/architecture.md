# jrip Architecture

`jrip` is engineered around the physical memory and compute characteristics of **Apple Silicon (macOS ARM64)**—zero runtime GC, zero DOM allocations, and Filter-First scanning directly over `16 KiB` page-aligned Unified Memory.

## 1. Two-Layer Separation

- **Lower Layer (`jrip` Core OSS — this repository)**:
  - Zero-copy `mmap` structured byte scanner (`src/root.zig`, `libjrip.a`, `include/jrip.h`)
- **Generic JSONL CLI** (`jrip <pattern>`, `count`, `extract`, `completions`, `info`, `bench`, `gen`)
- **Upper Layer ([`agentlog`](https://github.com/xiangma9712/agentlog))**:
  - Coding-agent JSONL session profiler, token/cache/tool/latency analyzer, and secret auditor built on `jrip`.

## 2. Unified Memory Zero-Copy Pipeline (`16 KiB` Page Alignment)

Apple Silicon uses a 16,384-byte (`16 KiB`) hardware VM page size (`vm_page_size`). Metal's zero-copy API (`newBufferWithBytesNoCopy:length:options:deallocator:`) strictly requires:
1. Pointer aligned to `16 KiB`.
2. `mapped_len` non-zero multiple of `16 KiB`.
3. VM region writable by the process (on macOS, `mmap` uses `MAP_PRIVATE` with `PROT_READ | PROT_WRITE` on an `O_RDONLY` fd—copy-on-write pages never modify the file on disk while satisfying Metal's writability check).

### Persistent `MTLBuffer` LRU Cache & ABA Safety
Creating and destroying a zero-copy `MTLBuffer` wrapper per scan call incurs `~0.14 ms/MiB` of kernel/IOMMU page-table map/unmap overhead (`36.2 ms` on 256 MiB).

- `src/metal/metal_bridge.m` maintains a **16-slot LRU cache** (`g_cache_ptrs`, `g_cache_lens`, `g_cache_bufs`, `g_cache_last_use`) plus persistent grow-only pools for stats, pattern tables, and offset output buffers, synchronized via `pthread_mutex_t` and atomic acquire/release lazy initialization (`g_ready`).
- `jrip_evict_buffer(data, mapped_len)` checks **interval overlap** `[data, data + mapped_len)` against every cached slot (not just exact pointer equality), and inserting a new slot evicts any overlapping entry. `MappedFile.close()` (`src/mmap.zig`) and `BatchArena.deinit()` (`src/batch.zig`) call `metal.evictBuffer` **before** `munmap()`.
- `BatchArena.alignedMappedLen()` returns the persistent arena capacity (`self.buf.len`) so repeated `reset()` cycles hit the same cached zero-copy `MTLBuffer` slot without LRU thrashing.
- This reduces 256 MiB Metal host overhead from **`36.202 ms` → `0.391 ms`** (**92.6× reduction**).

## 3. Execution Backends

### 3.1 Scalar Oracle (`src/scalar.zig`)
Clean sequential reference implementations for raw substring scan, quote-aware scan, multi-pattern (`scanMulti`), and structural indexing (`indexStage1`). Serves as the ground-truth oracle for every benchmark verification (`Wyhash` over both match and newline offsets) and differential fuzz test.

Unified newline-prefixed pattern semantics across all engines:
- **Raw mode (`quote_mode == .any`)**: raw byte scan (`\n`-prefixed patterns match identically across scalar, SIMD, NEON, NEON-MT, and Metal).
- **Quote-aware mode (`--in-strings` / `--outside-strings`)**: `\n` acts as a JSONL record reset boundary and is never matched as the start of a pattern.

### 3.2 ARM64 NEON Single-Core (`src/simd/neon_arm64.c`)
- **Raw scan (`jrip_neon_scan_phase1`)**: 64B-unrolled `vld1q_u8` + `vceqq_u8` + `neon_movemask_bulk` (`vandq` + 3× `vpaddq`) + 2-byte (`first` & `last`) SIMD prefilter + inlined byte comparison (`jrip_memeq_inline` for `n <= 16`).
- **Quote-aware scan (`PMULL`)**: Hardware carry-less multiplication `vmull_p64(unescaped_q, ~0ULL)` computes 64-byte quote parity in a single instruction (`__ARM_FEATURE_CRYPTO` is enabled by default on `aarch64-macos`). Backslash runs straddling 64B boundaries are tracked via `find_escaped_64`. A single branchless guard `((nl_mask & (post_in_quote | escaped)) | (bs_mask & ~post_in_quote)) != 0` falls back to an exact 64B scalar loop for malformed JSONL (unclosed strings hitting `\n` or stray `\` outside strings), preserving 100% equivalence with `scalar.zig`.
- **Multi-Pattern (2-Byte Teddy)**: Uses two pairs of 16-byte `vqtbl1q_u8` nibble LUTs (`lo0/hi0` on byte 0 and `lo1/hi1` on byte 1, using zero-extra-load `vextq_u8` for `b0..b2`), intersecting per-lane bucket masks before verifying candidates via `first_byte_mask[256]`.
  - *Known performance cliffs*: 8-bucket Teddy aliasing can raise false-positive candidates for certain byte pairs, and if **any** pattern in the set has length 1, the prefilter drops back to a 1-byte LUT.
- **JSONL Structural Indexer** *(newline-delimited, no UTF-8 validation)*: Zero-false-positive two-table `vqtbl1q_u8` classifier (`jrip_stage1_lo_cls` / `jrip_stage1_hi_cls`, exported for formal proof correspondence):
  - `0x01`: `' '` (`0x20`)
  - `0x02`: `'\t'` (`0x09`), `'\n'` (`0x0A`), `'\r'` (`0x0D`)
  - `0x04`: `','` (`0x2C`)
  - `0x08`: `':'` (`0x3A`)
  - `0x10`: `'['` (`0x5B`), `']'` (`0x5D`), `'{'` (`0x7B`), `'}'` (`0x7D`)
  Combines with `PMULL` quote parity to emit `{ } [ ] : ,`, opening `"`, record-boundary `\n`, and optional non-string scalar starts. Skips LUT classification altogether on 64B blocks wholly inside string literals (for both `include_scalars = false` and `include_scalars = true`, resetting `prev_was_delim = 0`).

### 3.3 Multi-Core P-Core NEON (`neon-mt`)
- Queries Apple Silicon performance cores via `sysctlbyname("hw.perflevel0.physicalcpu", ...)` (`4` on M1 Base) to avoid E-core stragglers.
- Maintains a persistent pthread worker pool (`QOS_CLASS_USER_INITIATED` on macOS) with **128-byte aligned** per-worker slots (`__attribute__((aligned(128)))` matching Apple Silicon cache lines) and grow-only per-worker offset scratch buffers whose retry allocations are strictly capped by the caller's remaining output capacity.
- **Phase 1**: 64B-aligned contiguous slices.
- **Phase 2 & Stage 1**: `\n`-aligned slices via `memchr` so **every worker starts at exact state `(in_quote = 0, odd_bs = 0, prev_was_delim = 1)`**—achieving single-pass parallelism with zero Pass 1 overhead.
- Merging slices in worker order guarantees strictly ascending output offsets with zero sort step.
- Note: concurrent calls to `neon-mt` serialize on a process-global mutex (`g_mt_mutex`).

### 3.4 Metal GPU (`src/metal/kernels.metal` + `src/metal/metal_bridge.m`)
- **Overflow & safety guards**: Because Metal 3 lacks `atomic_fetch_add_explicit` on 64-bit `atomic_ulong`, single-dispatch inputs are bounded to `JRIP_METAL_MAX_BYTES` (`0xFFFF0000`, ~4 GiB minus 64 KiB) and multi-pattern inputs to `JRIP_METAL_MAX_BYTES / max_per_byte`. Checked multiplication (`__builtin_mul_overflow`) protects all output buffer allocations. Inputs exceeding GPU limits return `-5` (`error.MetalInputTooLarge`), and `.auto` falls back transparently to `neon-mt`.
- **Phase 1 (`jrip_scan_phase1`)**: Coalesced 128-bit `uint4` loads across 32-wide SIMD-groups (`2048B` per SIMD-group = 4 iterations × `512B`). Uses exact carry-free SWAR (`swar_eq_exact` + `pack4_msb`), keeping `simd_sum(written_here)` outside per-lane branches to avoid SIMD-group divergence. Measures GPU-only kernel duration via `GPUEndTime - GPUStartTime`.
- **Phase 2 (Single `MTLCommandBuffer` 3-Pass Pipeline)**:
  1. `jrip_quote_pass1`: 4096B/thread 4-state transition table extracting bytes directly from loaded `uint4` registers with SWAR skip and early state collapse once all 4 states converge.
  2. `jrip_quote_prefix_scan`: Single 256-thread threadgroup associative prefix composition producing exact `entry_states[chunk]`.
  3. `jrip_scan_phase2`: Quote-filtered chunk scan extracting bytes from `uint4` registers and caching up to 16 local hits per thread.
- **Multi-Pattern (`jrip_scan_multi_phase1`)**: Constant-cached pattern table (`JripMultiPatTable`, max `2048` total pattern bytes). Uses SIMD-group uniform `simd_sum` reduction for `pattern_counts[p]`.
  - *Known performance cliffs*: When `unique_first_count > 8`, the kernel falls back to checking every byte against `first_byte_mask[256]`; total pattern bytes exceeding `2048` bytes reject GPU dispatch under Metal (and `.auto` routes to `neon-mt`).
- Note: on Metal truncation (`truncated != 0`), written offsets are an arbitrary subset of size `*_written` rather than a deterministic prefix. Concurrent Metal dispatches serialize on `g_pool_mutex`.

## 4. Nesting-Aware On-Demand Cursor (`src/structural.zig`)

`StructuralCursor` iterates JSONL records bounded strictly by `[start..line_end]` (derived from `\n` tokens), so malformed unclosed quotes never read across lines. `RecordView` (`ObjectView`) tracks `{}` / `[]` nesting depth so `findField(key)` matches only direct child keys (nested keys do not shadow top-level keys), returns complete balanced `{...}` / `[...]` slices, handles `include_scalars = false` by scanning after `:`, supports escape-aware key comparison (`\"`, `\uXXXX`, etc.), and provides `findObject`, `findArray` (`ArrayView`), and `unescapeString`.

## 5. Auto-Dispatcher Calibration (`src/dispatcher.zig`)

Default routing policy (calibrated on Apple M1 Base):
- `default_gpu_threshold_bytes = 256 MiB` (`268,435,456` bytes).
- `.auto` selects `.metal` only when `quote_mode == .any`, `len >= threshold`, `len <= metal.max_gpu_input_bytes`, input is 16 KiB zero-copy eligible (`isZeroCopyEligible`), and (for multi-pattern) total pattern bytes `<= 2048`.
- Otherwise `.auto` selects `.neon_mt` at `>= 512 KiB` on ARM64, `.neon` below `512 KiB`, or `.simd` on non-ARM64.
- Explicit `--engine metal` on Phase 2 executes the native Metal Phase 2 pipeline; explicit `--engine metal` on multi-pattern Phase 2 returns `error.MetalMultiPhase2NotImplemented`.
