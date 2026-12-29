# Changelog

All notable changes to `jrip` are documented here.

## [0.1.0] - 2026-12-29

Initial public release of `jrip`, an Apple Silicon-native Unified Memory JSONL scanner available as both a Zig 0.17.1 module and a C11 static library (`libjrip.a` + `include/jrip.h`) with a standalone CLI.

### Highlights
- **Zero-copy `16 KiB`-aligned `mmap` & `BatchArena`**: Uses `PROT_READ | PROT_WRITE` `MAP_PRIVATE` mapping on macOS for Metal `newBufferWithBytesNoCopy`, with a persistent 16-slot LRU `MTLBuffer` cache and overlap-aware pre-`munmap` eviction (`jrip_evict_buffer`).
- **ARM64 NEON & P-core Parallel Kernels (`neon`, `neon-mt`)**:
  - Phase 1: 64B-unrolled `vld1q_u8` + `neon_movemask_bulk` + 2-byte prefilter + inline byte compare.
  - Phase 2: Branchless `PMULL` (`vmull_p64`) quote parity + `find_escaped_64` + exact malformed-JSONL guard, with `\n`-aligned single-pass P-core parallelism (`QOS_CLASS_USER_INITIATED`).
  - Multi-Pattern: 2-byte Teddy (`vextq_u8` + dual `vqtbl1q_u8` nibble LUTs) supporting up to 32 simultaneous patterns in Phase 1 & Phase 2.
  - JSONL Stage 1 Structural Indexer: Zero-false-positive two-table `vqtbl1q_u8` classifier + `PMULL` quote parity (newline-delimited, no UTF-8 validation; skips LUT inside strings even with scalar starts enabled).
- **Metal GPU Compute Kernels (`metal`)**:
  - Coalesced 128-bit `uint4` + carry-free SWAR Phase 1 kernel (`2048B`/SIMD-group tiles).
  - Single-`MTLCommandBuffer` 3-pass Phase 2 pipeline (`jrip_quote_pass1` → `jrip_quote_prefix_scan` → `jrip_scan_phase2`) with register-resident `uint4` byte extraction.
  - Constant-cached 2-byte SWAR multi-pattern Phase 1 kernel with SIMD-group uniform count reduction.
  - Thread-safe atomic lazy init, checked buffer-size multiplication, and explicit 32-bit atomic input limits (`JRIP_METAL_MAX_BYTES`) with CPU fallback.
- **Nesting-Aware On-Demand Structural Cursor** (`src/structural.zig`): Depth-tracking `RecordView` / `ObjectView` / `ArrayView` bounded strictly to each line, supporting nested objects, balanced composite slices, `include_scalars = false` fallback, and escape-aware key matching / `unescapeString`.
- **Standalone CLI** (`jrip`): `info`, `scan`, `count` (with `--batch`, `--quote`, stdin `-` / pipe support, clean stdout piping), `bench` (Wyhash-verified over match & newline offsets), `gen`, and `--version`.
- **C11 ABI** (`include/jrip.h`, `src/c_abi.zig`): Fixed-width option structs, explicit `jrip_error_t` codes + `jrip_strerror`, `jrip_evict_buffer`, `jrip_metal_clear_cache`, `jrip_metal_device_name`, and strict argument validation.
- **Verification**: Monoid closure/associativity proof, exhaustive 256-byte production Stage 1 LUT proof + kernel check, exhaustive SWAR proof, bijective 64B backslash boundary matrix, deterministic differential fuzzing up to `1.125 MiB` (>256 Metal chunks), and concurrent C11 ABI integration tests.
