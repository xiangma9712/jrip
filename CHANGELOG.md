# Changelog

All notable changes to `jrip` are documented here.

## [Unreleased]

### Changed
- **ripgrep-style CLI UX**: Default invocation is now `jrip <pattern> [files... | -]`, printing matching JSONL lines (with TTY bold-red highlighting, `NO_COLOR`-aware, and raw pipe-safe output when piped). Removed internal `Phase 1`/`Phase 2`/`Stage 1` terminology from user-facing help, docs, and public C ABI (`jrip_index_structure`, `jrip_index_options_t`, `jrip_index_stats_t`).
- Added `--in-strings` / `--outside-strings`, repeatable `-e`/`--pattern` (up to 32 rules), `-c`/`--count`, `-o`/`--offsets`, `-m`/`--max-count`, `--color`, `-H`/`--with-filename`, `--no-filename`, `--stats` (stderr), and `--flag=value` parsing across all commands.
- Removed legacy `scan` subcommand alias and `--lines` flag (pre-public release).

### Added
- `jrip extract <path>` subcommand powered by the nesting-aware structural indexer (dotted path traversal, repeatable `-f`/`--field`, `-u`/`--unescape`, `--json`).
- `jrip completions <zsh|bash|fish>` shell completion generator.
- `LineSpan` and `extractEnclosingLineSpan` helpers in `src/types.zig`.

## [0.1.0] - 2026-12-29

Initial release of `jrip`, an Apple Silicon-native Unified Memory JSONL scanner available as both a Zig 0.17.1 module and a C11 static library (`libjrip.a` + `include/jrip.h`) with a standalone CLI.

### Highlights
- **Zero-copy `16 KiB`-aligned `mmap` & `BatchArena`**: Uses `PROT_READ | PROT_WRITE` `MAP_PRIVATE` mapping on macOS for Metal `newBufferWithBytesNoCopy`, with a persistent 16-slot LRU `MTLBuffer` cache and overlap-aware pre-`munmap` eviction (`jrip_evict_buffer`).
- **ARM64 NEON & P-core Parallel Kernels (`neon`, `neon-mt`)**: 64B-unrolled raw substring scan, branchless `PMULL` (`vmull_p64`) quote-aware matching, 2-byte Teddy multi-pattern scanner (up to 32 rules), and `vqtbl1q_u8` structural JSONL indexer.
- **Metal GPU Compute Kernels (`metal`)**: Coalesced 128-bit `uint4` + carry-free SWAR raw scan, single-`MTLCommandBuffer` 3-pass quote-aware pipeline, and constant-cached multi-pattern scan with thread-safe lazy init and overflow guards.
- **Nesting-Aware On-Demand Structural Cursor** (`src/structural.zig`): Depth-tracking `RecordView` / `ObjectView` / `ArrayView` bounded strictly per line, supporting nested objects, balanced composite slices, `include_scalars = false` fallback, and escape-aware key matching / `unescapeString`.
- **C11 ABI** (`include/jrip.h`, `src/c_abi.zig`) with fixed-width option structs, explicit `jrip_error_t` codes, `jrip_strerror`, `jrip_evict_buffer`, `jrip_metal_clear_cache`, `jrip_metal_device_name`, and strict argument validation.
- **Verification**: Monoid closure/associativity proof, exhaustive 256-byte production LUT proof + live kernel check, exhaustive SWAR proof, bijective 64B backslash boundary matrix, deterministic differential fuzzing up to `1.125 MiB`, and concurrent C11 ABI integration tests.
