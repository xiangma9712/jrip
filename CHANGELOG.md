# Changelog

All notable changes to `jrip` are documented here.

## [0.2.1] - 2027-01-02

### Added
- `jrip_shutdown()` C ABI API to cleanly join the MT worker pool and release Metal cache/scratch buffers (with safe post-shutdown reuse).
- Fatal UBSan (`-fno-sanitize-recover=undefined`) in `zig build sanitize`, release matrix validation, and prerelease detection in `release.yml`.
- Linux CI parity (`ReleaseFast` tests, `zig build sanitize`, and basic CLI smoke check in `linux-test`).
- Expanded verification coverage: `>= 1 MiB` `scanNeonMt` KMP cross-boundary parity, exact `metal.max_gpu_pattern_bytes` (`4096`) parity, exact IEEE-754 bit parity (including `-0.0`) against `std.json`, `jrip_scan_file` error-mapping tests (directory, overlong path, FIFO), and post-fork `jrip_shutdown()` verification.

### Changed
- `cmdExtract` now streams in 4 MiB chunks with `-m`/`--max-count` early exit, and `cmdSearch` follows `rg`-style exit codes (`0` match, `1` no match, `2` error).
- Shell completions now list only supported `extract -E` engines (`auto scalar neon neon-mt`) across zsh/bash/fish, scope bash `-E`/`--engine` completion by subcommand, and include `-V`/`--version` in zsh's default fallback.
- `benchmarks/bench_macos.sh` `DO_PURGE=1` mode parses `elapsed=` and `throughput=` cleanly into Markdown columns and warns if `sudo -n purge` fails mid-loop.

### Fixed
- **C ABI error mapping**: `jrip_scan_file` now forwards `MappedFile.open` errors through `mapError(err)` instead of collapsing them to `JRIP_ERR_IO`.
- **FIFO hang prevention**: `MappedFile.open` now opens with `O_NONBLOCK` so non-regular FIFOs fail immediately with `error.NotRegularFile` (`JRIP_ERR_INVALID_ARG`).
- **Metal post-fork safety**: Added async-signal-safe `pthread_atfork` handlers and forked-child guards around `g_pool_mutex` in `src/metal/metal_bridge.m` so post-fork `jrip_shutdown()` and scans never deadlock or touch ObjC/Metal state.
- **Metal midpoint prefilters**: Placed midpoint byte checks in the `jrip_scan_phase1` hot 16-byte loop and `jrip_scan_phase2` tail loop.
- **NEON KMP & multi-pattern guards**: Added `__builtin_mul_overflow` and `pattern_len > total_len - start` short-circuit (preserving newline counting) in `jrip_kmp_scan_slice`, overflow-safe bounds checks in `jrip_neon_multi_scalar_range`, and midpoint byte checks in multi-pattern matching.
- **`ArrayView.nextValue` bounds**: Guarded `prev_delim_off + 1 < off` and bounded `readScalarAtBounded` to `off` instead of `line_end` so malformed trailing bytes after `]` never fabricate phantom elements.
- **`BatchArena.synthetic_newlines`**, `Stage1Options.collect_newlines`, `isHelp` flag handling, `ReportedError` dedup, `--` separator support in `bench`/`gen`, Metal init retry/`maxBufferLength`/>16 MiB scratch release, and cold `noinline` fallback separation.

## [0.2.0] - 2026-12-30

### Changed
- **ripgrep-style CLI UX**: Default invocation is now `jrip <pattern> [files... | -]`, printing matching JSONL lines (with TTY bold-red highlighting, `NO_COLOR`-aware, and raw pipe-safe output when piped). Removed internal `Phase 1`/`Phase 2`/`Stage 1` terminology from user-facing help, docs, and public C ABI (`jrip_index_structure`, `jrip_index_options_t`, `jrip_index_stats_t`).
- Added `--in-strings` / `--outside-strings`, repeatable `-e`/`--pattern` (up to 32 rules), `-c`/`--count`, `-o`/`--offsets`, `-m`/`--max-count`, `--color`, `-H`/`--with-filename`, `--no-filename`, `--stats` (stderr), and `--flag=value` parsing across all commands.
- Removed legacy `scan` subcommand alias and `--lines` flag (pre-public release).
- Policy update: GitHub Discussions are welcome; Issues and Pull Requests are not accepted. Added `SECURITY.md`.

### Added
- `jrip extract <path>` subcommand powered by the nesting-aware structural indexer (dotted path traversal, repeatable `-f`/`--field`, `-u`/`--unescape`, `--json`).
- `jrip completions <zsh|bash|fish>` shell completion generator.
- `LineSpan` and `extractEnclosingLineSpan` helpers in `src/types.zig`.
- Type-safe `ValueKind` / `Value` API (`RecordView.findValue`, `ArrayView.nextValue`), `isValidJsonNumber`, strict RFC 8259 4-hex-digit `\uXXXX` parsing, UTF-16 surrogate pair decoding (rejecting lone surrogates), and bracket-type matching (`[1}` / `{1]` rejection) in `src/structural.zig`.
- Strict linear-time **O(N+M) KMP** fallback (`pattern_len >= 64`) in `src/simd/neon_arm64.c`, `JRIP_METAL_MAX_PATTERN_BYTES` (`4096B`) GPU dispatch cap with `.auto` CPU fallback, and interior midpoint byte checks in NEON and Metal kernels.
- `zig build sanitize` (ASan+UBSan & TSan over `libjrip_san_zig.a` + `neon_arm64.c` + `metal_bridge.m` + `tests/c_abi_test.c` with `1.125 MiB` MT/Metal/eviction stress) and optional `-Dwerror` flag in `build.zig`.
- Pure-Zig mutation testing runner (`tests/mutate.zig` -> `zig build mutate`, `--check` CI gate, **27/27 semantic mutants killed = 100.0%**, zero Python dependency).
- `std.json` oracle differential fuzzing (including escaped keys, floats, empty containers, CRLF, and `>512 KiB` `.neon_mt`), bijective all-64-residue Proof 4, MT/Metal truncation differential fuzzing, and `fork()` safety tests.

### Fixed
- Fixed `cmdSearch` infinite loop on CRLF `\r` / `\n` matches (`lineEndIncludingNewline` + termination assert).
- Fixed `extract --json` type erasure and invalid JSON emission for stringified scalars or invalid numeric tokens.
- Fixed `cmdBench` / `cmdBenchMulti` / `cmdBenchStructural` to verify every iteration and return non-zero on `MISMATCH`.
- Fixed Metal `commandBuffer` / `computeCommandEncoder` `nil` handling and strict `MTLCommandBufferStatusCompleted` check (preventing silent `JRIP_OK` on GPU failure).
- Fixed Metal `rc == -2` error mapping (`error.OutOfMemory` / `JRIP_ERR_OOM`) and `scanBuffer` fallback `elapsed_ns` timing.
- Added `pthread_atfork` handlers in `src/simd/neon_arm64.c` to prevent deadlocks when host processes call `fork()` after MT workers spawn.
- Added `__builtin_mul_overflow` guards, overflow-safe `compute_init_mt_cap`, and `release_oversized_scratch` in `src/simd/neon_arm64.c`.
- Fixed `tests/c_abi_test.c` `num_patterns = 33` test to pass real 33-element arrays and added full edge/error-path coverage.

## [0.1.0] - 2026-12-29

Initial release of `jrip`, an Apple Silicon-native Unified Memory JSONL scanner available as both a Zig 0.17.1 module and a C11 static library (`libjrip.a` + `include/jrip.h`) with a standalone CLI.

### Highlights
- **Zero-copy `16 KiB`-aligned `mmap` & `BatchArena`**: Uses `PROT_READ | PROT_WRITE` `MAP_PRIVATE` mapping on macOS for Metal `newBufferWithBytesNoCopy`, with a persistent 16-slot LRU `MTLBuffer` cache and overlap-aware pre-`munmap` eviction (`jrip_evict_buffer`).
- **ARM64 NEON & P-core Parallel Kernels (`neon`, `neon-mt`)**: 64B-unrolled raw substring scan, branchless `PMULL` (`vmull_p64`) quote-aware matching, 2-byte Teddy multi-pattern scanner (up to 32 rules), and `vqtbl1q_u8` structural JSONL indexer.
- **Metal GPU Compute Kernels (`metal`)**: Coalesced 128-bit `uint4` + carry-free SWAR raw scan, single-`MTLCommandBuffer` 3-pass quote-aware pipeline, and constant-cached multi-pattern scan with thread-safe lazy init and overflow guards.
- **Nesting-Aware On-Demand Structural Cursor** (`src/structural.zig`): Depth-tracking `RecordView` / `ObjectView` / `ArrayView` bounded strictly per line, supporting nested objects, balanced composite slices, `include_scalars = false` fallback, and escape-aware key matching / `unescapeString`.
- **C11 ABI** (`include/jrip.h`, `src/c_abi.zig`) with fixed-width option structs, explicit `jrip_error_t` codes, `jrip_strerror`, `jrip_evict_buffer`, `jrip_metal_clear_cache`, `jrip_metal_device_name`, and strict argument validation.
- **Verification**: Monoid closure/associativity proof, exhaustive 256-byte production LUT proof + live kernel check, exhaustive SWAR proof, bijective 64B backslash boundary matrix, deterministic differential fuzzing up to `1.125 MiB`, and concurrent C11 ABI integration tests.
