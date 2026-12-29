# jrip Architecture

`jrip` is designed from the ground up around the physical memory and compute characteristics of **Apple Silicon (macOS ARM64)**—abandoning cross-platform abstractions, runtime GCs, and full JSON DOM deserialization.

## 1. Two-Layer Separation

- **Lower Layer (`jrip` Core OSS — this repository)**:
  - Zero-copy `mmap` structured byte scanner (`src/root.zig`, `libjrip.a`, `include/jrip.h`)
  - Bundled generic JSONL CLI (`jrip scan`, `jrip count`, `jrip bench`, `jrip gen`)
- **Upper Layer ([`agentlog`](https://github.com/xiangma9712/agentlog))**:
  - Coding-agent JSONL session log profiler, token/cache/tool/latency analyzer, and secret auditor built strictly on top of `jrip`'s Filter-First offsets.

## 2. Unified Memory Zero-Copy Pipeline (`16 KiB` Page Alignment)

Apple Silicon uses a 16,384-byte (`16 KiB`) hardware VM page size (`vm_page_size`). Metal's zero-copy API:

```objc
[device newBufferWithBytesNoCopy:ptr
                          length:mapped_len
                         options:MTLResourceStorageModeShared
                     deallocator:nil];
```

strictly requires both `ptr` and `mapped_len` to be aligned to `16 KiB`.

- `src/mmap.zig` maps files with `mapped_len = alignUp(file_size, 16384)`. Because macOS zero-fills the tail of the final file-backed 16 KiB page, `mapped_len` never crosses into an unbacked page (avoiding `SIGBUS`), while `valid_len = file_size` is passed to every kernel so trailing zeros are never falsely matched.
- `src/batch.zig` (`BatchArena`) packs dozens or thousands of small session files into a single 16 KiB-aligned anonymous `mmap` region (inserting `\n` separators where needed) so a single Metal dispatch scans an entire directory of small files without per-file `MTLCommandBuffer` latency.

## 3. Execution Backends

1. **Scalar Baseline (`src/scalar.zig`)**:
   - Clean sequential byte loop; serves as the ground-truth oracle for verifying SIMD/NEON/Metal bit-for-bit.
2. **ARM64 NEON (`src/simd/neon_arm64.c` + `src/simd.zig`)**:
   - 64-byte-per-iteration unrolled `vld1q_u8` + `vceqq_u8` + simdjson-style `neon_movemask_bulk` (`vandq` + 3x `vpaddq`) horizontal bitmask extraction.
   - 2-byte SIMD prefilter (simultaneous first-byte AND last-byte vector match) to eliminate false-positive `memcmp` calls on frequent JSON bytes like `"`.
3. **Metal GPU (`src/metal/kernels.metal` + `src/metal/metal_bridge.m`)**:
   - 64 bytes per GPU thread using coalesced `uchar4` loads and 32-bit native Apple GPU bitmasks (`nl_lo`, `nl_hi`).
   - 32-wide Apple GPU SIMD-group aggregation (`simd_sum`, `simd_prefix_exclusive_sum`, `simd_is_first`) to cut global atomic contention by 32x.
   - Separately records GPU kernel execution time (`GPUEndTime - GPUStartTime`) vs end-to-end wall latency to isolate command dispatch overhead.

## 4. Phase 1 vs Phase 2 Quote & Backslash Parity

- **Phase 1 (Raw Byte & Newline Index)**:
  - Finds all `\n` positions and exact candidate byte offsets in one pass. Ideal for high-selectivity keys (`"input_tokens"`, `"cache_read_input_tokens"`, API key prefixes).
- **Phase 2 (2-Pass Parallel Quote & Backslash-Parity State Machine — `src/quote_state.zig` & `jrip_quote_pass1` in MSL)**:
  - **Pass 1 (Embarrassingly Parallel)**: Each 4 KiB chunk computes a 4-entry finite-state transition table mapping every possible entry state `(in_quote ∈ {0,1}, odd_backslash ∈ {0,1})` to its exit state (1 byte per 4 KiB chunk = 0.024% metadata overhead). Chunks with no `"`, `\`, or `\n` short-circuit in SIMD.
  - **Prefix Scan**: Composes transitions associatively across chunks to materialize exact `(in_quote, odd_backslash)` at every chunk boundary—even across pathological multi-kilobyte `\\\\...\"` runs.
  - **Pass 2**: Scans each chunk with exact boundary state to filter matches strictly `outside_string` (real JSON keys) or `inside_string` (escaped log/code content).

## 5. Cold vs Hot Evaluation Methodology

- **Cold (NVMe SSD effective bandwidth)**: Uses `F_NOCACHE` (`fcntl`) + `MADV_DONTNEED` (and optional `sudo purge` on macOS) to measure storage-bound throughput.
- **Hot (Unified Memory / OS Page Cache)**: Pre-warms page cache, then measures steady-state Unified Memory throughput (GB/s) and p50/p99 latency across file sizes (`1 MiB` -> `256 MiB`) to identify the exact NEON vs Metal crossover point.
