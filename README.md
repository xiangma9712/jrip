# jrip

**Apple Silicon-native Unified Memory JSONL high-speed scanner** built with Zig, ARM64 NEON, and Metal GPU compute shaders.

`jrip` abandons cross-platform abstractions, runtime GCs, and full JSON DOM deserialization. It operates **Filter-First** directly on 16 KiB page-aligned `mmap` buffers in Apple Silicon Unified Memory—extracting newline indices and matching byte offsets at memory-bandwidth speeds, then slicing only matching lines.

> Looking for the coding-agent log analyzer built on `jrip`? See **[`agentlog`](https://github.com/xiangma9712/agentlog)**.

## Highlights

- **Zero-Copy Unified Memory**: `mmap` rounded to Apple Silicon's `16 KiB` (`vm_page_size`) boundary -> directly passed to Metal `newBufferWithBytesNoCopy:MTLResourceStorageModeShared`.
- **3 Backends + Hybrid Auto-Dispatcher**:
  - `scalar`: Sequential baseline & exact verification oracle
  - `neon` / `simd`: 64B-unrolled ARM64 NEON (`neon_movemask_bulk` + 2-byte prefilter)
  - `metal`: Hand-written MSL compute kernel (coalesced `uchar4` loads + 32-wide `simd_sum` atomic coalescing)
  - `auto`: Routes small inputs to NEON and large/batched inputs to Metal above `--gpu-threshold`
- **Phase 2 Quote & Backslash-Parity Engine**: Exact 2-pass parallel chunk transition + prefix scan (`--quote outside|inside`) handling escaped quotes (`\"`) and backslash runs (`\\\\`) across chunk boundaries.
- **Dual OSS Packaging**: Import natively as a Zig package (`build.zig.zon`) or link as a zero-runtime C ABI static library (`libjrip.a` + `include/jrip.h`).

## Quickstart (macOS Apple Silicon)

```bash
brew install zig
git clone https://github.com/xiangma9712/jrip.git
cd jrip

# Build ReleaseFast binary (automatically enables ARM64 NEON + Metal GPU on macOS ARM64)
zig build -Doptimize=ReleaseFast
zig build test

# Verify hardware backends
./zig-out/bin/jrip info
```

## CLI Usage

```bash
# Scan JSONL files and print matching Filter-First lines or byte offsets
./zig-out/bin/jrip scan '"input_tokens"' session.jsonl --lines --limit 10
./zig-out/bin/jrip scan '"input_tokens"' session.jsonl --offsets --quote outside

# Count newlines & matches across many small files using 16KB-aligned BatchArena
./zig-out/bin/jrip count ~/.claude/projects/*/*.jsonl --pattern '"tool_use"' --batch

# Generate synthetic skewed Agent JSONL (with heavy escapes and giant lines)
./zig-out/bin/jrip gen --out /tmp/synth_64mb.jsonl --size-mb 64

# Head-to-head benchmark (Scalar vs SIMD vs NEON vs Metal, with bit-for-bit verification)
./zig-out/bin/jrip bench /tmp/synth_64mb.jsonl --pattern '"input_tokens"' --iters 10 --markdown
./zig-out/bin/jrip bench /tmp/synth_64mb.jsonl --pattern '"input_tokens"' --iters 3 --cold --markdown
```

## Full Apple Silicon Benchmark Suite (Cold / Hot / Crossover + `go` / `rg` / `jq`)

```bash
chmod +x benchmarks/bench_macos.sh
./benchmarks/bench_macos.sh

# For true NVMe SSD cold cache measurement on macOS (runs `sudo purge`):
DO_PURGE=1 ./benchmarks/bench_macos.sh
```

See [docs/architecture.md](docs/architecture.md) for deep-dive implementation details.

## License

MIT
