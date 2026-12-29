# Contributing to jrip

Thanks for contributing to `jrip`! Because `jrip` targets hardware memory-bandwidth limits with hand-tuned SIMD, Metal compute shaders, and zero-copy `mmap`, correctness and reproducible measurements come first.

## Requirements

- **Zig 0.17.1** (recommended via `mise use -g zig@0.17.1`)
- **macOS ARM64 (Apple Silicon) + Xcode / Command Line Tools** (Apple Clang & Metal SDK `xcrun -sdk macosx metal`) for Objective-C Metal bridge compilation, MSL shader checks, and C11 ABI testing.
- Linux x86_64/ARM64 works for portable SIMD, NEON cross-compilation, C11 ABI testing, and formal proofs (Metal runtime tests skip automatically when no Metal GPU is available).

## Workflow & Checks

Before opening a pull request, run:

```bash
# 1. Formatting
zig fmt --check src build.zig

# 2. Offline Metal shader check (macOS)
xcrun -sdk macosx metal -Wall -c src/metal/kernels.metal -o /tmp/kernels.air && rm -f /tmp/kernels.air

# 3. Multi-mode tests (includes formal proofs, differential fuzzing & C11 ABI test)
zig build test --summary all
zig build test -Doptimize=ReleaseSafe --summary all
zig build test -Doptimize=ReleaseFast --summary all

# 4. Cross-compile check (when on Linux)
zig build -Dtarget=aarch64-macos -Dneon=true -Dmetal=false -Doptimize=ReleaseFast
zig build -Dtarget=aarch64-linux-gnu -Dneon=true -Dmetal=false -Doptimize=ReleaseFast
```

## Coding & Verification Standards

- **Oracle parity**: Any new backend or optimization **must** match `src/scalar.zig` bit-for-bit (counts, offsets, per-pattern counts, and `truncated` flag). Add adversarial edge cases to `src/verify.zig`.
- **C ABI parity**: Public functions exported from `src/c_abi.zig` must match `include/jrip.h` exactly (fixed-width `uint32_t` struct fields, explicit error codes, `comptime` + `_Static_assert` layout checks) and be covered in `tests/c_abi_test.c` (compiled with `-std=c11 -Wall -Wextra -Werror`).
- **Metal zero-copy safety**: Any `mmap` or `BatchArena` region passed to Metal must remain `16 KiB` aligned, use `PROT_READ | PROT_WRITE` `MAP_PRIVATE` on macOS, and invoke `metal.evictBuffer(...)` / `jrip_evict_buffer(...)` before `munmap()`.
- **Benchmarks**: Clearly separate in-process resident microbenchmarks from end-to-end CLI wall-clock timings, label unpurged `DO_PURGE=0` runs honestly as Cold-Mapping (warm UBC soft-faults), and report raw hardware GB/s alongside exact chip and toolchain versions.
