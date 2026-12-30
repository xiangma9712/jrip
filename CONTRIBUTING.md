# Contributing & Community Policy

## Discussions Welcome · Issues & PRs Closed

- **GitHub Discussions are welcome** — feel free to share questions, benchmark numbers from other Apple Silicon chips (M2/M3/M4 Pro/Max/Ultra), architecture ideas, or bug observations.
- **Issues and Pull Requests are not accepted.** `jrip` is maintained independently and licensed under MIT; if you need changes, fixes, or custom features, you are very welcome to fork the repository.

For security vulnerabilities, see [SECURITY.md](SECURITY.md).

## Requirements

- **Zig 0.17.1** (recommended via `mise use -g zig@0.17.1`)
- **macOS ARM64 (Apple Silicon) + Xcode / Command Line Tools** (Apple Clang & Metal SDK `xcrun -sdk macosx metal`) for Objective-C Metal bridge compilation, MSL shader checks, sanitizers, and C11 ABI testing.
- Linux x86_64/ARM64 works for portable SIMD, NEON cross-compilation, C11 ABI testing, and formal proofs (Metal runtime tests skip automatically when no Metal GPU is available).

## Local Verification Commands

If you fork `jrip` and want to run the same deterministic verification suite used in CI:

```bash
# 1. Formatting
zig fmt --check src tests/mutate.zig build.zig

# 2. Validate mutation suite target integrity
zig build mutate -- --check

# 3. Offline Metal shader check (macOS)
xcrun -sdk macosx metal -Wall -c src/metal/kernels.metal -o /tmp/kernels.air && rm -f /tmp/kernels.air

# 4. Multi-mode tests (formal proofs, std.json oracle fuzzing, DoS tests & C11 ABI)
zig build test -Dwerror=true --summary all
zig build test -Doptimize=ReleaseSafe -Dwerror=true --summary all
zig build test -Doptimize=ReleaseFast -Dwerror=true --summary all

# 5. Native C/ObjC sanitizers (ASan+UBSan & TSan over 1.125 MiB MT + Metal + C11 ABI)
zig build sanitize -Dwerror=true --summary all

# 6. Full pure-Zig mutation testing suite (27 mutants, zero Python dependency)
zig build mutate

# 7. Cross-compile check (when on Linux)
zig build -Dtarget=aarch64-macos -Dneon=true -Dmetal=false -Doptimize=ReleaseFast -Dwerror=true
zig build -Dtarget=aarch64-linux-gnu -Dneon=true -Dmetal=false -Doptimize=ReleaseFast -Dwerror=true
```
