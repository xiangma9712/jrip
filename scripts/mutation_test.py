#!/usr/bin/env python3
"""Lightweight mutation testing runner for jrip.

Temporarily applies surgical single-point mutants to critical invariants across
C NEON kernels, StructuralCursor, CLI search/extract/bench, and C ABI guards,
verifying that `zig build test` kills every mutant (non-zero exit or timeout).
"""

import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent

# (name, relative_path, target_exact_string, replacement_string)
MUTANTS = [
    # --- ARM64 NEON kernels ---
    (
        "neon_phase1_inline_eq_skip",
        "src/simd/neon_arm64.c",
        "if (a[i] != b[i]) return 0;",
        "if (0 && a[i] != b[i]) return 0;",
    ),
    (
        "neon_phase1_drop_first_byte_match",
        "src/simd/neon_arm64.c",
        "                uint8x16_t p0 = vandq_u8(f0, l0);\n                uint8x16_t p1 = vandq_u8(f1, l1);\n                uint8x16_t p2 = vandq_u8(f2, l2);\n                uint8x16_t p3 = vandq_u8(f3, l3);\n\n                /* Quick zero skip: avoid movemask if all 64 candidates are 0 */",
        "                uint8x16_t p0 = l0; (void)f0;\n                uint8x16_t p1 = vandq_u8(f1, l1);\n                uint8x16_t p2 = vandq_u8(f2, l2);\n                uint8x16_t p3 = vandq_u8(f3, l3);\n\n                /* Quick zero skip: avoid movemask if all 64 candidates are 0 */",
    ),
    (
        "neon_phase2_drop_nl_mask",
        "src/simd/neon_arm64.c",
        "const uint64_t quote_filter = ((quote_mode == 2) ? pre_in_quote : ~pre_in_quote) & ~nl_mask;",
        "const uint64_t quote_filter = ((quote_mode == 2) ? pre_in_quote : ~pre_in_quote);",
    ),
    (
        "neon_phase2_disable_malformed_guard",
        "src/simd/neon_arm64.c",
        "if (__builtin_expect(((nl_mask & (post_in_quote | escaped)) | (bs_mask & ~post_in_quote)) != 0, 0)) {\n            in_quote = saved_in_quote;",
        "if (0) {\n            in_quote = saved_in_quote;",
    ),
    (
        "neon_find_escaped_drop_carry",
        "src/simd/neon_arm64.c",
        "*prev_escaped_io = ends_odd_bs ? 1ULL : 0ULL;",
        "*prev_escaped_io = 0ULL; (void)ends_odd_bs;",
    ),
    (
        "neon_stage1_drop_op_mask",
        "src/simd/neon_arm64.c",
        "struct_mask |= ((op_mask | unescaped_q) & ~pre_in_quote);",
        "struct_mask |= (unescaped_q & ~pre_in_quote); (void)op_mask;",
    ),
    (
        "neon_stage1_in_string_keep_delim",
        "src/simd/neon_arm64.c",
        "} else if (include_scalars != 0) {\n            prev_was_delim = 0;\n        }",
        "} else if (include_scalars != 0) {\n            prev_was_delim = 1;\n        }",
    ),
    (
        "neon_stage1_mt_stale_nl_flag",
        "src/simd/neon_arm64.c",
        "                    (slot->stage1_collect_nl && slot->nl_cap > 0) ? slot->nl_buf : NULL,\n                    slot->stage1_collect_nl ? slot->nl_cap : 0,",
        "                    (slot->collect_newlines && slot->nl_cap > 0) ? slot->nl_buf : NULL,\n                    slot->collect_newlines ? slot->nl_cap : 0,",
    ),
    (
        "neon_phase2_drop_escaped_mask",
        "src/simd/neon_arm64.c",
        "        const uint64_t unescaped_q = q_mask & ~escaped;\n        const uint64_t post_in_quote = prefix_xor_64(unescaped_q) ^ (in_quote ? ~0ULL : 0ULL);\n\n        /* Exact malformed-JSONL guard:",
        "        const uint64_t unescaped_q = q_mask; (void)escaped;\n        const uint64_t post_in_quote = prefix_xor_64(unescaped_q) ^ (in_quote ? ~0ULL : 0ULL);\n\n        /* Exact malformed-JSONL guard:",
    ),
    # --- StructuralCursor / JSON semantics ---
    (
        "structural_ignore_nesting_depth",
        "src/structural.zig",
        "if (b == '{' or b == '[') {\n            depth += 1;\n        } else if (b == '}' or b == ']') {\n            if (depth == 0) return null;\n            depth -= 1;\n            if (depth == 0) return i;\n        }",
        "if (b == '{' or b == '[') {\n            depth += 1;\n        } else if (b == '}' or b == ']') {\n            return i;\n        }",
    ),
    (
        "structural_break_utf16_surrogate",
        "src/structural.zig",
        "cp = 0x10000 + ((@as(u21, hi - 0xD800) << 10) | @as(u21, lo - 0xDC00));",
        "cp = 0x10000 + ((@as(u21, hi - 0xD800) << 9) | @as(u21, lo - 0xDC00));",
    ),
    (
        "structural_allow_unclosed_quote_cross_newline",
        "src/structural.zig",
        "if (b == '\\n') return null;",
        "if (b == '\\n') continue;",
    ),
    (
        "structural_misclassify_string_as_number",
        "src/structural.zig",
        ".val_kind = .string,",
        ".val_kind = .number,",
    ),
    # --- CLI termination, JSON output & bench verification ---
    (
        "cli_search_crlf_infinite_loop",
        "src/main.zig",
        "        const first_off: usize = @intCast(offsets[idx]);\n        const span = jrip.extractEnclosingLineSpan(buf_data, first_off);\n        const line_end_incl = lineEndIncludingNewline(buf_data, span.end);",
        "        const first_off: usize = @intCast(offsets[idx]);\n        const span = jrip.extractEnclosingLineSpan(buf_data, first_off);\n        const line_end_incl = span.end;",
    ),
    (
        "cli_extract_json_drop_string_branch",
        "src/main.zig",
        "                .string => {\n                    if (std.mem.indexOfScalar(u8, val.raw, '\\\\') == null) {\n                        try writeJsonEscaped(w, val.raw);",
        "                .string => {\n                    if (std.mem.indexOfScalar(u8, val.raw, '\\\\') == null) {\n                        try w.writeAll(val.raw);",
    ),
    (
        "cli_bench_mismatch_silent_pass",
        "src/main.zig",
        "if (!r.verified) return error.BenchmarkVerificationFailed;",
        "if (false and !r.verified) return error.BenchmarkVerificationFailed;",
    ),
    # --- C ABI safety ---
    (
        "c_abi_allow_too_many_patterns",
        "src/c_abi.zig",
        "if (o.num_patterns > jrip.types.max_multi_patterns) return JRIP_ERR_INVALID_ARG;",
        "if (o.num_patterns > 999) return JRIP_ERR_INVALID_ARG;",
    ),
    (
        "c_abi_allow_null_opts",
        "src/c_abi.zig",
        "    const o = opts orelse return JRIP_ERR_INVALID_ARG;\n    const z_opts = toZigOptions(o) orelse return JRIP_ERR_INVALID_ARG;",
        "    const o = opts orelse return JRIP_OK;\n    const z_opts = toZigOptions(o) orelse return JRIP_ERR_INVALID_ARG;",
    ),
]


def run_tests(timeout_s: int = 30) -> tuple[str, float]:
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            ["zig", "build", "test"],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_s,
        )
        dt = time.monotonic() - t0
        if proc.returncode != 0:
            return "KILLED", dt
        return "SURVIVED", dt
    except subprocess.TimeoutExpired:
        dt = time.monotonic() - t0
        return "KILLED(timeout)", dt


def main() -> int:
    # Ensure baseline passes before running mutants
    print("Checking clean baseline: zig build test ...")
    status, dt = run_tests(timeout_s=60)
    if status != "SURVIVED":
        print(f"ERROR: baseline test run failed ({status} in {dt:.1f}s)", file=sys.stderr)
        return 2
    print(f"Baseline PASS ({dt:.2f}s). Running {len(MUTANTS)} mutants...\n")

    killed = 0
    survived = []
    skipped = []

    for name, rel_path, target, replacement in MUTANTS:
        path = ROOT / rel_path
        original = path.read_text()
        count = original.count(target)
        if count != 1:
            print(f"[SKIP]     {name:44s} ({rel_path}: expected 1 match, found {count})")
            skipped.append(name)
            continue

        mutated = original.replace(target, replacement, 1)
        try:
            path.write_text(mutated)
            res, mdt = run_tests(timeout_s=20)
        finally:
            path.write_text(original)

        if res.startswith("KILLED"):
            killed += 1
            print(f"[{res:15s}] {name:44s} ({mdt:.2f}s)")
        else:
            survived.append(name)
            print(f"[SURVIVED       ] {name:44s} ({mdt:.2f}s)  <-- WEAK TEST!")

    total = killed + len(survived)
    rate = (100.0 * killed / total) if total else 0.0
    print(f"\nMutation Summary: {killed}/{total} killed ({rate:.1f}%), {len(survived)} survived, {len(skipped)} skipped")
    if survived:
        print("Survived mutants:", ", ".join(survived))
        return 1
    if skipped:
        print("Skipped mutants (update target strings):", ", ".join(skipped))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
