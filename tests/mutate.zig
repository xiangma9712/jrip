const std = @import("std");
const Io = std.Io;

const Mutant = struct {
    name: []const u8,
    path: []const u8,
    target: []const u8,
    replacement: []const u8,
};

const mutants = [_]Mutant{
    // --- ARM64 NEON kernels ---
    .{
        .name = "neon_phase1_inline_eq_skip",
        .path = "src/simd/neon_arm64.c",
        .target = "if (a[i] != b[i]) return 0;",
        .replacement = "if (0 && a[i] != b[i]) return 0;",
    },
    .{
        .name = "neon_phase1_drop_first_byte_match",
        .path = "src/simd/neon_arm64.c",
        .target = "                uint8x16_t p0 = vandq_u8(f0, l0);\n                uint8x16_t p1 = vandq_u8(f1, l1);\n                uint8x16_t p2 = vandq_u8(f2, l2);\n                uint8x16_t p3 = vandq_u8(f3, l3);\n\n                /* Quick zero skip: avoid movemask if all 64 candidates are 0 */",
        .replacement = "                uint8x16_t p0 = l0; (void)f0;\n                uint8x16_t p1 = vandq_u8(f1, l1);\n                uint8x16_t p2 = vandq_u8(f2, l2);\n                uint8x16_t p3 = vandq_u8(f3, l3);\n\n                /* Quick zero skip: avoid movemask if all 64 candidates are 0 */",
    },
    .{
        .name = "neon_phase2_drop_nl_mask",
        .path = "src/simd/neon_arm64.c",
        .target = "const uint64_t quote_filter = ((quote_mode == 2) ? pre_in_quote : ~pre_in_quote) & ~nl_mask;",
        .replacement = "const uint64_t quote_filter = ((quote_mode == 2) ? pre_in_quote : ~pre_in_quote);",
    },
    .{
        .name = "neon_phase2_disable_malformed_guard",
        .path = "src/simd/neon_arm64.c",
        .target = "if (__builtin_expect(((nl_mask & (post_in_quote | escaped)) | (bs_mask & ~post_in_quote)) != 0, 0)) {\n            in_quote = saved_in_quote;",
        .replacement = "if (0) {\n            in_quote = saved_in_quote;",
    },
    .{
        .name = "neon_find_escaped_drop_carry",
        .path = "src/simd/neon_arm64.c",
        .target = "*prev_escaped_io = ends_odd_bs ? 1ULL : 0ULL;",
        .replacement = "*prev_escaped_io = 0ULL; (void)ends_odd_bs;",
    },
    .{
        .name = "neon_stage1_drop_op_mask",
        .path = "src/simd/neon_arm64.c",
        .target = "struct_mask |= ((op_mask | unescaped_q) & ~pre_in_quote);",
        .replacement = "struct_mask |= (unescaped_q & ~pre_in_quote); (void)op_mask;",
    },
    .{
        .name = "neon_stage1_in_string_keep_delim",
        .path = "src/simd/neon_arm64.c",
        .target = "} else if (include_scalars != 0) {\n            prev_was_delim = 0;\n        }",
        .replacement = "} else if (include_scalars != 0) {\n            prev_was_delim = 1;\n        }",
    },
    .{
        .name = "neon_stage1_mt_stale_nl_flag",
        .path = "src/simd/neon_arm64.c",
        .target = "                    (slot->stage1_collect_nl && slot->nl_cap > 0) ? slot->nl_buf : NULL,\n                    slot->stage1_collect_nl ? slot->nl_cap : 0,",
        .replacement = "                    (slot->collect_newlines && slot->nl_cap > 0) ? slot->nl_buf : NULL,\n                    slot->collect_newlines ? slot->nl_cap : 0,",
    },
    .{
        .name = "neon_phase2_drop_escaped_mask",
        .path = "src/simd/neon_arm64.c",
        .target = "        const uint64_t unescaped_q = q_mask & ~escaped;\n        const uint64_t post_in_quote = prefix_xor_64(unescaped_q) ^ (in_quote ? ~0ULL : 0ULL);\n\n        /* Exact malformed-JSONL guard:",
        .replacement = "        const uint64_t unescaped_q = q_mask; (void)escaped;\n        const uint64_t post_in_quote = prefix_xor_64(unescaped_q) ^ (in_quote ? ~0ULL : 0ULL);\n\n        /* Exact malformed-JSONL guard:",
    },
    // --- StructuralCursor / JSON semantics ---
    .{
        .name = "structural_ignore_nesting_depth",
        .path = "src/structural.zig",
        .target = "if (b == '{' or b == '[') {\n            depth += 1;\n        } else if (b == '}' or b == ']') {\n            if (depth == 0) return null;\n            depth -= 1;\n            if (depth == 0) return i;\n        }",
        .replacement = "if (b == '{' or b == '[') {\n            depth += 1;\n        } else if (b == '}' or b == ']') {\n            return i;\n        }",
    },
    .{
        .name = "structural_break_utf16_surrogate",
        .path = "src/structural.zig",
        .target = "cp = 0x10000 + ((@as(u21, hi - 0xD800) << 10) | @as(u21, lo - 0xDC00));",
        .replacement = "cp = 0x10000 + ((@as(u21, hi - 0xD800) << 9) | @as(u21, lo - 0xDC00));",
    },
    .{
        .name = "structural_allow_unclosed_quote_cross_newline",
        .path = "src/structural.zig",
        .target = "if (b == '\\n') return null;",
        .replacement = "if (b == '\\n') continue;",
    },
    .{
        .name = "structural_misclassify_string_as_number",
        .path = "src/structural.zig",
        .target = ".val_kind = .string,",
        .replacement = ".val_kind = .number,",
    },
    // --- CLI termination, JSON output & bench verification ---
    .{
        .name = "cli_search_crlf_infinite_loop",
        .path = "src/main.zig",
        .target = "        const first_off: usize = @intCast(offsets[idx]);\n        const span = jrip.extractEnclosingLineSpan(buf_data, first_off);\n        const line_end_incl = lineEndIncludingNewline(buf_data, span.end);",
        .replacement = "        const first_off: usize = @intCast(offsets[idx]);\n        const span = jrip.extractEnclosingLineSpan(buf_data, first_off);\n        const line_end_incl = span.end;",
    },
    .{
        .name = "cli_extract_json_drop_string_branch",
        .path = "src/main.zig",
        .target = "                .string => {\n                    if (std.mem.indexOfScalar(u8, val.raw, '\\\\') == null) {\n                        try writeJsonEscaped(w, val.raw);",
        .replacement = "                .string => {\n                    if (std.mem.indexOfScalar(u8, val.raw, '\\\\') == null) {\n                        try w.writeAll(val.raw);",
    },
    .{
        .name = "cli_bench_mismatch_silent_pass",
        .path = "src/main.zig",
        .target = "if (!r.verified) return error.BenchmarkVerificationFailed;",
        .replacement = "if (false and !r.verified) return error.BenchmarkVerificationFailed;",
    },
    // --- C ABI safety ---
    .{
        .name = "c_abi_allow_too_many_patterns",
        .path = "src/c_abi.zig",
        .target = "if (o.num_patterns > jrip.types.max_multi_patterns) return JRIP_ERR_INVALID_ARG;",
        .replacement = "if (o.num_patterns > 999) return JRIP_ERR_INVALID_ARG;",
    },
    .{
        .name = "c_abi_allow_null_opts",
        .path = "src/c_abi.zig",
        .target = "    const o = opts orelse return JRIP_ERR_INVALID_ARG;\n    const z_opts = toZigOptions(o) orelse return JRIP_ERR_INVALID_ARG;",
        .replacement = "    const o = opts orelse return JRIP_OK;\n    const z_opts = toZigOptions(o) orelse return JRIP_ERR_INVALID_ARG;",
    },
};

const RunOutcome = enum {
    killed,
    killed_timeout,
    survived,

    fn label(self: RunOutcome) []const u8 {
        return switch (self) {
            .killed => "KILLED",
            .killed_timeout => "KILLED(timeout)",
            .survived => "SURVIVED",
        };
    }
};

const TestResult = struct {
    outcome: RunOutcome,
    elapsed_s: f64,
};

fn elapsedSeconds(start: Io.Clock.Timestamp, end: Io.Clock.Timestamp) f64 {
    const dur = start.durationTo(end);
    return @as(f64, @floatFromInt(dur.raw.toNanoseconds())) / 1_000_000_000.0;
}

fn runTestSuite(gpa: std.mem.Allocator, io: Io, zig_exe: []const u8, timeout_s: i64) !TestResult {
    const t0 = Io.Clock.Timestamp.now(io, .awake);
    const res = std.process.run(gpa, io, .{
        .argv = &.{ zig_exe, "build", "test" },
        .stdout_limit = .limited(256 * 1024),
        .stderr_limit = .limited(256 * 1024),
        .timeout = .{
            .duration = .{
                .raw = .fromSeconds(timeout_s),
                .clock = .awake,
            },
        },
    }) catch |err| switch (err) {
        error.Timeout => {
            const t1 = Io.Clock.Timestamp.now(io, .awake);
            return .{ .outcome = .killed_timeout, .elapsed_s = elapsedSeconds(t0, t1) };
        },
        else => return err,
    };
    defer gpa.free(res.stdout);
    defer gpa.free(res.stderr);

    const t1 = Io.Clock.Timestamp.now(io, .awake);
    const dt = elapsedSeconds(t0, t1);
    const passed = switch (res.term) {
        .exited => |code| code == 0,
        else => false,
    };
    return .{
        .outcome = if (passed) .survived else .killed,
        .elapsed_s = dt,
    };
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const arena = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(arena);

    const zig_exe: []const u8 = if (args.len >= 2) args[1] else "zig";
    const filter: ?[]const u8 = if (args.len >= 3) args[2] else null;

    var stdout_buf: [8 * 1024]u8 = undefined;
    var stdout_fw: Io.File.Writer = .init(.stdout(), io, &stdout_buf);
    const out = &stdout_fw.interface;
    defer out.flush() catch {};

    try out.print("Checking clean baseline: {s} build test ...\n", .{zig_exe});
    try out.flush();

    const base = try runTestSuite(gpa, io, zig_exe, 60);
    if (base.outcome != .survived) {
        std.debug.print("ERROR: baseline test run failed ({s} in {d:.2}s)\n", .{ base.outcome.label(), base.elapsed_s });
        std.process.exit(2);
    }

    var selected: usize = 0;
    for (mutants) |m| {
        if (filter) |f| {
            if (std.mem.indexOf(u8, m.name, f) == null) continue;
        }
        selected += 1;
    }

    try out.print("Baseline PASS ({d:.2}s). Running {d} mutants...\n\n", .{ base.elapsed_s, selected });
    try out.flush();

    var killed: usize = 0;
    var survived: usize = 0;
    var skipped: usize = 0;

    var survived_names: std.ArrayList([]const u8) = .empty;
    defer survived_names.deinit(gpa);
    var skipped_names: std.ArrayList([]const u8) = .empty;
    defer skipped_names.deinit(gpa);

    const cwd = Io.Dir.cwd();

    for (mutants) |m| {
        if (filter) |f| {
            if (std.mem.indexOf(u8, m.name, f) == null) continue;
        }

        const original = try cwd.readFileAlloc(io, m.path, gpa, .limited(16 * 1024 * 1024));
        defer gpa.free(original);

        const count = std.mem.count(u8, original, m.target);
        if (count != 1) {
            try out.print("[SKIP]            {s: <45} ({s}: expected 1 match, found {d})\n", .{ m.name, m.path, count });
            try out.flush();
            try skipped_names.append(gpa, m.name);
            skipped += 1;
            continue;
        }

        const pos = std.mem.indexOf(u8, original, m.target).?;
        const mutated = try std.mem.concat(gpa, u8, &.{
            original[0..pos],
            m.replacement,
            original[pos + m.target.len ..],
        });
        defer gpa.free(mutated);

        const res = blk: {
            try cwd.writeFile(io, .{ .sub_path = m.path, .data = mutated });
            defer cwd.writeFile(io, .{ .sub_path = m.path, .data = original }) catch |err| {
                std.debug.print("FATAL: failed to restore {s}: {s}\n", .{ m.path, @errorName(err) });
            };
            break :blk try runTestSuite(gpa, io, zig_exe, 30);
        };

        switch (res.outcome) {
            .killed, .killed_timeout => {
                killed += 1;
                try out.print("[{s: <15}] {s: <45} ({d:.2}s)\n", .{ res.outcome.label(), m.name, res.elapsed_s });
            },
            .survived => {
                survived += 1;
                try survived_names.append(gpa, m.name);
                try out.print("[{s: <15}] {s: <45} ({d:.2}s)  <-- WEAK TEST!\n", .{ res.outcome.label(), m.name, res.elapsed_s });
            },
        }
        try out.flush();
    }

    const total = killed + survived;
    const rate: f64 = if (total > 0) (100.0 * @as(f64, @floatFromInt(killed)) / @as(f64, @floatFromInt(total))) else 0.0;
    try out.print("\nMutation Summary: {d}/{d} killed ({d:.1}%), {d} survived, {d} skipped\n", .{
        killed,
        total,
        rate,
        survived,
        skipped,
    });
    if (survived_names.items.len > 0) {
        try out.writeAll("Survived mutants:");
        for (survived_names.items, 0..) |name, i| {
            try out.print("{s} {s}", .{ if (i == 0) "" else ",", name });
        }
        try out.writeByte('\n');
    }
    if (skipped_names.items.len > 0) {
        try out.writeAll("Skipped mutants (update target strings):");
        for (skipped_names.items, 0..) |name, i| {
            try out.print("{s} {s}", .{ if (i == 0) "" else ",", name });
        }
        try out.writeByte('\n');
    }
    try out.flush();

    if (survived > 0 or skipped > 0) {
        std.process.exit(1);
    }
}
