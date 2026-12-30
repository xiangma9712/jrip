const std = @import("std");
const Io = std.Io;

const Mutant = struct {
    name: []const u8,
    path: []const u8,
    target: []const u8,
    replacement: []const u8,
};

const mutants = [_]Mutant{
    // --- ARM64 NEON kernels (single, multi, Stage 1, MT) ---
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
        .name = "neon_phase2_drop_escaped_mask",
        .path = "src/simd/neon_arm64.c",
        .target = "        const uint64_t unescaped_q = q_mask & ~escaped;\n        const uint64_t post_in_quote = prefix_xor_64(unescaped_q) ^ (in_quote ? ~0ULL : 0ULL);\n\n        /* Exact malformed-JSONL guard:",
        .replacement = "        const uint64_t unescaped_q = q_mask; (void)escaped;\n        const uint64_t post_in_quote = prefix_xor_64(unescaped_q) ^ (in_quote ? ~0ULL : 0ULL);\n\n        /* Exact malformed-JSONL guard:",
    },
    .{
        .name = "neon_find_escaped_drop_carry",
        .path = "src/simd/neon_arm64.c",
        .target = "*prev_escaped_io = ends_odd_bs ? 1ULL : 0ULL;",
        .replacement = "*prev_escaped_io = 0ULL; (void)ends_odd_bs;",
    },
    .{
        .name = "neon_multi_disable_malformed_guard",
        .path = "src/simd/neon_arm64.c",
        .target = "            if (__builtin_expect(((nl_mask & (post_in_quote | escaped)) | (bs_mask & ~post_in_quote)) != 0, 0)) {\n                in_quote = saved_q;",
        .replacement = "            if (0) {\n                in_quote = saved_q;",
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
        .name = "neon_stage1_disable_malformed_guard",
        .path = "src/simd/neon_arm64.c",
        .target = "        if (__builtin_expect(((nl_mask & (post_in_quote | escaped)) | (bs_mask & ~post_in_quote)) != 0, 0)) {\n            in_quote = saved_q;\n            prev_escaped = saved_bs;\n            prev_was_delim = saved_delim;",
        .replacement = "        if (0) {\n            in_quote = saved_q;\n            prev_escaped = saved_bs;\n            prev_was_delim = saved_delim;",
    },
    .{
        .name = "neon_stage1_mt_stale_nl_flag",
        .path = "src/simd/neon_arm64.c",
        .target = "                    (slot->stage1_collect_nl && slot->nl_cap > 0) ? slot->nl_buf : NULL,\n                    slot->stage1_collect_nl ? slot->nl_cap : 0,",
        .replacement = "                    (slot->collect_newlines && slot->nl_cap > 0) ? slot->nl_buf : NULL,\n                    slot->collect_newlines ? slot->nl_cap : 0,",
    },
    // --- Metal GPU MSL kernel ---
    .{
        .name = "metal_swar_eq_drop_xor",
        .path = "src/metal/kernels.metal",
        .target = "static inline uint32_t swar_eq_exact(uint32_t w, uint32_t splat) {\n    uint32_t x = w ^ splat;",
        .replacement = "static inline uint32_t swar_eq_exact(uint32_t w, uint32_t splat) {\n    uint32_t x = w | splat;",
    },
    .{
        .name = "metal_phase1_drop_nl_inc",
        .path = "src/metal/kernels.metal",
        .target = "    /* ---- SIMD-group aggregated newline counting & offset output ---- */\n    const uint32_t sg_nl_total = simd_sum(local_nl);\n    const uint32_t sg_nl_prefix = simd_prefix_exclusive_sum(local_nl);\n\n    uint32_t sg_nl_base = 0u;",
        .replacement = "    /* ---- SIMD-group aggregated newline counting & offset output ---- */\n    const uint32_t sg_nl_total = simd_sum(local_nl & 0u);\n    const uint32_t sg_nl_prefix = simd_prefix_exclusive_sum(local_nl);\n\n    uint32_t sg_nl_base = 0u;",
    },
    .{
        .name = "metal_pattern_cap_drop",
        .path = "src/metal/metal_bridge.m",
        .target = "    if (pattern_len > JRIP_METAL_MAX_PATTERN_BYTES) {\n        return -5;\n    }",
        .replacement = "    if (pattern_len > (size_t)UINT32_MAX) {\n        return -5;\n    }",
    },
    // --- Portable SIMD & Quote-State monoid ---
    .{
        .name = "simd_portable_drop_nl_count",
        .path = "src/simd.zig",
        .target = "        while (i + 32 <= data.len) : (i += 32) {\n            const chunk: Vec = data[i..][0..32].*;\n            const nl_bits: MaskInt = @bitCast(chunk == v_nl);\n            nl_count += @popCount(nl_bits);\n            if (collect_nl) {\n                var bits = nl_bits;\n                while (bits != 0) {\n                    const tz = @ctz(bits);\n                    if (nl_written < out.newline_offsets.len) {\n                        out.newline_offsets[@intCast(nl_written)] = @intCast(i + tz);\n                        nl_written += 1;\n                    } else {\n                        truncated = true;\n                    }\n                    bits &= bits - 1;\n                }\n            }\n        }\n    } else {",
        .replacement = "        while (i + 32 <= data.len) : (i += 32) {\n            const chunk: Vec = data[i..][0..32].*;\n            const nl_bits: MaskInt = @bitCast(chunk == v_nl);\n            if (collect_nl) {\n                var bits = nl_bits;\n                while (bits != 0) {\n                    const tz = @ctz(bits);\n                    if (nl_written < out.newline_offsets.len) {\n                        out.newline_offsets[@intCast(nl_written)] = @intCast(i + tz);\n                        nl_written += 1;\n                    } else {\n                        truncated = true;\n                    }\n                    bits &= bits - 1;\n                }\n            }\n        }\n    } else {",
    },
    .{
        .name = "quote_state_compose_wrong_carry",
        .path = "src/quote_state.zig",
        .target = "    pub inline fn compose(self: ChunkTransition, other: ChunkTransition) ChunkTransition {\n        return .{\n            .next = .{\n                other.next[self.next[0].idx()],\n                other.next[self.next[1].idx()],",
        .replacement = "    pub inline fn compose(self: ChunkTransition, other: ChunkTransition) ChunkTransition {\n        return .{\n            .next = .{\n                self.next[other.next[0].idx()],\n                other.next[self.next[1].idx()],",
    },
    // --- StructuralCursor / JSON semantics ---
    .{
        .name = "structural_ignore_nesting_depth",
        .path = "src/structural.zig",
        .target = "        if (b == '{' or b == '[') {\n            if (depth >= stack.len) return null;\n            stack[depth] = if (b == '{') '}' else ']';\n            depth += 1;\n        } else if (b == '}' or b == ']') {\n            if (depth == 0 or stack[depth - 1] != b) return null;\n            depth -= 1;\n            if (depth == 0) return i;\n        }",
        .replacement = "        if (b == '{' or b == '[') {\n            if (depth >= stack.len) return null;\n            stack[depth] = if (b == '{') '}' else ']';\n            depth += 1;\n        } else if (b == '}' or b == ']') {\n            return i;\n        }",
    },
    .{
        .name = "structural_mismatch_bracket_allow",
        .path = "src/structural.zig",
        .target = "            if (depth == 0 or stack[depth - 1] != b) return null;",
        .replacement = "            if (depth == 0) return null;",
    },
    .{
        .name = "structural_hex4_allow_non_hex",
        .path = "src/structural.zig",
        .target = "fn parseHex4(s: []const u8) !u16 {\n    if (s.len != 4) return error.InvalidEscape;\n    var val: u16 = 0;\n    for (s) |c| {\n        const d: u16 = switch (c) {\n            '0'...'9' => c - '0',\n            'a'...'f' => c - 'a' + 10,\n            'A'...'F' => c - 'A' + 10,\n            else => return error.InvalidEscape,\n        };\n        val = (val << 4) | d;\n    }\n    return val;\n}",
        .replacement = "fn parseHex4(s: []const u8) !u16 {\n    return std.fmt.parseInt(u16, s, 16) catch return error.InvalidEscape;\n}",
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

// Async-signal-safe restore state for SIGINT/SIGTERM cleanup.
var g_active_path_z: [512]u8 = @splat(0);
var g_active_orig_ptr: ?[*]const u8 = null;
var g_active_orig_len: usize = 0;

fn restoreActiveSync() void {
    const ptr = g_active_orig_ptr orelse return;
    const len = g_active_orig_len;
    const path_ptr: [*:0]const u8 = @ptrCast(&g_active_path_z);
    const fd = std.c.open(path_ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
    if (fd < 0) return;
    defer _ = std.c.close(fd);
    var written: usize = 0;
    while (written < len) {
        const rc = std.c.write(fd, ptr + written, len - written);
        if (rc <= 0) break;
        written += @intCast(rc);
    }
}

fn handleSignal(sig: std.posix.SIG) callconv(.c) void {
    restoreActiveSync();
    const code: u8 = 128 + @as(u8, @intCast(@backingInt(sig)));
    std.c._exit(code);
}

fn installSignalHandlers() void {
    var sa: std.posix.Sigaction = .{
        .handler = .{ .handler = handleSignal },
        .mask = std.posix.sigemptyset(),
        .flags = 0,
    };
    std.posix.sigaction(std.posix.SIG.INT, &sa, null);
    std.posix.sigaction(std.posix.SIG.TERM, &sa, null);
}

fn setActiveRestore(path: []const u8, original: []const u8) !void {
    if (path.len >= g_active_path_z.len) return error.NameTooLong;
    @memcpy(g_active_path_z[0..path.len], path);
    g_active_path_z[path.len] = 0;
    g_active_orig_len = original.len;
    g_active_orig_ptr = original.ptr;
}

fn clearActiveRestore() void {
    g_active_orig_ptr = null;
    g_active_orig_len = 0;
}

const RunOutcome = enum {
    killed_test,
    killed_build,
    killed_timeout,
    survived,

    fn label(self: RunOutcome) []const u8 {
        return switch (self) {
            .killed_test => "KILLED(test)",
            .killed_build => "KILLED(build)",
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

fn isCompileFailure(stderr: []const u8) bool {
    return std.mem.indexOf(u8, stderr, "compilation errors") != null or
        std.mem.indexOf(u8, stderr, "compile lib ") != null or
        std.mem.indexOf(u8, stderr, "compile exe ") != null or
        std.mem.indexOf(u8, stderr, "compile test ") != null;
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
    if (passed) return .{ .outcome = .survived, .elapsed_s = dt };
    // Distinguish genuine test-runtime failure from accidental compilation breakage.
    if (isCompileFailure(res.stderr) and
        std.mem.indexOf(u8, res.stderr, "c_abi_test FAILED") == null and
        std.mem.indexOf(u8, res.stderr, "run test ") == null and
        std.mem.indexOf(u8, res.stderr, "failed:\n") == null)
    {
        return .{ .outcome = .killed_build, .elapsed_s = dt };
    }
    return .{ .outcome = .killed_test, .elapsed_s = dt };
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const arena = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(arena);

    const zig_exe: []const u8 = if (args.len >= 2) args[1] else "zig";
    var check_only = false;
    var filter: ?[]const u8 = null;
    for (args[2..]) |a| {
        if (std.mem.eql(u8, a, "--check")) {
            check_only = true;
        } else {
            filter = a;
        }
    }

    var stdout_buf: [8 * 1024]u8 = undefined;
    var stdout_fw: Io.File.Writer = .init(.stdout(), io, &stdout_buf);
    const out = &stdout_fw.interface;
    defer out.flush() catch {};

    const cwd = Io.Dir.cwd();

    if (check_only) {
        var ok: usize = 0;
        var bad: usize = 0;
        for (mutants) |m| {
            const original = try cwd.readFileAlloc(io, m.path, gpa, .limited(16 * 1024 * 1024));
            defer gpa.free(original);
            const count = std.mem.count(u8, original, m.target);
            if (count == 1) {
                ok += 1;
            } else {
                bad += 1;
                try out.print("[BAD] {s}: {s} expected 1 match, found {d}\n", .{ m.name, m.path, count });
            }
        }
        try out.print("Mutant target check: {d}/{d} valid\n", .{ ok, ok + bad });
        try out.flush();
        if (bad > 0) std.process.exit(1);
        return;
    }

    var selected: usize = 0;
    for (mutants) |m| {
        if (filter) |f| {
            if (std.mem.indexOf(u8, m.name, f) == null) continue;
        }
        selected += 1;
    }
    if (selected == 0) {
        try out.print("ERROR: filter matched 0 mutants\n", .{});
        try out.flush();
        std.process.exit(1);
    }

    installSignalHandlers();

    try out.print("Checking clean baseline: {s} build test ...\n", .{zig_exe});
    try out.flush();

    const base = try runTestSuite(gpa, io, zig_exe, 60);
    if (base.outcome != .survived) {
        try out.print("ERROR: baseline test run failed ({s} in {d:.2}s)\n", .{ base.outcome.label(), base.elapsed_s });
        try out.flush();
        std.process.exit(2);
    }

    try out.print("Baseline PASS ({d:.2}s). Running {d} mutants...\n\n", .{ base.elapsed_s, selected });
    try out.flush();

    var killed_test: usize = 0;
    var killed_build: usize = 0;
    var killed_timeout: usize = 0;
    var survived: usize = 0;
    var skipped: usize = 0;

    var survived_names: std.ArrayList([]const u8) = .empty;
    defer survived_names.deinit(gpa);
    var build_kill_names: std.ArrayList([]const u8) = .empty;
    defer build_kill_names.deinit(gpa);
    var skipped_names: std.ArrayList([]const u8) = .empty;
    defer skipped_names.deinit(gpa);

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
            try setActiveRestore(m.path, original);
            defer clearActiveRestore();
            try cwd.writeFile(io, .{ .sub_path = m.path, .data = mutated });
            defer cwd.writeFile(io, .{ .sub_path = m.path, .data = original }) catch |err| {
                std.debug.print("FATAL: failed to restore {s}: {s}\n", .{ m.path, @errorName(err) });
                std.process.exit(3);
            };
            break :blk try runTestSuite(gpa, io, zig_exe, 45);
        };

        switch (res.outcome) {
            .killed_test => {
                killed_test += 1;
                try out.print("[{s: <15}] {s: <45} ({d:.2}s)\n", .{ res.outcome.label(), m.name, res.elapsed_s });
            },
            .killed_timeout => {
                killed_timeout += 1;
                try out.print("[{s: <15}] {s: <45} ({d:.2}s)\n", .{ res.outcome.label(), m.name, res.elapsed_s });
            },
            .killed_build => {
                killed_build += 1;
                try build_kill_names.append(gpa, m.name);
                try out.print("[{s: <15}] {s: <45} ({d:.2}s)  <-- COMPILE ERROR, NOT TEST KILL!\n", .{ res.outcome.label(), m.name, res.elapsed_s });
            },
            .survived => {
                survived += 1;
                try survived_names.append(gpa, m.name);
                try out.print("[{s: <15}] {s: <45} ({d:.2}s)  <-- WEAK TEST!\n", .{ res.outcome.label(), m.name, res.elapsed_s });
            },
        }
        try out.flush();
    }

    const total_killed = killed_test + killed_timeout;
    const total = total_killed + killed_build + survived;
    const rate: f64 = if (total > 0) (100.0 * @as(f64, @floatFromInt(total_killed)) / @as(f64, @floatFromInt(total))) else 0.0;
    try out.print(
        "\nMutation Summary: {d}/{d} killed ({d:.1}%) [test={d}, timeout={d}, build={d}], {d} survived, {d} skipped\n",
        .{ total_killed, total, rate, killed_test, killed_timeout, killed_build, survived, skipped },
    );
    if (survived_names.items.len > 0) {
        try out.writeAll("Survived mutants:");
        for (survived_names.items, 0..) |name, i| {
            try out.print("{s} {s}", .{ if (i == 0) "" else ",", name });
        }
        try out.writeByte('\n');
    }
    if (build_kill_names.items.len > 0) {
        try out.writeAll("Build-error mutants (replace with semantic mutants):");
        for (build_kill_names.items, 0..) |name, i| {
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

    if (survived > 0 or killed_build > 0 or skipped > 0) {
        std.process.exit(1);
    }
}
