const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const types = @import("types.zig");
const quote_state = @import("quote_state.zig");

const NeonResult = extern struct {
    newline_count: u64,
    newlines_written: u64,
    match_count: u64,
    matches_written: u64,
    truncated: u32,
};

extern fn jrip_neon_pcore_count() u32;
extern fn jrip_neon_shutdown() void;

extern fn jrip_neon_scan_phase1(
    data: [*]const u8,
    len: usize,
    pattern: [*]const u8,
    pattern_len: usize,
    collect_newlines: u32,
    out_newline_offsets: ?[*]u64,
    newline_cap: usize,
    collect_matches: u32,
    out_match_offsets: ?[*]u64,
    match_cap: usize,
    out_res: *NeonResult,
) void;

extern fn jrip_neon_scan_phase1_mt(
    data: [*]const u8,
    len: usize,
    pattern: [*]const u8,
    pattern_len: usize,
    collect_newlines: u32,
    out_newline_offsets: ?[*]u64,
    newline_cap: usize,
    collect_matches: u32,
    out_match_offsets: ?[*]u64,
    match_cap: usize,
    out_res: *NeonResult,
) void;

extern fn jrip_neon_scan_phase2(
    data: [*]const u8,
    len: usize,
    pattern: [*]const u8,
    pattern_len: usize,
    quote_mode: u32,
    collect_newlines: u32,
    out_newline_offsets: ?[*]u64,
    newline_cap: usize,
    collect_matches: u32,
    out_match_offsets: ?[*]u64,
    match_cap: usize,
    out_res: *NeonResult,
) void;

extern fn jrip_neon_scan_phase2_mt(
    data: [*]const u8,
    len: usize,
    pattern: [*]const u8,
    pattern_len: usize,
    quote_mode: u32,
    collect_newlines: u32,
    out_newline_offsets: ?[*]u64,
    newline_cap: usize,
    collect_matches: u32,
    out_match_offsets: ?[*]u64,
    match_cap: usize,
    out_res: *NeonResult,
) void;

extern fn jrip_neon_scan_multi(
    data: [*]const u8,
    len: usize,
    patterns: [*]const ?[*]const u8,
    pattern_lens: [*]const usize,
    num_patterns: u32,
    quote_mode: u32,
    collect_newlines: u32,
    out_newline_offsets: ?[*]u64,
    newline_cap: usize,
    collect_matches: u32,
    out_matches: ?[*]types.MultiMatch,
    match_cap: usize,
    out_pattern_counts: ?[*]u64,
    out_res: *NeonResult,
) void;

const Stage1Result = extern struct {
    newline_count: u64,
    newlines_written: u64,
    structural_count: u64,
    structurals_written: u64,
    truncated: u32,
};

extern fn jrip_neon_index_stage1(
    data: [*]const u8,
    len: usize,
    include_scalars: u32,
    collect_offsets: u32,
    out_structural_offsets: ?[*]u64,
    structural_cap: usize,
    out_newline_offsets: ?[*]u64,
    newline_cap: usize,
    out_res: *Stage1Result,
) void;

extern fn jrip_neon_index_stage1_mt(
    data: [*]const u8,
    len: usize,
    include_scalars: u32,
    collect_offsets: u32,
    out_structural_offsets: ?[*]u64,
    structural_cap: usize,
    out_newline_offsets: ?[*]u64,
    newline_cap: usize,
    out_res: *Stage1Result,
) void;

extern fn jrip_neon_scan_multi_mt(
    data: [*]const u8,
    len: usize,
    patterns: [*]const ?[*]const u8,
    pattern_lens: [*]const usize,
    num_patterns: u32,
    quote_mode: u32,
    collect_newlines: u32,
    out_newline_offsets: ?[*]u64,
    newline_cap: usize,
    collect_matches: u32,
    out_matches: ?[*]types.MultiMatch,
    match_cap: usize,
    out_pattern_counts: ?[*]u64,
    out_res: *NeonResult,
) void;

pub fn hasHardwareNeon() bool {
    return build_options.enable_neon and builtin.cpu.arch == .aarch64;
}

pub fn pcoreCount() u32 {
    if (comptime build_options.enable_neon) {
        return jrip_neon_pcore_count();
    }
    return 1;
}

/// Joins persistent NEON worker threads and frees per-slot scratch buffers.
pub fn shutdownNeon() void {
    if (comptime build_options.enable_neon) {
        jrip_neon_shutdown();
    }
}

/// Dispatches to hand-tuned ARM64 NEON C kernel (Phase 1 or PMULL Phase 2) when available.
pub fn scanNeon(
    allocator: std.mem.Allocator,
    data: []const u8,
    opts: types.ScanOptions,
    out: types.ScanOutput,
) !types.ScanStats {
    if (comptime build_options.enable_neon and builtin.cpu.arch == .aarch64) {
        var res: NeonResult = undefined;
        const dummy: [1]u8 = .{0};
        const data_ptr: [*]const u8 = if (data.len > 0) data.ptr else &dummy;
        const pat_ptr: [*]const u8 = if (opts.pattern.len > 0) opts.pattern.ptr else &dummy;
        const nl_ptr: ?[*]u64 = if (out.newline_offsets.len > 0) out.newline_offsets.ptr else null;
        const m_ptr: ?[*]u64 = if (out.match_offsets.len > 0) out.match_offsets.ptr else null;

        if (opts.quote_mode == .any) {
            jrip_neon_scan_phase1(
                data_ptr,
                data.len,
                pat_ptr,
                opts.pattern.len,
                if (opts.collect_newlines) 1 else 0,
                nl_ptr,
                out.newline_offsets.len,
                if (opts.collect_matches) 1 else 0,
                m_ptr,
                out.match_offsets.len,
                &res,
            );
        } else {
            jrip_neon_scan_phase2(
                data_ptr,
                data.len,
                pat_ptr,
                opts.pattern.len,
                @backingInt(opts.quote_mode),
                if (opts.collect_newlines) 1 else 0,
                nl_ptr,
                out.newline_offsets.len,
                if (opts.collect_matches) 1 else 0,
                m_ptr,
                out.match_offsets.len,
                &res,
            );
        }
        return .{
            .bytes_scanned = data.len,
            .newline_count = res.newline_count,
            .newlines_written = res.newlines_written,
            .match_count = res.match_count,
            .matches_written = res.matches_written,
            .engine_used = .neon,
            .truncated = res.truncated != 0,
        };
    }

    if (opts.quote_mode != .any) {
        var st = try quote_state.scanTwoPass(allocator, data, opts, out);
        st.engine_used = .simd;
        return st;
    }
    return scanPortableSimd(allocator, data, opts, out);
}

/// Multi-core P-core ARM64 NEON scanner (Phase 1 & PMULL Phase 2).
pub fn scanNeonMt(
    allocator: std.mem.Allocator,
    data: []const u8,
    opts: types.ScanOptions,
    out: types.ScanOutput,
) !types.ScanStats {
    if (comptime build_options.enable_neon and builtin.cpu.arch == .aarch64) {
        var res: NeonResult = undefined;
        const dummy: [1]u8 = .{0};
        const data_ptr: [*]const u8 = if (data.len > 0) data.ptr else &dummy;
        const pat_ptr: [*]const u8 = if (opts.pattern.len > 0) opts.pattern.ptr else &dummy;
        const nl_ptr: ?[*]u64 = if (out.newline_offsets.len > 0) out.newline_offsets.ptr else null;
        const m_ptr: ?[*]u64 = if (out.match_offsets.len > 0) out.match_offsets.ptr else null;

        if (opts.quote_mode == .any) {
            jrip_neon_scan_phase1_mt(
                data_ptr,
                data.len,
                pat_ptr,
                opts.pattern.len,
                if (opts.collect_newlines) 1 else 0,
                nl_ptr,
                out.newline_offsets.len,
                if (opts.collect_matches) 1 else 0,
                m_ptr,
                out.match_offsets.len,
                &res,
            );
        } else {
            jrip_neon_scan_phase2_mt(
                data_ptr,
                data.len,
                pat_ptr,
                opts.pattern.len,
                @backingInt(opts.quote_mode),
                if (opts.collect_newlines) 1 else 0,
                nl_ptr,
                out.newline_offsets.len,
                if (opts.collect_matches) 1 else 0,
                m_ptr,
                out.match_offsets.len,
                &res,
            );
        }
        return .{
            .bytes_scanned = data.len,
            .newline_count = res.newline_count,
            .newlines_written = res.newlines_written,
            .match_count = res.match_count,
            .matches_written = res.matches_written,
            .engine_used = .neon_mt,
            .truncated = res.truncated != 0,
        };
    }

    if (opts.quote_mode != .any) {
        var st = try quote_state.scanTwoPass(allocator, data, opts, out);
        st.engine_used = .simd;
        return st;
    }
    return scanPortableSimd(allocator, data, opts, out);
}

/// Single-pass multi-pattern NEON scanner (`vqtbl1q_u8` nibble-LUT + optional PMULL Phase 2).
pub fn scanMultiNeon(
    data: []const u8,
    opts: types.MultiScanOptions,
    out: types.MultiScanOutput,
) types.MultiScanStats {
    const scalar = @import("scalar.zig");
    if (comptime build_options.enable_neon and builtin.cpu.arch == .aarch64) {
        const np = @min(opts.patterns.len, types.max_multi_patterns);
        var ptrs: [types.max_multi_patterns]?[*]const u8 = @splat(null);
        var lens: [types.max_multi_patterns]usize = @splat(0);
        for (0..np) |p| {
            ptrs[p] = if (opts.patterns[p].len > 0) opts.patterns[p].ptr else null;
            lens[p] = opts.patterns[p].len;
        }
        var counts_tmp: [types.max_multi_patterns]u64 = @splat(0);
        var res: NeonResult = undefined;
        const dummy: [1]u8 = .{0};
        const data_ptr: [*]const u8 = if (data.len > 0) data.ptr else &dummy;
        const nl_ptr: ?[*]u64 = if (out.newline_offsets.len > 0) out.newline_offsets.ptr else null;
        const m_ptr: ?[*]types.MultiMatch = if (out.matches.len > 0) out.matches.ptr else null;

        jrip_neon_scan_multi(
            data_ptr,
            data.len,
            &ptrs,
            &lens,
            @intCast(np),
            @backingInt(opts.quote_mode),
            if (opts.collect_newlines) 1 else 0,
            nl_ptr,
            out.newline_offsets.len,
            if (opts.collect_matches) 1 else 0,
            m_ptr,
            out.matches.len,
            &counts_tmp,
            &res,
        );
        for (0..@min(out.pattern_counts.len, np)) |p| out.pattern_counts[p] = counts_tmp[p];
        return .{
            .bytes_scanned = data.len,
            .newline_count = res.newline_count,
            .newlines_written = res.newlines_written,
            .match_count = res.match_count,
            .matches_written = res.matches_written,
            .engine_used = .neon,
            .truncated = res.truncated != 0,
        };
    }
    return scalar.scanMulti(data, opts, out);
}

/// Multi-core P-core single-pass multi-pattern NEON scanner.
pub fn scanMultiNeonMt(
    data: []const u8,
    opts: types.MultiScanOptions,
    out: types.MultiScanOutput,
) types.MultiScanStats {
    const scalar = @import("scalar.zig");
    if (comptime build_options.enable_neon and builtin.cpu.arch == .aarch64) {
        const np = @min(opts.patterns.len, types.max_multi_patterns);
        var ptrs: [types.max_multi_patterns]?[*]const u8 = @splat(null);
        var lens: [types.max_multi_patterns]usize = @splat(0);
        for (0..np) |p| {
            ptrs[p] = if (opts.patterns[p].len > 0) opts.patterns[p].ptr else null;
            lens[p] = opts.patterns[p].len;
        }
        var counts_tmp: [types.max_multi_patterns]u64 = @splat(0);
        var res: NeonResult = undefined;
        const dummy: [1]u8 = .{0};
        const data_ptr: [*]const u8 = if (data.len > 0) data.ptr else &dummy;
        const nl_ptr: ?[*]u64 = if (out.newline_offsets.len > 0) out.newline_offsets.ptr else null;
        const m_ptr: ?[*]types.MultiMatch = if (out.matches.len > 0) out.matches.ptr else null;

        jrip_neon_scan_multi_mt(
            data_ptr,
            data.len,
            &ptrs,
            &lens,
            @intCast(np),
            @backingInt(opts.quote_mode),
            if (opts.collect_newlines) 1 else 0,
            nl_ptr,
            out.newline_offsets.len,
            if (opts.collect_matches) 1 else 0,
            m_ptr,
            out.matches.len,
            &counts_tmp,
            &res,
        );
        for (0..@min(out.pattern_counts.len, np)) |p| out.pattern_counts[p] = counts_tmp[p];
        return .{
            .bytes_scanned = data.len,
            .newline_count = res.newline_count,
            .newlines_written = res.newlines_written,
            .match_count = res.match_count,
            .matches_written = res.matches_written,
            .engine_used = .neon_mt,
            .truncated = res.truncated != 0,
        };
    }
    return scalar.scanMulti(data, opts, out);
}

/// simdjson-compatible Stage 1 structural indexer (ARM64 NEON `vqtbl1q_u8` + `PMULL`).
pub fn indexStage1Neon(
    data: []const u8,
    opts: types.Stage1Options,
    out: types.Stage1Output,
) types.Stage1Stats {
    const scalar = @import("scalar.zig");
    if (comptime build_options.enable_neon and builtin.cpu.arch == .aarch64) {
        var res: Stage1Result = undefined;
        const dummy: [1]u8 = .{0};
        const data_ptr: [*]const u8 = if (data.len > 0) data.ptr else &dummy;
        const s_ptr: ?[*]u64 = if (out.structural_offsets.len > 0) out.structural_offsets.ptr else null;
        const nl_ptr: ?[*]u64 = if (out.newline_offsets.len > 0) out.newline_offsets.ptr else null;
        jrip_neon_index_stage1(
            data_ptr,
            data.len,
            if (opts.include_scalars) 1 else 0,
            if (opts.collect_offsets) 1 else 0,
            s_ptr,
            out.structural_offsets.len,
            nl_ptr,
            out.newline_offsets.len,
            &res,
        );
        return .{
            .bytes_scanned = data.len,
            .newline_count = res.newline_count,
            .newlines_written = res.newlines_written,
            .structural_count = res.structural_count,
            .structurals_written = res.structurals_written,
            .engine_used = .neon,
            .truncated = res.truncated != 0,
        };
    }
    return scalar.indexStage1(data, opts, out);
}

/// Multi-core P-core ARM64 NEON + PMULL Stage 1 structural indexer.
pub fn indexStage1NeonMt(
    data: []const u8,
    opts: types.Stage1Options,
    out: types.Stage1Output,
) types.Stage1Stats {
    const scalar = @import("scalar.zig");
    if (comptime build_options.enable_neon and builtin.cpu.arch == .aarch64) {
        var res: Stage1Result = undefined;
        const dummy: [1]u8 = .{0};
        const data_ptr: [*]const u8 = if (data.len > 0) data.ptr else &dummy;
        const s_ptr: ?[*]u64 = if (out.structural_offsets.len > 0) out.structural_offsets.ptr else null;
        const nl_ptr: ?[*]u64 = if (out.newline_offsets.len > 0) out.newline_offsets.ptr else null;
        jrip_neon_index_stage1_mt(
            data_ptr,
            data.len,
            if (opts.include_scalars) 1 else 0,
            if (opts.collect_offsets) 1 else 0,
            s_ptr,
            out.structural_offsets.len,
            nl_ptr,
            out.newline_offsets.len,
            &res,
        );
        return .{
            .bytes_scanned = data.len,
            .newline_count = res.newline_count,
            .newlines_written = res.newlines_written,
            .structural_count = res.structural_count,
            .structurals_written = res.structurals_written,
            .engine_used = .neon_mt,
            .truncated = res.truncated != 0,
        };
    }
    return scalar.indexStage1(data, opts, out);
}

/// Portable Zig `@Vector(32, u8)` SIMD scanner (compiles to NEON on ARM64, AVX2/SSE on x86_64).
/// Uses 32-byte vectors + 2-byte prefilter (first & last byte) + bitmask iteration (`@ctz`).
pub fn scanPortableSimd(
    allocator: std.mem.Allocator,
    data: []const u8,
    opts: types.ScanOptions,
    out: types.ScanOutput,
) !types.ScanStats {
    if (opts.quote_mode != .any) {
        var st = try quote_state.scanTwoPass(allocator, data, opts, out);
        st.engine_used = .simd;
        return st;
    }

    const Vec = @Vector(32, u8);
    const MaskInt = u32;
    const v_nl: Vec = @splat('\n');

    const pat = opts.pattern;
    const pat_len = pat.len;
    const collect_nl = opts.collect_newlines and out.newline_offsets.len > 0;
    const collect_m = opts.collect_matches and out.match_offsets.len > 0;

    var nl_count: u64 = 0;
    var nl_written: u64 = 0;
    var m_count: u64 = 0;
    var m_written: u64 = 0;
    var truncated = false;

    var i: usize = 0;
    if (pat_len == 0) {
        while (i + 32 <= data.len) : (i += 32) {
            const chunk: Vec = data[i..][0..32].*;
            const nl_bits: MaskInt = @bitCast(chunk == v_nl);
            nl_count += @popCount(nl_bits);
            if (collect_nl) {
                var bits = nl_bits;
                while (bits != 0) {
                    const tz = @ctz(bits);
                    if (nl_written < out.newline_offsets.len) {
                        out.newline_offsets[@intCast(nl_written)] = @intCast(i + tz);
                        nl_written += 1;
                    } else {
                        truncated = true;
                    }
                    bits &= bits - 1;
                }
            }
        }
    } else {
        const first_b = pat[0];
        const last_b = pat[pat_len - 1];
        const last_off = pat_len - 1;
        const v_first: Vec = @splat(first_b);
        const v_last: Vec = @splat(last_b);

        while (i + 32 <= data.len) : (i += 32) {
            const chunk: Vec = data[i..][0..32].*;
            const nl_bits: MaskInt = @bitCast(chunk == v_nl);
            nl_count += @popCount(nl_bits);
            if (collect_nl) {
                var bits = nl_bits;
                while (bits != 0) {
                    const tz = @ctz(bits);
                    if (nl_written < out.newline_offsets.len) {
                        out.newline_offsets[@intCast(nl_written)] = @intCast(i + tz);
                        nl_written += 1;
                    } else {
                        truncated = true;
                    }
                    bits &= bits - 1;
                }
            }

            const first_bits: MaskInt = @bitCast(chunk == v_first);
            var cand_bits: MaskInt = first_bits;
            if (pat_len > 1 and i + 32 + last_off <= data.len) {
                const tail_chunk: Vec = data[i + last_off ..][0..32].*;
                const last_bits: MaskInt = @bitCast(tail_chunk == v_last);
                cand_bits = first_bits & last_bits;
            }

            while (cand_bits != 0) {
                const tz = @ctz(cand_bits);
                const pos = i + tz;
                if (pos + pat_len <= data.len) {
                    if (pat_len == 1 or
                        (data[pos + last_off] == last_b and std.mem.eql(u8, data[pos .. pos + pat_len], pat)))
                    {
                        if (collect_m) {
                            if (m_written < out.match_offsets.len) {
                                out.match_offsets[@intCast(m_written)] = @intCast(pos);
                                m_written += 1;
                            } else {
                                truncated = true;
                            }
                        }
                        m_count += 1;
                    }
                }
                cand_bits &= cand_bits - 1;
            }
        }
    }

    // Scalar tail (< 32 bytes)
    while (i < data.len) : (i += 1) {
        const b = data[i];
        if (b == '\n') {
            if (collect_nl) {
                if (nl_written < out.newline_offsets.len) {
                    out.newline_offsets[@intCast(nl_written)] = @intCast(i);
                    nl_written += 1;
                } else {
                    truncated = true;
                }
            }
            nl_count += 1;
        }
        if (pat_len > 0 and b == pat[0] and i + pat_len <= data.len) {
            if (pat_len == 1 or (data[i + pat_len - 1] == pat[pat_len - 1] and std.mem.eql(u8, data[i .. i + pat_len], pat))) {
                if (collect_m) {
                    if (m_written < out.match_offsets.len) {
                        out.match_offsets[@intCast(m_written)] = @intCast(i);
                        m_written += 1;
                    } else {
                        truncated = true;
                    }
                }
                m_count += 1;
            }
        }
    }

    return .{
        .bytes_scanned = data.len,
        .newline_count = nl_count,
        .newlines_written = nl_written,
        .match_count = m_count,
        .matches_written = m_written,
        .engine_used = .simd,
        .truncated = truncated,
    };
}

test "portable SIMD matches scalar oracle on cross-32B-boundary patterns" {
    const scalar = @import("scalar.zig");
    const gpa = std.testing.allocator;

    const sample =
        "0123456789abcdef0123456789\"input_tokens\":42,\"cache_read_input_tokens\":1024\n" ++
        "{\"tool\":\"Read\",\"path\":\"/src/main.zig\",\"input_tokens\":999}\n" ++
        "short tail without newline input_tokens";

    var nl_ref: [16]u64 = undefined;
    var m_ref: [16]u64 = undefined;
    var nl_got: [16]u64 = undefined;
    var m_got: [16]u64 = undefined;

    for ([_][]const u8{ "", "input_tokens", "\"", "42", "cache_read_input_tokens" }) |pat| {
        const opts = types.ScanOptions{
            .pattern = pat,
            .collect_newlines = true,
            .collect_matches = true,
        };
        const ref = scalar.scan(sample, opts, .{ .newline_offsets = &nl_ref, .match_offsets = &m_ref });
        const got = try scanPortableSimd(gpa, sample, opts, .{ .newline_offsets = &nl_got, .match_offsets = &m_got });

        try std.testing.expectEqual(ref.newline_count, got.newline_count);
        try std.testing.expectEqual(ref.match_count, got.match_count);
        try std.testing.expectEqualSlices(u64, nl_ref[0..@intCast(ref.newlines_written)], nl_got[0..@intCast(got.newlines_written)]);
        try std.testing.expectEqualSlices(u64, m_ref[0..@intCast(ref.matches_written)], m_got[0..@intCast(got.matches_written)]);
    }
}

test "multi-core neon-mt matches scalar oracle across chunk boundaries on >1 MiB payload" {
    const scalar = @import("scalar.zig");
    const gpa = std.testing.allocator;

    const unit = "{\"ts\":1767000000,\"usage\":{\"input_tokens\":1234,\"cache_read_tokens\":567},\"msg\":\"escaped \\\"input_tokens\\\"\"}\n";
    const reps: usize = 12000; // ~1.3 MiB
    const buf = try gpa.alloc(u8, unit.len * reps);
    defer gpa.free(buf);
    for (0..reps) |idx| {
        @memcpy(buf[idx * unit.len .. (idx + 1) * unit.len], unit);
    }

    const nl_ref = try gpa.alloc(u64, reps + 16);
    defer gpa.free(nl_ref);
    const m_ref = try gpa.alloc(u64, reps * 2 + 16);
    defer gpa.free(m_ref);
    const nl_got = try gpa.alloc(u64, reps + 16);
    defer gpa.free(nl_got);
    const m_got = try gpa.alloc(u64, reps * 2 + 16);
    defer gpa.free(m_got);

    const opts = types.ScanOptions{
        .pattern = "\"input_tokens\"",
        .collect_newlines = true,
        .collect_matches = true,
    };
    const ref = scalar.scan(buf, opts, .{ .newline_offsets = nl_ref, .match_offsets = m_ref });
    const got = try scanNeonMt(gpa, buf, opts, .{ .newline_offsets = nl_got, .match_offsets = m_got });

    try std.testing.expectEqual(ref.newline_count, got.newline_count);
    try std.testing.expectEqual(ref.match_count, got.match_count);
    try std.testing.expectEqualSlices(u64, nl_ref[0..@intCast(ref.newlines_written)], nl_got[0..@intCast(got.newlines_written)]);
    try std.testing.expectEqualSlices(u64, m_ref[0..@intCast(ref.matches_written)], m_got[0..@intCast(got.matches_written)]);
}

test "NEON PMULL Phase 2 and neon-mt match scalar oracle on 64B-straddling backslashes and malformed JSONL" {
    const scalar = @import("scalar.zig");
    const gpa = std.testing.allocator;

    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(gpa);

    // Exhaustively test consecutive backslash runs of length 0..66 across 64B boundaries
    for (0..67) |bs_len| {
        try buf.appendSlice(gpa, "{\"k\":\"");
        for (0..bs_len) |_| try buf.append(gpa, '\\');
        try buf.appendSlice(gpa, "\"sk-proj-AAA\",\"k\":1,\"s\":\"sk-proj-BBB\"}\n");
    }
    // Malformed lines: unclosed quote reset by \n, and stray backslash outside string
    try buf.appendSlice(gpa, "{\"bad\":\"unclosed sk-proj-CCC\n");
    try buf.appendSlice(gpa, "{\"ok\":1,\\\"sk-proj-DDD\",\"k\":\"\\\"sk-proj-EEE\\\"\"}\n");
    try buf.appendSlice(gpa, "{\"bs_end\":\"");
    for (0..65) |_| try buf.append(gpa, '\\');
    try buf.appendSlice(gpa, "\n{\"after\":1,\"k\":2}\n");

    // Expand to >1.3 MiB to exercise neon-mt multi-worker line-aligned splitting
    const unit_len = buf.items.len;
    const reps = (1_350_000 / unit_len) + 1;
    const big = try gpa.alloc(u8, unit_len * reps);
    defer gpa.free(big);
    for (0..reps) |r| {
        @memcpy(big[r * unit_len .. (r + 1) * unit_len], buf.items);
    }

    const nl_ref = try gpa.alloc(u64, reps * 80);
    defer gpa.free(nl_ref);
    const m_ref = try gpa.alloc(u64, reps * 200);
    defer gpa.free(m_ref);
    const nl_got = try gpa.alloc(u64, reps * 80);
    defer gpa.free(nl_got);
    const m_got = try gpa.alloc(u64, reps * 200);
    defer gpa.free(m_got);

    for ([_]types.QuoteMode{ .outside_string, .inside_string }) |qm| {
        for ([_][]const u8{ "sk-proj-", "\"k\"", "\"" }) |pat| {
            const opts = types.ScanOptions{
                .quote_mode = qm,
                .pattern = pat,
                .collect_newlines = true,
                .collect_matches = true,
            };
            const ref = scalar.scan(big, opts, .{ .newline_offsets = nl_ref, .match_offsets = m_ref });

            const got_n = try scanNeon(gpa, big, opts, .{ .newline_offsets = nl_got, .match_offsets = m_got });
            try std.testing.expectEqual(ref.newline_count, got_n.newline_count);
            try std.testing.expectEqual(ref.match_count, got_n.match_count);
            try std.testing.expectEqualSlices(u64, nl_ref[0..@intCast(ref.newlines_written)], nl_got[0..@intCast(got_n.newlines_written)]);
            try std.testing.expectEqualSlices(u64, m_ref[0..@intCast(ref.matches_written)], m_got[0..@intCast(got_n.matches_written)]);

            const got_mt = try scanNeonMt(gpa, big, opts, .{ .newline_offsets = nl_got, .match_offsets = m_got });
            try std.testing.expectEqual(ref.newline_count, got_mt.newline_count);
            try std.testing.expectEqual(ref.match_count, got_mt.match_count);
            try std.testing.expectEqualSlices(u64, nl_ref[0..@intCast(ref.newlines_written)], nl_got[0..@intCast(got_mt.newlines_written)]);
            try std.testing.expectEqualSlices(u64, m_ref[0..@intCast(ref.matches_written)], m_got[0..@intCast(got_mt.matches_written)]);
        }
    }
}

test "multi-pattern neon and neon-mt match scalar oracle in Phase 1 and Phase 2" {
    const scalar = @import("scalar.zig");
    const gpa = std.testing.allocator;

    const pats = [_][]const u8{
        "sk-proj-",
        "sk-ant-",
        "AKIA",
        "ghp_",
        "gho_",
        "github_pat_",
        "xoxb-",
        "AIza",
        "-----BEGIN ",
    };

    const unit =
        "{\"k\":\"sk-proj-AAA\",\"x\":\"\\\"ghp_BBB\\\"\",\"a\":\"AKIA1234567890123456\"}\n" ++
        "{\"k\":\"github_pat_XYZ\",\"b\":\"AIza000\",\"c\":\"-----BEGIN RSA\",\"d\":\"sk-ant-111\"}\n" ++
        "{\"ok\":true,\"e\":\"xoxb-999\",\"f\":\"gho_888\",\"real_key\":1}\n";
    const reps: usize = 6500; // ~1.3 MiB
    const big = try gpa.alloc(u8, unit.len * reps);
    defer gpa.free(big);
    for (0..reps) |r| {
        @memcpy(big[r * unit.len .. (r + 1) * unit.len], unit);
    }

    const m_cap = reps * 12 + 16;
    const m_ref = try gpa.alloc(types.MultiMatch, m_cap);
    defer gpa.free(m_ref);
    const m_got = try gpa.alloc(types.MultiMatch, m_cap);
    defer gpa.free(m_got);
    var c_ref: [pats.len]u64 = undefined;
    var c_got: [pats.len]u64 = undefined;

    for ([_]types.QuoteMode{ .any, .outside_string, .inside_string }) |qm| {
        const opts = types.MultiScanOptions{
            .quote_mode = qm,
            .patterns = &pats,
            .collect_newlines = false,
            .collect_matches = true,
        };
        const ref = scalar.scanMulti(big, opts, .{ .matches = m_ref, .pattern_counts = &c_ref });

        const got_n = scanMultiNeon(big, opts, .{ .matches = m_got, .pattern_counts = &c_got });
        try std.testing.expectEqual(ref.match_count, got_n.match_count);
        try std.testing.expectEqualSlices(u64, &c_ref, &c_got);
        try std.testing.expectEqualSlices(types.MultiMatch, m_ref[0..@intCast(ref.matches_written)], m_got[0..@intCast(got_n.matches_written)]);

        const got_mt = scanMultiNeonMt(big, opts, .{ .matches = m_got, .pattern_counts = &c_got });
        try std.testing.expectEqual(ref.match_count, got_mt.match_count);
        try std.testing.expectEqualSlices(u64, &c_ref, &c_got);
        try std.testing.expectEqualSlices(types.MultiMatch, m_ref[0..@intCast(ref.matches_written)], m_got[0..@intCast(got_mt.matches_written)]);
    }

    // Mixed 1-byte + multi-byte patterns exercise the safe fallback path
    const mixed_pats = [_][]const u8{ ":", "sk-proj-", "AKIA", "}" };
    var mc_ref: [mixed_pats.len]u64 = undefined;
    var mc_got: [mixed_pats.len]u64 = undefined;
    const mm_cap = reps * 40 + 16;
    const mm_ref = try gpa.alloc(types.MultiMatch, mm_cap);
    defer gpa.free(mm_ref);
    const mm_got = try gpa.alloc(types.MultiMatch, mm_cap);
    defer gpa.free(mm_got);
    const mopts = types.MultiScanOptions{
        .quote_mode = .any,
        .patterns = &mixed_pats,
        .collect_newlines = false,
        .collect_matches = true,
    };
    const mref = scalar.scanMulti(big, mopts, .{ .matches = mm_ref, .pattern_counts = &mc_ref });
    const mgot = scanMultiNeonMt(big, mopts, .{ .matches = mm_got, .pattern_counts = &mc_got });
    try std.testing.expectEqual(mref.match_count, mgot.match_count);
    try std.testing.expectEqualSlices(u64, &mc_ref, &mc_got);
    try std.testing.expectEqualSlices(types.MultiMatch, mm_ref[0..@intCast(mref.matches_written)], mm_got[0..@intCast(mgot.matches_written)]);
}

test "Stage 1 structural indexer (neon and neon-mt) matches scalar oracle across escapes, scalars, and >1.3 MiB" {
    const scalar = @import("scalar.zig");
    const gpa = std.testing.allocator;

    var unit: std.ArrayList(u8) = .empty;
    defer unit.deinit(gpa);
    for (0..67) |bs_len| {
        try unit.appendSlice(gpa, "{\"a\":123,\"b\":true,\"c\":null,\"d\":\"");
        for (0..bs_len) |_| try unit.append(gpa, '\\');
        try unit.appendSlice(gpa, "\\\"fake:{},[]\\\"\",\"e\":[1,2,3]}\n");
    }
    try unit.appendSlice(gpa, "{\"bad\":\"unclosed\n{\"ok\": 42, \\\"str\\\": \"v\"}\n");

    const unit_len = unit.items.len;
    const reps = (1_350_000 / unit_len) + 1;
    const big = try gpa.alloc(u8, unit_len * reps);
    defer gpa.free(big);
    for (0..reps) |r| {
        @memcpy(big[r * unit_len .. (r + 1) * unit_len], unit.items);
    }

    const s_cap = big.len / 4 + 1024;
    const nl_cap = reps * 80 + 16;
    const s_ref = try gpa.alloc(u64, s_cap);
    defer gpa.free(s_ref);
    const nl_ref = try gpa.alloc(u64, nl_cap);
    defer gpa.free(nl_ref);
    const s_got = try gpa.alloc(u64, s_cap);
    defer gpa.free(s_got);
    const nl_got = try gpa.alloc(u64, nl_cap);
    defer gpa.free(nl_got);

    for ([_]bool{ false, true }) |inc_sc| {
        const opts = types.Stage1Options{
            .include_scalars = inc_sc,
            .collect_offsets = true,
        };
        const ref = scalar.indexStage1(big, opts, .{ .structural_offsets = s_ref, .newline_offsets = nl_ref });

        const got_n = indexStage1Neon(big, opts, .{ .structural_offsets = s_got, .newline_offsets = nl_got });
        try std.testing.expectEqual(ref.newline_count, got_n.newline_count);
        try std.testing.expectEqual(ref.structural_count, got_n.structural_count);
        try std.testing.expectEqualSlices(u64, nl_ref[0..@intCast(ref.newlines_written)], nl_got[0..@intCast(got_n.newlines_written)]);
        try std.testing.expectEqualSlices(u64, s_ref[0..@intCast(ref.structurals_written)], s_got[0..@intCast(got_n.structurals_written)]);

        const got_mt = indexStage1NeonMt(big, opts, .{ .structural_offsets = s_got, .newline_offsets = nl_got });
        try std.testing.expectEqual(ref.newline_count, got_mt.newline_count);
        try std.testing.expectEqual(ref.structural_count, got_mt.structural_count);
        try std.testing.expectEqualSlices(u64, nl_ref[0..@intCast(ref.newlines_written)], nl_got[0..@intCast(got_mt.newlines_written)]);
        try std.testing.expectEqualSlices(u64, s_ref[0..@intCast(ref.structurals_written)], s_got[0..@intCast(got_mt.structurals_written)]);
    }
}
