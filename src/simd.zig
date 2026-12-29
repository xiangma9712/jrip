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

pub fn hasHardwareNeon() bool {
    return build_options.enable_neon and builtin.cpu.arch == .aarch64;
}

pub fn pcoreCount() u32 {
    if (comptime build_options.enable_neon) {
        return jrip_neon_pcore_count();
    }
    return 1;
}

/// Dispatches to hand-tuned ARM64 NEON C kernel when available, falling back to Zig portable SIMD.
pub fn scanNeon(
    allocator: std.mem.Allocator,
    data: []const u8,
    opts: types.ScanOptions,
    out: types.ScanOutput,
) !types.ScanStats {
    if (opts.quote_mode != .any) {
        var st = try quote_state.scanTwoPass(allocator, data, opts, out);
        st.engine_used = if (hasHardwareNeon()) .neon else .simd;
        return st;
    }

    if (comptime build_options.enable_neon and builtin.cpu.arch == .aarch64) {
        var res: NeonResult = undefined;
        const dummy: [1]u8 = .{0};
        const data_ptr: [*]const u8 = if (data.len > 0) data.ptr else &dummy;
        const pat_ptr: [*]const u8 = if (opts.pattern.len > 0) opts.pattern.ptr else &dummy;
        const nl_ptr: ?[*]u64 = if (out.newline_offsets.len > 0) out.newline_offsets.ptr else null;
        const m_ptr: ?[*]u64 = if (out.match_offsets.len > 0) out.match_offsets.ptr else null;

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

    return scanPortableSimd(allocator, data, opts, out);
}

/// Multi-core P-core ARM64 NEON scanner (VLDB '26 style chunk-parallel Phase 1).
pub fn scanNeonMt(
    allocator: std.mem.Allocator,
    data: []const u8,
    opts: types.ScanOptions,
    out: types.ScanOutput,
) !types.ScanStats {
    if (opts.quote_mode != .any) {
        var st = try quote_state.scanTwoPass(allocator, data, opts, out);
        st.engine_used = if (hasHardwareNeon()) .neon_mt else .simd;
        return st;
    }

    if (comptime build_options.enable_neon and builtin.cpu.arch == .aarch64) {
        var res: NeonResult = undefined;
        const dummy: [1]u8 = .{0};
        const data_ptr: [*]const u8 = if (data.len > 0) data.ptr else &dummy;
        const pat_ptr: [*]const u8 = if (opts.pattern.len > 0) opts.pattern.ptr else &dummy;
        const nl_ptr: ?[*]u64 = if (out.newline_offsets.len > 0) out.newline_offsets.ptr else null;
        const m_ptr: ?[*]u64 = if (out.match_offsets.len > 0) out.match_offsets.ptr else null;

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

    return scanPortableSimd(allocator, data, opts, out);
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
