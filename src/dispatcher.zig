const std = @import("std");
const builtin = @import("builtin");
const types = @import("types.zig");
const mmap_mod = @import("mmap.zig");
const scalar = @import("scalar.zig");
const simd = @import("simd.zig");
const metal = @import("metal.zig");

pub fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    const clk = if (builtin.os.tag == .macos) std.c.CLOCK.UPTIME_RAW else std.c.CLOCK.MONOTONIC;
    if (std.c.clock_gettime(clk, &ts) != 0) return 0;
    const sec: u64 = if (ts.sec > 0) @intCast(ts.sec) else 0;
    const nsec: u64 = if (ts.nsec > 0) @intCast(ts.nsec) else 0;
    return sec * 1_000_000_000 + nsec;
}

pub fn isZeroCopyEligible(data: []const u8, mapped_len: usize) bool {
    return data.len > 0 and
        mapped_len >= data.len and
        (mapped_len % types.apple_page_size) == 0 and
        (@intFromPtr(data.ptr) % types.apple_page_size) == 0;
}

/// Chooses the optimal concrete execution engine for `(len, opts)`.
/// Kept for callers that only have input length; internal buffer dispatchers use
/// `resolveEngineForBuffer` so alignment and GPU size guards are respected.
pub fn resolveEngine(len: usize, opts: types.ScanOptions) types.Engine {
    if (opts.engine != .auto) return opts.engine;

    const threshold = if (opts.gpu_threshold_bytes == 0)
        types.default_gpu_threshold_bytes
    else
        opts.gpu_threshold_bytes;

    // On Apple Silicon M1 Base, P-core PMULL Phase 2 (`neon-mt`) beats GPU Phase 2
    // across all measured sizes; route Phase 1 >= threshold to Metal GPU.
    if (opts.quote_mode == .any and len >= threshold and len <= metal.max_gpu_input_bytes and metal.isAvailable()) {
        return .metal;
    }
    if (simd.hasHardwareNeon()) {
        if (len >= 512 * 1024) {
            return .neon_mt;
        }
        return .neon;
    }
    return .simd;
}

fn resolveEngineForBuffer(data: []const u8, mapped_len: usize, opts: types.ScanOptions) types.Engine {
    if (opts.engine != .auto) return opts.engine;

    const threshold = if (opts.gpu_threshold_bytes == 0)
        types.default_gpu_threshold_bytes
    else
        opts.gpu_threshold_bytes;

    if (opts.quote_mode == .any and
        data.len >= threshold and
        data.len <= metal.max_gpu_input_bytes and
        opts.pattern.len <= metal.max_gpu_pattern_bytes and
        isZeroCopyEligible(data, mapped_len) and
        metal.isAvailable())
    {
        return .metal;
    }
    if (simd.hasHardwareNeon()) {
        if (data.len >= 512 * 1024) {
            return .neon_mt;
        }
        return .neon;
    }
    return .simd;
}

/// Core zero-allocation scan entry point writing offsets into caller-owned buffers.
pub fn scanBuffer(
    allocator: std.mem.Allocator,
    data: []const u8,
    mapped_len: usize,
    opts: types.ScanOptions,
    out: types.ScanOutput,
) !types.ScanStats {
    const chosen = resolveEngineForBuffer(data, mapped_len, opts);
    const t0 = nowNs();

    var stats = switch (chosen) {
        .scalar => scalar.scan(data, opts, out),
        .simd => try simd.scanPortableSimd(allocator, data, opts, out),
        .neon => try simd.scanNeon(allocator, data, opts, out),
        .neon_mt => try simd.scanNeonMt(allocator, data, opts, out),
        .metal => metal.scan(data, mapped_len, opts, out) catch |err| blk: {
            if (opts.engine == .auto and err == error.MetalInputTooLarge) {
                if (simd.hasHardwareNeon()) {
                    break :blk if (data.len >= 512 * 1024)
                        try simd.scanNeonMt(allocator, data, opts, out)
                    else
                        try simd.scanNeon(allocator, data, opts, out);
                }
                break :blk try simd.scanPortableSimd(allocator, data, opts, out);
            }
            return err;
        },
        .auto => unreachable,
    };

    const t1 = nowNs();
    stats.elapsed_ns = if (t1 >= t0) t1 - t0 else 0;
    return stats;
}

/// High-level scan helper that dynamically sizes output buffers and re-runs once
/// only if output capacity was exceeded (rare in Filter-First low-selectivity workloads).
pub fn scanBufferOwned(
    allocator: std.mem.Allocator,
    data: []const u8,
    mapped_len: usize,
    opts: types.ScanOptions,
) !types.OwnedScanResult {
    var nl_cap: usize = if (opts.collect_newlines) @max(data.len / 256, 1024) else 0;
    var m_cap: usize = if (opts.collect_matches and opts.pattern.len > 0) @max(data.len / 4096, 1024) else 0;

    var nl_buf: []u64 = if (nl_cap > 0) try allocator.alloc(u64, nl_cap) else &.{};
    errdefer if (nl_buf.len > 0) allocator.free(nl_buf);
    var m_buf: []u64 = if (m_cap > 0) try allocator.alloc(u64, m_cap) else &.{};
    errdefer if (m_buf.len > 0) allocator.free(m_buf);

    var stats = try scanBuffer(allocator, data, mapped_len, opts, .{
        .newline_offsets = nl_buf,
        .match_offsets = m_buf,
    });

    if (stats.truncated) {
        const first_ns = stats.elapsed_ns;
        if (opts.collect_newlines and stats.newline_count > nl_cap) {
            if (nl_buf.len > 0) {
                allocator.free(nl_buf);
                nl_buf = &.{};
            }
            nl_cap = @intCast(stats.newline_count);
            nl_buf = try allocator.alloc(u64, nl_cap);
        }
        if (opts.collect_matches and stats.match_count > m_cap) {
            if (m_buf.len > 0) {
                allocator.free(m_buf);
                m_buf = &.{};
            }
            m_cap = @intCast(stats.match_count);
            m_buf = try allocator.alloc(u64, m_cap);
        }
        stats = try scanBuffer(allocator, data, mapped_len, opts, .{
            .newline_offsets = nl_buf,
            .match_offsets = m_buf,
        });
        stats.elapsed_ns += first_ns;
    }

    // Shrink slices in-place so errdefer always owns the exact live allocations.
    if (opts.collect_newlines and stats.newlines_written > 0) {
        nl_buf = try allocator.realloc(nl_buf, @intCast(stats.newlines_written));
    } else if (nl_buf.len > 0) {
        allocator.free(nl_buf);
        nl_buf = &.{};
    }
    if (opts.collect_matches and stats.matches_written > 0) {
        m_buf = try allocator.realloc(m_buf, @intCast(stats.matches_written));
    } else if (m_buf.len > 0) {
        allocator.free(m_buf);
        m_buf = &.{};
    }

    return .{
        .newline_offsets = nl_buf,
        .match_offsets = m_buf,
        .stats = stats,
        .allocator = allocator,
    };
}

/// Zero-copy mmap + scan convenience helper for a single file.
pub fn scanFileOwned(
    allocator: std.mem.Allocator,
    path: []const u8,
    map_opts: mmap_mod.MapOptions,
    scan_opts: types.ScanOptions,
) !types.OwnedScanResult {
    var mapped = try mmap_mod.MappedFile.open(path, map_opts);
    defer mapped.close();
    return scanBufferOwned(allocator, mapped.data(), mapped.mapped_len, scan_opts);
}

fn totalPatternBytes(patterns: []const []const u8) usize {
    var total: usize = 0;
    for (patterns) |p| total +|= p.len;
    return total;
}

pub fn scanMulti(
    data: []const u8,
    mapped_len: usize,
    opts: types.MultiScanOptions,
    out: types.MultiScanOutput,
) !types.MultiScanStats {
    if (opts.patterns.len > types.max_multi_patterns) {
        return error.TooManyPatterns;
    }
    const threshold = if (opts.gpu_threshold_bytes == 0)
        types.default_gpu_threshold_bytes
    else
        opts.gpu_threshold_bytes;

    const chosen: types.Engine = if (opts.engine != .auto)
        opts.engine
    else if (opts.quote_mode == .any and
        data.len >= threshold and
        data.len <= metal.max_gpu_input_bytes and
        isZeroCopyEligible(data, mapped_len) and
        totalPatternBytes(opts.patterns) <= 2048 and
        metal.isAvailable())
        .metal
    else if (simd.hasHardwareNeon() and data.len >= 512 * 1024)
        .neon_mt
    else if (simd.hasHardwareNeon())
        .neon
    else
        .scalar;

    if (opts.engine == .simd) {
        return error.UnsupportedEngine;
    }

    const t0 = nowNs();
    var stats = switch (chosen) {
        .scalar => scalar.scanMulti(data, opts, out),
        .simd => unreachable,
        .neon => simd.scanMultiNeon(data, opts, out),
        .neon_mt => simd.scanMultiNeonMt(data, opts, out),
        .metal => blk: {
            if (opts.quote_mode != .any) {
                return error.MetalMultiPhase2NotImplemented;
            }
            break :blk metal.scanMulti(data, mapped_len, opts, out) catch |err| {
                if (opts.engine == .auto and err == error.MetalInputTooLarge) {
                    if (simd.hasHardwareNeon()) {
                        break :blk if (data.len >= 512 * 1024)
                            simd.scanMultiNeonMt(data, opts, out)
                        else
                            simd.scanMultiNeon(data, opts, out);
                    }
                    break :blk scalar.scanMulti(data, opts, out);
                }
                return err;
            };
        },
        .auto => unreachable,
    };
    const t1 = nowNs();
    stats.elapsed_ns = if (t1 >= t0) t1 - t0 else 0;
    return stats;
}

pub fn scanMultiOwned(
    allocator: std.mem.Allocator,
    data: []const u8,
    mapped_len: usize,
    opts: types.MultiScanOptions,
) !types.OwnedMultiScanResult {
    if (opts.patterns.len > types.max_multi_patterns) {
        return error.TooManyPatterns;
    }
    const np = opts.patterns.len;
    var nl_cap: usize = if (opts.collect_newlines) @max(data.len / 256, 1024) else 0;
    var m_cap: usize = if (opts.collect_matches and np > 0) @max(data.len / 4096, 1024) else 0;

    var nl_buf: []u64 = if (nl_cap > 0) try allocator.alloc(u64, nl_cap) else &.{};
    errdefer if (nl_buf.len > 0) allocator.free(nl_buf);
    var m_buf: []types.MultiMatch = if (m_cap > 0) try allocator.alloc(types.MultiMatch, m_cap) else &.{};
    errdefer if (m_buf.len > 0) allocator.free(m_buf);
    const counts = try allocator.alloc(u64, np);
    errdefer allocator.free(counts);

    var stats = try scanMulti(data, mapped_len, opts, .{
        .newline_offsets = nl_buf,
        .matches = m_buf,
        .pattern_counts = counts,
    });

    if (stats.truncated) {
        const first_ns = stats.elapsed_ns;
        if (opts.collect_newlines and stats.newline_count > nl_cap) {
            if (nl_buf.len > 0) {
                allocator.free(nl_buf);
                nl_buf = &.{};
            }
            nl_cap = @intCast(stats.newline_count);
            nl_buf = try allocator.alloc(u64, nl_cap);
        }
        if (opts.collect_matches and stats.match_count > m_cap) {
            if (m_buf.len > 0) {
                allocator.free(m_buf);
                m_buf = &.{};
            }
            m_cap = @intCast(stats.match_count);
            m_buf = try allocator.alloc(types.MultiMatch, m_cap);
        }
        stats = try scanMulti(data, mapped_len, opts, .{
            .newline_offsets = nl_buf,
            .matches = m_buf,
            .pattern_counts = counts,
        });
        stats.elapsed_ns += first_ns;
    }

    if (opts.collect_newlines and stats.newlines_written > 0) {
        nl_buf = try allocator.realloc(nl_buf, @intCast(stats.newlines_written));
    } else if (nl_buf.len > 0) {
        allocator.free(nl_buf);
        nl_buf = &.{};
    }
    if (opts.collect_matches and stats.matches_written > 0) {
        m_buf = try allocator.realloc(m_buf, @intCast(stats.matches_written));
    } else if (m_buf.len > 0) {
        allocator.free(m_buf);
        m_buf = &.{};
    }

    return .{
        .newline_offsets = nl_buf,
        .matches = m_buf,
        .pattern_counts = counts,
        .stats = stats,
        .allocator = allocator,
    };
}

/// JSONL Stage 1 structural index builder (inspired by simdjson; newline-delimited, no UTF-8 validation).
pub fn indexStage1(
    data: []const u8,
    opts: types.Stage1Options,
    out: types.Stage1Output,
) types.Stage1Stats {
    const chosen: types.Engine = if (opts.engine != .auto)
        opts.engine
    else if (simd.hasHardwareNeon() and data.len >= 512 * 1024)
        .neon_mt
    else if (simd.hasHardwareNeon())
        .neon
    else
        .scalar;

    const t0 = nowNs();
    var stats = switch (chosen) {
        .scalar, .simd => scalar.indexStage1(data, opts, out),
        .neon => simd.indexStage1Neon(data, opts, out),
        .neon_mt, .metal => simd.indexStage1NeonMt(data, opts, out),
        .auto => unreachable,
    };
    const t1 = nowNs();
    stats.elapsed_ns = if (t1 >= t0) t1 - t0 else 0;
    return stats;
}

/// High-level Stage 1 structural indexer that allocates exact-sized offset buffers.
pub fn indexStage1Owned(
    allocator: std.mem.Allocator,
    data: []const u8,
    opts: types.Stage1Options,
) !types.OwnedStage1Result {
    var s_cap: usize = if (opts.collect_offsets) @max(data.len / 8, 1024) else 0;
    const want_nl = opts.collect_offsets and opts.collect_newlines;
    var nl_cap: usize = if (want_nl) @max(data.len / 256, 256) else 0;

    var s_buf: []u64 = if (s_cap > 0) try allocator.alloc(u64, s_cap) else &.{};
    errdefer if (s_buf.len > 0) allocator.free(s_buf);
    var nl_buf: []u64 = if (nl_cap > 0) try allocator.alloc(u64, nl_cap) else &.{};
    errdefer if (nl_buf.len > 0) allocator.free(nl_buf);

    var stats = indexStage1(data, opts, .{
        .structural_offsets = s_buf,
        .newline_offsets = nl_buf,
    });

    if (stats.truncated) {
        const first_ns = stats.elapsed_ns;
        if (opts.collect_offsets and stats.structural_count > s_cap) {
            if (s_buf.len > 0) {
                allocator.free(s_buf);
                s_buf = &.{};
            }
            s_cap = @intCast(stats.structural_count);
            s_buf = try allocator.alloc(u64, s_cap);
        }
        if (want_nl and stats.newline_count > nl_cap) {
            if (nl_buf.len > 0) {
                allocator.free(nl_buf);
                nl_buf = &.{};
            }
            nl_cap = @intCast(stats.newline_count);
            nl_buf = try allocator.alloc(u64, nl_cap);
        }
        stats = indexStage1(data, opts, .{
            .structural_offsets = s_buf,
            .newline_offsets = nl_buf,
        });
        stats.elapsed_ns += first_ns;
    }

    if (opts.collect_offsets and stats.structurals_written > 0) {
        s_buf = try allocator.realloc(s_buf, @intCast(stats.structurals_written));
    } else if (s_buf.len > 0) {
        allocator.free(s_buf);
        s_buf = &.{};
    }
    if (want_nl and stats.newlines_written > 0) {
        nl_buf = try allocator.realloc(nl_buf, @intCast(stats.newlines_written));
    } else if (nl_buf.len > 0) {
        allocator.free(nl_buf);
        nl_buf = &.{};
    }

    return .{
        .structural_offsets = s_buf,
        .newline_offsets = nl_buf,
        .stats = stats,
        .allocator = allocator,
    };
}

test "dispatcher produces identical results across scalar, simd, and auto engines" {
    const gpa = std.testing.allocator;
    const sample =
        "{\"session\":\"s1\",\"usage\":{\"input_tokens\":1200,\"cache_read_input_tokens\":800}}\n" ++
        "{\"session\":\"s1\",\"tool\":\"Read\",\"content\":\"line1\\nline2 \\\"input_tokens\\\"\"}\n" ++
        "{\"session\":\"s1\",\"usage\":{\"input_tokens\":450}}\n";

    var r_scalar = try scanBufferOwned(gpa, sample, 0, .{
        .engine = .scalar,
        .pattern = "input_tokens",
        .collect_newlines = true,
        .collect_matches = true,
    });
    defer r_scalar.deinit();

    var r_simd = try scanBufferOwned(gpa, sample, 0, .{
        .engine = .simd,
        .pattern = "input_tokens",
        .collect_newlines = true,
        .collect_matches = true,
    });
    defer r_simd.deinit();

    var r_auto = try scanBufferOwned(gpa, sample, 0, .{
        .engine = .auto,
        .pattern = "input_tokens",
        .collect_newlines = true,
        .collect_matches = true,
    });
    defer r_auto.deinit();

    try std.testing.expectEqual(r_scalar.stats.newline_count, r_simd.stats.newline_count);
    try std.testing.expectEqual(r_scalar.stats.match_count, r_simd.stats.match_count);
    try std.testing.expectEqualSlices(u64, r_scalar.newline_offsets, r_simd.newline_offsets);
    try std.testing.expectEqualSlices(u64, r_scalar.match_offsets, r_simd.match_offsets);
    try std.testing.expectEqualSlices(u64, r_scalar.match_offsets, r_auto.match_offsets);
}
