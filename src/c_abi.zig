const std = @import("std");
const jrip = @import("jrip");

pub const CScanOptions = extern struct {
    engine: u32,
    quote_mode: u32,
    pattern: ?[*]const u8,
    pattern_len: usize,
    collect_newlines: u32,
    collect_matches: u32,
    gpu_threshold_bytes: usize,
};

pub const CScanStats = extern struct {
    bytes_scanned: u64,
    newline_count: u64,
    match_count: u64,
    newlines_written: u64,
    matches_written: u64,
    elapsed_ns: u64,
    engine_used: u32,
    truncated: u32,
};

fn toZigOptions(c_opts: ?*const CScanOptions) jrip.ScanOptions {
    const o = c_opts orelse return .{};
    const eng: jrip.Engine = std.enums.fromInt(jrip.Engine, o.engine) orelse .auto;
    const qm: jrip.QuoteMode = std.enums.fromInt(jrip.QuoteMode, o.quote_mode) orelse .any;
    const pat: []const u8 = if (o.pattern != null and o.pattern_len > 0)
        o.pattern.?[0..o.pattern_len]
    else
        "";
    return .{
        .engine = eng,
        .quote_mode = qm,
        .pattern = pat,
        .collect_newlines = o.collect_newlines != 0,
        .collect_matches = o.collect_matches != 0,
        .gpu_threshold_bytes = if (o.gpu_threshold_bytes == 0)
            jrip.types.default_gpu_threshold_bytes
        else
            o.gpu_threshold_bytes,
    };
}

fn fillCStats(stats: jrip.ScanStats, out_stats: ?*CScanStats) void {
    const s = out_stats orelse return;
    s.* = .{
        .bytes_scanned = stats.bytes_scanned,
        .newline_count = stats.newline_count,
        .match_count = stats.match_count,
        .newlines_written = stats.newlines_written,
        .matches_written = stats.matches_written,
        .elapsed_ns = stats.elapsed_ns,
        .engine_used = @intFromEnum(stats.engine_used),
        .truncated = if (stats.truncated) 1 else 0,
    };
}

export fn jrip_scan_buffer(
    data: ?[*]const u8,
    len: usize,
    mapped_len: usize,
    opts: ?*const CScanOptions,
    out_newline_offsets: ?[*]u64,
    newline_cap: usize,
    out_match_offsets: ?[*]u64,
    match_cap: usize,
    out_stats: ?*CScanStats,
) c_int {
    const slice: []const u8 = if (data != null and len > 0) data.?[0..len] else &.{};
    const nl_slice: []u64 = if (out_newline_offsets != null and newline_cap > 0)
        out_newline_offsets.?[0..newline_cap]
    else
        &.{};
    const m_slice: []u64 = if (out_match_offsets != null and match_cap > 0)
        out_match_offsets.?[0..match_cap]
    else
        &.{};

    const stats = jrip.scanBuffer(
        std.heap.c_allocator,
        slice,
        mapped_len,
        toZigOptions(opts),
        .{ .newline_offsets = nl_slice, .match_offsets = m_slice },
    ) catch return -1;

    fillCStats(stats, out_stats);
    return 0;
}

export fn jrip_scan_file(
    path: ?[*:0]const u8,
    cold_hint: u32,
    opts: ?*const CScanOptions,
    out_newline_offsets: ?[*]u64,
    newline_cap: usize,
    out_match_offsets: ?[*]u64,
    match_cap: usize,
    out_stats: ?*CScanStats,
) c_int {
    const p = path orelse return -1;
    var mapped = jrip.MappedFile.open(std.mem.span(p), .{
        .cold_hint = cold_hint != 0,
    }) catch return -2;
    defer mapped.close();

    return jrip_scan_buffer(
        if (mapped.len > 0) mapped.data().ptr else null,
        mapped.len,
        mapped.mapped_len,
        opts,
        out_newline_offsets,
        newline_cap,
        out_match_offsets,
        match_cap,
        out_stats,
    );
}

export fn jrip_metal_available() c_int {
    return if (jrip.metal.isAvailable()) 1 else 0;
}
