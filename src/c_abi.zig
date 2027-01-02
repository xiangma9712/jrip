const std = @import("std");
const build_options = @import("build_options");
const jrip = @import("jrip");

pub const JRIP_OK: c_int = 0;
pub const JRIP_ERR_INVALID_ARG: c_int = -1;
pub const JRIP_ERR_IO: c_int = -2;
pub const JRIP_ERR_OOM: c_int = -3;
pub const JRIP_ERR_UNSUPPORTED: c_int = -4;
pub const JRIP_ERR_GPU: c_int = -5;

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
    gpu_kernel_ns: u64,
    engine_used: u32,
    truncated: u32,
    used_zero_copy: u32,
    _pad: u32 = 0,
};

pub const CMultiScanOptions = extern struct {
    engine: u32,
    quote_mode: u32,
    patterns: ?[*]const ?[*]const u8,
    pattern_lens: ?[*]const usize,
    num_patterns: usize,
    collect_newlines: u32,
    collect_matches: u32,
    gpu_threshold_bytes: usize,
};

pub const CIndexOptions = extern struct {
    engine: u32,
    include_scalars: u32,
    collect_offsets: u32,
};

pub const CIndexStats = extern struct {
    bytes_scanned: u64,
    newline_count: u64,
    structural_count: u64,
    newlines_written: u64,
    structurals_written: u64,
    elapsed_ns: u64,
    engine_used: u32,
    truncated: u32,
};

comptime {
    if (@sizeOf(usize) == 8) {
        std.debug.assert(@sizeOf(CScanOptions) == 40);
        std.debug.assert(@offsetOf(CScanOptions, "pattern") == 8);
        std.debug.assert(@offsetOf(CScanOptions, "pattern_len") == 16);
        std.debug.assert(@offsetOf(CScanOptions, "collect_newlines") == 24);
        std.debug.assert(@offsetOf(CScanOptions, "collect_matches") == 28);
        std.debug.assert(@offsetOf(CScanOptions, "gpu_threshold_bytes") == 32);

        std.debug.assert(@sizeOf(CScanStats) == 72);
        std.debug.assert(@offsetOf(CScanStats, "engine_used") == 56);
        std.debug.assert(@offsetOf(CScanStats, "truncated") == 60);
        std.debug.assert(@offsetOf(CScanStats, "used_zero_copy") == 64);

        std.debug.assert(@sizeOf(jrip.MultiMatch) == 16);
        std.debug.assert(@offsetOf(jrip.MultiMatch, "pattern_id") == 8);

        std.debug.assert(@sizeOf(CMultiScanOptions) == 48);
        std.debug.assert(@offsetOf(CMultiScanOptions, "patterns") == 8);
        std.debug.assert(@offsetOf(CMultiScanOptions, "num_patterns") == 24);
        std.debug.assert(@offsetOf(CMultiScanOptions, "gpu_threshold_bytes") == 40);

        std.debug.assert(@sizeOf(CIndexOptions) == 12);
        std.debug.assert(@sizeOf(CIndexStats) == 56);
    }
}

fn mapError(err: anyerror) c_int {
    return switch (err) {
        error.OutOfMemory, error.SystemResources => JRIP_ERR_OOM,
        error.TooManyPatterns, error.InvalidMetalArgument, error.NameTooLong, error.InvalidPath, error.NotRegularFile, error.IsDir, error.NotDir => JRIP_ERR_INVALID_ARG,
        error.MetalUnavailable, error.MetalMultiPhase2NotImplemented, error.MetalInputTooLarge, error.UnsupportedEngine => JRIP_ERR_UNSUPPORTED,
        error.MetalDispatchFailed => JRIP_ERR_GPU,
        else => JRIP_ERR_IO,
    };
}

fn toZigOptions(c_opts: *const CScanOptions) ?jrip.ScanOptions {
    const eng: jrip.Engine = std.enums.fromInt(jrip.Engine, c_opts.engine) orelse return null;
    const qm: jrip.QuoteMode = std.enums.fromInt(jrip.QuoteMode, c_opts.quote_mode) orelse return null;
    if (c_opts.pattern_len > 0 and c_opts.pattern == null) return null;
    const pat: []const u8 = if (c_opts.pattern_len > 0)
        c_opts.pattern.?[0..c_opts.pattern_len]
    else
        "";
    return .{
        .engine = eng,
        .quote_mode = qm,
        .pattern = pat,
        .collect_newlines = c_opts.collect_newlines != 0,
        .collect_matches = c_opts.collect_matches != 0,
        .gpu_threshold_bytes = if (c_opts.gpu_threshold_bytes == 0)
            jrip.types.default_gpu_threshold_bytes
        else
            c_opts.gpu_threshold_bytes,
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
        .gpu_kernel_ns = stats.gpu_kernel_ns,
        .engine_used = @backingInt(stats.engine_used),
        .truncated = if (stats.truncated) 1 else 0,
        .used_zero_copy = if (stats.used_zero_copy) 1 else 0,
        ._pad = 0,
    };
}

fn fillCMultiStats(stats: jrip.MultiScanStats, out_stats: ?*CScanStats) void {
    const s = out_stats orelse return;
    s.* = .{
        .bytes_scanned = stats.bytes_scanned,
        .newline_count = stats.newline_count,
        .match_count = stats.match_count,
        .newlines_written = stats.newlines_written,
        .matches_written = stats.matches_written,
        .elapsed_ns = stats.elapsed_ns,
        .gpu_kernel_ns = stats.gpu_kernel_ns,
        .engine_used = @backingInt(stats.engine_used),
        .truncated = if (stats.truncated) 1 else 0,
        .used_zero_copy = if (stats.used_zero_copy) 1 else 0,
        ._pad = 0,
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
    const o = opts orelse return JRIP_ERR_INVALID_ARG;
    const z_opts = toZigOptions(o) orelse return JRIP_ERR_INVALID_ARG;
    if (len > 0 and data == null) return JRIP_ERR_INVALID_ARG;
    if (newline_cap > 0 and out_newline_offsets == null) return JRIP_ERR_INVALID_ARG;
    if (match_cap > 0 and out_match_offsets == null) return JRIP_ERR_INVALID_ARG;

    const slice: []const u8 = if (len > 0) data.?[0..len] else &.{};
    const nl_slice: []u64 = if (newline_cap > 0) out_newline_offsets.?[0..newline_cap] else &.{};
    const m_slice: []u64 = if (match_cap > 0) out_match_offsets.?[0..match_cap] else &.{};

    const stats = jrip.scanBuffer(
        std.heap.c_allocator,
        slice,
        mapped_len,
        z_opts,
        .{ .newline_offsets = nl_slice, .match_offsets = m_slice },
    ) catch |err| return mapError(err);

    fillCStats(stats, out_stats);
    return JRIP_OK;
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
    const p = path orelse return JRIP_ERR_INVALID_ARG;
    if (opts == null) return JRIP_ERR_INVALID_ARG;
    if (toZigOptions(opts.?) == null) return JRIP_ERR_INVALID_ARG;
    if (newline_cap > 0 and out_newline_offsets == null) return JRIP_ERR_INVALID_ARG;
    if (match_cap > 0 and out_match_offsets == null) return JRIP_ERR_INVALID_ARG;

    var mapped = jrip.MappedFile.open(std.mem.span(p), .{
        .cold_hint = cold_hint != 0,
    }) catch |err| return mapError(err);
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

export fn jrip_scan_multi(
    data: ?[*]const u8,
    len: usize,
    mapped_len: usize,
    opts: ?*const CMultiScanOptions,
    out_newline_offsets: ?[*]u64,
    newline_cap: usize,
    out_matches: ?[*]jrip.MultiMatch,
    match_cap: usize,
    out_pattern_counts: ?[*]u64,
    out_stats: ?*CScanStats,
) c_int {
    const o = opts orelse return JRIP_ERR_INVALID_ARG;
    if (len > 0 and data == null) return JRIP_ERR_INVALID_ARG;
    if (newline_cap > 0 and out_newline_offsets == null) return JRIP_ERR_INVALID_ARG;
    if (match_cap > 0 and out_matches == null) return JRIP_ERR_INVALID_ARG;
    if (o.num_patterns > jrip.types.max_multi_patterns) return JRIP_ERR_INVALID_ARG;

    const eng: jrip.Engine = std.enums.fromInt(jrip.Engine, o.engine) orelse return JRIP_ERR_INVALID_ARG;
    const qm: jrip.QuoteMode = std.enums.fromInt(jrip.QuoteMode, o.quote_mode) orelse return JRIP_ERR_INVALID_ARG;

    const np = o.num_patterns;
    var pat_slices: [jrip.types.max_multi_patterns][]const u8 = @splat("");
    if (np > 0) {
        const ptrs = o.patterns orelse return JRIP_ERR_INVALID_ARG;
        const lens = o.pattern_lens orelse return JRIP_ERR_INVALID_ARG;
        for (0..np) |i| {
            const plen = lens[i];
            if (plen > 0) {
                const p = ptrs[i] orelse return JRIP_ERR_INVALID_ARG;
                pat_slices[i] = p[0..plen];
            }
        }
    }

    const slice: []const u8 = if (len > 0) data.?[0..len] else &.{};
    const nl_slice: []u64 = if (newline_cap > 0) out_newline_offsets.?[0..newline_cap] else &.{};
    const m_slice: []jrip.MultiMatch = if (match_cap > 0) out_matches.?[0..match_cap] else &.{};
    const c_slice: []u64 = if (out_pattern_counts != null and np > 0)
        out_pattern_counts.?[0..np]
    else
        &.{};

    const stats = jrip.scanMulti(
        slice,
        mapped_len,
        .{
            .engine = eng,
            .quote_mode = qm,
            .patterns = pat_slices[0..np],
            .collect_newlines = o.collect_newlines != 0,
            .collect_matches = o.collect_matches != 0,
            .gpu_threshold_bytes = if (o.gpu_threshold_bytes == 0)
                jrip.types.default_gpu_threshold_bytes
            else
                o.gpu_threshold_bytes,
        },
        .{
            .newline_offsets = nl_slice,
            .matches = m_slice,
            .pattern_counts = c_slice,
        },
    ) catch |err| return mapError(err);

    fillCMultiStats(stats, out_stats);
    return JRIP_OK;
}

export fn jrip_index_structure(
    data: ?[*]const u8,
    len: usize,
    opts: ?*const CIndexOptions,
    out_structural_offsets: ?[*]u64,
    structural_cap: usize,
    out_newline_offsets: ?[*]u64,
    newline_cap: usize,
    out_stats: ?*CIndexStats,
) c_int {
    const o = opts orelse return JRIP_ERR_INVALID_ARG;
    if (len > 0 and data == null) return JRIP_ERR_INVALID_ARG;
    if (structural_cap > 0 and out_structural_offsets == null) return JRIP_ERR_INVALID_ARG;
    if (newline_cap > 0 and out_newline_offsets == null) return JRIP_ERR_INVALID_ARG;

    const eng: jrip.Engine = std.enums.fromInt(jrip.Engine, o.engine) orelse return JRIP_ERR_INVALID_ARG;
    if (eng == .metal) return JRIP_ERR_UNSUPPORTED;
    const slice: []const u8 = if (len > 0) data.?[0..len] else &.{};
    const s_slice: []u64 = if (structural_cap > 0) out_structural_offsets.?[0..structural_cap] else &.{};
    const nl_slice: []u64 = if (newline_cap > 0) out_newline_offsets.?[0..newline_cap] else &.{};

    const stats = jrip.indexStage1(slice, .{
        .engine = eng,
        .include_scalars = o.include_scalars != 0,
        .collect_offsets = o.collect_offsets != 0,
    }, .{
        .structural_offsets = s_slice,
        .newline_offsets = nl_slice,
    });

    if (out_stats) |s| {
        s.* = .{
            .bytes_scanned = stats.bytes_scanned,
            .newline_count = stats.newline_count,
            .structural_count = stats.structural_count,
            .newlines_written = stats.newlines_written,
            .structurals_written = stats.structurals_written,
            .elapsed_ns = stats.elapsed_ns,
            .engine_used = @backingInt(stats.engine_used),
            .truncated = if (stats.truncated) 1 else 0,
        };
    }
    return JRIP_OK;
}

export fn jrip_evict_buffer(data: ?*const anyopaque, mapped_len: usize) void {
    const p = data orelse return;
    jrip.metal.evictBuffer(@ptrCast(p), mapped_len);
}

export fn jrip_metal_clear_cache() void {
    jrip.metal.clearCache();
}

export fn jrip_shutdown() void {
    jrip.simd.shutdownNeon();
    jrip.metal.clearCache();
}

export fn jrip_metal_available() c_int {
    return if (jrip.metal.isAvailable()) 1 else 0;
}

export fn jrip_metal_device_name() [*:0]const u8 {
    return @ptrCast(jrip.metal.deviceName().ptr);
}

export fn jrip_pcore_count() u32 {
    return jrip.simd.pcoreCount();
}

const version_z: [:0]const u8 = build_options.version ++ "";

export fn jrip_version() [*:0]const u8 {
    return version_z.ptr;
}

export fn jrip_strerror(err: c_int) [*:0]const u8 {
    return switch (err) {
        JRIP_OK => "ok",
        JRIP_ERR_INVALID_ARG => "invalid argument",
        JRIP_ERR_IO => "I/O or mmap error",
        JRIP_ERR_OOM => "out of memory",
        JRIP_ERR_UNSUPPORTED => "unsupported engine or input size",
        JRIP_ERR_GPU => "Metal GPU dispatch error",
        else => "unknown error",
    };
}
