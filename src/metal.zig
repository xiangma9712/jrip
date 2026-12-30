const std = @import("std");
const build_options = @import("build_options");
const types = @import("types.zig");

const embedded_msl_source = @embedFile("metal/kernels.metal");

/// Maximum input size supported by a single Metal GPU dispatch under 32-bit atomic counters
/// (4 GiB minus 64 KiB, 16 KiB aligned).
pub const max_gpu_input_bytes: usize = 0xFFFF_0000;

/// Maximum single-pattern length dispatched to Metal GPU to avoid O(N*M) watchdog stalls.
pub const max_gpu_pattern_bytes: usize = 4096;

const MetalResult = extern struct {
    newline_count: u64,
    newlines_written: u64,
    match_count: u64,
    matches_written: u64,
    gpu_kernel_ns: u64,
    truncated: u32,
    used_zero_copy: u32,
};

const Bridge = if (build_options.enable_metal) struct {
    extern fn jrip_metal_init(msl_source: [*]const u8, msl_len: usize) c_int;
    extern fn jrip_metal_is_available() c_int;
    extern fn jrip_metal_bridge_device_name() [*:0]const u8;
    extern fn jrip_metal_evict_buffer(data: ?*const anyopaque, mapped_len: usize) void;
    extern fn jrip_metal_bridge_clear_cache() void;
    extern fn jrip_metal_scan_phase1(
        data: [*]const u8,
        valid_len: usize,
        mapped_len: usize,
        pattern: [*]const u8,
        pattern_len: usize,
        collect_newlines: u32,
        out_newline_offsets: ?[*]u64,
        newline_cap: usize,
        collect_matches: u32,
        out_match_offsets: ?[*]u64,
        match_cap: usize,
        out_res: *MetalResult,
    ) c_int;
    extern fn jrip_metal_scan_phase2(
        data: [*]const u8,
        valid_len: usize,
        mapped_len: usize,
        pattern: [*]const u8,
        pattern_len: usize,
        quote_mode: u32,
        collect_newlines: u32,
        out_newline_offsets: ?[*]u64,
        newline_cap: usize,
        collect_matches: u32,
        out_match_offsets: ?[*]u64,
        match_cap: usize,
        out_res: *MetalResult,
    ) c_int;
    extern fn jrip_metal_scan_multi(
        data: [*]const u8,
        valid_len: usize,
        mapped_len: usize,
        patterns: [*]const ?[*]const u8,
        pattern_lens: [*]const usize,
        num_patterns: u32,
        collect_newlines: u32,
        out_newline_offsets: ?[*]u64,
        newline_cap: usize,
        collect_matches: u32,
        out_matches: ?[*]types.MultiMatch,
        match_cap: usize,
        out_pattern_counts: ?[*]u64,
        out_res: *MetalResult,
    ) c_int;
} else struct {};

pub fn init() bool {
    if (comptime !build_options.enable_metal) return false;
    return Bridge.jrip_metal_init(embedded_msl_source.ptr, embedded_msl_source.len) == 0;
}

pub fn isAvailable() bool {
    if (comptime !build_options.enable_metal) return false;
    if (Bridge.jrip_metal_is_available() != 0) return true;
    return init();
}

pub fn deviceName() []const u8 {
    if (comptime !build_options.enable_metal) return "unavailable (not macOS ARM64)";
    _ = init();
    return std.mem.span(Bridge.jrip_metal_bridge_device_name());
}

/// Evicts any cached zero-copy `MTLBuffer` overlapping `[ptr, ptr + mapped_len)` before `munmap`.
pub fn evictBuffer(ptr: [*]const u8, mapped_len: usize) void {
    if (comptime !build_options.enable_metal) return;
    Bridge.jrip_metal_evict_buffer(@ptrCast(ptr), mapped_len);
}

/// Evicts all cached zero-copy `MTLBuffer` entries.
pub fn clearCache() void {
    if (comptime !build_options.enable_metal) return;
    Bridge.jrip_metal_bridge_clear_cache();
}

/// Scans `data` on the Apple Silicon Metal GPU using zero-copy `newBufferWithBytesNoCopy`
/// whenever `data.ptr` and `mapped_len` are 16KB page-aligned.
pub fn scan(
    data: []const u8,
    mapped_len: usize,
    opts: types.ScanOptions,
    out: types.ScanOutput,
) !types.ScanStats {
    if (comptime !build_options.enable_metal) {
        return error.MetalUnavailable;
    }
    if (!isAvailable()) {
        return error.MetalUnavailable;
    }

    var res: MetalResult = undefined;
    const dummy: [1]u8 = .{0};
    const data_ptr: [*]const u8 = if (data.len > 0) data.ptr else &dummy;
    const pat_ptr: [*]const u8 = if (opts.pattern.len > 0) opts.pattern.ptr else &dummy;
    const nl_ptr: ?[*]u64 = if (out.newline_offsets.len > 0) out.newline_offsets.ptr else null;
    const m_ptr: ?[*]u64 = if (out.match_offsets.len > 0) out.match_offsets.ptr else null;

    const rc = if (opts.quote_mode == .any)
        Bridge.jrip_metal_scan_phase1(
            data_ptr,
            data.len,
            mapped_len,
            pat_ptr,
            opts.pattern.len,
            if (opts.collect_newlines) 1 else 0,
            nl_ptr,
            out.newline_offsets.len,
            if (opts.collect_matches) 1 else 0,
            m_ptr,
            out.match_offsets.len,
            &res,
        )
    else
        Bridge.jrip_metal_scan_phase2(
            data_ptr,
            data.len,
            mapped_len,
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
    if (rc != 0) {
        return switch (rc) {
            -1 => error.MetalUnavailable,
            -2 => error.OutOfMemory,
            -4 => error.InvalidMetalArgument,
            -5 => error.MetalInputTooLarge,
            else => error.MetalDispatchFailed,
        };
    }

    // GPU SIMD-groups append out of thread order; sort offsets on host so output
    // matches Scalar and SIMD/NEON bit-for-bit.
    if (opts.sort_gpu_offsets) {
        if (opts.collect_matches and res.matches_written > 1) {
            const n: usize = @intCast(@min(res.matches_written, out.match_offsets.len));
            std.mem.sort(u64, out.match_offsets[0..n], {}, std.sort.asc(u64));
        }
        if (opts.collect_newlines and res.newlines_written > 1) {
            const n: usize = @intCast(@min(res.newlines_written, out.newline_offsets.len));
            std.mem.sort(u64, out.newline_offsets[0..n], {}, std.sort.asc(u64));
        }
    }

    return .{
        .bytes_scanned = data.len,
        .newline_count = res.newline_count,
        .newlines_written = res.newlines_written,
        .match_count = res.match_count,
        .matches_written = res.matches_written,
        .gpu_kernel_ns = res.gpu_kernel_ns,
        .engine_used = .metal,
        .truncated = res.truncated != 0,
        .used_zero_copy = res.used_zero_copy != 0,
    };
}

/// Single-pass multi-pattern scan on Metal GPU (up to 32 patterns).
pub fn scanMulti(
    data: []const u8,
    mapped_len: usize,
    opts: types.MultiScanOptions,
    out: types.MultiScanOutput,
) !types.MultiScanStats {
    if (comptime !build_options.enable_metal) {
        return error.MetalUnavailable;
    }
    if (!isAvailable()) {
        return error.MetalUnavailable;
    }
    if (opts.quote_mode != .any) {
        return error.MetalMultiPhase2NotImplemented;
    }

    const np = @min(opts.patterns.len, types.max_multi_patterns);
    var ptrs: [types.max_multi_patterns]?[*]const u8 = @splat(null);
    var lens: [types.max_multi_patterns]usize = @splat(0);
    for (0..np) |p| {
        ptrs[p] = if (opts.patterns[p].len > 0) opts.patterns[p].ptr else null;
        lens[p] = opts.patterns[p].len;
    }

    var counts_tmp: [types.max_multi_patterns]u64 = @splat(0);
    var res: MetalResult = undefined;
    const dummy: [1]u8 = .{0};
    const data_ptr: [*]const u8 = if (data.len > 0) data.ptr else &dummy;
    const nl_ptr: ?[*]u64 = if (out.newline_offsets.len > 0) out.newline_offsets.ptr else null;
    const m_ptr: ?[*]types.MultiMatch = if (out.matches.len > 0) out.matches.ptr else null;

    const rc = Bridge.jrip_metal_scan_multi(
        data_ptr,
        data.len,
        mapped_len,
        &ptrs,
        &lens,
        @intCast(np),
        if (opts.collect_newlines) 1 else 0,
        nl_ptr,
        out.newline_offsets.len,
        if (opts.collect_matches) 1 else 0,
        m_ptr,
        out.matches.len,
        &counts_tmp,
        &res,
    );
    if (rc != 0) {
        return switch (rc) {
            -1 => error.MetalUnavailable,
            -2 => error.OutOfMemory,
            -4 => error.InvalidMetalArgument,
            -5 => error.MetalInputTooLarge,
            else => error.MetalDispatchFailed,
        };
    }

    for (0..@min(out.pattern_counts.len, np)) |p| {
        out.pattern_counts[p] = counts_tmp[p];
    }

    if (opts.sort_gpu_offsets) {
        if (opts.collect_matches and res.matches_written > 1) {
            const n: usize = @intCast(@min(res.matches_written, out.matches.len));
            std.mem.sort(types.MultiMatch, out.matches[0..n], {}, struct {
                fn lessThan(_: void, a: types.MultiMatch, b: types.MultiMatch) bool {
                    if (a.offset != b.offset) return a.offset < b.offset;
                    return a.pattern_id < b.pattern_id;
                }
            }.lessThan);
        }
        if (opts.collect_newlines and res.newlines_written > 1) {
            const n: usize = @intCast(@min(res.newlines_written, out.newline_offsets.len));
            std.mem.sort(u64, out.newline_offsets[0..n], {}, std.sort.asc(u64));
        }
    }

    return .{
        .bytes_scanned = data.len,
        .newline_count = res.newline_count,
        .newlines_written = res.newlines_written,
        .match_count = res.match_count,
        .matches_written = res.matches_written,
        .gpu_kernel_ns = res.gpu_kernel_ns,
        .engine_used = .metal,
        .truncated = res.truncated != 0,
        .used_zero_copy = res.used_zero_copy != 0,
    };
}
