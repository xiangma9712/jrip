const std = @import("std");
const build_options = @import("build_options");
const types = @import("types.zig");

const embedded_msl_source = @embedFile("metal/kernels.metal");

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
    extern fn jrip_metal_device_name() [*:0]const u8;
    extern fn jrip_metal_evict_buffer(data: ?*const anyopaque, mapped_len: usize) void;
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
    return std.mem.span(Bridge.jrip_metal_device_name());
}

/// Evicts any cached zero-copy `MTLBuffer` referencing `[ptr, ptr + mapped_len)` before `munmap`.
pub fn evictBuffer(ptr: [*]const u8, mapped_len: usize) void {
    if (comptime !build_options.enable_metal) return;
    Bridge.jrip_metal_evict_buffer(@ptrCast(ptr), mapped_len);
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
    if (opts.quote_mode != .any) {
        return error.MetalPhase2NotYetWired;
    }

    var res: MetalResult = undefined;
    const dummy: [1]u8 = .{0};
    const data_ptr: [*]const u8 = if (data.len > 0) data.ptr else &dummy;
    const pat_ptr: [*]const u8 = if (opts.pattern.len > 0) opts.pattern.ptr else &dummy;
    const nl_ptr: ?[*]u64 = if (out.newline_offsets.len > 0) out.newline_offsets.ptr else null;
    const m_ptr: ?[*]u64 = if (out.match_offsets.len > 0) out.match_offsets.ptr else null;

    const rc = Bridge.jrip_metal_scan_phase1(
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
    );
    if (rc != 0) {
        return error.MetalDispatchFailed;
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
