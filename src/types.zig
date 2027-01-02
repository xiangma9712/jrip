const std = @import("std");

/// Apple Silicon (macOS ARM64) hardware VM page size is 16 KiB.
/// Metal `newBufferWithBytesNoCopy` strictly requires both pointer and mapped length
/// to be aligned to `vm_page_size` (16384 bytes on Apple Silicon).
pub const apple_page_size: usize = 16384;

pub const default_gpu_threshold_bytes: usize = 256 * 1024 * 1024; // 256 MiB (M1 Base calibrated crossover)

pub const max_multi_patterns: usize = 32;

pub const MultiMatch = extern struct {
    offset: u64,
    pattern_id: u32,
    _pad: u32 = 0,
};

pub const Engine = enum(u32) {
    auto = 0,
    scalar = 1,
    simd = 2,
    neon = 3,
    metal = 4,
    neon_mt = 5,

    pub fn parse(s: []const u8) ?Engine {
        if (std.mem.eql(u8, s, "auto")) return .auto;
        if (std.mem.eql(u8, s, "scalar")) return .scalar;
        if (std.mem.eql(u8, s, "simd")) return .simd;
        if (std.mem.eql(u8, s, "neon")) return .neon;
        if (std.mem.eql(u8, s, "neon-mt") or std.mem.eql(u8, s, "neon_mt")) return .neon_mt;
        if (std.mem.eql(u8, s, "metal") or std.mem.eql(u8, s, "gpu")) return .metal;
        return null;
    }

    pub fn name(self: Engine) []const u8 {
        return switch (self) {
            .auto => "auto",
            .scalar => "scalar",
            .simd => "simd",
            .neon => "neon",
            .neon_mt => "neon-mt",
            .metal => "metal",
        };
    }
};

pub const QuoteMode = enum(u32) {
    /// Match raw byte patterns regardless of JSON string literal boundaries.
    any = 0,
    /// Only report matches starting outside JSON string literals (structural keys/values).
    outside_string = 1,
    /// Only report matches starting inside JSON string literals (e.g. secret scanning).
    inside_string = 2,

    pub fn parse(s: []const u8) ?QuoteMode {
        if (std.mem.eql(u8, s, "any")) return .any;
        if (std.mem.eql(u8, s, "outside") or std.mem.eql(u8, s, "outside_string")) return .outside_string;
        if (std.mem.eql(u8, s, "inside") or std.mem.eql(u8, s, "inside_string")) return .inside_string;
        return null;
    }
};

pub const ScanOptions = struct {
    engine: Engine = .auto,
    quote_mode: QuoteMode = .any,
    pattern: []const u8 = "",
    collect_newlines: bool = false,
    collect_matches: bool = true,
    gpu_threshold_bytes: usize = default_gpu_threshold_bytes,
    /// When true, Metal GPU outputs are sorted in ascending offset order to match CPU engines bit-for-bit.
    sort_gpu_offsets: bool = true,
};

pub const ScanOutput = struct {
    newline_offsets: []u64 = &.{},
    match_offsets: []u64 = &.{},
};

pub const ScanStats = struct {
    bytes_scanned: u64 = 0,
    newline_count: u64 = 0,
    match_count: u64 = 0,
    newlines_written: u64 = 0,
    matches_written: u64 = 0,
    elapsed_ns: u64 = 0,
    gpu_kernel_ns: u64 = 0,
    engine_used: Engine = .scalar,
    truncated: bool = false,
    used_zero_copy: bool = false,

    pub fn throughputGBps(self: ScanStats) f64 {
        if (self.elapsed_ns == 0) return 0.0;
        const bytes_f: f64 = @floatFromInt(self.bytes_scanned);
        const sec_f: f64 = @as(f64, @floatFromInt(self.elapsed_ns)) / 1_000_000_000.0;
        return (bytes_f / 1_000_000_000.0) / sec_f;
    }

    pub fn throughputGiBps(self: ScanStats) f64 {
        if (self.elapsed_ns == 0) return 0.0;
        const bytes_f: f64 = @floatFromInt(self.bytes_scanned);
        const sec_f: f64 = @as(f64, @floatFromInt(self.elapsed_ns)) / 1_000_000_000.0;
        return (bytes_f / (1024.0 * 1024.0 * 1024.0)) / sec_f;
    }
};

/// Result owning dynamically allocated offset arrays for convenient high-level API use.
pub const OwnedScanResult = struct {
    newline_offsets: []u64,
    match_offsets: []u64,
    stats: ScanStats,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *OwnedScanResult) void {
        if (self.newline_offsets.len > 0) self.allocator.free(self.newline_offsets);
        if (self.match_offsets.len > 0) self.allocator.free(self.match_offsets);
        self.newline_offsets = &.{};
        self.match_offsets = &.{};
    }
};

pub const MultiScanOptions = struct {
    engine: Engine = .auto,
    quote_mode: QuoteMode = .any,
    patterns: []const []const u8,
    collect_newlines: bool = false,
    collect_matches: bool = true,
    gpu_threshold_bytes: usize = default_gpu_threshold_bytes,
    sort_gpu_offsets: bool = true,
};

pub const MultiScanOutput = struct {
    newline_offsets: []u64 = &.{},
    matches: []MultiMatch = &.{},
    pattern_counts: []u64 = &.{},
};

pub const MultiScanStats = struct {
    bytes_scanned: u64 = 0,
    newline_count: u64 = 0,
    match_count: u64 = 0,
    newlines_written: u64 = 0,
    matches_written: u64 = 0,
    elapsed_ns: u64 = 0,
    gpu_kernel_ns: u64 = 0,
    engine_used: Engine = .scalar,
    truncated: bool = false,
    used_zero_copy: bool = false,
};

pub const OwnedMultiScanResult = struct {
    newline_offsets: []u64,
    matches: []MultiMatch,
    pattern_counts: []u64,
    stats: MultiScanStats,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *OwnedMultiScanResult) void {
        if (self.newline_offsets.len > 0) self.allocator.free(self.newline_offsets);
        if (self.matches.len > 0) self.allocator.free(self.matches);
        if (self.pattern_counts.len > 0) self.allocator.free(self.pattern_counts);
        self.newline_offsets = &.{};
        self.matches = &.{};
        self.pattern_counts = &.{};
    }
};

pub const Stage1Options = struct {
    engine: Engine = .auto,
    /// When true, also indexes the first byte of non-string scalars (numbers, true/false/null).
    include_scalars: bool = false,
    /// When false, counts structural tokens and newlines without materializing offset arrays.
    collect_offsets: bool = true,
    /// When true (and `collect_offsets` is true), `indexStage1Owned` also allocates/returns `newline_offsets`.
    collect_newlines: bool = false,
};

pub const Stage1Output = struct {
    structural_offsets: []u64 = &.{},
    newline_offsets: []u64 = &.{},
};

pub const Stage1Stats = struct {
    bytes_scanned: u64 = 0,
    newline_count: u64 = 0,
    structural_count: u64 = 0,
    newlines_written: u64 = 0,
    structurals_written: u64 = 0,
    elapsed_ns: u64 = 0,
    engine_used: Engine = .scalar,
    truncated: bool = false,
};

pub const OwnedStage1Result = struct {
    structural_offsets: []u64,
    newline_offsets: []u64,
    stats: Stage1Stats,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *OwnedStage1Result) void {
        if (self.structural_offsets.len > 0) self.allocator.free(self.structural_offsets);
        if (self.newline_offsets.len > 0) self.allocator.free(self.newline_offsets);
        self.structural_offsets = &.{};
        self.newline_offsets = &.{};
    }
};

pub const LineSpan = struct {
    start: usize,
    end: usize,
};

/// Given a byte offset inside `data`, returns the enclosing JSONL line byte span
/// `[start, end)` excluding trailing `\n` / `\r`.
pub fn extractEnclosingLineSpan(data: []const u8, offset: usize) LineSpan {
    if (data.len == 0 or offset >= data.len) return .{ .start = 0, .end = 0 };

    var start = offset;
    while (start > 0 and data[start - 1] != '\n') : (start -= 1) {}

    var end = offset;
    while (end < data.len and data[end] != '\n') : (end += 1) {}
    if (end > start and data[end - 1] == '\r') {
        end -= 1;
    }
    return .{ .start = start, .end = end };
}

/// Given a byte offset inside `data`, returns the enclosing JSONL line slice (excluding trailing `\n` / `\r`).
/// Only matched lines are sliced, never the entire corpus.
pub fn extractEnclosingLine(data: []const u8, offset: usize) []const u8 {
    const span = extractEnclosingLineSpan(data, offset);
    return data[span.start..span.end];
}

pub fn alignUp(value: usize, alignment: usize) usize {
    return (value + alignment - 1) & ~(alignment - 1);
}

test "extractEnclosingLine and extractEnclosingLineSpan handle start, middle, end, and CRLF" {
    const sample = "{\"a\":1}\n{\"b\":2,\"k\":\"v\"}\r\n{\"c\":3}";
    try std.testing.expectEqualStrings("{\"a\":1}", extractEnclosingLine(sample, 2));
    try std.testing.expectEqualStrings("{\"b\":2,\"k\":\"v\"}", extractEnclosingLine(sample, 15));
    try std.testing.expectEqualStrings("{\"c\":3}", extractEnclosingLine(sample, sample.len - 2));

    const s1 = extractEnclosingLineSpan(sample, 2);
    try std.testing.expectEqual(@as(usize, 0), s1.start);
    try std.testing.expectEqual(@as(usize, 7), s1.end);

    const s2 = extractEnclosingLineSpan(sample, 15);
    try std.testing.expectEqual(@as(usize, 8), s2.start);
    try std.testing.expectEqual(@as(usize, 23), s2.end);
}
