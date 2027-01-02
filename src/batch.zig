const std = @import("std");
const types = @import("types.zig");
const mmap_mod = @import("mmap.zig");
const metal = @import("metal.zig");

/// Descriptor for a single file packed into a `BatchArena`.
pub const PackedEntry = struct {
    file_index: usize,
    offset: usize,
    len: usize,
};

/// 16KB-page-aligned Unified Memory arena for batching many small JSONL files
/// into a single contiguous buffer before a single Metal GPU dispatch.
///
/// Why this exists:
/// Agent logs typically consist of dozens to thousands of small-to-medium session files.
/// Dispatching one `MTLCommandBuffer` per 50 KB file is dominated by GPU command
/// submission latency (~100-300 µs). Packing small files into a 16KB-aligned anonymous
/// `mmap` arena amortizes dispatch overhead across the entire batch while remaining
/// eligible for zero-copy `newBufferWithBytesNoCopy` on Apple Silicon.
pub const BatchArena = struct {
    buf: []align(std.heap.page_size_min) u8,
    used: usize,
    synthetic_newlines: u64 = 0,
    entries: std.ArrayList(PackedEntry),
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator, min_capacity: usize) !BatchArena {
        const cap = types.alignUp(@max(min_capacity, types.apple_page_size), types.apple_page_size);
        const mapped = try std.posix.mmap(
            null,
            cap,
            .{ .READ = true, .WRITE = true },
            .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
            -1,
            0,
        );
        return .{
            .buf = mapped,
            .used = 0,
            .entries = .empty,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *BatchArena) void {
        self.entries.deinit(self.allocator);
        metal.evictBuffer(self.buf.ptr, self.buf.len);
        std.posix.munmap(self.buf);
        self.used = 0;
    }

    pub fn reset(self: *BatchArena) void {
        self.used = 0;
        self.synthetic_newlines = 0;
        self.entries.clearRetainingCapacity();
    }

    pub fn capacity(self: BatchArena) usize {
        return self.buf.len;
    }

    pub fn remaining(self: BatchArena) usize {
        return self.buf.len - self.used;
    }

    /// Appends raw file bytes into the arena, inserting a separating `\n` if needed
    /// so JSONL records from consecutive files never merge into one line.
    /// Returns `false` if the entry does not fit in the remaining capacity.
    pub fn tryAppendBytes(self: *BatchArena, file_index: usize, bytes: []const u8) !bool {
        const needs_sep = bytes.len > 0 and bytes[bytes.len - 1] != '\n';
        const needed = bytes.len + @as(usize, if (needs_sep) 1 else 0);
        if (needed > self.remaining()) return false;

        const start = self.used;
        @memcpy(self.buf[start .. start + bytes.len], bytes);
        if (needs_sep) {
            self.buf[start + bytes.len] = '\n';
            self.synthetic_newlines += 1;
        }
        self.used += needed;
        try self.entries.append(self.allocator, .{
            .file_index = file_index,
            .offset = start,
            .len = bytes.len,
        });
        return true;
    }

    /// Returns the valid slice of packed bytes.
    pub fn data(self: BatchArena) []const u8 {
        return self.buf[0..self.used];
    }

    /// Returns the persistent 16KB-rounded arena capacity so repeated `reset()` cycles
    /// hit the same cached zero-copy `MTLBuffer` slot without LRU thrashing.
    pub fn alignedMappedLen(self: BatchArena) usize {
        if (self.used == 0) return 0;
        return self.buf.len;
    }

    /// Maps an arena-global byte offset back to `(file_index, local_offset)` via binary search.
    pub fn resolveOffset(self: BatchArena, global_offset: u64) ?struct { file_index: usize, local_offset: u64 } {
        const off: usize = @intCast(global_offset);
        const items = self.entries.items;
        var lo: usize = 0;
        var hi: usize = items.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            const e = items[mid];
            if (off < e.offset) {
                hi = mid;
            } else if (off >= e.offset + e.len) {
                lo = mid + 1;
            } else {
                return .{
                    .file_index = e.file_index,
                    .local_offset = @intCast(off - e.offset),
                };
            }
        }
        return null;
    }
};

test "BatchArena packs multiple files 16KB-aligned and resolves offsets accurately" {
    const gpa = std.testing.allocator;
    var arena = try BatchArena.init(gpa, 64 * 1024);
    defer arena.deinit();

    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(arena.buf.ptr) % std.heap.pageSize());
    try std.testing.expect(try arena.tryAppendBytes(10, "{\"a\":1}")); // missing \n -> separator inserted
    try std.testing.expect(try arena.tryAppendBytes(20, "{\"b\":2}\n"));

    try std.testing.expectEqualStrings("{\"a\":1}\n{\"b\":2}\n", arena.data());
    try std.testing.expectEqual(@as(u64, 1), arena.synthetic_newlines);

    const r1 = arena.resolveOffset(2).?;
    try std.testing.expectEqual(@as(usize, 10), r1.file_index);
    try std.testing.expectEqual(@as(u64, 2), r1.local_offset);

    const r2 = arena.resolveOffset(10).?;
    try std.testing.expectEqual(@as(usize, 20), r2.file_index);
    try std.testing.expectEqual(@as(u64, 2), r2.local_offset);
}
