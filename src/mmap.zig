const std = @import("std");
const builtin = @import("builtin");
const types = @import("types.zig");
const metal = @import("metal.zig");

const c = std.c;

// macOS F_NOCACHE = 48, F_RDAHEAD = 45
const MACOS_F_NOCACHE: c_int = 48;
const MACOS_F_RDAHEAD: c_int = 45;
// Linux POSIX_FADV_DONTNEED = 4, POSIX_FADV_SEQUENTIAL = 2
const LINUX_POSIX_FADV_SEQUENTIAL: c_int = 2;
const LINUX_POSIX_FADV_DONTNEED: c_int = 4;

extern "c" fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) c_int;
extern "c" fn madvise(addr: *anyopaque, len: usize, advice: c_int) c_int;

const MADV_SEQUENTIAL: c_int = 2;
const MADV_WILLNEED: c_int = 3;
const MADV_DONTNEED: c_int = 4;

pub const MapOptions = struct {
    /// Request cold-cache behavior (F_NOCACHE on macOS, POSIX_FADV_DONTNEED on Linux).
    cold_hint: bool = false,
    /// Hint sequential access to OS VM subsystem for prefetching in hot/streaming scans.
    sequential_hint: bool = true,
};

/// Zero-copy page-aligned memory-mapped file.
///
/// On Apple Silicon (macOS ARM64), `vm_page_size` is 16,384 bytes (16 KiB).
/// `mapped_len` is rounded up to the OS page size so the raw mapping satisfies
/// Metal's `newBufferWithBytesNoCopy:length:options:deallocator:` alignment contract
/// while `data()` exposes only the exact valid file bytes (`0..len`).
pub const MappedFile = struct {
    raw: ?[]align(std.heap.page_size_min) const u8,
    len: usize,
    mapped_len: usize,
    page_size: usize,

    pub fn open(path: []const u8, opts: MapOptions) !MappedFile {
        if (std.mem.indexOfScalar(u8, path, 0) != null) return error.InvalidPath;
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        if (path.len >= path_buf.len) return error.NameTooLong;
        @memcpy(path_buf[0..path.len], path);
        path_buf[path.len] = 0;
        const path_z: [*:0]const u8 = path_buf[0..path.len :0];

        const fd = c.open(path_z, .{ .ACCMODE = .RDONLY, .NONBLOCK = true });
        if (fd < 0) {
            return switch (std.posix.errno(fd)) {
                .NOENT => error.FileNotFound,
                .ACCES, .PERM => error.AccessDenied,
                .ISDIR => error.IsDir,
                .NOTDIR => error.NotDir,
                .NAMETOOLONG => error.NameTooLong,
                .NOMEM, .MFILE, .NFILE => error.SystemResources,
                else => error.OpenFailed,
            };
        }
        defer _ = c.close(fd);

        var stat_buf: c.Stat = undefined;
        if (c.fstat(fd, &stat_buf) != 0) return error.StatFailed;
        if ((stat_buf.mode & c.S.IFMT) != c.S.IFREG) return error.NotRegularFile;
        if (stat_buf.size < 0) return error.StatFailed;

        const file_size: usize = @intCast(stat_buf.size);
        if (file_size == 0) {
            return .{
                .raw = null,
                .len = 0,
                .mapped_len = 0,
                .page_size = hostPageSize(),
            };
        }

        if (builtin.os.tag == .macos) {
            if (opts.cold_hint) {
                _ = c.fcntl(fd, MACOS_F_NOCACHE, @as(c_int, 1));
                _ = c.fcntl(fd, MACOS_F_RDAHEAD, @as(c_int, 0));
            } else if (opts.sequential_hint) {
                _ = c.fcntl(fd, MACOS_F_RDAHEAD, @as(c_int, 1));
            }
        } else if (builtin.os.tag == .linux) {
            if (opts.cold_hint) {
                _ = posix_fadvise(fd, 0, @intCast(file_size), LINUX_POSIX_FADV_DONTNEED);
            } else if (opts.sequential_hint) {
                _ = posix_fadvise(fd, 0, @intCast(file_size), LINUX_POSIX_FADV_SEQUENTIAL);
            }
        }

        const ps = hostPageSize();
        // Round up to the OS page size so on Apple Silicon (16KB pages),
        // mapped_len is a multiple of 16KB and lies within the final file-backed page
        // (macOS/POSIX zero-fill the tail of the final page, never SIGBUSing).
        const map_len = types.alignUp(file_size, ps);

        // On macOS, request PROT_READ | PROT_WRITE on a MAP_PRIVATE mapping of an
        // O_RDONLY fd so copy-on-write pages never modify the file while satisfying
        // Metal's VM writability check for `newBufferWithBytesNoCopy`.
        const prot: std.posix.PROT = if (builtin.os.tag == .macos)
            .{ .READ = true, .WRITE = true }
        else
            .{ .READ = true };

        const mapped = try std.posix.mmap(
            null,
            map_len,
            prot,
            .{ .TYPE = .PRIVATE },
            fd,
            0,
        );

        if (opts.cold_hint) {
            _ = madvise(@ptrCast(mapped.ptr), map_len, MADV_DONTNEED);
        } else if (opts.sequential_hint) {
            _ = madvise(@ptrCast(mapped.ptr), map_len, MADV_SEQUENTIAL);
        }

        return .{
            .raw = mapped,
            .len = file_size,
            .mapped_len = map_len,
            .page_size = ps,
        };
    }

    pub fn data(self: MappedFile) []const u8 {
        const r = self.raw orelse return &.{};
        return r[0..self.len];
    }

    /// Returns true if the mapping satisfies Apple Silicon Metal 16KB NoCopy constraints.
    pub fn isMetalAligned(self: MappedFile) bool {
        const r = self.raw orelse return false;
        const addr = @intFromPtr(r.ptr);
        return (addr % types.apple_page_size == 0) and
            (self.mapped_len > 0) and
            (self.mapped_len % types.apple_page_size == 0);
    }

    /// Touches one byte per page to warm the OS page cache before hot-cache measurements.
    pub fn warmPages(self: MappedFile) u8 {
        const slice = self.data();
        var acc: u8 = 0;
        var i: usize = 0;
        while (i < slice.len) : (i += self.page_size) {
            acc ^= slice[i];
        }
        return acc;
    }

    /// Evicts mapped pages from working set where supported (for cold-cache benchmarking).
    pub fn evictPages(self: MappedFile) void {
        const r = self.raw orelse return;
        _ = madvise(@ptrCast(@constCast(r.ptr)), self.mapped_len, MADV_DONTNEED);
    }

    pub fn close(self: *MappedFile) void {
        if (self.raw) |r| {
            metal.evictBuffer(r.ptr, self.mapped_len);
            std.posix.munmap(r);
            self.raw = null;
        }
        self.len = 0;
        self.mapped_len = 0;
    }
};

pub fn hostPageSize() usize {
    if (builtin.os.tag == .macos and builtin.cpu.arch == .aarch64) {
        return types.apple_page_size;
    }
    return std.heap.pageSize();
}

/// Evicts a file from OS page cache on Linux (POSIX_FADV_DONTNEED) or marks F_NOCACHE on macOS.
/// Note: on macOS, full system buffer cache purge for true NVMe cold tests also uses `sudo purge`.
pub fn dropFilePageCache(path: []const u8) void {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    if (path.len >= path_buf.len) return;
    @memcpy(path_buf[0..path.len], path);
    path_buf[path.len] = 0;
    const fd = c.open(path_buf[0..path.len :0], .{ .ACCMODE = .RDONLY });
    if (fd < 0) return;
    defer _ = c.close(fd);

    if (builtin.os.tag == .linux) {
        _ = posix_fadvise(fd, 0, 0, LINUX_POSIX_FADV_DONTNEED);
    } else if (builtin.os.tag == .macos) {
        _ = c.fcntl(fd, MACOS_F_NOCACHE, @as(c_int, 1));
    }
}
