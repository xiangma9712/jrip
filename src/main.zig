const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const Io = std.Io;
const jrip = @import("jrip");

const StdinAlignedBuf = struct {
    buf: []align(std.heap.page_size_min) u8,
    len: usize,

    fn data(self: StdinAlignedBuf) []const u8 {
        return self.buf[0..self.len];
    }

    fn mappedLen(self: StdinAlignedBuf) usize {
        if (self.len == 0) return 0;
        return self.buf.len;
    }

    fn deinit(self: *StdinAlignedBuf) void {
        if (self.buf.len > 0) {
            jrip.metal.evictBuffer(self.buf.ptr, self.buf.len);
            std.posix.munmap(self.buf);
            self.buf = &.{};
            self.len = 0;
        }
    }
};

fn readStdinAligned(gpa: std.mem.Allocator) !StdinAlignedBuf {
    var raw: std.ArrayList(u8) = .empty;
    defer raw.deinit(gpa);

    var tmp: [64 * 1024]u8 = undefined;
    while (true) {
        const n = std.c.read(std.posix.STDIN_FILENO, &tmp, tmp.len);
        if (n < 0) {
            const e = std.posix.errno(n);
            if (e == .INTR) continue;
            return error.StdinReadFailed;
        }
        if (n == 0) break;
        try raw.appendSlice(gpa, tmp[0..@intCast(n)]);
    }

    const cap = jrip.types.alignUp(@max(raw.items.len, jrip.types.apple_page_size), jrip.types.apple_page_size);
    const mapped = try std.posix.mmap(
        null,
        cap,
        .{ .READ = true, .WRITE = true },
        .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
        -1,
        0,
    );
    if (raw.items.len > 0) {
        @memcpy(mapped[0..raw.items.len], raw.items);
    }
    return .{ .buf = mapped, .len = raw.items.len };
}

fn isStdinTty() bool {
    return std.c.isatty(std.posix.STDIN_FILENO) != 0;
}

fn printErrorAndExit(err: anyerror) noreturn {
    switch (err) {
        error.InvalidEngine => {
            std.debug.print("error: invalid --engine value (valid: auto, scalar, simd, neon, neon-mt, metal)\n", .{});
            std.process.exit(2);
        },
        error.InvalidQuoteMode => {
            std.debug.print("error: invalid --quote value (valid: any, outside, inside)\n", .{});
            std.process.exit(2);
        },
        error.TooManyPatterns => {
            std.debug.print("error: too many patterns (maximum is {d})\n", .{jrip.types.max_multi_patterns});
            std.process.exit(2);
        },
        error.UnknownFlag, error.MissingOptionValue, error.InvalidArgument, error.EmptyPatternList => {
            std.process.exit(2);
        },
        error.FileNotFound => {
            std.debug.print("error: file not found or cannot be opened\n", .{});
            std.process.exit(1);
        },
        else => {
            std.debug.print("error: {s}\n", .{@errorName(err)});
            std.process.exit(1);
        },
    }
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const arena = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(arena);

    var stdout_buf: [64 * 1024]u8 = undefined;
    var stdout_fw: Io.File.Writer = .init(.stdout(), io, &stdout_buf);
    const out = &stdout_fw.interface;
    defer out.flush() catch {};

    if (args.len < 2 or isHelp(args[1])) {
        try printUsage(out);
        return;
    }

    const cmd = args[1];
    const rest = args[2..];

    if (std.mem.eql(u8, cmd, "-V") or std.mem.eql(u8, cmd, "--version")) {
        try out.print("jrip {s}\n", .{build_options.version});
        return;
    }

    if (std.mem.eql(u8, cmd, "info")) {
        cmdInfo(out, rest) catch |err| {
            out.flush() catch {};
            printErrorAndExit(err);
        };
    } else if (std.mem.eql(u8, cmd, "scan")) {
        cmdScan(gpa, out, rest) catch |err| {
            out.flush() catch {};
            printErrorAndExit(err);
        };
    } else if (std.mem.eql(u8, cmd, "count")) {
        cmdCount(gpa, out, rest) catch |err| {
            out.flush() catch {};
            printErrorAndExit(err);
        };
    } else if (std.mem.eql(u8, cmd, "bench")) {
        cmdBench(gpa, out, rest) catch |err| {
            out.flush() catch {};
            printErrorAndExit(err);
        };
    } else if (std.mem.eql(u8, cmd, "gen")) {
        cmdGen(gpa, io, out, rest) catch |err| {
            out.flush() catch {};
            printErrorAndExit(err);
        };
    } else {
        std.debug.print("error: unknown subcommand: {s}\n\n", .{cmd});
        try printUsage(out);
        try out.flush();
        std.process.exit(2);
    }
}

fn isHelp(arg: []const u8) bool {
    return std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "help");
}

fn printUsage(w: *Io.Writer) !void {
    try w.writeAll(
        \\jrip — Apple Silicon Unified Memory JSONL High-Speed Scanner
        \\
        \\USAGE:
        \\  jrip info
        \\  jrip scan  <pattern> [files... | -] [options]
        \\  jrip count [files... | -] [options]
        \\  jrip bench <files...> [options]
        \\  jrip gen   --out <path> [--size-mb <N>]
        \\  jrip --version
        \\
        \\COMMON OPTIONS:
        \\  --engine <auto|scalar|simd|neon|neon-mt|metal> Execution backend (default: auto)
        \\  --quote  <any|outside|inside>           Phase 1 (any) or Phase 2 quote filter
        \\  --gpu-threshold <bytes>                 Auto CPU/GPU crossover threshold (default: 268435456 / 256 MiB)
        \\  --cold                                  Request cold-mapping reads (F_NOCACHE / MADV_DONTNEED)
        \\
        \\SCAN OPTIONS:
        \\  --offsets                               Print matched byte offsets (suppresses stdout summary)
        \\  --lines                                 Print Filter-First enclosing JSONL lines (suppresses stdout summary)
        \\  --limit <N>                             Max hits to print (default: 0 / unlimited)
        \\  --                                      End of options
        \\
        \\COUNT OPTIONS:
        \\  --pattern <str>                         Optional pattern to count alongside newlines
        \\  --batch                                 Pack small files into a 16 KiB-aligned BatchArena
        \\  --                                      End of options
        \\
        \\BENCH OPTIONS:
        \\  --pattern <str>                         Single pattern to match (default: "\"input_tokens\"" with quotes)
        \\  --patterns <p1,p2,...>                  Multi-pattern 1-pass benchmark (up to 32 rules)
        \\  --index                                 Benchmark JSONL Stage 1 structural index
        \\  --scalars                               Include non-string scalar starts (with --index)
        \\  --iters <N>                             Measured iterations per engine (default: 10)
        \\  --warmup <N>                            Warmup runs for hot mode (default: 2)
        \\  --collect-newlines                      Also extract newline/structural offsets
        \\  --markdown                              Output benchmark results as Markdown table
        \\
        \\GEN OPTIONS:
        \\  --out <path>                            Output JSONL file path
        \\  --size-mb <N>                           Target file size in MiB (>= 1, default: 16)
        \\
    );
}

fn cmdInfo(w: *Io.Writer, args: []const []const u8) !void {
    for (args) |a| {
        if (isHelp(a)) {
            try w.writeAll("Usage: jrip info\n\nPrints hardware, page size, P-core, NEON, and Metal GPU capabilities.\n");
            return;
        }
        if (std.mem.startsWith(u8, a, "-")) {
            std.debug.print("error: unknown flag for info: {s}\n", .{a});
            return error.UnknownFlag;
        }
    }
    const metal_ok = jrip.metal.isAvailable();
    try w.print(
        \\jrip v{s}
        \\  arch:            {s}
        \\  os:              {s}
        \\  vm_page_size:    {d} bytes
        \\  p_cores:         {d}
        \\  arm64_neon:      {s}
        \\  metal_gpu:       {s} ({s})
        \\  default_gpu_thr: {d} bytes ({d} MiB)
        \\
    , .{
        build_options.version,
        @tagName(builtin.cpu.arch),
        @tagName(builtin.os.tag),
        jrip.mmap.hostPageSize(),
        jrip.simd.pcoreCount(),
        if (jrip.simd.hasHardwareNeon()) "enabled" else "unavailable (using portable SIMD)",
        if (metal_ok) "available" else "unavailable",
        jrip.metal.deviceName(),
        jrip.types.default_gpu_threshold_bytes,
        jrip.types.default_gpu_threshold_bytes / (1024 * 1024),
    });
}

fn cmdScan(gpa: std.mem.Allocator, w: *Io.Writer, args: []const []const u8) !void {
    var engine: jrip.Engine = .auto;
    var quote_mode: jrip.QuoteMode = .any;
    var gpu_threshold: usize = jrip.types.default_gpu_threshold_bytes;
    var cold = false;
    var show_offsets = false;
    var show_lines = false;
    var limit: usize = 0; // 0 = unlimited
    var end_of_opts = false;

    var positional: std.ArrayList([]const u8) = .empty;
    defer positional.deinit(gpa);

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (!end_of_opts and std.mem.eql(u8, a, "--")) {
            end_of_opts = true;
            continue;
        }
        if (!end_of_opts and isHelp(a)) {
            try printUsage(w);
            return;
        } else if (!end_of_opts and std.mem.eql(u8, a, "--engine")) {
            if (i + 1 >= args.len) {
                std.debug.print("error: --engine requires a value\n", .{});
                return error.MissingOptionValue;
            }
            i += 1;
            engine = jrip.Engine.parse(args[i]) orelse return error.InvalidEngine;
        } else if (!end_of_opts and std.mem.eql(u8, a, "--quote")) {
            if (i + 1 >= args.len) {
                std.debug.print("error: --quote requires a value\n", .{});
                return error.MissingOptionValue;
            }
            i += 1;
            quote_mode = jrip.QuoteMode.parse(args[i]) orelse return error.InvalidQuoteMode;
        } else if (!end_of_opts and std.mem.eql(u8, a, "--gpu-threshold")) {
            if (i + 1 >= args.len) {
                std.debug.print("error: --gpu-threshold requires a value\n", .{});
                return error.MissingOptionValue;
            }
            i += 1;
            gpu_threshold = try std.fmt.parseInt(usize, args[i], 10);
        } else if (!end_of_opts and std.mem.eql(u8, a, "--limit")) {
            if (i + 1 >= args.len) {
                std.debug.print("error: --limit requires a value\n", .{});
                return error.MissingOptionValue;
            }
            i += 1;
            limit = try std.fmt.parseInt(usize, args[i], 10);
        } else if (!end_of_opts and std.mem.eql(u8, a, "--cold")) {
            cold = true;
        } else if (!end_of_opts and std.mem.eql(u8, a, "--offsets")) {
            show_offsets = true;
        } else if (!end_of_opts and std.mem.eql(u8, a, "--lines")) {
            show_lines = true;
        } else if (!end_of_opts and std.mem.startsWith(u8, a, "-") and a.len > 1) {
            std.debug.print("error: unknown flag for scan: {s}\n", .{a});
            return error.UnknownFlag;
        } else {
            try positional.append(gpa, a);
        }
    }

    if (positional.items.len < 1) {
        std.debug.print("Usage: jrip scan <pattern> [files... | -] [options]\n", .{});
        return error.InvalidArgument;
    }

    const pattern = positional.items[0];
    var files_buf: [1][]const u8 = .{"-"};
    const files: []const []const u8 = if (positional.items.len >= 2)
        positional.items[1..]
    else if (!isStdinTty())
        files_buf[0..]
    else {
        std.debug.print("Usage: jrip scan <pattern> [files... | -] [options]\n", .{});
        return error.InvalidArgument;
    };

    var total_bytes: u64 = 0;
    var total_newlines: u64 = 0;
    var total_matches: u64 = 0;
    var total_ns: u64 = 0;
    var printed: usize = 0;
    var hit_limit = false;
    var last_engine: jrip.Engine = engine;

    for (files) |path| {
        const is_stdin = std.mem.eql(u8, path, "-");
        var stdin_buf: StdinAlignedBuf = .{ .buf = &.{}, .len = 0 };
        var mapped: jrip.MappedFile = undefined;
        var mapped_open = false;
        defer {
            if (is_stdin) stdin_buf.deinit();
            if (mapped_open) mapped.close();
        }

        const buf_data: []const u8 = if (is_stdin) blk: {
            stdin_buf = try readStdinAligned(gpa);
            break :blk stdin_buf.data();
        } else blk: {
            mapped = jrip.MappedFile.open(path, .{ .cold_hint = cold }) catch |err| {
                std.debug.print("error: cannot open '{s}': {s}\n", .{ path, @errorName(err) });
                return err;
            };
            mapped_open = true;
            break :blk mapped.data();
        };
        const mlen: usize = if (is_stdin) stdin_buf.mappedLen() else mapped.mapped_len;
        const display_path: []const u8 = if (is_stdin) "<stdin>" else path;

        var res = try jrip.scanBufferOwned(gpa, buf_data, mlen, .{
            .engine = engine,
            .quote_mode = quote_mode,
            .pattern = pattern,
            .collect_newlines = false,
            .collect_matches = show_offsets or show_lines,
            .gpu_threshold_bytes = gpu_threshold,
        });
        defer res.deinit();

        total_bytes += res.stats.bytes_scanned;
        total_newlines += res.stats.newline_count;
        total_matches += res.stats.match_count;
        total_ns += res.stats.elapsed_ns;
        last_engine = res.stats.engine_used;

        if (show_offsets or show_lines) {
            for (res.match_offsets) |off| {
                if (limit > 0 and printed >= limit) {
                    hit_limit = true;
                    break;
                }
                if (show_lines) {
                    const line = jrip.extractEnclosingLine(buf_data, @intCast(off));
                    if (show_offsets) {
                        try w.print("{s}:{d}: {s}\n", .{ display_path, off, line });
                    } else {
                        try w.print("{s}\n", .{line});
                    }
                } else {
                    try w.print("{s}:{d}\n", .{ display_path, off });
                }
                printed += 1;
            }
        }
    }

    if (hit_limit) {
        std.debug.print("note: output limited to {d} matches (--limit {d}; total={d})\n", .{ printed, limit, total_matches });
    }

    if (!show_offsets and !show_lines) {
        const sec = @as(f64, @floatFromInt(@max(total_ns, 1))) / 1_000_000_000.0;
        const gbps = (@as(f64, @floatFromInt(total_bytes)) / 1_000_000_000.0) / sec;
        try w.print(
            "summary: files={d} bytes={d} lines={d} matches={d} engine={s} elapsed={d:.3}ms throughput={d:.2} GB/s\n",
            .{ files.len, total_bytes, total_newlines, total_matches, last_engine.name(), sec * 1000.0, gbps },
        );
    }
}

fn cmdCount(gpa: std.mem.Allocator, w: *Io.Writer, args: []const []const u8) !void {
    var engine: jrip.Engine = .auto;
    var quote_mode: jrip.QuoteMode = .any;
    var gpu_threshold: usize = jrip.types.default_gpu_threshold_bytes;
    var pattern: []const u8 = "";
    var cold = false;
    var use_batch = false;
    var end_of_opts = false;

    var files: std.ArrayList([]const u8) = .empty;
    defer files.deinit(gpa);

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (!end_of_opts and std.mem.eql(u8, a, "--")) {
            end_of_opts = true;
            continue;
        }
        if (!end_of_opts and isHelp(a)) {
            try printUsage(w);
            return;
        } else if (!end_of_opts and std.mem.eql(u8, a, "--engine")) {
            if (i + 1 >= args.len) {
                std.debug.print("error: --engine requires a value\n", .{});
                return error.MissingOptionValue;
            }
            i += 1;
            engine = jrip.Engine.parse(args[i]) orelse return error.InvalidEngine;
        } else if (!end_of_opts and std.mem.eql(u8, a, "--quote")) {
            if (i + 1 >= args.len) {
                std.debug.print("error: --quote requires a value\n", .{});
                return error.MissingOptionValue;
            }
            i += 1;
            quote_mode = jrip.QuoteMode.parse(args[i]) orelse return error.InvalidQuoteMode;
        } else if (!end_of_opts and std.mem.eql(u8, a, "--gpu-threshold")) {
            if (i + 1 >= args.len) {
                std.debug.print("error: --gpu-threshold requires a value\n", .{});
                return error.MissingOptionValue;
            }
            i += 1;
            gpu_threshold = try std.fmt.parseInt(usize, args[i], 10);
        } else if (!end_of_opts and std.mem.eql(u8, a, "--pattern")) {
            if (i + 1 >= args.len) {
                std.debug.print("error: --pattern requires a value\n", .{});
                return error.MissingOptionValue;
            }
            i += 1;
            pattern = args[i];
        } else if (!end_of_opts and std.mem.eql(u8, a, "--cold")) {
            cold = true;
        } else if (!end_of_opts and std.mem.eql(u8, a, "--batch")) {
            use_batch = true;
        } else if (!end_of_opts and std.mem.startsWith(u8, a, "-") and a.len > 1) {
            std.debug.print("error: unknown flag for count: {s}\n", .{a});
            return error.UnknownFlag;
        } else {
            try files.append(gpa, a);
        }
    }

    if (files.items.len == 0) {
        if (!isStdinTty()) {
            try files.append(gpa, "-");
        } else {
            std.debug.print("Usage: jrip count [files... | -] [--pattern <pat>] [--quote <mode>] [--engine <e>] [--batch]\n", .{});
            return error.InvalidArgument;
        }
    }

    var total_bytes: u64 = 0;
    var total_nl: u64 = 0;
    var total_m: u64 = 0;
    var total_ns: u64 = 0;

    const has_stdin = blk: {
        for (files.items) |p| {
            if (std.mem.eql(u8, p, "-")) break :blk true;
        }
        break :blk false;
    };

    if (use_batch and files.items.len > 1 and !has_stdin) {
        var arena_batch = try jrip.BatchArena.init(gpa, 32 * 1024 * 1024);
        defer arena_batch.deinit();

        for (files.items, 0..) |path, fidx| {
            var mapped = jrip.MappedFile.open(path, .{ .cold_hint = cold }) catch |err| {
                std.debug.print("error: cannot open '{s}': {s}\n", .{ path, @errorName(err) });
                return err;
            };
            defer mapped.close();

            if (mapped.len > arena_batch.capacity() / 2) {
                const st = try jrip.scanBuffer(gpa, mapped.data(), mapped.mapped_len, .{
                    .engine = engine,
                    .quote_mode = quote_mode,
                    .pattern = pattern,
                    .gpu_threshold_bytes = gpu_threshold,
                    .collect_newlines = false,
                    .collect_matches = false,
                }, .{});
                total_bytes += st.bytes_scanned;
                total_nl += st.newline_count;
                total_m += st.match_count;
                total_ns += st.elapsed_ns;
                continue;
            }

            if (!(try arena_batch.tryAppendBytes(fidx, mapped.data()))) {
                const st = try jrip.scanBuffer(gpa, arena_batch.data(), arena_batch.alignedMappedLen(), .{
                    .engine = engine,
                    .quote_mode = quote_mode,
                    .pattern = pattern,
                    .gpu_threshold_bytes = gpu_threshold,
                    .collect_newlines = false,
                    .collect_matches = false,
                }, .{});
                total_bytes += st.bytes_scanned;
                total_nl += st.newline_count;
                total_m += st.match_count;
                total_ns += st.elapsed_ns;
                arena_batch.reset();
                _ = try arena_batch.tryAppendBytes(fidx, mapped.data());
            }
        }
        if (arena_batch.used > 0) {
            const st = try jrip.scanBuffer(gpa, arena_batch.data(), arena_batch.alignedMappedLen(), .{
                .engine = engine,
                .quote_mode = quote_mode,
                .pattern = pattern,
                .gpu_threshold_bytes = gpu_threshold,
                .collect_newlines = false,
                .collect_matches = false,
            }, .{});
            total_bytes += st.bytes_scanned;
            total_nl += st.newline_count;
            total_m += st.match_count;
            total_ns += st.elapsed_ns;
        }
    } else {
        for (files.items) |path| {
            const is_stdin = std.mem.eql(u8, path, "-");
            var stdin_buf: StdinAlignedBuf = .{ .buf = &.{}, .len = 0 };
            var mapped: jrip.MappedFile = undefined;
            var mapped_open = false;
            defer {
                if (is_stdin) stdin_buf.deinit();
                if (mapped_open) mapped.close();
            }

            const buf_data: []const u8 = if (is_stdin) blk: {
                stdin_buf = try readStdinAligned(gpa);
                break :blk stdin_buf.data();
            } else blk: {
                mapped = jrip.MappedFile.open(path, .{ .cold_hint = cold }) catch |err| {
                    std.debug.print("error: cannot open '{s}': {s}\n", .{ path, @errorName(err) });
                    return err;
                };
                mapped_open = true;
                break :blk mapped.data();
            };
            const mlen: usize = if (is_stdin) stdin_buf.mappedLen() else mapped.mapped_len;

            const st = try jrip.scanBuffer(gpa, buf_data, mlen, .{
                .engine = engine,
                .quote_mode = quote_mode,
                .pattern = pattern,
                .gpu_threshold_bytes = gpu_threshold,
                .collect_newlines = false,
                .collect_matches = false,
            }, .{});
            total_bytes += st.bytes_scanned;
            total_nl += st.newline_count;
            total_m += st.match_count;
            total_ns += st.elapsed_ns;
        }
    }

    const sec = @as(f64, @floatFromInt(@max(total_ns, 1))) / 1_000_000_000.0;
    const gbps = (@as(f64, @floatFromInt(total_bytes)) / 1_000_000_000.0) / sec;
    try w.print(
        "files={d} bytes={d} newlines={d} matches={d} elapsed={d:.3}ms throughput={d:.2} GB/s\n",
        .{ files.items.len, total_bytes, total_nl, total_m, sec * 1000.0, gbps },
    );
}

const EngineBenchRow = struct {
    engine: jrip.Engine,
    bytes: u64,
    newlines: u64,
    matches: u64,
    p50_ns: u64,
    p99_ns: u64,
    min_ns: u64,
    gpu_p50_ns: u64,
    verified: bool,
    used_zero_copy: bool = false,
};

fn percentile(sorted_ns: []const u64, p: f64) u64 {
    if (sorted_ns.len == 0) return 0;
    const idx_f = @floor((@as(f64, @floatFromInt(sorted_ns.len - 1))) * p);
    const idx: usize = @intFromFloat(@max(0.0, idx_f));
    return sorted_ns[@min(idx, sorted_ns.len - 1)];
}

fn cmdBench(gpa: std.mem.Allocator, w: *Io.Writer, args: []const []const u8) !void {
    var pattern: []const u8 = "\"input_tokens\"";
    var patterns_csv: ?[]const u8 = null;
    var quote_mode: jrip.QuoteMode = .any;
    var index_mode = false;
    var include_scalars = false;
    var iters: usize = 10;
    var warmup: usize = 2;
    var cold = false;
    var collect_nl = false;
    var markdown = false;

    var files: std.ArrayList([]const u8) = .empty;
    defer files.deinit(gpa);

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (isHelp(a)) {
            try printUsage(w);
            return;
        } else if (std.mem.eql(u8, a, "--pattern")) {
            if (i + 1 >= args.len) {
                std.debug.print("error: --pattern requires a value\n", .{});
                return error.MissingOptionValue;
            }
            i += 1;
            pattern = args[i];
        } else if (std.mem.eql(u8, a, "--patterns")) {
            if (i + 1 >= args.len) {
                std.debug.print("error: --patterns requires a value\n", .{});
                return error.MissingOptionValue;
            }
            i += 1;
            patterns_csv = args[i];
        } else if (std.mem.eql(u8, a, "--quote")) {
            if (i + 1 >= args.len) {
                std.debug.print("error: --quote requires a value\n", .{});
                return error.MissingOptionValue;
            }
            i += 1;
            quote_mode = jrip.QuoteMode.parse(args[i]) orelse return error.InvalidQuoteMode;
        } else if (std.mem.eql(u8, a, "--iters")) {
            if (i + 1 >= args.len) {
                std.debug.print("error: --iters requires a value\n", .{});
                return error.MissingOptionValue;
            }
            i += 1;
            const parsed = try std.fmt.parseInt(usize, args[i], 10);
            if (parsed < 1) {
                std.debug.print("error: --iters must be >= 1\n", .{});
                return error.InvalidArgument;
            }
            iters = parsed;
        } else if (std.mem.eql(u8, a, "--warmup")) {
            if (i + 1 >= args.len) {
                std.debug.print("error: --warmup requires a value\n", .{});
                return error.MissingOptionValue;
            }
            i += 1;
            warmup = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--cold")) {
            cold = true;
        } else if (std.mem.eql(u8, a, "--collect-newlines")) {
            collect_nl = true;
        } else if (std.mem.eql(u8, a, "--index")) {
            index_mode = true;
        } else if (std.mem.eql(u8, a, "--scalars")) {
            include_scalars = true;
        } else if (std.mem.eql(u8, a, "--markdown")) {
            markdown = true;
        } else if (std.mem.startsWith(u8, a, "-")) {
            std.debug.print("error: unknown flag for bench: {s}\n", .{a});
            return error.UnknownFlag;
        } else {
            try files.append(gpa, a);
        }
    }

    if (files.items.len == 0) {
        std.debug.print("Usage: jrip bench <files...> [--pattern <pat>] [--patterns <p1,p2,...>] [--index] [--quote <mode>] [--iters N] [--cold] [--markdown]\n", .{});
        return error.InvalidArgument;
    }

    if (index_mode) {
        try cmdBenchStage1(gpa, w, files.items, include_scalars, collect_nl, iters, warmup, cold, markdown);
        return;
    }

    if (patterns_csv) |csv| {
        try cmdBenchMulti(gpa, w, files.items, csv, quote_mode, iters, warmup, cold, collect_nl, markdown);
        return;
    }

    // Build engine list for this hardware platform
    var engines: std.ArrayList(jrip.Engine) = .empty;
    defer engines.deinit(gpa);
    try engines.append(gpa, .scalar);
    try engines.append(gpa, .simd);
    if (jrip.simd.hasHardwareNeon()) {
        try engines.append(gpa, .neon);
        try engines.append(gpa, .neon_mt);
    }
    if (jrip.metal.isAvailable()) {
        try engines.append(gpa, .metal);
    }

    // In HOT mode, keep mappings resident across warmup and iterations so Metal's
    // persistent zero-copy MTLBuffer cache stays hot (modeling resident/multi-query scans).
    var hot_files: std.ArrayList(jrip.MappedFile) = .empty;
    defer {
        for (hot_files.items) |*mf| mf.close();
        hot_files.deinit(gpa);
    }

    // Measure total bytes across input files
    var total_bytes: u64 = 0;
    for (files.items) |p| {
        var mf = try jrip.MappedFile.open(p, .{ .cold_hint = cold });
        total_bytes += mf.len;
        if (!cold) {
            _ = mf.warmPages();
            try hot_files.append(gpa, mf);
        } else {
            mf.close();
        }
    }

    // Allocate reusable output buffers once so benchmark measures pure scan throughput
    const nl_cap: usize = if (collect_nl) @max(@as(usize, @intCast(total_bytes / 16)), 65536) else 0;
    const m_cap: usize = @max(@as(usize, @intCast(total_bytes / 64)), 65536);
    const nl_buf: []u64 = if (nl_cap > 0) try gpa.alloc(u64, nl_cap) else &.{};
    defer if (nl_cap > 0) gpa.free(nl_buf);
    const m_buf = try gpa.alloc(u64, m_cap);
    defer gpa.free(m_buf);

    var ref_nl: u64 = 0;
    var ref_m: u64 = 0;
    var ref_first_hash: u64 = 0;

    var rows: std.ArrayList(EngineBenchRow) = .empty;
    defer rows.deinit(gpa);

    const times = try gpa.alloc(u64, iters);
    defer gpa.free(times);
    const gpu_times = try gpa.alloc(u64, iters);
    defer gpa.free(gpu_times);

    for (engines.items) |eng| {
        const opts = jrip.ScanOptions{
            .engine = eng,
            .quote_mode = quote_mode,
            .pattern = pattern,
            .collect_newlines = collect_nl,
            .collect_matches = pattern.len > 0,
            .sort_gpu_offsets = true,
        };

        // Warmup (for hot mode only; also warms Metal command queue / shaders / buffer cache)
        if (!cold) {
            for (0..warmup) |_| {
                for (hot_files.items) |mf| {
                    _ = try jrip.scanBuffer(gpa, mf.data(), mf.mapped_len, opts, .{
                        .newline_offsets = nl_buf,
                        .match_offsets = m_buf,
                    });
                }
            }
        }

        var last_nl: u64 = 0;
        var last_m: u64 = 0;
        var last_hash: u64 = 0;
        var last_zc: bool = false;

        for (0..iters) |it| {
            var iter_ns: u64 = 0;
            var iter_gpu_ns: u64 = 0;
            last_nl = 0;
            last_m = 0;
            last_zc = (files.items.len > 0);
            var hasher = std.hash.Wyhash.init(0);

            if (!cold) {
                for (hot_files.items) |mf| {
                    const st = try jrip.scanBuffer(gpa, mf.data(), mf.mapped_len, opts, .{
                        .newline_offsets = nl_buf,
                        .match_offsets = m_buf,
                    });
                    iter_ns += st.elapsed_ns;
                    iter_gpu_ns += st.gpu_kernel_ns;
                    last_nl += st.newline_count;
                    last_m += st.match_count;
                    last_zc = last_zc and st.used_zero_copy;

                    const mw: usize = @intCast(@min(st.matches_written, m_buf.len));
                    hasher.update(std.mem.sliceAsBytes(m_buf[0..mw]));
                    if (collect_nl) {
                        const nlw: usize = @intCast(@min(st.newlines_written, nl_buf.len));
                        hasher.update(std.mem.sliceAsBytes(nl_buf[0..nlw]));
                    }
                }
            } else {
                for (files.items) |p| {
                    jrip.mmap.dropFilePageCache(p);
                    const t0 = jrip.nowNs();
                    var mf = try jrip.MappedFile.open(p, .{ .cold_hint = true });
                    defer mf.close();

                    const st = try jrip.scanBuffer(gpa, mf.data(), mf.mapped_len, opts, .{
                        .newline_offsets = nl_buf,
                        .match_offsets = m_buf,
                    });
                    const t1 = jrip.nowNs();

                    // In cold mode, include mmap+fault+scan wall time
                    iter_ns += if (t1 >= t0) t1 - t0 else 0;
                    iter_gpu_ns += st.gpu_kernel_ns;
                    last_nl += st.newline_count;
                    last_m += st.match_count;
                    last_zc = last_zc and st.used_zero_copy;

                    const mw: usize = @intCast(@min(st.matches_written, m_buf.len));
                    hasher.update(std.mem.sliceAsBytes(m_buf[0..mw]));
                    if (collect_nl) {
                        const nlw: usize = @intCast(@min(st.newlines_written, nl_buf.len));
                        hasher.update(std.mem.sliceAsBytes(nl_buf[0..nlw]));
                    }
                }
            }
            last_hash = hasher.final();
            times[it] = iter_ns;
            gpu_times[it] = iter_gpu_ns;
        }

        std.mem.sort(u64, times, {}, std.sort.asc(u64));
        std.mem.sort(u64, gpu_times, {}, std.sort.asc(u64));

        if (eng == .scalar) {
            ref_nl = last_nl;
            ref_m = last_m;
            ref_first_hash = last_hash;
        }

        try rows.append(gpa, .{
            .engine = eng,
            .bytes = total_bytes,
            .newlines = last_nl,
            .matches = last_m,
            .p50_ns = percentile(times, 0.50),
            .p99_ns = percentile(times, 0.99),
            .min_ns = times[0],
            .gpu_p50_ns = percentile(gpu_times, 0.50),
            .verified = (last_nl == ref_nl and last_m == ref_m and last_hash == ref_first_hash),
            .used_zero_copy = (eng == .metal and last_zc),
        });
    }

    const mode_label = if (cold) "COLD-MAPPING (warm UBC soft-faults unless purged)" else "HOT (OS Page Cache / Unified Memory)";
    if (markdown) {
        try w.print("### jrip Benchmark — {s}\n", .{mode_label});
        try w.print("- Corpus: `{d}` file(s), `{d:.2} MiB` (`{d}` bytes), pattern=`{s}`, quote=`{s}`, iters=`{d}`\n", .{
            files.items.len,
            @as(f64, @floatFromInt(total_bytes)) / (1024.0 * 1024.0),
            total_bytes,
            pattern,
            @tagName(quote_mode),
            iters,
        });
        try w.print("- Hardware: `{s}-{s}`, page=`{d}B`, Metal=`{s}`\n\n", .{
            @tagName(builtin.cpu.arch),
            @tagName(builtin.os.tag),
            jrip.mmap.hostPageSize(),
            jrip.metal.deviceName(),
        });
        try w.writeAll("| Engine | Throughput (GB/s, p50) | Peak (GB/s, min) | p50 (ms) | p99 (ms) | GPU Kernel p50 (ms) | Lines | Matches | Verify |\n");
        try w.writeAll("|---|---:|---:|---:|---:|---:|---:|---:|---|\n");
        for (rows.items) |r| {
            const p50_s = @as(f64, @floatFromInt(@max(r.p50_ns, 1))) / 1e9;
            const min_s = @as(f64, @floatFromInt(@max(r.min_ns, 1))) / 1e9;
            const p99_ms = @as(f64, @floatFromInt(r.p99_ns)) / 1e6;
            const gpu_ms = @as(f64, @floatFromInt(r.gpu_p50_ns)) / 1e6;
            var gpu_buf: [24]u8 = undefined;
            const gpu_str = if (r.engine == .metal)
                try std.fmt.bufPrint(&gpu_buf, "{d:.3}", .{gpu_ms})
            else
                "-";
            const gbps_p50 = (@as(f64, @floatFromInt(r.bytes)) / 1e9) / p50_s;
            const gbps_min = (@as(f64, @floatFromInt(r.bytes)) / 1e9) / min_s;
            const verify_label = if (!r.verified)
                "MISMATCH"
            else if (r.engine == .metal)
                (if (r.used_zero_copy) "PASS(zc)" else "PASS(cp)")
            else
                "PASS";
            try w.print("| `{s}` | {d:.2} | {d:.2} | {d:.3} | {d:.3} | {s} | {d} | {d} | {s} |\n", .{
                r.engine.name(),
                gbps_p50,
                gbps_min,
                p50_s * 1000.0,
                p99_ms,
                gpu_str,
                r.newlines,
                r.matches,
                verify_label,
            });
        }
    } else {
        try w.print("Mode: {s} | Files: {d} | Size: {d:.2} MiB | Pattern: {s} | Quote: {s} | Iters: {d}\n", .{
            mode_label,
            files.items.len,
            @as(f64, @floatFromInt(total_bytes)) / (1024.0 * 1024.0),
            pattern,
            @tagName(quote_mode),
            iters,
        });
        try w.writeAll("-----------------------------------------------------------------------------------------------------\n");
        try w.writeAll("Engine   |  p50 GB/s | Peak GB/s |   p50 ms |   p99 ms | GPU-only ms |    Lines |  Matches | Verify\n");
        try w.writeAll("-----------------------------------------------------------------------------------------------------\n");
        for (rows.items) |r| {
            const p50_s = @as(f64, @floatFromInt(@max(r.p50_ns, 1))) / 1e9;
            const min_s = @as(f64, @floatFromInt(@max(r.min_ns, 1))) / 1e9;
            const p99_ms = @as(f64, @floatFromInt(r.p99_ns)) / 1e6;
            const gpu_ms = @as(f64, @floatFromInt(r.gpu_p50_ns)) / 1e6;
            var gpu_buf: [24]u8 = undefined;
            const gpu_str = if (r.engine == .metal)
                try std.fmt.bufPrint(&gpu_buf, "{d:.3}", .{gpu_ms})
            else
                "-";
            const gbps_p50 = (@as(f64, @floatFromInt(r.bytes)) / 1e9) / p50_s;
            const gbps_min = (@as(f64, @floatFromInt(r.bytes)) / 1e9) / min_s;
            const verify_label = if (!r.verified)
                "MISMATCH"
            else if (r.engine == .metal)
                (if (r.used_zero_copy) "PASS(zc)" else "PASS(cp)")
            else
                "PASS";
            try w.print("{s:<8} | {d:>9.2} | {d:>9.2} | {d:>8.3} | {d:>8.3} | {s:>11} | {d:>8} | {d:>8} | {s}\n", .{
                r.engine.name(),
                gbps_p50,
                gbps_min,
                p50_s * 1000.0,
                p99_ms,
                gpu_str,
                r.newlines,
                r.matches,
                verify_label,
            });
        }
    }
}

/// Benchmarks single-pass multi-pattern scanning (up to 32 comma-separated rules).
fn cmdBenchMulti(
    gpa: std.mem.Allocator,
    w: *Io.Writer,
    file_paths: []const []const u8,
    csv: []const u8,
    quote_mode: jrip.QuoteMode,
    iters: usize,
    warmup: usize,
    cold: bool,
    collect_nl: bool,
    markdown: bool,
) !void {
    var pats: std.ArrayList([]const u8) = .empty;
    defer pats.deinit(gpa);
    var it_tok = std.mem.splitScalar(u8, csv, ',');
    while (it_tok.next()) |tok| {
        if (tok.len > 0) {
            if (pats.items.len >= jrip.types.max_multi_patterns) {
                return error.TooManyPatterns;
            }
            try pats.append(gpa, tok);
        }
    }
    if (pats.items.len == 0) return error.EmptyPatternList;

    var engines: std.ArrayList(jrip.Engine) = .empty;
    defer engines.deinit(gpa);
    try engines.append(gpa, .scalar);
    if (jrip.simd.hasHardwareNeon()) {
        try engines.append(gpa, .neon);
        try engines.append(gpa, .neon_mt);
    }
    if (quote_mode == .any and jrip.metal.isAvailable()) {
        try engines.append(gpa, .metal);
    }

    var hot_files: std.ArrayList(jrip.MappedFile) = .empty;
    defer {
        for (hot_files.items) |*mf| mf.close();
        hot_files.deinit(gpa);
    }
    var total_bytes: u64 = 0;
    for (file_paths) |p| {
        var mf = try jrip.MappedFile.open(p, .{ .cold_hint = cold });
        total_bytes += mf.len;
        if (!cold) {
            _ = mf.warmPages();
            try hot_files.append(gpa, mf);
        } else {
            mf.close();
        }
    }

    const nl_cap: usize = if (collect_nl) @max(@as(usize, @intCast(total_bytes / 16)), 65536) else 0;
    const m_cap: usize = @max(@as(usize, @intCast(total_bytes / 64)), 65536);
    const nl_buf: []u64 = if (nl_cap > 0) try gpa.alloc(u64, nl_cap) else &.{};
    defer if (nl_cap > 0) gpa.free(nl_buf);
    const m_buf = try gpa.alloc(jrip.MultiMatch, m_cap);
    defer gpa.free(m_buf);
    const counts_buf = try gpa.alloc(u64, pats.items.len);
    defer gpa.free(counts_buf);
    const ref_counts = try gpa.alloc(u64, pats.items.len);
    defer gpa.free(ref_counts);

    var ref_nl: u64 = 0;
    var ref_m: u64 = 0;
    var ref_hash: u64 = 0;

    var rows: std.ArrayList(EngineBenchRow) = .empty;
    defer rows.deinit(gpa);
    const times = try gpa.alloc(u64, iters);
    defer gpa.free(times);
    const gpu_times = try gpa.alloc(u64, iters);
    defer gpa.free(gpu_times);

    for (engines.items) |eng| {
        const opts = jrip.MultiScanOptions{
            .engine = eng,
            .quote_mode = quote_mode,
            .patterns = pats.items,
            .collect_newlines = collect_nl,
            .collect_matches = true,
            .sort_gpu_offsets = true,
        };
        if (!cold) {
            for (0..warmup) |_| {
                for (hot_files.items) |mf| {
                    _ = try jrip.scanMulti(mf.data(), mf.mapped_len, opts, .{
                        .newline_offsets = nl_buf,
                        .matches = m_buf,
                        .pattern_counts = counts_buf,
                    });
                }
            }
        }

        var last_nl: u64 = 0;
        var last_m: u64 = 0;
        var last_hash: u64 = 0;
        var last_zc = false;
        var counts_ok = true;

        for (0..iters) |it| {
            var iter_ns: u64 = 0;
            var iter_gpu_ns: u64 = 0;
            last_nl = 0;
            last_m = 0;
            last_zc = (file_paths.len > 0);
            var hasher = std.hash.Wyhash.init(0);
            @memset(counts_buf, 0);

            if (!cold) {
                for (hot_files.items) |mf| {
                    var per_counts: [jrip.types.max_multi_patterns]u64 = @splat(0);
                    const st = try jrip.scanMulti(mf.data(), mf.mapped_len, opts, .{
                        .newline_offsets = nl_buf,
                        .matches = m_buf,
                        .pattern_counts = per_counts[0..pats.items.len],
                    });
                    iter_ns += st.elapsed_ns;
                    iter_gpu_ns += st.gpu_kernel_ns;
                    last_nl += st.newline_count;
                    last_m += st.match_count;
                    last_zc = last_zc and st.used_zero_copy;
                    for (0..pats.items.len) |p| counts_buf[p] += per_counts[p];
                    const mw: usize = @intCast(@min(st.matches_written, m_buf.len));
                    hasher.update(std.mem.sliceAsBytes(m_buf[0..mw]));
                    if (collect_nl) {
                        const nlw: usize = @intCast(@min(st.newlines_written, nl_buf.len));
                        hasher.update(std.mem.sliceAsBytes(nl_buf[0..nlw]));
                    }
                }
            } else {
                for (file_paths) |p| {
                    jrip.mmap.dropFilePageCache(p);
                    const t0 = jrip.nowNs();
                    var mf = try jrip.MappedFile.open(p, .{ .cold_hint = true });
                    defer mf.close();
                    var per_counts: [jrip.types.max_multi_patterns]u64 = @splat(0);
                    const st = try jrip.scanMulti(mf.data(), mf.mapped_len, opts, .{
                        .newline_offsets = nl_buf,
                        .matches = m_buf,
                        .pattern_counts = per_counts[0..pats.items.len],
                    });
                    const t1 = jrip.nowNs();
                    iter_ns += if (t1 >= t0) t1 - t0 else 0;
                    iter_gpu_ns += st.gpu_kernel_ns;
                    last_nl += st.newline_count;
                    last_m += st.match_count;
                    last_zc = last_zc and st.used_zero_copy;
                    for (0..pats.items.len) |idx| counts_buf[idx] += per_counts[idx];
                    const mw: usize = @intCast(@min(st.matches_written, m_buf.len));
                    hasher.update(std.mem.sliceAsBytes(m_buf[0..mw]));
                    if (collect_nl) {
                        const nlw: usize = @intCast(@min(st.newlines_written, nl_buf.len));
                        hasher.update(std.mem.sliceAsBytes(nl_buf[0..nlw]));
                    }
                }
            }
            last_hash = hasher.final();
            times[it] = iter_ns;
            gpu_times[it] = iter_gpu_ns;
        }
        std.mem.sort(u64, times, {}, std.sort.asc(u64));
        std.mem.sort(u64, gpu_times, {}, std.sort.asc(u64));
        if (eng == .scalar) {
            ref_nl = last_nl;
            ref_m = last_m;
            ref_hash = last_hash;
            @memcpy(ref_counts, counts_buf);
        } else {
            counts_ok = std.mem.eql(u64, ref_counts, counts_buf);
        }
        try rows.append(gpa, .{
            .engine = eng,
            .bytes = total_bytes,
            .newlines = last_nl,
            .matches = last_m,
            .p50_ns = percentile(times, 0.50),
            .p99_ns = percentile(times, 0.99),
            .min_ns = times[0],
            .gpu_p50_ns = percentile(gpu_times, 0.50),
            .verified = (last_nl == ref_nl and last_m == ref_m and last_hash == ref_hash and counts_ok),
            .used_zero_copy = (eng == .metal and last_zc),
        });
    }

    const mode_label = if (cold) "COLD-MAPPING (warm UBC soft-faults unless purged)" else "HOT (OS Page Cache / Unified Memory)";
    if (!markdown) {
        try w.print("Multi-Pattern Mode: {s} | Patterns: {d} | Size: {d:.2} MiB | Quote: {s} | Iters: {d}\n", .{
            mode_label,
            pats.items.len,
            @as(f64, @floatFromInt(total_bytes)) / (1024.0 * 1024.0),
            @tagName(quote_mode),
            iters,
        });
        try w.writeAll("-----------------------------------------------------------------------------------------------------\n");
        try w.writeAll("Engine   |  p50 GB/s | Peak GB/s |   p50 ms |   p99 ms | GPU-only ms |    Lines |  Matches | Verify\n");
        try w.writeAll("-----------------------------------------------------------------------------------------------------\n");
        for (rows.items) |r| {
            const p50_s = @as(f64, @floatFromInt(@max(r.p50_ns, 1))) / 1e9;
            const min_s = @as(f64, @floatFromInt(@max(r.min_ns, 1))) / 1e9;
            const p99_ms = @as(f64, @floatFromInt(r.p99_ns)) / 1e6;
            const gpu_ms = @as(f64, @floatFromInt(r.gpu_p50_ns)) / 1e6;
            var gpu_buf: [24]u8 = undefined;
            const gpu_str = if (r.engine == .metal)
                try std.fmt.bufPrint(&gpu_buf, "{d:.3}", .{gpu_ms})
            else
                "-";
            const gbps_p50 = (@as(f64, @floatFromInt(r.bytes)) / 1e9) / p50_s;
            const gbps_min = (@as(f64, @floatFromInt(r.bytes)) / 1e9) / min_s;
            const verify_label = if (!r.verified)
                "MISMATCH"
            else if (r.engine == .metal)
                (if (r.used_zero_copy) "PASS(zc)" else "PASS(cp)")
            else
                "PASS";
            try w.print("{s:<8} | {d:>9.2} | {d:>9.2} | {d:>8.3} | {d:>8.3} | {s:>11} | {d:>8} | {d:>8} | {s}\n", .{
                r.engine.name(), gbps_p50, gbps_min, p50_s * 1000.0, p99_ms, gpu_str, r.newlines, r.matches, verify_label,
            });
        }
    } else {
        try w.print("### jrip Multi-Pattern ({d} patterns, quote=`{s}`)\n", .{ pats.items.len, @tagName(quote_mode) });
        try w.writeAll("| Engine | p50 GB/s | Peak GB/s | p50 ms | GPU ms | Lines | Matches | Verify |\n|---|---:|---:|---:|---:|---:|---:|---|\n");
        for (rows.items) |r| {
            const p50_s = @as(f64, @floatFromInt(@max(r.p50_ns, 1))) / 1e9;
            const min_s = @as(f64, @floatFromInt(@max(r.min_ns, 1))) / 1e9;
            const gpu_ms = @as(f64, @floatFromInt(r.gpu_p50_ns)) / 1e6;
            var gpu_buf: [24]u8 = undefined;
            const gpu_str = if (r.engine == .metal)
                try std.fmt.bufPrint(&gpu_buf, "{d:.3}", .{gpu_ms})
            else
                "-";
            const gbps_p50 = (@as(f64, @floatFromInt(r.bytes)) / 1e9) / p50_s;
            const gbps_min = (@as(f64, @floatFromInt(r.bytes)) / 1e9) / min_s;
            const verify_label = if (!r.verified)
                "MISMATCH"
            else if (r.engine == .metal)
                (if (r.used_zero_copy) "PASS(zc)" else "PASS(cp)")
            else
                "PASS";
            try w.print("| `{s}` | {d:.2} | {d:.2} | {d:.3} | {s} | {d} | {d} | {s} |\n", .{
                r.engine.name(), gbps_p50, gbps_min, p50_s * 1000.0, gpu_str, r.newlines, r.matches, verify_label,
            });
        }
    }
}

/// Benchmarks the JSONL Stage 1 structural indexer (with or without scalar starts).
fn cmdBenchStage1(
    gpa: std.mem.Allocator,
    w: *Io.Writer,
    file_paths: []const []const u8,
    include_scalars: bool,
    collect_offsets: bool,
    iters: usize,
    warmup: usize,
    cold: bool,
    markdown: bool,
) !void {
    var engines: std.ArrayList(jrip.Engine) = .empty;
    defer engines.deinit(gpa);
    try engines.append(gpa, .scalar);
    if (jrip.simd.hasHardwareNeon()) {
        try engines.append(gpa, .neon);
        try engines.append(gpa, .neon_mt);
    }

    var hot_files: std.ArrayList(jrip.MappedFile) = .empty;
    defer {
        for (hot_files.items) |*mf| mf.close();
        hot_files.deinit(gpa);
    }
    var total_bytes: u64 = 0;
    for (file_paths) |p| {
        var mf = try jrip.MappedFile.open(p, .{ .cold_hint = cold });
        total_bytes += mf.len;
        if (!cold) {
            _ = mf.warmPages();
            try hot_files.append(gpa, mf);
        } else {
            mf.close();
        }
    }

    const s_cap: usize = if (collect_offsets) @max(@as(usize, @intCast(total_bytes / 4)), 65536) else 0;
    const nl_cap: usize = if (collect_offsets) @max(@as(usize, @intCast(total_bytes / 16)), 16384) else 0;
    const s_buf: []u64 = if (s_cap > 0) try gpa.alloc(u64, s_cap) else &.{};
    defer if (s_cap > 0) gpa.free(s_buf);
    const nl_buf: []u64 = if (nl_cap > 0) try gpa.alloc(u64, nl_cap) else &.{};
    defer if (nl_cap > 0) gpa.free(nl_buf);

    var ref_nl: u64 = 0;
    var ref_s: u64 = 0;
    var ref_hash: u64 = 0;

    var rows: std.ArrayList(EngineBenchRow) = .empty;
    defer rows.deinit(gpa);
    const times = try gpa.alloc(u64, iters);
    defer gpa.free(times);

    for (engines.items) |eng| {
        const opts = jrip.Stage1Options{
            .engine = eng,
            .include_scalars = include_scalars,
            .collect_offsets = collect_offsets,
        };
        if (!cold) {
            for (0..warmup) |_| {
                for (hot_files.items) |mf| {
                    _ = jrip.indexStage1(mf.data(), opts, .{
                        .structural_offsets = s_buf,
                        .newline_offsets = nl_buf,
                    });
                }
            }
        }

        var last_nl: u64 = 0;
        var last_s: u64 = 0;
        var last_hash: u64 = 0;
        for (0..iters) |it| {
            var iter_ns: u64 = 0;
            last_nl = 0;
            last_s = 0;
            var hasher = std.hash.Wyhash.init(0);
            if (!cold) {
                for (hot_files.items) |mf| {
                    const st = jrip.indexStage1(mf.data(), opts, .{
                        .structural_offsets = s_buf,
                        .newline_offsets = nl_buf,
                    });
                    iter_ns += st.elapsed_ns;
                    last_nl += st.newline_count;
                    last_s += st.structural_count;
                    const sw: usize = @intCast(@min(st.structurals_written, s_buf.len));
                    hasher.update(std.mem.sliceAsBytes(s_buf[0..sw]));
                    if (collect_offsets) {
                        const nlw: usize = @intCast(@min(st.newlines_written, nl_buf.len));
                        hasher.update(std.mem.sliceAsBytes(nl_buf[0..nlw]));
                    }
                }
            } else {
                for (file_paths) |p| {
                    jrip.mmap.dropFilePageCache(p);
                    const t0 = jrip.nowNs();
                    var mf = try jrip.MappedFile.open(p, .{ .cold_hint = true });
                    defer mf.close();
                    const st = jrip.indexStage1(mf.data(), opts, .{
                        .structural_offsets = s_buf,
                        .newline_offsets = nl_buf,
                    });
                    const t1 = jrip.nowNs();
                    iter_ns += if (t1 >= t0) t1 - t0 else 0;
                    last_nl += st.newline_count;
                    last_s += st.structural_count;
                    const sw: usize = @intCast(@min(st.structurals_written, s_buf.len));
                    hasher.update(std.mem.sliceAsBytes(s_buf[0..sw]));
                    if (collect_offsets) {
                        const nlw: usize = @intCast(@min(st.newlines_written, nl_buf.len));
                        hasher.update(std.mem.sliceAsBytes(nl_buf[0..nlw]));
                    }
                }
            }
            last_hash = hasher.final();
            times[it] = iter_ns;
        }
        std.mem.sort(u64, times, {}, std.sort.asc(u64));
        if (eng == .scalar) {
            ref_nl = last_nl;
            ref_s = last_s;
            ref_hash = last_hash;
        }
        try rows.append(gpa, .{
            .engine = eng,
            .bytes = total_bytes,
            .newlines = last_nl,
            .matches = last_s,
            .p50_ns = percentile(times, 0.50),
            .p99_ns = percentile(times, 0.99),
            .min_ns = times[0],
            .gpu_p50_ns = 0,
            .verified = (last_nl == ref_nl and last_s == ref_s and last_hash == ref_hash),
        });
    }

    const mode_label = if (cold) "COLD" else "HOT";
    if (!markdown) {
        try w.print("Stage 1 Structural Index ({s}) | Size: {d:.2} MiB | Scalars: {s} | Offsets: {s} | Iters: {d}\n", .{
            mode_label,
            @as(f64, @floatFromInt(total_bytes)) / (1024.0 * 1024.0),
            if (include_scalars) "yes" else "no",
            if (collect_offsets) "yes" else "no",
            iters,
        });
        try w.writeAll("-----------------------------------------------------------------------------------------------------\n");
        try w.writeAll("Engine   |  p50 GB/s | Peak GB/s |   p50 ms |   p99 ms |    Lines |  Tokens  | Verify\n");
        try w.writeAll("-----------------------------------------------------------------------------------------------------\n");
        for (rows.items) |r| {
            const p50_s = @as(f64, @floatFromInt(@max(r.p50_ns, 1))) / 1e9;
            const min_s = @as(f64, @floatFromInt(@max(r.min_ns, 1))) / 1e9;
            const p99_ms = @as(f64, @floatFromInt(r.p99_ns)) / 1e6;
            const gbps_p50 = (@as(f64, @floatFromInt(r.bytes)) / 1e9) / p50_s;
            const gbps_min = (@as(f64, @floatFromInt(r.bytes)) / 1e9) / min_s;
            try w.print("{s:<8} | {d:>9.2} | {d:>9.2} | {d:>8.3} | {d:>8.3} | {d:>8} | {d:>8} | {s}\n", .{
                r.engine.name(), gbps_p50, gbps_min, p50_s * 1000.0, p99_ms, r.newlines, r.matches, if (r.verified) "PASS" else "MISMATCH",
            });
        }
    } else {
        try w.print("### jrip Stage 1 Index ({s}, scalars=`{s}`, offsets=`{s}`)\n", .{
            mode_label,
            if (include_scalars) "yes" else "no",
            if (collect_offsets) "yes" else "no",
        });
        try w.writeAll("| Engine | p50 GB/s | Peak GB/s | p50 ms | Lines | Tokens | Verify |\n|---|---:|---:|---:|---:|---:|---|\n");
        for (rows.items) |r| {
            const p50_s = @as(f64, @floatFromInt(@max(r.p50_ns, 1))) / 1e9;
            const min_s = @as(f64, @floatFromInt(@max(r.min_ns, 1))) / 1e9;
            const gbps_p50 = (@as(f64, @floatFromInt(r.bytes)) / 1e9) / p50_s;
            const gbps_min = (@as(f64, @floatFromInt(r.bytes)) / 1e9) / min_s;
            try w.print("| `{s}` | {d:.2} | {d:.2} | {d:.3} | {d} | {d} | {s} |\n", .{
                r.engine.name(), gbps_p50, gbps_min, p50_s * 1000.0, r.newlines, r.matches, if (r.verified) "PASS" else "MISMATCH",
            });
        }
    }
}

/// Generates a realistic skewed-line-length, high-escape-density Agent JSONL test file.
fn cmdGen(gpa: std.mem.Allocator, io: Io, w: *Io.Writer, args: []const []const u8) !void {
    if (args.len == 0) {
        std.debug.print("Usage: jrip gen --out <path> [--size-mb <N>]\n", .{});
        return error.InvalidArgument;
    }

    var out_path: ?[]const u8 = null;
    var size_mb: usize = 16;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (isHelp(a)) {
            try w.writeAll("Usage: jrip gen --out <path> [--size-mb <N>]\n\nGenerates a synthetic skewed-line-length Agent JSONL corpus.\n");
            return;
        } else if (std.mem.eql(u8, a, "--out")) {
            if (i + 1 >= args.len) {
                std.debug.print("error: --out requires a value\n", .{});
                return error.MissingOptionValue;
            }
            i += 1;
            out_path = args[i];
        } else if (std.mem.eql(u8, a, "--size-mb")) {
            if (i + 1 >= args.len) {
                std.debug.print("error: --size-mb requires a value\n", .{});
                return error.MissingOptionValue;
            }
            i += 1;
            const parsed = try std.fmt.parseInt(usize, args[i], 10);
            if (parsed < 1) {
                std.debug.print("error: --size-mb must be >= 1\n", .{});
                return error.InvalidArgument;
            }
            size_mb = parsed;
        } else {
            std.debug.print("error: unknown argument for gen: {s}\n", .{a});
            return error.UnknownFlag;
        }
    }

    const path = out_path orelse "synthetic_agent.jsonl";
    const target_bytes: usize = size_mb * 1024 * 1024;
    var file = try Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);

    var file_buf: [256 * 1024]u8 = undefined;
    var fw: Io.File.Writer = .init(file, io, &file_buf);
    const out = &fw.interface;

    var prng = std.Random.DefaultPrng.init(0x5eed_cafe_1234_5678);
    const rnd = prng.random();

    const escaped_code_chunk =
        "const std = @import(\\\"std\\\");\\n" ++
        "pub fn scan(buf: []const u8) usize {\\n" ++
        "    // path: C:\\\\Users\\\\dev\\\\src\\\\main.zig\\n" ++
        "    var n: usize = 0;\\n" ++
        "    for (buf) |b| if (b == '\\\\n') { n += 1; }\\n" ++
        "    return n;\\n" ++
        "}\\n";

    var written: usize = 0;
    var line_idx: usize = 0;
    var line_buf: std.ArrayList(u8) = .empty;
    defer line_buf.deinit(gpa);

    while (written < target_bytes) : (line_idx += 1) {
        line_buf.clearRetainingCapacity();
        const r = rnd.uintLessThan(u32, 100);
        const ts_sec: u64 = 1767000000 + line_idx * 2;

        if (r < 8) {
            // Usage / token metric line (~8% selectivity)
            const in_tok = 500 + rnd.uintLessThan(u32, 40000);
            const cache_read = rnd.uintLessThan(u32, in_tok);
            const out_tok = 50 + rnd.uintLessThan(u32, 2000);
            try line_buf.print(
                gpa,
                "{{\"ts\":{d},\"session\":\"sess-{d}\",\"type\":\"assistant\",\"usage\":{{\"input_tokens\":{d},\"cache_read_input_tokens\":{d},\"output_tokens\":{d}}},\"text\":\"Applying patch and running tests.\"}}\n",
                .{ ts_sec, line_idx % 16, in_tok, cache_read, out_tok },
            );
        } else if (r < 12) {
            // Giant escaped stdout/diff line (32KB - 256KB)
            const reps = 128 + rnd.uintLessThan(usize, 512);
            try line_buf.print(
                gpa,
                "{{\"ts\":{d},\"session\":\"sess-{d}\",\"type\":\"tool_result\",\"tool\":\"Read\",\"file_path\":\"src/core_{d}.zig\",\"content\":\"",
                .{ ts_sec, line_idx % 16, line_idx % 12 },
            );
            for (0..reps) |_| {
                try line_buf.appendSlice(gpa, escaped_code_chunk);
            }
            if (line_idx % 97 == 0) {
                try line_buf.appendSlice(gpa, "export OPENAI_API_KEY=\\\"sk-proj-SYNTHETICTESTKEY0000000000000000\\\"\\n");
            }
            try line_buf.appendSlice(gpa, "\"}\n");
        } else {
            // Normal tool / thinking record (~300B - 2KB) with heavy escapes
            const reps = 2 + rnd.uintLessThan(usize, 8);
            const is_err = (r >= 95);
            try line_buf.print(
                gpa,
                "{{\"ts\":{d},\"session\":\"sess-{d}\",\"type\":\"tool_use\",\"tool\":\"{s}\",\"is_error\":{s},\"input\":\"",
                .{
                    ts_sec,
                    line_idx % 16,
                    if (r % 3 == 0) "Read" else if (r % 3 == 1) "Edit" else "Bash",
                    if (is_err) "true" else "false",
                },
            );
            for (0..reps) |_| {
                try line_buf.appendSlice(gpa, escaped_code_chunk);
            }
            try line_buf.appendSlice(gpa, "\"}\n");
        }

        try out.writeAll(line_buf.items);
        written += line_buf.items.len;
    }

    try out.flush();
    try w.print("generated {s}: {d} lines, {d:.2} MiB ({d} bytes)\n", .{
        path,
        line_idx,
        @as(f64, @floatFromInt(written)) / (1024.0 * 1024.0),
        written,
    });
}
