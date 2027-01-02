const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const Io = std.Io;
const jrip = @import("jrip");
const completions = @import("completions.zig");

const ansi_reset = "\x1b[0m";
const ansi_match = "\x1b[1;31m";
const ansi_path = "\x1b[35m";
const ansi_sep = "\x1b[36m";

const ColorMode = enum {
    auto,
    always,
    never,

    fn parse(s: []const u8) ?ColorMode {
        if (std.mem.eql(u8, s, "auto")) return .auto;
        if (std.mem.eql(u8, s, "always")) return .always;
        if (std.mem.eql(u8, s, "never")) return .never;
        return null;
    }

    fn enabled(self: ColorMode) bool {
        return switch (self) {
            .always => true,
            .never => false,
            .auto => blk: {
                if (std.c.isatty(std.posix.STDOUT_FILENO) == 0) break :blk false;
                if (std.c.getenv("NO_COLOR")) |val| {
                    if (val[0] != 0) break :blk false;
                }
                break :blk true;
            },
        };
    }
};

const ParsedFlag = struct {
    name: []const u8,
    inline_val: ?[]const u8,
};

fn parseFlag(arg: []const u8) ParsedFlag {
    if (std.mem.startsWith(u8, arg, "--")) {
        if (std.mem.indexOfScalar(u8, arg, '=')) |eq| {
            return .{ .name = arg[0..eq], .inline_val = arg[eq + 1 ..] };
        }
    }
    return .{ .name = arg, .inline_val = null };
}

fn takeValue(flag: ParsedFlag, args: []const []const u8, idx: *usize) ![]const u8 {
    if (flag.inline_val) |v| return v;
    if (idx.* + 1 >= args.len) {
        std.debug.print("error: {s} requires a value\n", .{flag.name});
        return error.MissingOptionValue;
    }
    idx.* += 1;
    return args[idx.*];
}

fn rejectInlineVal(flag: ParsedFlag) !void {
    if (flag.inline_val != null) {
        std.debug.print("error: {s} does not take a value\n", .{flag.name});
        return error.InvalidArgument;
    }
}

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

fn isHelp(arg: []const u8) bool {
    return std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help");
}

fn printErrorAndExit(err: anyerror) noreturn {
    switch (err) {
        error.ReportedError => std.process.exit(2),
        error.InvalidEngine => {
            std.debug.print("error: invalid --engine value (valid: auto, scalar, simd, neon, neon-mt, metal)\n", .{});
            std.process.exit(2);
        },
        error.UnsupportedEngine => {
            std.debug.print("error: requested --engine is not supported for this operation\n", .{});
            std.process.exit(2);
        },
        error.InvalidQuoteMode => {
            std.debug.print("error: invalid --quote value (valid: any, outside, inside)\n", .{});
            std.process.exit(2);
        },
        error.InvalidColorMode => {
            std.debug.print("error: invalid --color value (valid: auto, always, never)\n", .{});
            std.process.exit(2);
        },
        error.TooManyPatterns => {
            std.debug.print("error: too many patterns (maximum is {d})\n", .{jrip.types.max_multi_patterns});
            std.process.exit(2);
        },
        error.InvalidCharacter, error.Overflow => {
            std.debug.print("error: invalid numeric flag value\n", .{});
            std.process.exit(2);
        },
        error.UnknownFlag, error.MissingOptionValue, error.InvalidArgument, error.EmptyPatternList => {
            std.process.exit(2);
        },
        else => {
            std.debug.print("error: {s}\n", .{@errorName(err)});
            std.process.exit(2);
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

    if (args.len < 2 or isHelp(args[1]) or std.mem.eql(u8, args[1], "help")) {
        try printUsage(out);
        return;
    }

    const first = args[1];
    const rest = args[2..];

    if (std.mem.eql(u8, first, "-V") or std.mem.eql(u8, first, "--version")) {
        try out.print("jrip {s}\n", .{build_options.version});
        return;
    }

    if (std.mem.eql(u8, first, "count")) {
        cmdCount(gpa, out, rest) catch |err| {
            out.flush() catch {};
            printErrorAndExit(err);
        };
    } else if (std.mem.eql(u8, first, "extract")) {
        cmdExtract(gpa, out, rest) catch |err| {
            out.flush() catch {};
            printErrorAndExit(err);
        };
    } else if (std.mem.eql(u8, first, "completions")) {
        cmdCompletions(out, rest) catch |err| {
            out.flush() catch {};
            printErrorAndExit(err);
        };
    } else if (std.mem.eql(u8, first, "info")) {
        cmdInfo(out, rest) catch |err| {
            out.flush() catch {};
            printErrorAndExit(err);
        };
    } else if (std.mem.eql(u8, first, "bench")) {
        cmdBench(gpa, out, rest) catch |err| {
            out.flush() catch {};
            printErrorAndExit(err);
        };
    } else if (std.mem.eql(u8, first, "gen")) {
        cmdGen(gpa, io, out, rest) catch |err| {
            out.flush() catch {};
            printErrorAndExit(err);
        };
    } else {
        // ripgrep-style default: `jrip <pattern> [files... | -] [options]`
        const found = cmdSearch(gpa, out, args[1..]) catch |err| {
            out.flush() catch {};
            printErrorAndExit(err);
        };
        if (!found) {
            out.flush() catch {};
            std.process.exit(1);
        }
    }
}

fn printUsage(w: *Io.Writer) !void {
    try w.writeAll(
        \\jrip — Fast JSONL search and field extraction for Apple Silicon
        \\
        \\USAGE:
        \\  jrip <pattern> [files... | -] [options]
        \\  jrip <command> [args...]
        \\
        \\COMMANDS:
        \\  count        Count newlines and pattern matches across files or stdin
        \\  extract      Extract JSON fields by dotted path (e.g. usage.input_tokens)
        \\  completions  Generate shell completion scripts (zsh, bash, fish)
        \\  info         Show hardware, page size, NEON, and Metal GPU capabilities
        \\  bench        Run self-verified throughput benchmarks across engines
        \\  gen          Generate a synthetic skewed-line-length JSONL corpus
        \\
        \\SEARCH OPTIONS:
        \\  -e, --pattern <str>      Pattern to match (repeatable, up to 32 rules)
        \\      --in-strings         Match only inside JSON string literals
        \\      --outside-strings    Match only outside JSON string literals
        \\      --quote <mode>       Quote filter mode: any | outside | inside
        \\  -c, --count              Print match counts only
        \\  -o, --offsets            Print match byte offsets
        \\  -m, --max-count <N>      Stop after N printed lines/hits (0 = unlimited)
        \\      --color <when>       Highlight matches: auto | always | never (default: auto)
        \\  -H, --with-filename      Always prefix output with filename
        \\      --no-filename        Never prefix output with filename
        \\      --stats              Print throughput summary to stderr
        \\  -E, --engine <engine>    auto | scalar | neon | neon-mt | metal
        \\      --gpu-threshold <B>  Auto CPU/GPU crossover threshold in bytes
        \\      --cold               Request cold-mapping reads (F_NOCACHE / MADV_DONTNEED)
        \\  -V, --version            Print version
        \\  -h, --help               Print help
        \\
        \\EXAMPLES:
        \\  jrip '"input_tokens"' session.jsonl
        \\  jrip 'sk-proj-' logs/*.jsonl --in-strings
        \\  jrip -e 'sk-proj-' -e 'AKIA' session.jsonl --in-strings -c
        \\  jrip extract usage.input_tokens session.jsonl
        \\  jrip count logs/*.jsonl -e '"tool_use"' --batch
        \\  source <(jrip completions zsh)
        \\
    );
}

fn printSearchHelp(w: *Io.Writer) !void {
    try printUsage(w);
}

fn printCountHelp(w: *Io.Writer) !void {
    try w.writeAll(
        \\Usage: jrip count [files... | -] [options]
        \\
        \\Counts newlines and optional pattern matches across files or stdin.
        \\
        \\OPTIONS:
        \\  -e, --pattern <str>      Pattern to count (repeatable, up to 32 rules)
        \\      --in-strings         Count only matches inside JSON string literals
        \\      --outside-strings    Count only matches outside JSON string literals
        \\      --quote <mode>       Quote filter mode: any | outside | inside
        \\      --batch              Pack small files into a 16 KiB-aligned BatchArena
        \\  -E, --engine <engine>    auto | scalar | neon | neon-mt | metal
        \\      --gpu-threshold <B>  Auto CPU/GPU crossover threshold in bytes
        \\      --cold               Request cold-mapping reads (F_NOCACHE / MADV_DONTNEED)
        \\  -h, --help               Print this help
        \\
        \\EXAMPLES:
        \\  jrip count logs/*.jsonl --batch
        \\  jrip count session.jsonl -e '"tool_use"' --outside-strings
        \\  jrip count session.jsonl -e 'sk-proj-' -e 'ghp_' --in-strings
        \\
    );
}

fn printExtractHelp(w: *Io.Writer) !void {
    try w.writeAll(
        \\Usage: jrip extract <path> [files... | -] [options]
        \\       jrip extract -f <path> [-f <path>...] [files... | -] [options]
        \\
        \\Extracts JSON fields from JSONL records by dotted path using the
        \\nesting-aware structural indexer (skips lines missing all requested fields).
        \\
        \\OPTIONS:
        \\  -f, --field <path>       Dotted field path (repeatable; e.g. usage.input_tokens)
        \\  -u, --unescape           Decode JSON escape sequences in string values
        \\      --json               Emit each matching record as a compact JSON object
        \\  -m, --max-count <N>      Stop after N matching records (0 = unlimited)
        \\      --stats              Print throughput summary to stderr
        \\  -E, --engine <engine>    auto | scalar | neon | neon-mt
        \\      --cold               Request cold-mapping reads
        \\  -h, --help               Print this help
        \\
        \\EXAMPLES:
        \\  jrip extract usage.input_tokens session.jsonl
        \\  jrip extract -f tool -f usage.input_tokens session.jsonl
        \\  jrip extract -f tool -f msg -u --json session.jsonl
        \\
    );
}

fn printCompletionsHelp(w: *Io.Writer) !void {
    try w.writeAll(
        \\Usage: jrip completions <zsh|bash|fish>
        \\
        \\Prints a shell completion script to stdout.
        \\
        \\SETUP:
        \\  zsh:   source <(jrip completions zsh)
        \\         # or save to ~/.zfunc/_jrip
        \\  bash:  eval "$(jrip completions bash)"
        \\  fish:  jrip completions fish | source
        \\
    );
}

fn printBenchHelp(w: *Io.Writer) !void {
    try w.writeAll(
        \\Usage: jrip bench <files...> [options]
        \\
        \\Runs self-verified throughput benchmarks across available engines.
        \\
        \\OPTIONS:
        \\  -e, --pattern <str>      Single pattern to match (default: "\"input_tokens\"")
        \\      --patterns <csv>     Comma-separated multi-pattern list (up to 32 rules)
        \\      --in-strings         Match only inside JSON string literals
        \\      --outside-strings    Match only outside JSON string literals
        \\      --quote <mode>       Quote filter mode: any | outside | inside
        \\      --index              Benchmark structural JSONL indexer
        \\      --scalars            Include non-string scalar starts (with --index)
        \\      --iters <N>          Measured iterations per engine (default: 10)
        \\      --warmup <N>         Warmup runs for hot mode (default: 2)
        \\      --cold               Cold-mapping mode (fresh mmap + soft faults)
        \\      --collect-newlines   Also extract newline/structural offsets
        \\      --markdown           Output results as a Markdown table
        \\  -h, --help               Print this help
        \\
    );
}

fn cmdCompletions(w: *Io.Writer, args: []const []const u8) !void {
    if (args.len == 0 or isHelp(args[0])) {
        try printCompletionsHelp(w);
        if (args.len == 0) return error.InvalidArgument;
        return;
    }
    const shell = args[0];
    if (args.len > 1) {
        std.debug.print("error: unexpected extra argument for completions: {s}\n", .{args[1]});
        return error.InvalidArgument;
    }
    if (std.mem.eql(u8, shell, "zsh")) {
        try completions.writeZsh(w);
    } else if (std.mem.eql(u8, shell, "bash")) {
        try completions.writeBash(w);
    } else if (std.mem.eql(u8, shell, "fish")) {
        try completions.writeFish(w);
    } else {
        std.debug.print("error: unsupported shell '{s}' (valid: zsh, bash, fish)\n", .{shell});
        return error.InvalidArgument;
    }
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

fn writeLinePrefix(w: *Io.Writer, show_filename: bool, path: []const u8, use_color: bool) !void {
    if (!show_filename) return;
    if (use_color) {
        try w.print("{s}{s}{s}{s}:{s}", .{ ansi_path, path, ansi_reset, ansi_sep, ansi_reset });
    } else {
        try w.print("{s}:", .{path});
    }
}

const HighlightRange = struct {
    start: usize,
    end: usize,
};

fn lessHighlight(_: void, a: HighlightRange, b: HighlightRange) bool {
    if (a.start != b.start) return a.start < b.start;
    return a.end > b.end;
}

fn writeHighlightedLine(
    w: *Io.Writer,
    line: []const u8,
    ranges: []HighlightRange,
    use_color: bool,
) !void {
    if (!use_color or ranges.len == 0) {
        try w.writeAll(line);
        return;
    }
    std.mem.sort(HighlightRange, ranges, {}, lessHighlight);
    var cur: usize = 0;
    for (ranges) |r| {
        const rs = @min(r.start, line.len);
        const re = @min(r.end, line.len);
        if (re <= cur) continue;
        const s = @max(rs, cur);
        if (s > cur) try w.writeAll(line[cur..s]);
        try w.writeAll(ansi_match);
        try w.writeAll(line[s..re]);
        try w.writeAll(ansi_reset);
        cur = re;
    }
    if (cur < line.len) try w.writeAll(line[cur..]);
}

fn lineEndIncludingNewline(buf_data: []const u8, span_end: usize) usize {
    var e = span_end;
    while (e < buf_data.len and buf_data[e] != '\n') : (e += 1) {}
    return if (e < buf_data.len) e + 1 else buf_data.len;
}

fn writeMatchedLines(
    gpa: std.mem.Allocator,
    w: *Io.Writer,
    buf_data: []const u8,
    offsets: []const u64,
    pat_len: usize,
    max_count: usize,
    show_filename: bool,
    display_path: []const u8,
    use_color: bool,
    printed: *usize,
    hit_limit: *bool,
    hl_ranges: *std.ArrayList(HighlightRange),
) !void {
    var idx: usize = 0;
    while (idx < offsets.len) {
        if (max_count > 0 and printed.* >= max_count) {
            hit_limit.* = true;
            break;
        }
        const prev_idx = idx;
        const first_off: usize = @intCast(offsets[idx]);
        const span = jrip.extractEnclosingLineSpan(buf_data, first_off);
        const line_end_incl = lineEndIncludingNewline(buf_data, span.end);
        hl_ranges.clearRetainingCapacity();
        while (idx < offsets.len) : (idx += 1) {
            const m_off: usize = @intCast(offsets[idx]);
            if (m_off >= line_end_incl) break;
            if (m_off < span.end) {
                try hl_ranges.append(gpa, .{
                    .start = m_off - span.start,
                    .end = @min(m_off - span.start + pat_len, span.end - span.start),
                });
            }
        }
        std.debug.assert(idx > prev_idx);
        try writeLinePrefix(w, show_filename, display_path, use_color);
        try writeHighlightedLine(w, buf_data[span.start..span.end], hl_ranges.items, use_color);
        try w.writeByte('\n');
        printed.* += 1;
    }
}

fn writeMultiMatchedLines(
    gpa: std.mem.Allocator,
    w: *Io.Writer,
    buf_data: []const u8,
    matches: []const jrip.MultiMatch,
    patterns: []const []const u8,
    max_count: usize,
    show_filename: bool,
    display_path: []const u8,
    use_color: bool,
    printed: *usize,
    hit_limit: *bool,
    hl_ranges: *std.ArrayList(HighlightRange),
) !void {
    var idx: usize = 0;
    while (idx < matches.len) {
        if (max_count > 0 and printed.* >= max_count) {
            hit_limit.* = true;
            break;
        }
        const prev_idx = idx;
        const first_off: usize = @intCast(matches[idx].offset);
        const span = jrip.extractEnclosingLineSpan(buf_data, first_off);
        const line_end_incl = lineEndIncludingNewline(buf_data, span.end);
        hl_ranges.clearRetainingCapacity();
        while (idx < matches.len) : (idx += 1) {
            const mm = matches[idx];
            const m_off: usize = @intCast(mm.offset);
            if (m_off >= line_end_incl) break;
            if (m_off < span.end) {
                const plen = patterns[mm.pattern_id].len;
                try hl_ranges.append(gpa, .{
                    .start = m_off - span.start,
                    .end = @min(m_off - span.start + plen, span.end - span.start),
                });
            }
        }
        std.debug.assert(idx > prev_idx);
        try writeLinePrefix(w, show_filename, display_path, use_color);
        try writeHighlightedLine(w, buf_data[span.start..span.end], hl_ranges.items, use_color);
        try w.writeByte('\n');
        printed.* += 1;
    }
}

fn cmdSearch(gpa: std.mem.Allocator, w: *Io.Writer, args: []const []const u8) !bool {
    var engine: jrip.Engine = .auto;
    var quote_mode: jrip.QuoteMode = .any;
    var gpu_threshold: usize = jrip.types.default_gpu_threshold_bytes;
    var cold = false;
    var count_only = false;
    var show_offsets = false;
    var show_stats = false;
    var max_count: usize = 0; // 0 = unlimited
    var color_mode: ColorMode = .auto;
    var with_filename: ?bool = null;
    var end_of_opts = false;

    var patterns: std.ArrayList([]const u8) = .empty;
    defer patterns.deinit(gpa);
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
            try printSearchHelp(w);
            return true;
        }
        if (!end_of_opts and std.mem.startsWith(u8, a, "-") and a.len > 1) {
            const flag = parseFlag(a);
            if (std.mem.eql(u8, flag.name, "-e") or std.mem.eql(u8, flag.name, "--pattern")) {
                if (patterns.items.len >= jrip.types.max_multi_patterns) return error.TooManyPatterns;
                try patterns.append(gpa, try takeValue(flag, args, &i));
            } else if (std.mem.eql(u8, flag.name, "-E") or std.mem.eql(u8, flag.name, "--engine")) {
                engine = jrip.Engine.parse(try takeValue(flag, args, &i)) orelse return error.InvalidEngine;
            } else if (std.mem.eql(u8, flag.name, "--quote")) {
                quote_mode = jrip.QuoteMode.parse(try takeValue(flag, args, &i)) orelse return error.InvalidQuoteMode;
            } else if (std.mem.eql(u8, flag.name, "--in-strings")) {
                try rejectInlineVal(flag);
                quote_mode = .inside_string;
            } else if (std.mem.eql(u8, flag.name, "--outside-strings")) {
                try rejectInlineVal(flag);
                quote_mode = .outside_string;
            } else if (std.mem.eql(u8, flag.name, "--gpu-threshold")) {
                gpu_threshold = try std.fmt.parseInt(usize, try takeValue(flag, args, &i), 10);
            } else if (std.mem.eql(u8, flag.name, "-m") or std.mem.eql(u8, flag.name, "--max-count")) {
                max_count = try std.fmt.parseInt(usize, try takeValue(flag, args, &i), 10);
            } else if (std.mem.eql(u8, flag.name, "--color")) {
                color_mode = ColorMode.parse(try takeValue(flag, args, &i)) orelse return error.InvalidColorMode;
            } else if (std.mem.eql(u8, flag.name, "-c") or std.mem.eql(u8, flag.name, "--count")) {
                try rejectInlineVal(flag);
                count_only = true;
            } else if (std.mem.eql(u8, flag.name, "-o") or std.mem.eql(u8, flag.name, "--offsets")) {
                try rejectInlineVal(flag);
                show_offsets = true;
            } else if (std.mem.eql(u8, flag.name, "-H") or std.mem.eql(u8, flag.name, "--with-filename")) {
                try rejectInlineVal(flag);
                with_filename = true;
            } else if (std.mem.eql(u8, flag.name, "--no-filename")) {
                try rejectInlineVal(flag);
                with_filename = false;
            } else if (std.mem.eql(u8, flag.name, "--stats")) {
                try rejectInlineVal(flag);
                show_stats = true;
            } else if (std.mem.eql(u8, flag.name, "--cold")) {
                try rejectInlineVal(flag);
                cold = true;
            } else {
                std.debug.print("error: unknown flag: {s}\n", .{flag.name});
                return error.UnknownFlag;
            }
        } else {
            try positional.append(gpa, a);
        }
    }

    var file_start: usize = 0;
    if (patterns.items.len == 0) {
        if (positional.items.len == 0) {
            std.debug.print("Usage: jrip <pattern> [files... | -] [options]\n", .{});
            return error.InvalidArgument;
        }
        try patterns.append(gpa, positional.items[0]);
        file_start = 1;
    }

    var stdin_fallback: [1][]const u8 = .{"-"};
    const files: []const []const u8 = if (positional.items.len > file_start)
        positional.items[file_start..]
    else if (!isStdinTty())
        stdin_fallback[0..]
    else {
        std.debug.print("Usage: jrip <pattern> [files... | -] [options]\n", .{});
        return error.InvalidArgument;
    };

    const show_filename = with_filename orelse (files.len > 1);
    const use_color = color_mode.enabled();

    var total_bytes: u64 = 0;
    var total_newlines: u64 = 0;
    var total_matches: u64 = 0;
    var total_ns: u64 = 0;
    var printed: usize = 0;
    var hit_limit = false;
    var last_engine: jrip.Engine = engine;

    var hl_ranges: std.ArrayList(HighlightRange) = .empty;
    defer hl_ranges.deinit(gpa);

    for (files) |path| {
        if (hit_limit) break;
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
                return error.ReportedError;
            };
            mapped_open = true;
            break :blk mapped.data();
        };
        const mlen: usize = if (is_stdin) stdin_buf.mappedLen() else mapped.mapped_len;
        const display_path: []const u8 = if (is_stdin) "<stdin>" else path;

        if (patterns.items.len == 1) {
            const pat = patterns.items[0];
            var res = try jrip.scanBufferOwned(gpa, buf_data, mlen, .{
                .engine = engine,
                .quote_mode = quote_mode,
                .pattern = pat,
                .collect_newlines = false,
                .collect_matches = !count_only,
                .gpu_threshold_bytes = gpu_threshold,
            });
            defer res.deinit();

            total_bytes += res.stats.bytes_scanned;
            total_newlines += res.stats.newline_count;
            total_matches += res.stats.match_count;
            total_ns += res.stats.elapsed_ns;
            last_engine = res.stats.engine_used;

            if (count_only) {
                if (show_filename) {
                    try w.print("{s}:{d}\n", .{ display_path, res.stats.match_count });
                } else {
                    try w.print("{d}\n", .{res.stats.match_count});
                }
            } else if (show_offsets) {
                for (res.match_offsets) |off| {
                    if (max_count > 0 and printed >= max_count) {
                        hit_limit = true;
                        break;
                    }
                    try writeLinePrefix(w, show_filename, display_path, use_color);
                    try w.print("{d}\n", .{off});
                    printed += 1;
                }
            } else {
                try writeMatchedLines(
                    gpa,
                    w,
                    buf_data,
                    res.match_offsets,
                    pat.len,
                    max_count,
                    show_filename,
                    display_path,
                    use_color,
                    &printed,
                    &hit_limit,
                    &hl_ranges,
                );
            }
        } else {
            var res = try jrip.scanMultiOwned(gpa, buf_data, mlen, .{
                .engine = engine,
                .quote_mode = quote_mode,
                .patterns = patterns.items,
                .collect_newlines = false,
                .collect_matches = !count_only,
                .gpu_threshold_bytes = gpu_threshold,
            });
            defer res.deinit();

            total_bytes += res.stats.bytes_scanned;
            total_newlines += res.stats.newline_count;
            total_matches += res.stats.match_count;
            total_ns += res.stats.elapsed_ns;
            last_engine = res.stats.engine_used;

            if (count_only) {
                if (show_filename) {
                    try w.print("{s}:{d}\n", .{ display_path, res.stats.match_count });
                } else {
                    try w.print("{d}\n", .{res.stats.match_count});
                }
            } else if (show_offsets) {
                for (res.matches) |mm| {
                    if (max_count > 0 and printed >= max_count) {
                        hit_limit = true;
                        break;
                    }
                    try writeLinePrefix(w, show_filename, display_path, use_color);
                    try w.print("{d}\n", .{mm.offset});
                    printed += 1;
                }
            } else {
                try writeMultiMatchedLines(
                    gpa,
                    w,
                    buf_data,
                    res.matches,
                    patterns.items,
                    max_count,
                    show_filename,
                    display_path,
                    use_color,
                    &printed,
                    &hit_limit,
                    &hl_ranges,
                );
            }
        }
    }

    if (show_stats) {
        const sec = @as(f64, @floatFromInt(@max(total_ns, 1))) / 1_000_000_000.0;
        const gbps = (@as(f64, @floatFromInt(total_bytes)) / 1_000_000_000.0) / sec;
        std.debug.print(
            "stats: files={d} bytes={d} lines={d} matches={d} engine={s} elapsed={d:.3}ms throughput={d:.2} GB/s\n",
            .{ files.len, total_bytes, total_newlines, total_matches, last_engine.name(), sec * 1000.0, gbps },
        );
    }
    return total_matches > 0;
}

fn cmdCount(gpa: std.mem.Allocator, w: *Io.Writer, args: []const []const u8) !void {
    var engine: jrip.Engine = .auto;
    var quote_mode: jrip.QuoteMode = .any;
    var gpu_threshold: usize = jrip.types.default_gpu_threshold_bytes;
    var cold = false;
    var use_batch = false;
    var end_of_opts = false;

    var patterns: std.ArrayList([]const u8) = .empty;
    defer patterns.deinit(gpa);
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
            try printCountHelp(w);
            return;
        }
        if (!end_of_opts and std.mem.startsWith(u8, a, "-") and a.len > 1) {
            const flag = parseFlag(a);
            if (std.mem.eql(u8, flag.name, "-E") or std.mem.eql(u8, flag.name, "--engine")) {
                engine = jrip.Engine.parse(try takeValue(flag, args, &i)) orelse return error.InvalidEngine;
            } else if (std.mem.eql(u8, flag.name, "--quote")) {
                quote_mode = jrip.QuoteMode.parse(try takeValue(flag, args, &i)) orelse return error.InvalidQuoteMode;
            } else if (std.mem.eql(u8, flag.name, "--in-strings")) {
                try rejectInlineVal(flag);
                quote_mode = .inside_string;
            } else if (std.mem.eql(u8, flag.name, "--outside-strings")) {
                try rejectInlineVal(flag);
                quote_mode = .outside_string;
            } else if (std.mem.eql(u8, flag.name, "--gpu-threshold")) {
                gpu_threshold = try std.fmt.parseInt(usize, try takeValue(flag, args, &i), 10);
            } else if (std.mem.eql(u8, flag.name, "-e") or std.mem.eql(u8, flag.name, "--pattern")) {
                if (patterns.items.len >= jrip.types.max_multi_patterns) return error.TooManyPatterns;
                try patterns.append(gpa, try takeValue(flag, args, &i));
            } else if (std.mem.eql(u8, flag.name, "--cold")) {
                try rejectInlineVal(flag);
                cold = true;
            } else if (std.mem.eql(u8, flag.name, "--batch")) {
                try rejectInlineVal(flag);
                use_batch = true;
            } else {
                std.debug.print("error: unknown flag for count: {s}\n", .{flag.name});
                return error.UnknownFlag;
            }
        } else {
            try files.append(gpa, a);
        }
    }

    if (files.items.len == 0) {
        if (!isStdinTty()) {
            try files.append(gpa, "-");
        } else {
            std.debug.print("Usage: jrip count [files... | -] [-e <pat>] [--in-strings|--outside-strings] [--batch]\n", .{});
            return error.InvalidArgument;
        }
    }

    const is_multi = patterns.items.len > 1;
    const single_pat: []const u8 = if (patterns.items.len == 1) patterns.items[0] else "";
    var total_bytes: u64 = 0;
    var total_nl: u64 = 0;
    var total_m: u64 = 0;
    var total_ns: u64 = 0;
    var per_pat_totals: [jrip.types.max_multi_patterns]u64 = @splat(0);

    const has_stdin = blk: {
        for (files.items) |p| {
            if (std.mem.eql(u8, p, "-")) break :blk true;
        }
        break :blk false;
    };

    const runChunk = struct {
        fn exec(
            alloc: std.mem.Allocator,
            data: []const u8,
            mlen: usize,
            eng: jrip.Engine,
            qm: jrip.QuoteMode,
            thr: usize,
            pats: []const []const u8,
            sp: []const u8,
            multi: bool,
            bytes_acc: *u64,
            nl_acc: *u64,
            m_acc: *u64,
            ns_acc: *u64,
            pat_acc: *[jrip.types.max_multi_patterns]u64,
        ) !void {
            if (multi) {
                var tmp_counts: [jrip.types.max_multi_patterns]u64 = @splat(0);
                const st = try jrip.scanMulti(data, mlen, .{
                    .engine = eng,
                    .quote_mode = qm,
                    .patterns = pats,
                    .gpu_threshold_bytes = thr,
                    .collect_newlines = false,
                    .collect_matches = false,
                }, .{ .pattern_counts = tmp_counts[0..pats.len] });
                bytes_acc.* += st.bytes_scanned;
                nl_acc.* += st.newline_count;
                m_acc.* += st.match_count;
                ns_acc.* += st.elapsed_ns;
                for (0..pats.len) |idx| pat_acc[idx] += tmp_counts[idx];
            } else {
                const st = try jrip.scanBuffer(alloc, data, mlen, .{
                    .engine = eng,
                    .quote_mode = qm,
                    .pattern = sp,
                    .gpu_threshold_bytes = thr,
                    .collect_newlines = false,
                    .collect_matches = false,
                }, .{});
                bytes_acc.* += st.bytes_scanned;
                nl_acc.* += st.newline_count;
                m_acc.* += st.match_count;
                ns_acc.* += st.elapsed_ns;
            }
        }
    }.exec;

    if (use_batch and files.items.len > 1 and !has_stdin) {
        var arena_batch = try jrip.BatchArena.init(gpa, 32 * 1024 * 1024);
        defer arena_batch.deinit();

        for (files.items, 0..) |path, fidx| {
            var mapped = jrip.MappedFile.open(path, .{ .cold_hint = cold }) catch |err| {
                std.debug.print("error: cannot open '{s}': {s}\n", .{ path, @errorName(err) });
                return error.ReportedError;
            };
            defer mapped.close();

            if (mapped.len > arena_batch.capacity() / 2) {
                try runChunk(gpa, mapped.data(), mapped.mapped_len, engine, quote_mode, gpu_threshold, patterns.items, single_pat, is_multi, &total_bytes, &total_nl, &total_m, &total_ns, &per_pat_totals);
                continue;
            }

            if (!(try arena_batch.tryAppendBytes(fidx, mapped.data()))) {
                try runChunk(gpa, arena_batch.data(), arena_batch.alignedMappedLen(), engine, quote_mode, gpu_threshold, patterns.items, single_pat, is_multi, &total_bytes, &total_nl, &total_m, &total_ns, &per_pat_totals);
                total_nl -|= arena_batch.synthetic_newlines;
                arena_batch.reset();
                _ = try arena_batch.tryAppendBytes(fidx, mapped.data());
            }
        }
        if (arena_batch.used > 0) {
            try runChunk(gpa, arena_batch.data(), arena_batch.alignedMappedLen(), engine, quote_mode, gpu_threshold, patterns.items, single_pat, is_multi, &total_bytes, &total_nl, &total_m, &total_ns, &per_pat_totals);
            total_nl -|= arena_batch.synthetic_newlines;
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
                    return error.ReportedError;
                };
                mapped_open = true;
                break :blk mapped.data();
            };
            const mlen: usize = if (is_stdin) stdin_buf.mappedLen() else mapped.mapped_len;
            try runChunk(gpa, buf_data, mlen, engine, quote_mode, gpu_threshold, patterns.items, single_pat, is_multi, &total_bytes, &total_nl, &total_m, &total_ns, &per_pat_totals);
        }
    }

    const sec = @as(f64, @floatFromInt(@max(total_ns, 1))) / 1_000_000_000.0;
    const gbps = (@as(f64, @floatFromInt(total_bytes)) / 1_000_000_000.0) / sec;
    try w.print(
        "files={d} bytes={d} newlines={d} matches={d} elapsed={d:.3}ms throughput={d:.2} GB/s\n",
        .{ files.items.len, total_bytes, total_nl, total_m, sec * 1000.0, gbps },
    );
    if (is_multi) {
        for (patterns.items, 0..) |p, idx| {
            try w.print("  {s}: {d}\n", .{ p, per_pat_totals[idx] });
        }
    }
}

fn resolveDottedValue(rec: jrip.RecordView, dotted_path: []const u8) ?jrip.Value {
    var cur = rec;
    var it = std.mem.splitScalar(u8, dotted_path, '.');
    var seg = it.next() orelse return null;
    while (it.next()) |next_seg| {
        cur = cur.findObject(seg) orelse return null;
        seg = next_seg;
    }
    return cur.findValue(seg);
}

fn writeExtractedRecord(
    gpa: std.mem.Allocator,
    w: *Io.Writer,
    rec: jrip.RecordView,
    fields: []const []const u8,
    unescape: bool,
    as_json: bool,
) !bool {
    var any_found = false;
    for (fields) |fp| {
        if (resolveDottedValue(rec, fp) != null) {
            any_found = true;
            break;
        }
    }
    if (!any_found) return false;

    if (as_json) {
        try w.writeByte('{');
        var first_kv = true;
        for (fields) |fp| {
            const val = resolveDottedValue(rec, fp) orelse continue;
            if (!first_kv) try w.writeByte(',');
            first_kv = false;
            try writeJsonEscaped(w, fp);
            try w.writeByte(':');
            switch (val.kind) {
                .string => {
                    if (std.mem.indexOfScalar(u8, val.raw, '\\') == null) {
                        try writeJsonEscaped(w, val.raw);
                    } else if (jrip.structural.unescapeString(gpa, val.raw)) |decoded| {
                        defer gpa.free(decoded);
                        try writeJsonEscaped(w, decoded);
                    } else |_| {
                        // Fall back to escaping raw bytes so `--json` never emits invalid JSON.
                        try writeJsonEscaped(w, val.raw);
                    }
                },
                .number => {
                    if (jrip.structural.isValidJsonNumber(val.raw)) {
                        try w.writeAll(val.raw);
                    } else {
                        try writeJsonEscaped(w, val.raw);
                    }
                },
                .bool, .null, .object, .array => try w.writeAll(val.raw),
            }
        }
        try w.writeAll("}\n");
    } else {
        for (fields, 0..) |fp, fi| {
            if (fi > 0) try w.writeByte('\t');
            if (resolveDottedValue(rec, fp)) |val| {
                if (unescape and val.kind == .string and val.raw.len > 0 and std.mem.indexOfScalar(u8, val.raw, '\\') != null) {
                    const decoded = jrip.structural.unescapeString(gpa, val.raw) catch val.raw;
                    defer if (decoded.ptr != val.raw.ptr) gpa.free(decoded);
                    try w.writeAll(decoded);
                } else {
                    try w.writeAll(val.raw);
                }
            }
        }
        try w.writeByte('\n');
    }
    return true;
}

fn writeJsonEscaped(w: *Io.Writer, s: []const u8) !void {
    try w.writeByte('"');
    for (s) |b| {
        switch (b) {
            '"' => try w.writeAll("\\\""),
            '\\' => try w.writeAll("\\\\"),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            0x00...0x07, 0x0B, 0x0E...0x1F => try w.print("\\u{x:0>4}", .{b}),
            0x08 => try w.writeAll("\\b"),
            0x0C => try w.writeAll("\\f"),
            else => try w.writeByte(b),
        }
    }
    try w.writeByte('"');
}

fn cmdExtract(gpa: std.mem.Allocator, w: *Io.Writer, args: []const []const u8) !void {
    var engine: jrip.Engine = .auto;
    var cold = false;
    var unescape = false;
    var as_json = false;
    var show_stats = false;
    var max_count: usize = 0;
    var end_of_opts = false;

    var fields: std.ArrayList([]const u8) = .empty;
    defer fields.deinit(gpa);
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
            try printExtractHelp(w);
            return;
        }
        if (!end_of_opts and std.mem.startsWith(u8, a, "-") and a.len > 1) {
            const flag = parseFlag(a);
            if (std.mem.eql(u8, flag.name, "-f") or std.mem.eql(u8, flag.name, "--field")) {
                try fields.append(gpa, try takeValue(flag, args, &i));
            } else if (std.mem.eql(u8, flag.name, "-E") or std.mem.eql(u8, flag.name, "--engine")) {
                engine = jrip.Engine.parse(try takeValue(flag, args, &i)) orelse return error.InvalidEngine;
            } else if (std.mem.eql(u8, flag.name, "-m") or std.mem.eql(u8, flag.name, "--max-count")) {
                max_count = try std.fmt.parseInt(usize, try takeValue(flag, args, &i), 10);
            } else if (std.mem.eql(u8, flag.name, "-u") or std.mem.eql(u8, flag.name, "--unescape")) {
                try rejectInlineVal(flag);
                unescape = true;
            } else if (std.mem.eql(u8, flag.name, "--json")) {
                try rejectInlineVal(flag);
                as_json = true;
            } else if (std.mem.eql(u8, flag.name, "--stats")) {
                try rejectInlineVal(flag);
                show_stats = true;
            } else if (std.mem.eql(u8, flag.name, "--cold")) {
                try rejectInlineVal(flag);
                cold = true;
            } else {
                std.debug.print("error: unknown flag for extract: {s}\n", .{flag.name});
                return error.UnknownFlag;
            }
        } else {
            try positional.append(gpa, a);
        }
    }

    var file_start: usize = 0;
    if (fields.items.len == 0) {
        if (positional.items.len == 0) {
            std.debug.print("Usage: jrip extract <path> [files... | -] [options]\n", .{});
            return error.InvalidArgument;
        }
        try fields.append(gpa, positional.items[0]);
        file_start = 1;
    }

    var stdin_fallback: [1][]const u8 = .{"-"};
    const files: []const []const u8 = if (positional.items.len > file_start)
        positional.items[file_start..]
    else if (!isStdinTty())
        stdin_fallback[0..]
    else {
        std.debug.print("Usage: jrip extract <path> [files... | -] [options]\n", .{});
        return error.InvalidArgument;
    };

    if (engine == .metal or engine == .simd) {
        return error.UnsupportedEngine;
    }

    var total_bytes: u64 = 0;
    var total_ns: u64 = 0;
    var emitted: usize = 0;
    var hit_limit = false;

    const extract_chunk_bytes: usize = 4 * 1024 * 1024;
    for (files) |path| {
        if (hit_limit) break;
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
                return error.ReportedError;
            };
            mapped_open = true;
            break :blk mapped.data();
        };

        // Stream in newline-aligned bounded windows to cap structural tape memory
        // and allow -m/--max-count to exit before indexing the entire file.
        var pos: usize = 0;
        while (pos < buf_data.len and !hit_limit) {
            var end: usize = @min(pos + extract_chunk_bytes, buf_data.len);
            if (end < buf_data.len) {
                if (std.mem.indexOfScalarPos(u8, buf_data, end, '\n')) |nl| {
                    end = nl + 1;
                } else {
                    end = buf_data.len;
                }
            }
            const chunk = buf_data[pos..end];
            pos = end;

            var idx_res = try jrip.indexStructureOwned(gpa, chunk, .{
                .engine = engine,
                .include_scalars = true,
                .collect_offsets = true,
                .collect_newlines = false,
            });
            defer idx_res.deinit();

            total_bytes += idx_res.stats.bytes_scanned;
            total_ns += idx_res.stats.elapsed_ns;

            var cur = jrip.StructuralCursor.init(chunk, idx_res.structural_offsets);
            while (cur.nextLine()) |rec| {
                if (max_count > 0 and emitted >= max_count) {
                    hit_limit = true;
                    break;
                }
                if (try writeExtractedRecord(gpa, w, rec, fields.items, unescape, as_json)) {
                    emitted += 1;
                }
            }
        }
    }

    if (show_stats) {
        const sec = @as(f64, @floatFromInt(@max(total_ns, 1))) / 1_000_000_000.0;
        const gbps = (@as(f64, @floatFromInt(total_bytes)) / 1_000_000_000.0) / sec;
        std.debug.print(
            "stats: files={d} bytes={d} records={d} elapsed={d:.3}ms throughput={d:.2} GB/s\n",
            .{ files.len, total_bytes, emitted, sec * 1000.0, gbps },
        );
    }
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

    var end_of_opts = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (!end_of_opts and std.mem.eql(u8, a, "--")) {
            end_of_opts = true;
            continue;
        }
        if (!end_of_opts and isHelp(a)) {
            try printBenchHelp(w);
            return;
        }
        if (!end_of_opts and std.mem.startsWith(u8, a, "-") and a.len > 1) {
            const flag = parseFlag(a);
            if (std.mem.eql(u8, flag.name, "-e") or std.mem.eql(u8, flag.name, "--pattern")) {
                pattern = try takeValue(flag, args, &i);
            } else if (std.mem.eql(u8, flag.name, "--patterns")) {
                patterns_csv = try takeValue(flag, args, &i);
            } else if (std.mem.eql(u8, flag.name, "--quote")) {
                quote_mode = jrip.QuoteMode.parse(try takeValue(flag, args, &i)) orelse return error.InvalidQuoteMode;
            } else if (std.mem.eql(u8, flag.name, "--in-strings")) {
                try rejectInlineVal(flag);
                quote_mode = .inside_string;
            } else if (std.mem.eql(u8, flag.name, "--outside-strings")) {
                try rejectInlineVal(flag);
                quote_mode = .outside_string;
            } else if (std.mem.eql(u8, flag.name, "--iters")) {
                const parsed = try std.fmt.parseInt(usize, try takeValue(flag, args, &i), 10);
                if (parsed < 1) {
                    std.debug.print("error: --iters must be >= 1\n", .{});
                    return error.InvalidArgument;
                }
                iters = parsed;
            } else if (std.mem.eql(u8, flag.name, "--warmup")) {
                warmup = try std.fmt.parseInt(usize, try takeValue(flag, args, &i), 10);
            } else if (std.mem.eql(u8, flag.name, "--cold")) {
                try rejectInlineVal(flag);
                cold = true;
            } else if (std.mem.eql(u8, flag.name, "--collect-newlines")) {
                try rejectInlineVal(flag);
                collect_nl = true;
            } else if (std.mem.eql(u8, flag.name, "--index")) {
                try rejectInlineVal(flag);
                index_mode = true;
            } else if (std.mem.eql(u8, flag.name, "--scalars")) {
                try rejectInlineVal(flag);
                include_scalars = true;
            } else if (std.mem.eql(u8, flag.name, "--markdown")) {
                try rejectInlineVal(flag);
                markdown = true;
            } else {
                std.debug.print("error: unknown flag for bench: {s}\n", .{flag.name});
                return error.UnknownFlag;
            }
        } else {
            try files.append(gpa, a);
        }
    }

    if (files.items.len == 0) {
        std.debug.print("Usage: jrip bench <files...> [-e <pat>] [--patterns <csv>] [--index] [--in-strings|--outside-strings] [--iters N] [--cold] [--markdown]\n", .{});
        return error.InvalidArgument;
    }

    if (index_mode) {
        try cmdBenchStructural(gpa, w, files.items, include_scalars, collect_nl, iters, warmup, cold, markdown);
        return;
    }

    if (patterns_csv) |csv| {
        try cmdBenchMulti(gpa, w, files.items, csv, quote_mode, iters, warmup, cold, collect_nl, markdown);
        return;
    }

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

    var hot_files: std.ArrayList(jrip.MappedFile) = .empty;
    defer {
        for (hot_files.items) |*mf| mf.close();
        hot_files.deinit(gpa);
    }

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
        var all_iters_ok = true;
        var iter0_nl: u64 = 0;
        var iter0_m: u64 = 0;
        var iter0_hash: u64 = 0;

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
            if (eng == .scalar) {
                if (it == 0) {
                    iter0_nl = last_nl;
                    iter0_m = last_m;
                    iter0_hash = last_hash;
                } else if (last_nl != iter0_nl or last_m != iter0_m or last_hash != iter0_hash) {
                    all_iters_ok = false;
                }
            } else if (last_nl != ref_nl or last_m != ref_m or last_hash != ref_first_hash) {
                all_iters_ok = false;
            }
        }

        std.mem.sort(u64, times, {}, std.sort.asc(u64));
        std.mem.sort(u64, gpu_times, {}, std.sort.asc(u64));

        if (eng == .scalar) {
            ref_nl = iter0_nl;
            ref_m = iter0_m;
            ref_first_hash = iter0_hash;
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
            .verified = all_iters_ok,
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
                r.engine.name(), gbps_p50, gbps_min, p50_s * 1000.0, p99_ms, gpu_str, r.newlines, r.matches, verify_label,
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
                r.engine.name(), gbps_p50, gbps_min, p50_s * 1000.0, p99_ms, gpu_str, r.newlines, r.matches, verify_label,
            });
        }
    }
    try ensureAllRowsVerified(rows.items);
}

fn ensureAllRowsVerified(rows: []const EngineBenchRow) !void {
    for (rows) |r| {
        if (!r.verified) return error.BenchmarkVerificationFailed;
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
        var all_iters_ok = true;
        var iter0_nl: u64 = 0;
        var iter0_m: u64 = 0;
        var iter0_hash: u64 = 0;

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
            if (eng == .scalar) {
                if (it == 0) {
                    iter0_nl = last_nl;
                    iter0_m = last_m;
                    iter0_hash = last_hash;
                    @memcpy(ref_counts, counts_buf);
                } else if (last_nl != iter0_nl or last_m != iter0_m or last_hash != iter0_hash or !std.mem.eql(u64, ref_counts, counts_buf)) {
                    all_iters_ok = false;
                }
            } else if (last_nl != ref_nl or last_m != ref_m or last_hash != ref_hash or !std.mem.eql(u64, ref_counts, counts_buf)) {
                all_iters_ok = false;
            }
        }
        std.mem.sort(u64, times, {}, std.sort.asc(u64));
        std.mem.sort(u64, gpu_times, {}, std.sort.asc(u64));
        if (eng == .scalar) {
            ref_nl = iter0_nl;
            ref_m = iter0_m;
            ref_hash = iter0_hash;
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
            .verified = all_iters_ok,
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
    try ensureAllRowsVerified(rows.items);
}

/// Benchmarks the structural JSONL indexer (with or without scalar starts).
fn cmdBenchStructural(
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
        const opts = jrip.IndexOptions{
            .engine = eng,
            .include_scalars = include_scalars,
            .collect_offsets = collect_offsets,
        };
        if (!cold) {
            for (0..warmup) |_| {
                for (hot_files.items) |mf| {
                    _ = jrip.indexStructure(mf.data(), opts, .{
                        .structural_offsets = s_buf,
                        .newline_offsets = nl_buf,
                    });
                }
            }
        }

        var last_nl: u64 = 0;
        var last_s: u64 = 0;
        var last_hash: u64 = 0;
        var all_iters_ok = true;
        var iter0_nl: u64 = 0;
        var iter0_s: u64 = 0;
        var iter0_hash: u64 = 0;
        for (0..iters) |it| {
            var iter_ns: u64 = 0;
            last_nl = 0;
            last_s = 0;
            var hasher = std.hash.Wyhash.init(0);
            if (!cold) {
                for (hot_files.items) |mf| {
                    const st = jrip.indexStructure(mf.data(), opts, .{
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
                    const st = jrip.indexStructure(mf.data(), opts, .{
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
            if (eng == .scalar) {
                if (it == 0) {
                    iter0_nl = last_nl;
                    iter0_s = last_s;
                    iter0_hash = last_hash;
                } else if (last_nl != iter0_nl or last_s != iter0_s or last_hash != iter0_hash) {
                    all_iters_ok = false;
                }
            } else if (last_nl != ref_nl or last_s != ref_s or last_hash != ref_hash) {
                all_iters_ok = false;
            }
        }
        std.mem.sort(u64, times, {}, std.sort.asc(u64));
        if (eng == .scalar) {
            ref_nl = iter0_nl;
            ref_s = iter0_s;
            ref_hash = iter0_hash;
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
            .verified = all_iters_ok,
        });
    }

    const mode_label = if (cold) "COLD-MAPPING" else "HOT";
    if (!markdown) {
        try w.print("Structural Index ({s}) | Size: {d:.2} MiB | Scalars: {s} | Offsets: {s} | Iters: {d}\n", .{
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
        try w.print("### jrip Structural Index ({s}, scalars=`{s}`, offsets=`{s}`)\n", .{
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
    try ensureAllRowsVerified(rows.items);
}

fn cmdGen(gpa: std.mem.Allocator, io: Io, w: *Io.Writer, args: []const []const u8) !void {
    if (args.len == 0) {
        std.debug.print("Usage: jrip gen --out <path> [--size-mb <N>]\n", .{});
        return error.InvalidArgument;
    }

    var out_path: ?[]const u8 = null;
    var size_mb: usize = 16;

    var end_of_opts = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (!end_of_opts and std.mem.eql(u8, a, "--")) {
            end_of_opts = true;
            continue;
        }
        if (!end_of_opts and isHelp(a)) {
            try w.writeAll("Usage: jrip gen --out <path> [--size-mb <N>]\n\nGenerates a synthetic skewed-line-length JSONL corpus.\n");
            return;
        }
        if (!end_of_opts and std.mem.startsWith(u8, a, "-") and a.len > 1) {
            const flag = parseFlag(a);
            if (std.mem.eql(u8, flag.name, "--out")) {
                out_path = try takeValue(flag, args, &i);
            } else if (std.mem.eql(u8, flag.name, "--size-mb")) {
                const parsed = try std.fmt.parseInt(usize, try takeValue(flag, args, &i), 10);
                if (parsed < 1) {
                    std.debug.print("error: --size-mb must be >= 1\n", .{});
                    return error.InvalidArgument;
                }
                size_mb = parsed;
            } else {
                std.debug.print("error: unknown argument for gen: {s}\n", .{a});
                return error.UnknownFlag;
            }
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
            const in_tok = 500 + rnd.uintLessThan(u32, 40000);
            const cache_read = rnd.uintLessThan(u32, in_tok);
            const out_tok = 50 + rnd.uintLessThan(u32, 2000);
            try line_buf.print(
                gpa,
                "{{\"ts\":{d},\"session\":\"sess-{d}\",\"type\":\"assistant\",\"usage\":{{\"input_tokens\":{d},\"cache_read_input_tokens\":{d},\"output_tokens\":{d}}},\"text\":\"Applying patch and running tests.\"}}\n",
                .{ ts_sec, line_idx % 16, in_tok, cache_read, out_tok },
            );
        } else if (r < 12) {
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

test "writeMatchedLines terminates and deduplicates on CRLF, LF, empty lines, and color" {
    const gpa = std.testing.allocator;
    const sample = "alpha\r\nbeta\r\n\r\naaa\n";

    // Matching `\r`, `\n`, `\r\n`, and `a` must always terminate and emit deduplicated lines.
    for ([_][]const u8{ "\r", "\n", "\r\n", "a" }) |pat| {
        var res = try jrip.scanBufferOwned(gpa, sample, 0, .{
            .engine = .scalar,
            .pattern = pat,
            .collect_matches = true,
        });
        defer res.deinit();

        var out_buf: [512]u8 = undefined;
        var out_w: Io.Writer = .fixed(&out_buf);
        var printed: usize = 0;
        var hit_limit = false;
        var hl: std.ArrayList(HighlightRange) = .empty;
        defer hl.deinit(gpa);

        try writeMatchedLines(gpa, &out_w, sample, res.match_offsets, pat.len, 0, false, "", std.mem.eql(u8, pat, "a"), &printed, &hit_limit, &hl);
        const written = out_w.buffered();

        if (std.mem.eql(u8, pat, "a")) {
            try std.testing.expectEqual(@as(usize, 3), printed);
            try std.testing.expect(std.mem.indexOf(u8, written, ansi_match ++ "a" ++ ansi_reset) != null);
        } else if (std.mem.eql(u8, pat, "\r") or std.mem.eql(u8, pat, "\r\n")) {
            try std.testing.expectEqual(@as(usize, 3), printed);
            try std.testing.expectEqualStrings("alpha\nbeta\n\n", written);
        } else {
            try std.testing.expectEqual(@as(usize, 4), printed);
        }
    }
}

test "writeMultiMatchedLines terminates on CRLF and highlights multiple patterns" {
    const gpa = std.testing.allocator;
    const sample = "foo bar\r\nbaz\r\n";
    const pats = [_][]const u8{ "\r", "foo", "bar" };
    var res = try jrip.scanMultiOwned(gpa, sample, 0, .{
        .engine = .scalar,
        .patterns = &pats,
        .collect_matches = true,
    });
    defer res.deinit();

    var out_buf: [512]u8 = undefined;
    var out_w: Io.Writer = .fixed(&out_buf);
    var printed: usize = 0;
    var hit_limit = false;
    var hl: std.ArrayList(HighlightRange) = .empty;
    defer hl.deinit(gpa);

    try writeMultiMatchedLines(gpa, &out_w, sample, res.matches, &pats, 0, false, "", true, &printed, &hit_limit, &hl);
    try std.testing.expectEqual(@as(usize, 2), printed);
    const written = out_w.buffered();
    try std.testing.expect(std.mem.indexOf(u8, written, ansi_match ++ "foo" ++ ansi_reset) != null);
    try std.testing.expect(std.mem.indexOf(u8, written, ansi_match ++ "bar" ++ ansi_reset) != null);
}

test "writeExtractedRecord preserves JSON string vs scalar types and decodes UTF-16 surrogates" {
    const gpa = std.testing.allocator;
    const sample = "{\"s_num\":\"123\",\"s_bool\":\"true\",\"s_null\":\"null\",\"s_obj\":\"{x}\",\"n\":123,\"b\":true,\"emoji\":\"hi \\uD83D\\uDE00\"}\n";
    var idx = try jrip.indexStructureOwned(gpa, sample, .{
        .engine = .neon,
        .include_scalars = true,
        .collect_offsets = true,
    });
    defer idx.deinit();

    var cur = jrip.StructuralCursor.init(sample, idx.structural_offsets);
    const rec = cur.nextLine().?;
    const fields = [_][]const u8{ "s_num", "s_bool", "s_null", "s_obj", "n", "b", "emoji" };

    var out_buf: [1024]u8 = undefined;
    var out_w: Io.Writer = .fixed(&out_buf);
    try std.testing.expect(try writeExtractedRecord(gpa, &out_w, rec, &fields, false, true));

    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, std.mem.trimEnd(u8, out_w.buffered(), "\n"), .{});
    defer parsed.deinit();

    const obj = parsed.value.object;
    try std.testing.expect(obj.get("s_num").? == .string);
    try std.testing.expectEqualStrings("123", obj.get("s_num").?.string);
    try std.testing.expect(obj.get("s_bool").? == .string);
    try std.testing.expectEqualStrings("true", obj.get("s_bool").?.string);
    try std.testing.expect(obj.get("s_null").? == .string);
    try std.testing.expectEqualStrings("null", obj.get("s_null").?.string);
    try std.testing.expect(obj.get("s_obj").? == .string);
    try std.testing.expectEqualStrings("{x}", obj.get("s_obj").?.string);
    try std.testing.expect(obj.get("n").? == .integer);
    try std.testing.expectEqual(@as(i64, 123), obj.get("n").?.integer);
    try std.testing.expect(obj.get("b").? == .bool);
    try std.testing.expectEqual(true, obj.get("b").?.bool);
    try std.testing.expectEqualStrings("hi 😀", obj.get("emoji").?.string);
}

test "ensureAllRowsVerified rejects MISMATCH rows" {
    const ok_rows = [_]EngineBenchRow{.{
        .engine = .scalar,
        .bytes = 1,
        .newlines = 0,
        .matches = 0,
        .p50_ns = 1,
        .p99_ns = 1,
        .min_ns = 1,
        .gpu_p50_ns = 0,
        .verified = true,
    }};
    try ensureAllRowsVerified(&ok_rows);

    const bad_rows = [_]EngineBenchRow{.{
        .engine = .neon,
        .bytes = 1,
        .newlines = 0,
        .matches = 1,
        .p50_ns = 1,
        .p99_ns = 1,
        .min_ns = 1,
        .gpu_p50_ns = 0,
        .verified = false,
    }};
    try std.testing.expectError(error.BenchmarkVerificationFailed, ensureAllRowsVerified(&bad_rows));
}

test "writeExtractedRecord handles unescape, invalid escapes, invalid scalars, writeJsonEscaped control chars, and LF output" {
    const gpa = std.testing.allocator;

    // 1. unescape=true TSV mode & invalid-escape / invalid-number --json fallbacks
    {
        const sample = "{\"s\":\"a\\nb\\uD83D\\uDE00\",\"bad_esc\":\"\\x\",\"bad_num\":tru}\n";
        var idx = try jrip.indexStructureOwned(gpa, sample, .{
            .engine = .neon,
            .include_scalars = true,
            .collect_offsets = true,
        });
        defer idx.deinit();
        var cur = jrip.StructuralCursor.init(sample, idx.structural_offsets);
        const rec = cur.nextLine().?;

        var tsv_buf: [256]u8 = undefined;
        var tsv_w: Io.Writer = .fixed(&tsv_buf);
        try std.testing.expect(try writeExtractedRecord(gpa, &tsv_w, rec, &.{"s"}, true, false));
        try std.testing.expectEqualStrings("a\nb😀\n", tsv_w.buffered());

        var json_buf: [256]u8 = undefined;
        var json_w: Io.Writer = .fixed(&json_buf);
        try std.testing.expect(try writeExtractedRecord(gpa, &json_w, rec, &.{ "bad_esc", "bad_num" }, false, true));
        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, std.mem.trimEnd(u8, json_w.buffered(), "\n"), .{});
        defer parsed.deinit();
        try std.testing.expectEqualStrings("\\x", parsed.value.object.get("bad_esc").?.string);
        try std.testing.expectEqualStrings("tru", parsed.value.object.get("bad_num").?.string);
    }

    // 2. writeJsonEscaped escapes control chars including \b, \f, and 0x00..0x1F
    {
        var out_buf: [128]u8 = undefined;
        var out_w: Io.Writer = .fixed(&out_buf);
        try writeJsonEscaped(&out_w, "\x00\x08\x0c\x1f\t\r\n\"\\");
        try std.testing.expectEqualStrings("\"\\u0000\\b\\f\\u001f\\t\\r\\n\\\"\\\\\"", out_w.buffered());
    }

    // 3. writeMatchedLines exact output for pat == "\n"
    {
        const lines = "first\nsecond\n";
        var res = try jrip.scanBufferOwned(gpa, lines, 0, .{
            .engine = .scalar,
            .pattern = "\n",
            .collect_newlines = false,
            .collect_matches = true,
        });
        defer res.deinit();
        var out_buf: [64]u8 = undefined;
        var out_w: Io.Writer = .fixed(&out_buf);
        var printed: usize = 0;
        var hit_limit = false;
        var hl: std.ArrayList(HighlightRange) = .empty;
        defer hl.deinit(gpa);
        try writeMatchedLines(gpa, &out_w, lines, res.match_offsets, 1, 0, false, "", false, &printed, &hit_limit, &hl);
        try std.testing.expectEqualStrings("first\nsecond\n", out_w.buffered());
        try std.testing.expectEqual(@as(usize, 2), printed);
    }
}
