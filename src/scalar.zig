const std = @import("std");
const types = @import("types.zig");

/// Sequential CPU baseline scanner.
///
/// Serves both as:
/// 1. The clean Baseline for throughput/latency comparison against SIMD/NEON/Metal.
/// 2. The exact ground-truth oracle for Phase 1 (raw byte scan) and Phase 2
///    (quote & backslash-parity aware scan).
pub fn scan(data: []const u8, opts: types.ScanOptions, out: types.ScanOutput) types.ScanStats {
    var stats = types.ScanStats{
        .bytes_scanned = data.len,
        .engine_used = .scalar,
    };

    const pat = opts.pattern;
    const pat_len = pat.len;
    const collect_nl = opts.collect_newlines and out.newline_offsets.len > 0;
    const collect_m = opts.collect_matches and out.match_offsets.len > 0;

    if (opts.quote_mode == .any) {
        scanPhase1(data, pat, collect_nl, collect_m, out, &stats);
    } else {
        scanPhase2(data, pat, opts.quote_mode, collect_nl, collect_m, out, &stats);
    }

    _ = pat_len;
    return stats;
}

fn scanPhase1(
    data: []const u8,
    pat: []const u8,
    collect_nl: bool,
    collect_m: bool,
    out: types.ScanOutput,
    stats: *types.ScanStats,
) void {
    const pat_len = pat.len;
    const first_byte: u8 = if (pat_len > 0) pat[0] else 0;
    const last_byte: u8 = if (pat_len > 0) pat[pat_len - 1] else 0;

    var nl_count: u64 = 0;
    var nl_written: u64 = 0;
    var m_count: u64 = 0;
    var m_written: u64 = 0;
    var truncated = false;

    for (data, 0..) |b, i| {
        if (b == '\n') {
            if (collect_nl) {
                if (nl_written < out.newline_offsets.len) {
                    out.newline_offsets[@intCast(nl_written)] = @intCast(i);
                    nl_written += 1;
                } else {
                    truncated = true;
                }
            }
            nl_count += 1;
        }
        if (pat_len > 0 and b == first_byte and i + pat_len <= data.len) {
            if (pat_len == 1 or (data[i + pat_len - 1] == last_byte and std.mem.eql(u8, data[i .. i + pat_len], pat))) {
                if (collect_m) {
                    if (m_written < out.match_offsets.len) {
                        out.match_offsets[@intCast(m_written)] = @intCast(i);
                        m_written += 1;
                    } else {
                        truncated = true;
                    }
                }
                m_count += 1;
            }
        }
    }

    stats.newline_count = nl_count;
    stats.newlines_written = nl_written;
    stats.match_count = m_count;
    stats.matches_written = m_written;
    stats.truncated = truncated;
}

fn scanPhase2(
    data: []const u8,
    pat: []const u8,
    quote_mode: types.QuoteMode,
    collect_nl: bool,
    collect_m: bool,
    out: types.ScanOutput,
    stats: *types.ScanStats,
) void {
    const pat_len = pat.len;
    const first_byte: u8 = if (pat_len > 0) pat[0] else 0;
    const last_byte: u8 = if (pat_len > 0) pat[pat_len - 1] else 0;

    var in_quote = false;
    var odd_backslash = false;

    var nl_count: u64 = 0;
    var nl_written: u64 = 0;
    var m_count: u64 = 0;
    var m_written: u64 = 0;
    var truncated = false;

    for (data, 0..) |b, i| {
        // Record quote state *before* consuming byte `i`.
        // Note: a structural opening `"` starts at the boundary of a string; we evaluate
        // matches against the pre-byte `in_quote` state, except when matching an opening `"`
        // pattern outside strings (e.g., searching for `"input_tokens"` outside strings).
        const pre_in_quote = in_quote;

        if (b == '\n') {
            if (collect_nl) {
                if (nl_written < out.newline_offsets.len) {
                    out.newline_offsets[@intCast(nl_written)] = @intCast(i);
                    nl_written += 1;
                } else {
                    truncated = true;
                }
            }
            nl_count += 1;
            // In JSONL, each line is an independent JSON document; reset quote state on newline
            // so malformed records never poison subsequent lines.
            in_quote = false;
            odd_backslash = false;
            continue;
        }

        if (pat_len > 0 and b == first_byte and i + pat_len <= data.len) {
            const want_match = switch (quote_mode) {
                .any => true,
                .outside_string => !pre_in_quote,
                .inside_string => pre_in_quote,
            };
            if (want_match and (pat_len == 1 or (data[i + pat_len - 1] == last_byte and std.mem.eql(u8, data[i .. i + pat_len], pat)))) {
                if (collect_m) {
                    if (m_written < out.match_offsets.len) {
                        out.match_offsets[@intCast(m_written)] = @intCast(i);
                        m_written += 1;
                    } else {
                        truncated = true;
                    }
                }
                m_count += 1;
            }
        }

        if (b == '\\') {
            if (in_quote) {
                odd_backslash = !odd_backslash;
            } else {
                odd_backslash = false;
            }
        } else if (b == '"') {
            if (!odd_backslash) {
                in_quote = !in_quote;
            }
            odd_backslash = false;
        } else {
            odd_backslash = false;
        }
    }

    stats.newline_count = nl_count;
    stats.newlines_written = nl_written;
    stats.match_count = m_count;
    stats.matches_written = m_written;
    stats.truncated = truncated;
}

test "scalar Phase 1 counts newlines and pattern offsets" {
    const sample =
        "{\"type\":\"msg\",\"input_tokens\":100}\n" ++
        "{\"type\":\"tool\",\"text\":\"fake \\\"input_tokens\\\":999\"}\n" ++
        "{\"type\":\"msg\",\"input_tokens\":250}\n";

    var nl_buf: [16]u64 = undefined;
    var m_buf: [16]u64 = undefined;
    const stats = scan(sample, .{
        .engine = .scalar,
        .quote_mode = .any,
        .pattern = "input_tokens",
        .collect_newlines = true,
        .collect_matches = true,
    }, .{
        .newline_offsets = &nl_buf,
        .match_offsets = &m_buf,
    });

    try std.testing.expectEqual(@as(u64, 3), stats.newline_count);
    try std.testing.expectEqual(@as(u64, 3), stats.match_count);
    try std.testing.expectEqual(@as(u64, 3), stats.newlines_written);
    try std.testing.expectEqual(@as(u64, 3), stats.matches_written);
}

test "scalar Phase 2 distinguishes escaped quotes and inside/outside strings" {
    const sample =
        "{\"key\":\"hello \\\"secret\\\" \\\\\",\"key\":1}\n";
    var m_out: [8]u64 = undefined;
    var m_in: [8]u64 = undefined;

    const s_out = scan(sample, .{
        .engine = .scalar,
        .quote_mode = .outside_string,
        .pattern = "\"key\"",
    }, .{ .match_offsets = &m_out });

    const s_in = scan(sample, .{
        .engine = .scalar,
        .quote_mode = .inside_string,
        .pattern = "secret",
    }, .{ .match_offsets = &m_in });

    try std.testing.expectEqual(@as(u64, 2), s_out.match_count);
    try std.testing.expectEqual(@as(u64, 1), s_in.match_count);
}

/// Sequential multi-pattern oracle supporting Phase 1 (`.any`) and Phase 2 (`.outside_string`/`.inside_string`).
/// At each byte `i`, checks patterns in ascending ID order `0..patterns.len-1`.
pub fn scanMulti(
    data: []const u8,
    opts: types.MultiScanOptions,
    out: types.MultiScanOutput,
) types.MultiScanStats {
    var stats = types.MultiScanStats{
        .bytes_scanned = data.len,
        .engine_used = .scalar,
    };

    const np = @min(opts.patterns.len, types.max_multi_patterns);
    for (0..@min(out.pattern_counts.len, np)) |p| {
        out.pattern_counts[p] = 0;
    }

    const collect_nl = opts.collect_newlines and out.newline_offsets.len > 0;
    const collect_m = opts.collect_matches and out.matches.len > 0;

    var in_quote = false;
    var odd_backslash = false;
    var nl_count: u64 = 0;
    var nl_written: u64 = 0;
    var m_count: u64 = 0;
    var m_written: u64 = 0;
    var truncated = false;

    for (data, 0..) |b, i| {
        const pre_in_quote = in_quote;

        if (b == '\n') {
            if (collect_nl) {
                if (nl_written < out.newline_offsets.len) {
                    out.newline_offsets[@intCast(nl_written)] = @intCast(i);
                    nl_written += 1;
                } else {
                    truncated = true;
                }
            }
            nl_count += 1;
            if (opts.quote_mode != .any) {
                in_quote = false;
                odd_backslash = false;
                continue;
            }
        }

        const want_match = switch (opts.quote_mode) {
            .any => true,
            .outside_string => !pre_in_quote,
            .inside_string => pre_in_quote,
        };
        if (want_match) {
            for (0..np) |p| {
                const pat = opts.patterns[p];
                if (pat.len == 0 or pat[0] != b or i + pat.len > data.len) continue;
                if (pat.len == 1 or (data[i + pat.len - 1] == pat[pat.len - 1] and std.mem.eql(u8, data[i .. i + pat.len], pat))) {
                    if (collect_m) {
                        if (m_written < out.matches.len) {
                            out.matches[@intCast(m_written)] = .{
                                .offset = @intCast(i),
                                .pattern_id = @intCast(p),
                            };
                            m_written += 1;
                        } else {
                            truncated = true;
                        }
                    }
                    if (p < out.pattern_counts.len) {
                        out.pattern_counts[p] += 1;
                    }
                    m_count += 1;
                }
            }
        }

        if (opts.quote_mode != .any) {
            if (b == '\\') {
                odd_backslash = if (in_quote) !odd_backslash else false;
            } else if (b == '"') {
                if (!odd_backslash) {
                    in_quote = !in_quote;
                }
                odd_backslash = false;
            } else {
                odd_backslash = false;
            }
        }
    }

    stats.newline_count = nl_count;
    stats.newlines_written = nl_written;
    stats.match_count = m_count;
    stats.matches_written = m_written;
    stats.truncated = truncated;
    return stats;
}

/// Exact ground-truth oracle for `simdjson`-compatible Stage 1 structural indexing.
/// Marks `{ } [ ] : ,`, opening `"`, record-boundary `\n`, and (optionally) the
/// first byte of non-string scalars (numbers, `true`, `false`, `null`).
pub fn indexStage1(
    data: []const u8,
    opts: types.Stage1Options,
    out: types.Stage1Output,
) types.Stage1Stats {
    var stats = types.Stage1Stats{
        .bytes_scanned = data.len,
        .engine_used = .scalar,
    };

    const collect_s = opts.collect_offsets and out.structural_offsets.len > 0;
    const collect_nl = opts.collect_offsets and out.newline_offsets.len > 0;

    var in_quote = false;
    var odd_backslash = false;
    var prev_was_delim = true;

    var nl_count: u64 = 0;
    var nl_written: u64 = 0;
    var s_count: u64 = 0;
    var s_written: u64 = 0;
    var truncated = false;

    for (data, 0..) |b, i| {
        const pre_in_quote = in_quote;

        if (b == '\n') {
            if (collect_nl) {
                if (nl_written < out.newline_offsets.len) {
                    out.newline_offsets[@intCast(nl_written)] = @intCast(i);
                    nl_written += 1;
                } else {
                    truncated = true;
                }
            }
            nl_count += 1;
            if (collect_s) {
                if (s_written < out.structural_offsets.len) {
                    out.structural_offsets[@intCast(s_written)] = @intCast(i);
                    s_written += 1;
                } else {
                    truncated = true;
                }
            }
            s_count += 1;
            in_quote = false;
            odd_backslash = false;
            prev_was_delim = true;
            continue;
        }

        const is_op = (b == '{' or b == '}' or b == '[' or b == ']' or b == ':' or b == ',');
        const is_ws = (b == ' ' or b == '\t' or b == '\r');
        const is_open_q = (!pre_in_quote and b == '"');
        const is_scalar_start = opts.include_scalars and !pre_in_quote and prev_was_delim and !is_op and !is_ws and b != '"';

        if ((!pre_in_quote and is_op) or is_open_q or is_scalar_start) {
            if (collect_s) {
                if (s_written < out.structural_offsets.len) {
                    out.structural_offsets[@intCast(s_written)] = @intCast(i);
                    s_written += 1;
                } else {
                    truncated = true;
                }
            }
            s_count += 1;
        }

        prev_was_delim = (!pre_in_quote) and (is_op or is_ws);

        if (b == '\\') {
            odd_backslash = if (in_quote) !odd_backslash else false;
        } else if (b == '"') {
            if (!odd_backslash) {
                in_quote = !in_quote;
            }
            odd_backslash = false;
        } else {
            odd_backslash = false;
        }
    }

    stats.newline_count = nl_count;
    stats.newlines_written = nl_written;
    stats.structural_count = s_count;
    stats.structurals_written = s_written;
    stats.truncated = truncated;
    return stats;
}
