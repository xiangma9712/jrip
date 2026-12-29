const std = @import("std");
const types = @import("types.zig");

/// Phase 2 Parallel 2-Pass Quote & Backslash-Parity Engine.
///
/// Architectural overview (matches the GPU MSL 2-pass design):
/// - **Pass 1 (Chunk-local state transition, embarrassingly parallel):**
///   Each fixed-size chunk (e.g. 64 bytes or 4096 bytes) computes its exact finite-state
///   transfer function `ChunkTransition` mapping each of the 4 possible entry states
///   `(in_quote ∈ {0,1}, in_odd_bs ∈ {0,1})` to the exact exit state `(out_quote, out_odd_bs)`.
///   This handles arbitrarily long backslash runs crossing chunk boundaries (`\\\\...\"`)
///   and JSONL newline resets (`\n` resets state to `(0, 0)`) with 100% mathematical exactness.
///
/// - **Prefix Scan (Associative composition over chunks):**
///   Starting from `(in_quote = 0, in_odd_bs = 0)` at chunk 0, compose transitions to
///   materialize the exact entry state `entry_state[c]` for every chunk `c`.
///   Because transition composition is associative (`(f ∘ g)(s) = g(f(s))`), this step
///   is also parallelizable via Blelloch / Kogge-Stone prefix scan on GPU.
///
/// - **Pass 2 (Parallel chunk scan with exact boundary state):**
///   Every chunk independently scans its bytes starting from `entry_state[c]`, producing
///   exact `inside_string` / `outside_string` masks and filtered pattern matches.

pub const State = packed struct(u2) {
    in_quote: u1 = 0,
    odd_bs: u1 = 0,

    pub inline fn idx(self: State) u2 {
        return @bitCast(self);
    }

    pub inline fn fromIdx(i: u2) State {
        return @bitCast(i);
    }
};

/// 4-entry transition table for a chunk: `next[s]` is the exit state given entry state `s`.
/// Fits in a single `u8` (4 × 2 bits)!
pub const ChunkTransition = struct {
    next: [4]State,

    pub const identity = ChunkTransition{
        .next = .{
            State.fromIdx(0),
            State.fromIdx(1),
            State.fromIdx(2),
            State.fromIdx(3),
        },
    };

    /// Associative composition: apply `self` then `other`.
    pub inline fn compose(self: ChunkTransition, other: ChunkTransition) ChunkTransition {
        return .{
            .next = .{
                other.next[self.next[0].idx()],
                other.next[self.next[1].idx()],
                other.next[self.next[2].idx()],
                other.next[self.next[3].idx()],
            },
        };
    }

    pub inline fn apply(self: ChunkTransition, s: State) State {
        return self.next[s.idx()];
    }
};

inline fn stepByte(state: State, b: u8) State {
    if (b == '\n') {
        return .{ .in_quote = 0, .odd_bs = 0 };
    }
    if (b == '\\') {
        return .{
            .in_quote = state.in_quote,
            .odd_bs = if (state.in_quote == 1) state.odd_bs ^ 1 else 0,
        };
    }
    if (b == '"') {
        return .{
            .in_quote = if (state.odd_bs == 0) state.in_quote ^ 1 else state.in_quote,
            .odd_bs = 0,
        };
    }
    return .{ .in_quote = state.in_quote, .odd_bs = 0 };
}

/// Pass 1: Compute the exact 4-state transition table for `chunk`.
///
/// Fast-path optimization:
/// Uses 64-bit / SIMD-friendly detection to skip chunks containing no `"`, `\`, or `\n`
/// in O(len/16) — any chunk without quotes/backslashes/newlines simply clears `odd_bs`
/// while preserving `in_quote`!
pub fn computeChunkTransition(chunk: []const u8) ChunkTransition {
    if (chunk.len == 0) return ChunkTransition.identity;

    // Fast SIMD pre-check: if chunk contains no `"`, `\`, or `\n`,
    // then every byte just resets odd_bs = 0 while preserving in_quote.
    const Vec16 = @Vector(16, u8);
    const v_q: Vec16 = @splat('"');
    const v_bs: Vec16 = @splat('\\');
    const v_nl: Vec16 = @splat('\n');

    var has_special = false;
    var pos: usize = 0;
    while (pos + 16 <= chunk.len) : (pos += 16) {
        const v: Vec16 = chunk[pos..][0..16].*;
        const any_s = (v == v_q) | (v == v_bs) | (v == v_nl);
        if (@reduce(.Or, any_s)) {
            has_special = true;
            break;
        }
    }
    if (!has_special) {
        while (pos < chunk.len) : (pos += 1) {
            const b = chunk[pos];
            if (b == '"' or b == '\\' or b == '\n') {
                has_special = true;
                break;
            }
        }
    }
    if (!has_special) {
        return .{
            .next = .{
                .{ .in_quote = 0, .odd_bs = 0 },
                .{ .in_quote = 1, .odd_bs = 0 },
                .{ .in_quote = 0, .odd_bs = 0 },
                .{ .in_quote = 1, .odd_bs = 0 },
            },
        };
    }

    // Evaluate all 4 entry states across the chunk.
    // Because we can fuse all 4 states in registers, this has zero heap allocations.
    var s0 = State.fromIdx(0);
    var s1 = State.fromIdx(1);
    var s2 = State.fromIdx(2);
    var s3 = State.fromIdx(3);
    for (chunk) |b| {
        s0 = stepByte(s0, b);
        s1 = stepByte(s1, b);
        s2 = stepByte(s2, b);
        s3 = stepByte(s3, b);
    }
    return .{ .next = .{ s0, s1, s2, s3 } };
}

/// Full 2-pass parallel-ready quote-aware scan over `data`.
/// Uses `chunk_size` (default 4096 bytes) so Pass 1 + Prefix Scan + Pass 2 run
/// with tiny metadata overhead (1 byte per 4 KiB = 0.024% memory overhead).
pub fn scanTwoPass(
    allocator: std.mem.Allocator,
    data: []const u8,
    opts: types.ScanOptions,
    out: types.ScanOutput,
) !types.ScanStats {
    const chunk_size: usize = 4096;
    const num_chunks = (data.len + chunk_size - 1) / chunk_size;

    var stats = types.ScanStats{
        .bytes_scanned = data.len,
        .engine_used = .simd,
    };
    if (num_chunks == 0) return stats;

    // Pass 1: independent chunk transition calculation
    const transitions = try allocator.alloc(ChunkTransition, num_chunks);
    defer allocator.free(transitions);

    for (0..num_chunks) |ci| {
        const start = ci * chunk_size;
        const end = @min(start + chunk_size, data.len);
        transitions[ci] = computeChunkTransition(data[start..end]);
    }

    // Prefix scan: resolve exact entry state for every chunk
    const entry_states = try allocator.alloc(State, num_chunks);
    defer allocator.free(entry_states);

    var cur = State{ .in_quote = 0, .odd_bs = 0 };
    for (0..num_chunks) |ci| {
        entry_states[ci] = cur;
        cur = transitions[ci].apply(cur);
    }

    // Pass 2: chunk scan with exact boundary state
    const pat = opts.pattern;
    const pat_len = pat.len;
    const first_byte: u8 = if (pat_len > 0) pat[0] else 0;
    const last_byte: u8 = if (pat_len > 0) pat[pat_len - 1] else 0;
    const collect_nl = opts.collect_newlines and out.newline_offsets.len > 0;
    const collect_m = opts.collect_matches and out.match_offsets.len > 0;

    var nl_count: u64 = 0;
    var nl_written: u64 = 0;
    var m_count: u64 = 0;
    var m_written: u64 = 0;
    var truncated = false;

    for (0..num_chunks) |ci| {
        const start = ci * chunk_size;
        const end = @min(start + chunk_size, data.len);
        var st = entry_states[ci];

        var i = start;
        while (i < end) : (i += 1) {
            const b = data[i];
            const pre_in_quote = st.in_quote == 1;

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
                st = .{ .in_quote = 0, .odd_bs = 0 };
                continue;
            }

            if (pat_len > 0 and b == first_byte and i + pat_len <= data.len) {
                const want_match = switch (opts.quote_mode) {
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

            st = stepByte(st, b);
        }
    }

    stats.newline_count = nl_count;
    stats.newlines_written = nl_written;
    stats.match_count = m_count;
    stats.matches_written = m_written;
    stats.truncated = truncated;
    return stats;
}

test "Phase 2 two-pass matches scalar oracle across 4096-byte boundary backslash runs" {
    const scalar = @import("scalar.zig");
    const gpa = std.testing.allocator;

    // Build a nasty payload with long escaped strings and backslash runs straddling 4096B chunk boundaries!
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(gpa);

    try buf.appendSlice(gpa, "{\"key\":\"");
    // Fill up to offset 4093 with regular chars, then place 5 backslashes straddling 4096!
    while (buf.items.len < 4093) try buf.append(gpa, 'a');
    try buf.appendSlice(gpa, "\\\\\\\\\\\"token_inside\\\" ");
    try buf.appendSlice(gpa, "sk-proj-FAKEKEY12345");
    try buf.appendSlice(gpa, "\",\"real_key\":123,\"note\":\"fake \\\"real_key\\\"\"}\n");
    // Second line with even backslashes right before closing quote straddling another chunk
    try buf.appendSlice(gpa, "{\"real_key\":\"");
    while (buf.items.len < 8190) try buf.append(gpa, 'b');
    try buf.appendSlice(gpa, "\\\\\\\\\",\"real_key\":456}\n");

    const data = buf.items;
    var s_out: [32]u64 = undefined;
    var t_out: [32]u64 = undefined;

    for ([_]types.QuoteMode{ .outside_string, .inside_string }) |mode| {
        for ([_][]const u8{ "\"real_key\"", "sk-proj-", "token_inside" }) |pat| {
            const opts = types.ScanOptions{
                .quote_mode = mode,
                .pattern = pat,
                .collect_newlines = false,
                .collect_matches = true,
            };
            const ref = scalar.scan(data, opts, .{ .match_offsets = &s_out });
            const got = try scanTwoPass(gpa, data, opts, .{ .match_offsets = &t_out });

            try std.testing.expectEqual(ref.newline_count, got.newline_count);
            try std.testing.expectEqual(ref.match_count, got.match_count);
            try std.testing.expectEqualSlices(
                u64,
                s_out[0..@intCast(ref.matches_written)],
                t_out[0..@intCast(got.matches_written)],
            );
        }
    }
}
