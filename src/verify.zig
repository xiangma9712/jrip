//! Formal Algebraic Proofs & Deterministic Differential Fuzz Suite for `jrip`.
//!
//! Runs automatically inside `zig build test` across Debug, ReleaseSafe, and ReleaseFast:
//! 1. Finite Monoid Closure & Associativity Proof for the 4-state `ChunkTransition` table.
//! 2. Exhaustive 256-byte Proof of the `vqtbl1q_u8` Stage 1 structural classifier LUT.
//! 3. Exhaustive Proof of carry-free SWAR `swar_eq_exact` and `pack4_msb`.
//! 4. Exact 64-byte boundary matrix for `find_escaped_64` (single `\` at 0..63, runs 1..66).
//! 5. Differential Fuzzing (250+ adversarial corpora) asserting bit-for-bit agreement across
//!    `scalar`, `simd`, `neon`, `neon-mt`, and `metal` (when available).

const std = @import("std");
const build_options = @import("build_options");
const types = @import("types.zig");
const scalar = @import("scalar.zig");
const simd = @import("simd.zig");
const quote_state = @import("quote_state.zig");
const metal = @import("metal.zig");
const batch = @import("batch.zig");

extern const jrip_stage1_lo_cls: [16]u8;
extern const jrip_stage1_hi_cls: [16]u8;

fn encodeTransition(t: quote_state.ChunkTransition) u8 {
    return @as(u8, t.next[0].idx()) |
        (@as(u8, t.next[1].idx()) << 2) |
        (@as(u8, t.next[2].idx()) << 4) |
        (@as(u8, t.next[3].idx()) << 6);
}

fn decodeTransition(b: u8) quote_state.ChunkTransition {
    return .{
        .next = .{
            quote_state.State.fromIdx(@truncate(b & 3)),
            quote_state.State.fromIdx(@truncate((b >> 2) & 3)),
            quote_state.State.fromIdx(@truncate((b >> 4) & 3)),
            quote_state.State.fromIdx(@truncate((b >> 6) & 3)),
        },
    };
}

test "Formal Proof 1: 4-state ChunkTransition forms an associative monoid under BFS closure" {
    const id_byte = encodeTransition(quote_state.ChunkTransition.identity);
    try std.testing.expectEqual(@as(u8, 0xE4), id_byte);

    // Byte equivalence classes under quote/backslash/newline FSM
    const classes = [_]u8{ '"', '\\', '\n', 'a' };
    var visited: [256]bool = @splat(false);
    var monoid: [256]u8 = undefined;
    var count: usize = 0;

    visited[id_byte] = true;
    monoid[count] = id_byte;
    count += 1;

    var head: usize = 0;
    while (head < count) : (head += 1) {
        const cur = decodeTransition(monoid[head]);
        for (classes) |ch| {
            const step_t = quote_state.computeChunkTransition(&.{ch});
            const next_b = encodeTransition(cur.compose(step_t));
            if (!visited[next_b]) {
                visited[next_b] = true;
                monoid[count] = next_b;
                count += 1;
            }
        }
    }

    // Verify finite monoid is small and closed
    try std.testing.expect(count >= 4 and count <= 32);

    // Left/right identity laws for every element
    const id_t = quote_state.ChunkTransition.identity;
    for (monoid[0..count]) |a_b| {
        const a = decodeTransition(a_b);
        try std.testing.expectEqual(a_b, encodeTransition(id_t.compose(a)));
        try std.testing.expectEqual(a_b, encodeTransition(a.compose(id_t)));
    }

    // Exhaustive associativity across EVERY (a, b, c) triple in the reachable monoid
    for (monoid[0..count]) |a_b| {
        const a = decodeTransition(a_b);
        for (monoid[0..count]) |b_b| {
            const b = decodeTransition(b_b);
            const ab = a.compose(b);
            for (monoid[0..count]) |c_b| {
                const c = decodeTransition(c_b);
                const lhs = ab.compose(c);
                const rhs = a.compose(b.compose(c));
                try std.testing.expectEqual(encodeTransition(lhs), encodeTransition(rhs));
            }
        }
    }
}

test "Formal Proof 2: exhaustive 256-byte verification of production Stage 1 vqtbl1q_u8 LUT" {
    const lo_cls: [16]u8 = if (build_options.enable_neon) jrip_stage1_lo_cls else .{
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x02, 0x0A, 0x10, 0x04, 0x12, 0x00, 0x00,
    };
    const hi_cls: [16]u8 = if (build_options.enable_neon) jrip_stage1_hi_cls else .{
        0x02, 0x00, 0x05, 0x08, 0x00, 0x10, 0x00, 0x10,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    };

    for (0..256) |v| {
        const b: u8 = @intCast(v);
        const cls = lo_cls[b & 0x0F] & hi_cls[(b >> 4) & 0x0F];
        const lut_op = (cls & 0x1C) != 0;
        const lut_ws = (cls & 0x03) != 0;

        const ref_op = (b == '{' or b == '}' or b == '[' or b == ']' or b == ':' or b == ',');
        const ref_ws = (b == ' ' or b == '\t' or b == '\n' or b == '\r');

        try std.testing.expectEqual(ref_op, lut_op);
        try std.testing.expectEqual(ref_ws, lut_ws);

        // Also execute the real NEON Stage 1 kernel on 1-2B inputs AND full 64B NEON SIMD blocks
        const one = [_]u8{b};
        const two = [_]u8{ b, '1' };
        var s_ref: [16]u64 = undefined;
        var s_got: [16]u64 = undefined;
        var nl_ref: [16]u64 = undefined;
        var nl_got: [16]u64 = undefined;
        for ([_]bool{ false, true }) |inc_sc| {
            const sopts = types.Stage1Options{ .include_scalars = inc_sc, .collect_offsets = true };
            for ([_][]const u8{ &one, &two }) |inp| {
                const r = scalar.indexStage1(inp, sopts, .{ .structural_offsets = &s_ref, .newline_offsets = &nl_ref });
                const g = simd.indexStage1Neon(inp, sopts, .{ .structural_offsets = &s_got, .newline_offsets = &nl_got });
                try std.testing.expectEqual(r.newline_count, g.newline_count);
                try std.testing.expectEqual(r.structural_count, g.structural_count);
                try std.testing.expectEqualSlices(u64, s_ref[0..@intCast(r.structurals_written)], s_got[0..@intCast(g.structurals_written)]);
            }

            // Full 64-byte SIMD block sweep: hits `while (i + 64 <= end)` vqtbl1q_u8 path for every byte value.
            for ([_]usize{ 0, 1, 15, 16, 31, 32, 47, 48, 62, 63 }) |pos| {
                var blk: [64]u8 = @splat(' ');
                blk[pos] = b;
                const r64 = scalar.indexStage1(&blk, sopts, .{ .structural_offsets = &s_ref, .newline_offsets = &nl_ref });
                const g64 = simd.indexStage1Neon(&blk, sopts, .{ .structural_offsets = &s_got, .newline_offsets = &nl_got });
                try std.testing.expectEqual(r64.newline_count, g64.newline_count);
                try std.testing.expectEqual(r64.structural_count, g64.structural_count);
                try std.testing.expectEqualSlices(u64, s_ref[0..@intCast(r64.structurals_written)], s_got[0..@intCast(g64.structurals_written)]);
            }
        }
    }
}

fn swarEqExact(w: u32, splat: u32) u32 {
    const x = w ^ splat;
    const lo = (x & 0x7F7F7F7F) +% 0x7F7F7F7F;
    return ~(lo | x | 0x7F7F7F7F);
}

fn pack4Msb(m: u32) u32 {
    return (((m >> 7) *% 0x01020408) >> 24) & 0xF;
}

test "Formal Proof 3: exhaustive verification of carry-free SWAR swar_eq_exact and pack4_msb" {
    // Verify pack4_msb for all 16 possible MSB masks
    for (0..16) |bits| {
        var m: u32 = 0;
        if ((bits & 1) != 0) m |= 0x00000080;
        if ((bits & 2) != 0) m |= 0x00008000;
        if ((bits & 4) != 0) m |= 0x00800000;
        if ((bits & 8) != 0) m |= 0x80000000;
        try std.testing.expectEqual(@as(u32, @intCast(bits)), pack4Msb(m));
    }

    // Verify swar_eq_exact for all 256 x 256 (byte, target) pairs
    for (0..256) |target_i| {
        const target: u8 = @intCast(target_i);
        const splat = @as(u32, target) * 0x01010101;
        for (0..256) |byte_i| {
            const b: u8 = @intCast(byte_i);
            const word = @as(u32, b) * 0x01010101;
            const res = swarEqExact(word, splat);
            const expected: u32 = if (b == target) 0x80808080 else 0;
            try std.testing.expectEqual(expected, res);
        }
    }

    // Adjacent-byte borrow/carry stress words
    const stress = [_]u32{ 0x00010001, 0x01000100, 0x7F8000FF, 0xFF00017F, 0x0A090B0C, 0x225C0A22 };
    for (stress) |word| {
        for ([_]u8{ 0x00, 0x01, 0x0A, 0x22, 0x5C, 0x7F, 0x80, 0xFF }) |target| {
            const splat = @as(u32, target) * 0x01010101;
            const mask = pack4Msb(swarEqExact(word, splat));
            var ref_mask: u32 = 0;
            for (0..4) |lane| {
                const byte_val: u8 = @truncate(word >> @intCast(lane * 8));
                if (byte_val == target) ref_mask |= @as(u32, 1) << @intCast(lane);
            }
            try std.testing.expectEqual(ref_mask, mask);
        }
    }
}

test "Formal Proof 4: find_escaped_64 single-backslash positions 0..63 and runs 1..66" {
    const gpa = std.testing.allocator;
    const metal_ok = build_options.enable_metal and metal.isAvailable();
    const stride: usize = 192; // 3 * 64 == 0 (mod 64), so base + 64 + pos hits every residue 0..63 exactly once.
    const arena_cap: usize = 64 * stride + 66 * 80;
    const mapped_len = types.alignUp(arena_cap, types.apple_page_size);
    var big_arena = try batch.BatchArena.init(gpa, mapped_len);
    defer big_arena.deinit();

    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(gpa);

    var seen_mod64: u64 = 0;
    for (0..64) |pos| {
        const base = buf.items.len;
        var line: [stride]u8 = @splat(' ');
        line[0] = '{';
        line[1] = '"';
        for (2..64 + pos) |k| line[k] = 'x';
        const bs_rel = 64 + pos;
        line[bs_rel] = '\\';
        line[bs_rel + 1] = '"';
        line[bs_rel + 2] = 'Z';
        line[bs_rel + 3] = '"';
        line[bs_rel + 4] = '}';
        line[stride - 1] = '\n';
        seen_mod64 |= @as(u64, 1) << @intCast((base + bs_rel) % 64);
        try buf.appendSlice(gpa, &line);
    }
    // Proves every single even and odd mod-64 residue {0..63} was populated.
    try std.testing.expectEqual(~@as(u64, 0), seen_mod64);

    // Consecutive runs 1..66 straddling 64B chunk boundaries
    for (1..67) |run_len| {
        try buf.appendSlice(gpa, "{\"a\":\"");
        for (0..run_len) |_| try buf.append(gpa, '\\');
        try buf.appendSlice(gpa, "\"Z\",\"b\":\"Z\"}\n");
    }

    const data_len = buf.items.len;
    @memcpy(big_arena.buf[0..data_len], buf.items);
    const data = big_arena.buf[0..data_len];

    const nl_cap = data_len + 16;
    const nl_ref = try gpa.alloc(u64, nl_cap);
    defer gpa.free(nl_ref);
    const nl_got = try gpa.alloc(u64, nl_cap);
    defer gpa.free(nl_got);
    const m_cap = data_len + 16;
    const m_ref = try gpa.alloc(u64, m_cap);
    defer gpa.free(m_ref);
    const m_got = try gpa.alloc(u64, m_cap);
    defer gpa.free(m_got);

    for ([_]types.QuoteMode{ .outside_string, .inside_string }) |qm| {
        const opts = types.ScanOptions{
            .quote_mode = qm,
            .pattern = "Z",
            .collect_newlines = true,
            .collect_matches = true,
            .sort_gpu_offsets = true,
        };
        const ref = scalar.scan(data, opts, .{ .newline_offsets = nl_ref, .match_offsets = m_ref });
        const got = try simd.scanNeon(gpa, data, opts, .{ .newline_offsets = nl_got, .match_offsets = m_got });
        try std.testing.expectEqual(ref.newline_count, got.newline_count);
        try std.testing.expectEqual(ref.match_count, got.match_count);
        try std.testing.expectEqualSlices(u64, nl_ref[0..@intCast(ref.newlines_written)], nl_got[0..@intCast(got.newlines_written)]);
        try std.testing.expectEqualSlices(u64, m_ref[0..@intCast(ref.matches_written)], m_got[0..@intCast(got.matches_written)]);

        const mt = try simd.scanNeonMt(gpa, data, opts, .{ .newline_offsets = nl_got, .match_offsets = m_got });
        try std.testing.expectEqual(ref.newline_count, mt.newline_count);
        try std.testing.expectEqual(ref.match_count, mt.match_count);
        try std.testing.expectEqualSlices(u64, nl_ref[0..@intCast(ref.newlines_written)], nl_got[0..@intCast(mt.newlines_written)]);
        try std.testing.expectEqualSlices(u64, m_ref[0..@intCast(ref.matches_written)], m_got[0..@intCast(mt.matches_written)]);

        if (metal_ok) {
            const gpu = try metal.scan(data, mapped_len, opts, .{ .newline_offsets = nl_got, .match_offsets = m_got });
            try std.testing.expectEqual(ref.newline_count, gpu.newline_count);
            try std.testing.expectEqual(ref.match_count, gpu.match_count);
            try std.testing.expectEqualSlices(u64, nl_ref[0..@intCast(ref.newlines_written)], nl_got[0..@intCast(gpu.newlines_written)]);
            try std.testing.expectEqualSlices(u64, m_ref[0..@intCast(ref.matches_written)], m_got[0..@intCast(gpu.matches_written)]);
        }
    }
}

fn generateAdversarialCorpus(allocator: std.mem.Allocator, rnd: std.Random, target_len: usize) ![]u8 {
    const alphabet = [_]u8{
        '{',  '}',  '[', ']',  ':',  ',',  '"',  '\\',
        '\n', '\r', ' ', '\t', 'a',  'b',  'k',  's',
        '-',  'p',  '0', '1',  0x7F, 0x80, 0xC3, 0xFF,
    };
    const out = try allocator.alloc(u8, target_len);
    var i: usize = 0;
    while (i < target_len) {
        const roll = rnd.uintLessThan(u32, 100);
        if (roll < 8 and i + 8 <= target_len) {
            @memcpy(out[i .. i + 8], "sk-proj-");
            i += 8;
        } else if (roll < 14 and i + 4 <= target_len) {
            @memcpy(out[i .. i + 4], "AKIA");
            i += 4;
        } else if (roll < 20 and i + 2 <= target_len) {
            @memcpy(out[i .. i + 2], "\\\"");
            i += 2;
        } else if (roll < 25 and i + 4 <= target_len) {
            @memcpy(out[i .. i + 4], "\\\\\\\\");
            i += 4;
        } else {
            out[i] = alphabet[rnd.uintLessThan(usize, alphabet.len)];
            i += 1;
        }
    }
    return out;
}

test "Differential Fuzzing: 250+ adversarial corpora across all engines (Phase 1, Phase 2, Multi, Stage 1)" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xdead_beef_cafe_babe);
    const rnd = prng.random();

    const exact_lens = [_]usize{
        0, 1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 511, 512, 513, 2047, 2048, 2049, 4095, 4096, 4097,
    };

    const max_len: usize = 8192;
    const nl_ref = try gpa.alloc(u64, max_len + 16);
    defer gpa.free(nl_ref);
    const m_ref = try gpa.alloc(u64, max_len + 16);
    defer gpa.free(m_ref);
    const nl_got = try gpa.alloc(u64, max_len + 16);
    defer gpa.free(nl_got);
    const m_got = try gpa.alloc(u64, max_len + 16);
    defer gpa.free(m_got);
    const mm_ref = try gpa.alloc(types.MultiMatch, max_len * 2 + 16);
    defer gpa.free(mm_ref);
    const mm_got = try gpa.alloc(types.MultiMatch, max_len * 2 + 16);
    defer gpa.free(mm_got);

    const metal_ok = metal.isAvailable();
    var arena = if (metal_ok) try batch.BatchArena.init(gpa, 32 * 1024) else undefined;
    defer if (metal_ok) arena.deinit();

    const multi_pats = [_][]const u8{ "sk-proj-", "AKIA", "a", "\\\"" };
    const total_cases: usize = exact_lens.len + 230;

    for (0..total_cases) |tc| {
        const len = if (tc < exact_lens.len) exact_lens[tc] else rnd.uintLessThan(usize, max_len);
        const data = try generateAdversarialCorpus(gpa, rnd, len);
        defer gpa.free(data);

        const pat: []const u8 = switch (tc % 5) {
            0 => "",
            1 => "a",
            2 => "sk-proj-",
            3 => "AKIA",
            else => "\"k",
        };

        // Test Phase 1 & Phase 2 across engines
        for ([_]types.QuoteMode{ .any, .outside_string, .inside_string }) |qm| {
            const opts = types.ScanOptions{
                .quote_mode = qm,
                .pattern = pat,
                .collect_newlines = true,
                .collect_matches = true,
                .sort_gpu_offsets = true,
            };
            const ref = scalar.scan(data, opts, .{ .newline_offsets = nl_ref, .match_offsets = m_ref });

            const got_s = try simd.scanPortableSimd(gpa, data, opts, .{ .newline_offsets = nl_got, .match_offsets = m_got });
            try std.testing.expectEqual(ref.newline_count, got_s.newline_count);
            try std.testing.expectEqual(ref.match_count, got_s.match_count);
            try std.testing.expectEqualSlices(u64, nl_ref[0..@intCast(ref.newlines_written)], nl_got[0..@intCast(got_s.newlines_written)]);
            try std.testing.expectEqualSlices(u64, m_ref[0..@intCast(ref.matches_written)], m_got[0..@intCast(got_s.matches_written)]);

            const got_n = try simd.scanNeon(gpa, data, opts, .{ .newline_offsets = nl_got, .match_offsets = m_got });
            try std.testing.expectEqual(ref.newline_count, got_n.newline_count);
            try std.testing.expectEqual(ref.match_count, got_n.match_count);
            try std.testing.expectEqualSlices(u64, nl_ref[0..@intCast(ref.newlines_written)], nl_got[0..@intCast(got_n.newlines_written)]);
            try std.testing.expectEqualSlices(u64, m_ref[0..@intCast(ref.matches_written)], m_got[0..@intCast(got_n.matches_written)]);

            const got_mt = try simd.scanNeonMt(gpa, data, opts, .{ .newline_offsets = nl_got, .match_offsets = m_got });
            try std.testing.expectEqual(ref.newline_count, got_mt.newline_count);
            try std.testing.expectEqual(ref.match_count, got_mt.match_count);
            try std.testing.expectEqualSlices(u64, nl_ref[0..@intCast(ref.newlines_written)], nl_got[0..@intCast(got_mt.newlines_written)]);
            try std.testing.expectEqualSlices(u64, m_ref[0..@intCast(ref.matches_written)], m_got[0..@intCast(got_mt.matches_written)]);

            // Test Metal GPU zero-copy path on boundary cases and a deterministic sample of fuzz cases
            if (metal_ok and (tc < exact_lens.len or tc % 16 == 0)) {
                arena.reset();
                @memcpy(arena.buf[0..data.len], data);
                const mapped_len = if (data.len == 0) @as(usize, 0) else types.alignUp(data.len, types.apple_page_size);
                const got_g = try metal.scan(arena.buf[0..data.len], mapped_len, opts, .{ .newline_offsets = nl_got, .match_offsets = m_got });
                try std.testing.expectEqual(ref.newline_count, got_g.newline_count);
                try std.testing.expectEqual(ref.match_count, got_g.match_count);
                try std.testing.expectEqualSlices(u64, nl_ref[0..@intCast(ref.newlines_written)], nl_got[0..@intCast(got_g.newlines_written)]);
                try std.testing.expectEqualSlices(u64, m_ref[0..@intCast(ref.matches_written)], m_got[0..@intCast(got_g.matches_written)]);
            }
        }

        // Test Multi-Pattern (mixed 1-byte + multi-byte)
        if (tc < exact_lens.len or tc % 4 == 0) {
            var c_ref: [multi_pats.len]u64 = undefined;
            var c_got: [multi_pats.len]u64 = undefined;
            const mopts = types.MultiScanOptions{
                .quote_mode = if (tc % 3 == 0) .any else if (tc % 3 == 1) .outside_string else .inside_string,
                .patterns = &multi_pats,
                .collect_newlines = true,
                .collect_matches = true,
                .sort_gpu_offsets = true,
            };
            const mref = scalar.scanMulti(data, mopts, .{ .newline_offsets = nl_ref, .matches = mm_ref, .pattern_counts = &c_ref });
            const mgot = simd.scanMultiNeon(data, mopts, .{ .newline_offsets = nl_got, .matches = mm_got, .pattern_counts = &c_got });
            try std.testing.expectEqual(mref.match_count, mgot.match_count);
            try std.testing.expectEqualSlices(u64, &c_ref, &c_got);
            try std.testing.expectEqualSlices(types.MultiMatch, mm_ref[0..@intCast(mref.matches_written)], mm_got[0..@intCast(mgot.matches_written)]);

            if (metal_ok and mopts.quote_mode == .any and (tc < exact_lens.len or tc % 16 == 0)) {
                arena.reset();
                @memcpy(arena.buf[0..data.len], data);
                const mapped_len = if (data.len == 0) @as(usize, 0) else types.alignUp(data.len, types.apple_page_size);
                const mgpu = try metal.scanMulti(arena.buf[0..data.len], mapped_len, mopts, .{ .newline_offsets = nl_got, .matches = mm_got, .pattern_counts = &c_got });
                try std.testing.expectEqual(mref.match_count, mgpu.match_count);
                try std.testing.expectEqualSlices(u64, &c_ref, &c_got);
                try std.testing.expectEqualSlices(types.MultiMatch, mm_ref[0..@intCast(mref.matches_written)], mm_got[0..@intCast(mgpu.matches_written)]);
            }
        }

        // Test Stage 1 Structural Index
        if (tc < exact_lens.len or tc % 4 == 0) {
            for ([_]bool{ false, true }) |inc_sc| {
                const sopts = types.Stage1Options{ .include_scalars = inc_sc, .collect_offsets = true };
                const sref = scalar.indexStage1(data, sopts, .{ .structural_offsets = m_ref, .newline_offsets = nl_ref });
                const sgot = simd.indexStage1Neon(data, sopts, .{ .structural_offsets = m_got, .newline_offsets = nl_got });
                try std.testing.expectEqual(sref.newline_count, sgot.newline_count);
                try std.testing.expectEqual(sref.structural_count, sgot.structural_count);
                try std.testing.expectEqualSlices(u64, m_ref[0..@intCast(sref.structurals_written)], m_got[0..@intCast(sgot.structurals_written)]);
            }
        }
    }

    // Truncated buffer capacity edge cases (0, 1, 3)
    const trunc_data = "{\"k\":\"sk-proj-AAA\",\"k\":\"sk-proj-BBB\",\"k\":\"sk-proj-CCC\",\"k\":\"sk-proj-DDD\"}\n";
    for ([_]usize{ 0, 1, 3 }) |cap| {
        const opts = types.ScanOptions{ .quote_mode = .inside_string, .pattern = "sk-proj-", .collect_newlines = true, .collect_matches = true };
        var t_nl: [3]u64 = undefined;
        var t_m: [3]u64 = undefined;
        const ref = scalar.scan(trunc_data, opts, .{ .newline_offsets = t_nl[0..cap], .match_offsets = t_m[0..cap] });
        var g_nl: [3]u64 = undefined;
        var g_m: [3]u64 = undefined;
        const got = try simd.scanNeon(gpa, trunc_data, opts, .{ .newline_offsets = g_nl[0..cap], .match_offsets = g_m[0..cap] });
        try std.testing.expectEqual(ref.match_count, got.match_count);
        try std.testing.expectEqual(ref.matches_written, got.matches_written);
        try std.testing.expectEqual(ref.truncated, got.truncated);
        try std.testing.expectEqualSlices(u64, t_m[0..@intCast(ref.matches_written)], g_m[0..@intCast(got.matches_written)]);
    }

    // Newline-prefixed patterns must agree bit-for-bit across all engines
    const nl_pat_data = "{\"a\":1}\n{\"b\":2}\n\"x\\n{\"}\n{\"c\":3}\n";
    for ([_][]const u8{ "\n", "\n{" }) |nlpat| {
        for ([_]types.QuoteMode{ .any, .outside_string, .inside_string }) |qm| {
            const opts = types.ScanOptions{
                .quote_mode = qm,
                .pattern = nlpat,
                .collect_newlines = true,
                .collect_matches = true,
                .sort_gpu_offsets = true,
            };
            const ref = scalar.scan(nl_pat_data, opts, .{ .newline_offsets = nl_ref, .match_offsets = m_ref });
            const got_s = try simd.scanPortableSimd(gpa, nl_pat_data, opts, .{ .newline_offsets = nl_got, .match_offsets = m_got });
            const got_n = try simd.scanNeon(gpa, nl_pat_data, opts, .{ .newline_offsets = nl_got, .match_offsets = m_got });
            try std.testing.expectEqual(ref.match_count, got_s.match_count);
            try std.testing.expectEqual(ref.match_count, got_n.match_count);
            try std.testing.expectEqualSlices(u64, m_ref[0..@intCast(ref.matches_written)], m_got[0..@intCast(got_n.matches_written)]);

            const mp = [_][]const u8{ nlpat, "a" };
            var cr: [2]u64 = undefined;
            var cg: [2]u64 = undefined;
            const mopts = types.MultiScanOptions{ .quote_mode = qm, .patterns = &mp, .collect_newlines = true, .collect_matches = true };
            const mr = scalar.scanMulti(nl_pat_data, mopts, .{ .newline_offsets = nl_ref, .matches = mm_ref, .pattern_counts = &cr });
            const mg = simd.scanMultiNeon(nl_pat_data, mopts, .{ .newline_offsets = nl_got, .matches = mm_got, .pattern_counts = &cg });
            try std.testing.expectEqual(mr.match_count, mg.match_count);
            try std.testing.expectEqualSlices(u64, &cr, &cg);
            try std.testing.expectEqualSlices(types.MultiMatch, mm_ref[0..@intCast(mr.matches_written)], mm_got[0..@intCast(mg.matches_written)]);
        }
    }
}

test "Differential Fuzzing: >512 KiB neon-mt and >1.1 MiB Metal multi-chunk & multi-pattern branches" {
    const gpa = std.testing.allocator;
    const big_len: usize = 1152 * 1024; // 1.125 MiB -> >280 4 KiB chunks for Metal prefix scan & >512 KiB for neon-mt
    const metal_ok = metal.isAvailable();
    var big_arena = try batch.BatchArena.init(gpa, types.alignUp(big_len, types.apple_page_size));
    defer big_arena.deinit();

    const line = "{\"tool\":\"Read\",\"usage\":{\"input_tokens\":42},\"msg\":\"sk-proj-AAA ghp_BBB AKIA123 xoxb-456 \\\"q\\\"\"}\n";
    const dense_line = "{\"k\":\"aa aa aa aa aa aa aa aa aa aa aa aa aa aa aa aa aa aa aa aa aa aa aa\"}\n";
    var off: usize = 0;
    var row_i: usize = 0;
    while (off + dense_line.len < big_len) : (row_i += 1) {
        const src = if (row_i % 64 == 0) dense_line else line;
        @memcpy(big_arena.buf[off .. off + src.len], src);
        off += src.len;
    }
    const big_data = big_arena.buf[0..off];
    const mapped_len = big_arena.buf.len;

    const nl_ref = try gpa.alloc(u64, 65536);
    defer gpa.free(nl_ref);
    const nl_got = try gpa.alloc(u64, 65536);
    defer gpa.free(nl_got);
    const m_ref = try gpa.alloc(u64, 131072);
    defer gpa.free(m_ref);
    const m_got = try gpa.alloc(u64, 131072);
    defer gpa.free(m_got);
    const s_ref = try gpa.alloc(u64, big_len / 2);
    defer gpa.free(s_ref);
    const s_got = try gpa.alloc(u64, big_len / 2);
    defer gpa.free(s_got);
    const mm_ref = try gpa.alloc(types.MultiMatch, 131072);
    defer gpa.free(mm_ref);
    const mm_got = try gpa.alloc(types.MultiMatch, 131072);
    defer gpa.free(mm_got);

    // 1. Single-pattern Phase 1 & Phase 2 (>256 Metal chunks + neon-mt)
    for ([_]types.QuoteMode{ .any, .outside_string, .inside_string }) |qm| {
        const pat: []const u8 = if (qm == .outside_string) "\"tool\"" else "sk-proj-";
        const opts = types.ScanOptions{
            .quote_mode = qm,
            .pattern = pat,
            .collect_newlines = true,
            .collect_matches = true,
            .sort_gpu_offsets = true,
        };
        const ref = scalar.scan(big_data, opts, .{ .newline_offsets = nl_ref, .match_offsets = m_ref });
        const mt = try simd.scanNeonMt(gpa, big_data, opts, .{ .newline_offsets = nl_got, .match_offsets = m_got });
        try std.testing.expectEqual(ref.newline_count, mt.newline_count);
        try std.testing.expectEqual(ref.match_count, mt.match_count);
        try std.testing.expectEqualSlices(u64, nl_ref[0..@intCast(ref.newlines_written)], nl_got[0..@intCast(mt.newlines_written)]);
        try std.testing.expectEqualSlices(u64, m_ref[0..@intCast(ref.matches_written)], m_got[0..@intCast(mt.matches_written)]);

        if (metal_ok) {
            const gpu = try metal.scan(big_data, mapped_len, opts, .{ .newline_offsets = nl_got, .match_offsets = m_got });
            try std.testing.expectEqual(ref.newline_count, gpu.newline_count);
            try std.testing.expectEqual(ref.match_count, gpu.match_count);
            try std.testing.expectEqualSlices(u64, nl_ref[0..@intCast(ref.newlines_written)], nl_got[0..@intCast(gpu.newlines_written)]);
            try std.testing.expectEqualSlices(u64, m_ref[0..@intCast(ref.matches_written)], m_got[0..@intCast(gpu.matches_written)]);
        }
    }

    // 2. Multi-pattern: exercise 2-byte prefilter (has_len1 == 0 && usc <= 8), ufc > 8 fallback, and >16 matches/tile spill
    const pats_2b = [_][]const u8{ "sk-proj-", "AKIA", "ghp_", "xoxb-" };
    const pats_9u = [_][]const u8{ "sk-", "AKIA", "ghp_", "xoxb-", "Read", "tool", "usage", "msg", "42" };
    const pats_spill = [_][]const u8{"aa"};

    inline for (.{ &pats_2b, &pats_9u, &pats_spill }) |pats_ptr| {
        var c_ref: [pats_ptr.len]u64 = undefined;
        var c_got: [pats_ptr.len]u64 = undefined;
        const mopts = types.MultiScanOptions{
            .quote_mode = .any,
            .patterns = pats_ptr,
            .collect_newlines = false,
            .collect_matches = true,
            .sort_gpu_offsets = true,
        };
        const mref = scalar.scanMulti(big_data, mopts, .{ .matches = mm_ref, .pattern_counts = &c_ref });
        const mmt = simd.scanMultiNeonMt(big_data, mopts, .{ .matches = mm_got, .pattern_counts = &c_got });
        try std.testing.expectEqual(mref.match_count, mmt.match_count);
        try std.testing.expectEqualSlices(u64, &c_ref, &c_got);
        try std.testing.expectEqualSlices(types.MultiMatch, mm_ref[0..@intCast(mref.matches_written)], mm_got[0..@intCast(mmt.matches_written)]);

        if (metal_ok) {
            const mgpu = try metal.scanMulti(big_data, mapped_len, mopts, .{ .matches = mm_got, .pattern_counts = &c_got });
            try std.testing.expectEqual(mref.match_count, mgpu.match_count);
            try std.testing.expectEqualSlices(u64, &c_ref, &c_got);
            try std.testing.expectEqualSlices(types.MultiMatch, mm_ref[0..@intCast(mref.matches_written)], mm_got[0..@intCast(mgpu.matches_written)]);
        }
    }

    // 3. Stage 1 MT with stale worker nl_buf regression check (structural_cap > 0, newline_cap == 0)
    {
        // Prime worker nl_buf with a prior newline-collecting MT scan
        _ = try simd.scanNeonMt(gpa, big_data, .{ .collect_newlines = true, .collect_matches = false }, .{ .newline_offsets = nl_got[0..64] });
        const sopts = types.Stage1Options{ .include_scalars = true, .collect_offsets = true };
        const sref = scalar.indexStage1(big_data, sopts, .{ .structural_offsets = s_ref, .newline_offsets = &.{} });
        const smt = simd.indexStage1NeonMt(big_data, sopts, .{ .structural_offsets = s_got, .newline_offsets = &.{} });
        try std.testing.expectEqual(sref.structural_count, smt.structural_count);
        try std.testing.expectEqual(sref.newline_count, smt.newline_count);
        try std.testing.expect(!smt.truncated);
        try std.testing.expectEqualSlices(u64, s_ref[0..@intCast(sref.structurals_written)], s_got[0..@intCast(smt.structurals_written)]);
    }

    // 4. Randomized 1.125 MiB adversarial fuzz corpus (exercises MT splits, Metal >256-chunk prefix scan, malformed JSONL)
    {
        var prng = std.Random.DefaultPrng.init(0x9e37_79b9_7f4a_7c15);
        const rnd = prng.random();
        const adv = try generateAdversarialCorpus(gpa, rnd, big_len);
        defer gpa.free(adv);
        @memcpy(big_arena.buf[0..big_len], adv);
        const adv_data = big_arena.buf[0..big_len];

        const adv_nl_ref = try gpa.alloc(u64, big_len / 4 + 16);
        defer gpa.free(adv_nl_ref);
        const adv_nl_got = try gpa.alloc(u64, big_len / 4 + 16);
        defer gpa.free(adv_nl_got);
        const adv_m_ref = try gpa.alloc(u64, big_len / 4 + 16);
        defer gpa.free(adv_m_ref);
        const adv_m_got = try gpa.alloc(u64, big_len / 4 + 16);
        defer gpa.free(adv_m_got);

        for ([_]types.QuoteMode{ .any, .outside_string, .inside_string }) |qm| {
            const opts = types.ScanOptions{
                .quote_mode = qm,
                .pattern = "sk-proj-",
                .collect_newlines = true,
                .collect_matches = true,
                .sort_gpu_offsets = true,
            };
            const ref = scalar.scan(adv_data, opts, .{ .newline_offsets = adv_nl_ref, .match_offsets = adv_m_ref });
            const mt = try simd.scanNeonMt(gpa, adv_data, opts, .{ .newline_offsets = adv_nl_got, .match_offsets = adv_m_got });
            try std.testing.expectEqual(ref.newline_count, mt.newline_count);
            try std.testing.expectEqual(ref.match_count, mt.match_count);
            try std.testing.expectEqualSlices(u64, adv_nl_ref[0..@intCast(ref.newlines_written)], adv_nl_got[0..@intCast(mt.newlines_written)]);
            try std.testing.expectEqualSlices(u64, adv_m_ref[0..@intCast(ref.matches_written)], adv_m_got[0..@intCast(mt.matches_written)]);

            if (metal_ok) {
                const gpu = try metal.scan(adv_data, mapped_len, opts, .{ .newline_offsets = adv_nl_got, .match_offsets = adv_m_got });
                try std.testing.expectEqual(ref.newline_count, gpu.newline_count);
                try std.testing.expectEqual(ref.match_count, gpu.match_count);
                try std.testing.expectEqualSlices(u64, adv_nl_ref[0..@intCast(ref.newlines_written)], adv_nl_got[0..@intCast(gpu.newlines_written)]);
                try std.testing.expectEqualSlices(u64, adv_m_ref[0..@intCast(ref.matches_written)], adv_m_got[0..@intCast(gpu.matches_written)]);
            }
        }

        // Multi-pattern adversarial fuzzing across MT NEON (all quote modes) and Metal (Phase 1)
        const adv_pats = [_][]const u8{ "sk-proj-", "ab", "\\", "\"", "\n" };
        const adv_mm_ref = try gpa.alloc(types.MultiMatch, big_len / 2 + 16);
        defer gpa.free(adv_mm_ref);
        const adv_mm_got = try gpa.alloc(types.MultiMatch, big_len / 2 + 16);
        defer gpa.free(adv_mm_got);
        var c_ref: [adv_pats.len]u64 = undefined;
        var c_got: [adv_pats.len]u64 = undefined;
        for ([_]types.QuoteMode{ .any, .outside_string, .inside_string }) |qm| {
            const mopts = types.MultiScanOptions{
                .quote_mode = qm,
                .patterns = &adv_pats,
                .collect_newlines = true,
                .collect_matches = true,
                .sort_gpu_offsets = true,
            };
            const ref = scalar.scanMulti(adv_data, mopts, .{ .newline_offsets = adv_nl_ref, .matches = adv_mm_ref, .pattern_counts = &c_ref });
            const mt = simd.scanMultiNeonMt(adv_data, mopts, .{ .newline_offsets = adv_nl_got, .matches = adv_mm_got, .pattern_counts = &c_got });
            try std.testing.expectEqual(ref.newline_count, mt.newline_count);
            try std.testing.expectEqual(ref.match_count, mt.match_count);
            try std.testing.expectEqualSlices(u64, &c_ref, &c_got);
            try std.testing.expectEqualSlices(u64, adv_nl_ref[0..@intCast(ref.newlines_written)], adv_nl_got[0..@intCast(mt.newlines_written)]);
            try std.testing.expectEqualSlices(types.MultiMatch, adv_mm_ref[0..@intCast(ref.matches_written)], adv_mm_got[0..@intCast(mt.matches_written)]);

            if (metal_ok and qm == .any) {
                const gpu = try metal.scanMulti(adv_data, mapped_len, mopts, .{ .newline_offsets = adv_nl_got, .matches = adv_mm_got, .pattern_counts = &c_got });
                try std.testing.expectEqual(ref.newline_count, gpu.newline_count);
                try std.testing.expectEqual(ref.match_count, gpu.match_count);
                try std.testing.expectEqualSlices(u64, &c_ref, &c_got);
                try std.testing.expectEqualSlices(u64, adv_nl_ref[0..@intCast(ref.newlines_written)], adv_nl_got[0..@intCast(gpu.newlines_written)]);
                try std.testing.expectEqualSlices(types.MultiMatch, adv_mm_ref[0..@intCast(ref.matches_written)], adv_mm_got[0..@intCast(gpu.matches_written)]);
            }
        }

        // Stage 1 adversarial fuzzing across MT NEON (include_scalars false/true)
        const adv_s_ref = try gpa.alloc(u64, big_len + 16);
        defer gpa.free(adv_s_ref);
        const adv_s_got = try gpa.alloc(u64, big_len + 16);
        defer gpa.free(adv_s_got);
        for ([_]bool{ false, true }) |inc_sc| {
            const sopts = types.Stage1Options{ .include_scalars = inc_sc, .collect_offsets = true };
            const sref = scalar.indexStage1(adv_data, sopts, .{ .structural_offsets = adv_s_ref, .newline_offsets = adv_nl_ref });
            const smt = simd.indexStage1NeonMt(adv_data, sopts, .{ .structural_offsets = adv_s_got, .newline_offsets = adv_nl_got });
            try std.testing.expectEqual(sref.newline_count, smt.newline_count);
            try std.testing.expectEqual(sref.structural_count, smt.structural_count);
            try std.testing.expect(!smt.truncated);
            try std.testing.expectEqualSlices(u64, adv_s_ref[0..@intCast(sref.structurals_written)], adv_s_got[0..@intCast(smt.structurals_written)]);
            try std.testing.expectEqualSlices(u64, adv_nl_ref[0..@intCast(sref.newlines_written)], adv_nl_got[0..@intCast(smt.newlines_written)]);
        }

        // Explicit truncated-cap differential tests (cap = 0, 1, 16) across MT NEON and Metal
        for ([_]usize{ 0, 1, 16 }) |cap| {
            const opts_tr = types.ScanOptions{
                .quote_mode = .any,
                .pattern = "a",
                .collect_newlines = cap > 0,
                .collect_matches = cap > 0,
                .sort_gpu_offsets = true,
            };
            const ref_tr = scalar.scan(adv_data, opts_tr, .{ .newline_offsets = adv_nl_ref[0..cap], .match_offsets = adv_m_ref[0..cap] });
            const mt_tr = try simd.scanNeonMt(gpa, adv_data, opts_tr, .{ .newline_offsets = adv_nl_got[0..cap], .match_offsets = adv_m_got[0..cap] });
            try std.testing.expectEqual(ref_tr.newline_count, mt_tr.newline_count);
            try std.testing.expectEqual(ref_tr.match_count, mt_tr.match_count);
            try std.testing.expectEqual(ref_tr.newlines_written, mt_tr.newlines_written);
            try std.testing.expectEqual(ref_tr.matches_written, mt_tr.matches_written);
            try std.testing.expectEqual(ref_tr.truncated, mt_tr.truncated);
            if (cap > 0) {
                try std.testing.expectEqualSlices(u64, adv_nl_ref[0..cap], adv_nl_got[0..cap]);
                try std.testing.expectEqualSlices(u64, adv_m_ref[0..cap], adv_m_got[0..cap]);
            }

            if (metal_ok and cap > 0) {
                const gpu_tr = try metal.scan(adv_data, mapped_len, opts_tr, .{ .newline_offsets = adv_nl_got[0..cap], .match_offsets = adv_m_got[0..cap] });
                try std.testing.expectEqual(ref_tr.newline_count, gpu_tr.newline_count);
                try std.testing.expectEqual(ref_tr.match_count, gpu_tr.match_count);
                try std.testing.expectEqual(@as(u64, cap), gpu_tr.newlines_written);
                try std.testing.expectEqual(@as(u64, cap), gpu_tr.matches_written);
                try std.testing.expect(gpu_tr.truncated);
            }
        }
    }
}

test "std.json Oracle Differential Fuzzing: StructuralCursor matches std.json on 200+ random JSONL records" {
    const structural = @import("structural.zig");
    const dispatcher = @import("dispatcher.zig");
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xc0de_cafe_2026_0101);
    const rnd = prng.random();

    const str_pool = [_][]const u8{
        "123",
        "true",
        "false",
        "null",
        "{x}",
        "[1,2]",
        "plain",
        "quote\\\"here",
        "slash\\\\end",
        "tab\\tline\\nend",
        "emoji\\uD83D\\uDE00ok",
        "bmp\\u0041z",
    };

    var corpus: std.ArrayList(u8) = .empty;
    defer corpus.deinit(gpa);

    for (0..220) |i| {
        const s_val = str_pool[rnd.uintLessThan(usize, str_pool.len)];
        const n_val: i64 = @as(i64, @intCast(i * 17)) - 500;
        const b_val = (rnd.uintLessThan(u8, 2) == 0);
        const include_null = (rnd.uintLessThan(u8, 3) == 0);
        const nested_id = str_pool[rnd.uintLessThan(usize, str_pool.len)];
        const top_id = str_pool[rnd.uintLessThan(usize, str_pool.len)];

        if (include_null) {
            try corpus.print(
                gpa,
                "{{\"meta\":{{\"inner\":{{\"x\":{d}}},\"id\":\"{s}\",\"n\":{d}}},\"id\":\"{s}\",\"s\":\"{s}\",\"f\":-0.0,\"e\":3.14159e-5,\"b\":{s},\"opt\":null,\"empty_obj\":{{}},\"empty_arr\":[],\"\\u0074ag\":\"ek{d}\",\"arr\":[1,\"{s}\",true]}}{s}",
                .{ i, nested_id, n_val, top_id, s_val, if (b_val) "true" else "false", i, s_val, if (i % 5 == 0) "\r\n" else "\n" },
            );
        } else {
            try corpus.print(
                gpa,
                "{{\"meta\":{{\"inner\":{{\"x\":{d}}},\"id\":\"{s}\",\"n\":{d}}},\"id\":\"{s}\",\"s\":\"{s}\",\"f\":1.5,\"e\":1e10,\"b\":{s},\"empty_obj\":{{}},\"empty_arr\":[],\"\\u0074ag\":\"ek{d}\",\"arr\":[1,\"{s}\",false]}}{s}",
                .{ i, nested_id, n_val, top_id, s_val, if (b_val) "true" else "false", i, s_val, if (i % 5 == 0) "\r\n" else "\n" },
            );
        }
    }

    // Build a >512 KiB copy to also verify StructuralCursor over `.neon_mt`.
    var big_corpus: std.ArrayList(u8) = .empty;
    defer big_corpus.deinit(gpa);
    while (big_corpus.items.len < 600 * 1024) {
        try big_corpus.appendSlice(gpa, corpus.items);
    }

    const cases = [_]struct { data: []const u8, engine: types.Engine, expected_recs: usize }{
        .{ .data = corpus.items, .engine = .scalar, .expected_recs = 220 },
        .{ .data = corpus.items, .engine = .neon, .expected_recs = 220 },
        .{ .data = big_corpus.items, .engine = .neon_mt, .expected_recs = (big_corpus.items.len / corpus.items.len) * 220 },
    };

    for (cases) |tc| {
        for ([_]bool{ true, false }) |inc_sc| {
            var idx = try dispatcher.indexStage1Owned(gpa, tc.data, .{
                .engine = tc.engine,
                .include_scalars = inc_sc,
                .collect_offsets = true,
            });
            defer idx.deinit();

            var cur = structural.StructuralCursor.init(tc.data, idx.structural_offsets);
            var line_it = std.mem.splitScalar(u8, tc.data, '\n');
            var checked: usize = 0;

            while (line_it.next()) |raw_line| {
                const line = std.mem.trimEnd(u8, raw_line, "\r");
                if (line.len == 0) continue;
                const parsed = try std.json.parseFromSlice(std.json.Value, gpa, line, .{});
                defer parsed.deinit();
                const obj = parsed.value.object;
                const rec = cur.nextLine().?;

                // Top-level "id" must match std.json (never shadowed by meta.id)
                const id_val = rec.findValue("id").?;
                try std.testing.expectEqual(structural.ValueKind.string, id_val.kind);
                const id_dec = try structural.unescapeString(gpa, id_val.raw);
                defer gpa.free(id_dec);
                try std.testing.expectEqualStrings(obj.get("id").?.string, id_dec);

                // Nested "meta.id", "meta.inner.x", and "meta.n" must match std.json
                const meta_obj = rec.findObject("meta").?;
                const meta_id = meta_obj.findValue("id").?;
                try std.testing.expectEqual(structural.ValueKind.string, meta_id.kind);
                const meta_id_dec = try structural.unescapeString(gpa, meta_id.raw);
                defer gpa.free(meta_id_dec);
                try std.testing.expectEqualStrings(obj.get("meta").?.object.get("id").?.string, meta_id_dec);
                const meta_inner_x = meta_obj.findObject("inner").?.findValue("x").?;
                try std.testing.expectEqual(structural.ValueKind.number, meta_inner_x.kind);
                try std.testing.expectEqual(obj.get("meta").?.object.get("inner").?.object.get("x").?.integer, try std.fmt.parseInt(i64, meta_inner_x.raw, 10));
                const meta_n = meta_obj.findValue("n").?;
                try std.testing.expectEqual(structural.ValueKind.number, meta_n.kind);
                const parsed_n = try std.fmt.parseInt(i64, meta_n.raw, 10);
                try std.testing.expectEqual(obj.get("meta").?.object.get("n").?.integer, parsed_n);

                // Escaped key `\u0074ag` -> `"tag"`
                const tag_val = rec.findValue("tag").?;
                try std.testing.expectEqual(structural.ValueKind.string, tag_val.kind);
                try std.testing.expectEqualStrings(obj.get("tag").?.string, tag_val.raw);

                // Floats, exponents, empty containers (exact IEEE-754 bit parity incl. -0.0 sign bit)
                const f_val = rec.findValue("f").?;
                try std.testing.expectEqual(structural.ValueKind.number, f_val.kind);
                try std.testing.expect(structural.isValidJsonNumber(f_val.raw));
                const f_got: f64 = try std.fmt.parseFloat(f64, f_val.raw);
                const f_exp: f64 = obj.get("f").?.float;
                try std.testing.expectEqual(@as(u64, @bitCast(f_exp)), @as(u64, @bitCast(f_got)));
                const e_val = rec.findValue("e").?;
                try std.testing.expectEqual(structural.ValueKind.number, e_val.kind);
                try std.testing.expect(structural.isValidJsonNumber(e_val.raw));
                const e_got: f64 = try std.fmt.parseFloat(f64, e_val.raw);
                const e_exp: f64 = obj.get("e").?.float;
                try std.testing.expectEqual(@as(u64, @bitCast(e_exp)), @as(u64, @bitCast(e_got)));
                try std.testing.expectEqualStrings("{}", rec.findValue("empty_obj").?.raw);
                try std.testing.expectEqualStrings("[]", rec.findValue("empty_arr").?.raw);

                // Stringified scalars must stay .string and unescape identically to std.json
                const s_val = rec.findValue("s").?;
                try std.testing.expectEqual(structural.ValueKind.string, s_val.kind);
                const s_dec = try structural.unescapeString(gpa, s_val.raw);
                defer gpa.free(s_dec);
                try std.testing.expectEqualStrings(obj.get("s").?.string, s_dec);

                // Boolean kind and value
                const b_val = rec.findValue("b").?;
                try std.testing.expectEqual(structural.ValueKind.bool, b_val.kind);
                try std.testing.expectEqual(obj.get("b").?.bool, std.mem.eql(u8, b_val.raw, "true"));

                // Null kind
                if (obj.get("opt")) |_| {
                    const o_val = rec.findValue("opt").?;
                    try std.testing.expectEqual(structural.ValueKind.null, o_val.kind);
                    try std.testing.expectEqualStrings("null", o_val.raw);
                } else {
                    try std.testing.expect(rec.findValue("opt") == null);
                }

                // Array iteration parity with std.json
                var arr = rec.findArray("arr").?;
                const jarr = obj.get("arr").?.array.items;
                const e0 = arr.nextValue().?;
                try std.testing.expectEqual(structural.ValueKind.number, e0.kind);
                try std.testing.expectEqual(jarr[0].integer, try std.fmt.parseInt(i64, e0.raw, 10));
                const e1 = arr.nextValue().?;
                try std.testing.expectEqual(structural.ValueKind.string, e1.kind);
                const e1_dec = try structural.unescapeString(gpa, e1.raw);
                defer gpa.free(e1_dec);
                try std.testing.expectEqualStrings(jarr[1].string, e1_dec);
                const e2 = arr.nextValue().?;
                try std.testing.expectEqual(structural.ValueKind.bool, e2.kind);
                try std.testing.expectEqual(jarr[2].bool, std.mem.eql(u8, e2.raw, "true"));
                try std.testing.expect(arr.nextValue() == null);

                checked += 1;
            }
            try std.testing.expectEqual(tc.expected_recs, checked);
            try std.testing.expect(cur.nextLine() == null);
        }
    }
}

test "Regression: Phase 2 newline pattern excluded from quote filter & MT stage1 ignores stale collect_newlines" {
    const dispatcher = @import("dispatcher.zig");
    const gpa = std.testing.allocator;

    // 1. Valid JSONL lines >= 64 bytes: searching for "\n" in outside/inside string mode must match 0.
    const valid_jsonl =
        "{\"padding\":\"01234567890123456789012345678901234567890123456789\"}\n" ++
        "{\"padding\":\"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ\"}\n";
    var m_ref: [8]u64 = undefined;
    var m_got: [8]u64 = undefined;
    for ([_]types.QuoteMode{ .outside_string, .inside_string }) |qm| {
        const ref = scalar.scan(valid_jsonl, .{
            .quote_mode = qm,
            .pattern = "\n",
            .collect_newlines = false,
            .collect_matches = true,
        }, .{ .match_offsets = &m_ref });
        const got = try dispatcher.scanBuffer(gpa, valid_jsonl, 0, .{
            .engine = .neon,
            .quote_mode = qm,
            .pattern = "\n",
            .collect_newlines = false,
            .collect_matches = true,
        }, .{ .match_offsets = &m_got });
        try std.testing.expectEqual(@as(u64, 0), ref.match_count);
        try std.testing.expectEqual(ref.match_count, got.match_count);
        try std.testing.expectEqual(ref.newline_count, got.newline_count);
    }

    // 2. MT worker slot reuse: prior scan with tiny nl_cap=16 must NOT make subsequent
    //    indexStage1 (with newline_cap=0) spuriously report truncated=true.
    const line = "{\"k\":\"v\",\"n\":1}\n"; // 16 bytes -> 73,728 newlines in 1.125 MiB
    const total = 1152 * 1024;
    const big = try gpa.alloc(u8, total);
    defer gpa.free(big);
    var pos: usize = 0;
    while (pos < total) : (pos += line.len) {
        @memcpy(big[pos .. pos + line.len], line);
    }

    // Force release_oversized_scratch (>524,288 u64 per worker) so slot->nl_cap resets to 0
    // regardless of prior test order, then seed a tiny nl_cap=16.
    const pcores: usize = @max(@as(usize, simd.pcoreCount()), 1);
    const big_nl_reset = try gpa.alloc(u64, 524_289 * pcores);
    defer gpa.free(big_nl_reset);
    _ = try dispatcher.scanBuffer(gpa, big, 0, .{
        .engine = .neon_mt,
        .quote_mode = .any,
        .pattern = "k",
        .collect_newlines = true,
        .collect_matches = false,
    }, .{ .newline_offsets = big_nl_reset });

    var nl_tiny: [16]u64 = undefined;
    _ = try dispatcher.scanBuffer(gpa, big, 0, .{
        .engine = .neon_mt,
        .quote_mode = .any,
        .pattern = "k",
        .collect_newlines = true,
        .collect_matches = false,
    }, .{ .newline_offsets = &nl_tiny });

    // Exact tokens per 16-byte line = 10 (`{`, `"`, `:`, `"`, `,`, `"`, `:`, `1`, `}`, `\n`) -> 737,280 tokens.
    const s_buf = try gpa.alloc(u64, 800_000);
    defer gpa.free(s_buf);
    const idx_st = dispatcher.indexStage1(big, .{
        .engine = .neon_mt,
        .include_scalars = true,
        .collect_offsets = true,
    }, .{ .structural_offsets = s_buf, .newline_offsets = &.{} });
    try std.testing.expect(!idx_st.truncated);
    try std.testing.expectEqual(@as(u64, total / line.len), idx_st.newline_count);
    try std.testing.expectEqual(idx_st.structural_count, idx_st.structurals_written);
}

test "Regression: O(N+M) KMP long-pattern DoS parity and Metal max_gpu_pattern_bytes cap" {
    const dispatcher = @import("dispatcher.zig");
    const gpa = std.testing.allocator;
    const metal_ok = build_options.enable_metal and metal.isAvailable();

    // 1. Adversarial `"a"*N` corpus with long patterns (triggers KMP path >= 64B on CPU NEON).
    const n: usize = 65_536;
    const arena_len = types.alignUp(n, types.apple_page_size);
    var arena_buf = try batch.BatchArena.init(gpa, arena_len);
    defer arena_buf.deinit();
    const buf = arena_buf.buf[0..n];
    @memset(buf, 'a');
    buf[1000] = '"';
    buf[1001] = '\n';
    buf[1002] = '"';
    buf[12_345] = 'X';
    buf[40_000] = 'b';
    buf[40_001] = '"';

    const p1 = try gpa.alloc(u8, 2001);
    defer gpa.free(p1);
    @memset(p1[0..2000], 'a');
    p1[2000] = 'b';

    const p2 = try gpa.alloc(u8, 2001);
    defer gpa.free(p2);
    @memset(p2, 'a');
    p2[1000] = 'X';

    var m_ref: [16]u64 = undefined;
    var m_got: [16]u64 = undefined;
    for ([_][]const u8{ p1, p2 }) |pat| {
        for ([_]types.QuoteMode{ .any, .outside_string, .inside_string }) |qm| {
            const opts = types.ScanOptions{
                .quote_mode = qm,
                .pattern = pat,
                .collect_newlines = false,
                .collect_matches = true,
            };
            const ref = scalar.scan(buf, opts, .{ .match_offsets = &m_ref });
            const got = try simd.scanNeon(gpa, buf, opts, .{ .match_offsets = &m_got });
            try std.testing.expectEqual(ref.match_count, got.match_count);
            try std.testing.expectEqual(ref.newline_count, got.newline_count);
            try std.testing.expectEqualSlices(u64, m_ref[0..@intCast(ref.matches_written)], m_got[0..@intCast(got.matches_written)]);
        }
    }

    // 2. Pattern longer than metal.max_gpu_pattern_bytes (4096): Metal rejects with MetalInputTooLarge,
    //    while .auto falls back cleanly to CPU KMP and returns exact matches.
    const huge_pat = try gpa.alloc(u8, metal.max_gpu_pattern_bytes + 1);
    defer gpa.free(huge_pat);
    @memset(huge_pat, 'a');
    huge_pat[2000] = 'b';

    if (metal_ok) {
        try std.testing.expectError(error.MetalInputTooLarge, metal.scan(buf, arena_len, .{
            .engine = .metal,
            .quote_mode = .any,
            .pattern = huge_pat,
            .collect_newlines = false,
            .collect_matches = false,
        }, .{}));
    }
    const auto_ref = scalar.scan(buf, .{ .quote_mode = .any, .pattern = huge_pat, .collect_matches = true }, .{ .match_offsets = &m_ref });
    const auto_got = try dispatcher.scanBuffer(gpa, buf, arena_len, .{
        .engine = .auto,
        .quote_mode = .any,
        .pattern = huge_pat,
        .gpu_threshold_bytes = 1,
        .collect_matches = true,
    }, .{ .match_offsets = &m_got });
    try std.testing.expectEqual(auto_ref.match_count, auto_got.match_count);
    try std.testing.expectEqualSlices(u64, m_ref[0..@intCast(auto_ref.matches_written)], m_got[0..@intCast(auto_got.matches_written)]);

    // 3. Exact Metal pattern_len == max_gpu_pattern_bytes (4096) parity in .any and .outside_string
    if (metal_ok) {
        const cap_pat = try gpa.alloc(u8, metal.max_gpu_pattern_bytes);
        defer gpa.free(cap_pat);
        @memset(cap_pat, 'a');
        cap_pat[2048] = 'Q';
        buf[20_000 + 2048] = 'Q';
        for ([_]types.QuoteMode{ .any, .outside_string }) |qm| {
            const opts_cap = types.ScanOptions{
                .engine = .metal,
                .quote_mode = qm,
                .pattern = cap_pat,
                .collect_newlines = false,
                .collect_matches = true,
                .sort_gpu_offsets = true,
            };
            const ref_cap = scalar.scan(buf, opts_cap, .{ .match_offsets = &m_ref });
            const gpu_cap = try metal.scan(buf, arena_len, opts_cap, .{ .match_offsets = &m_got });
            try std.testing.expectEqual(ref_cap.match_count, gpu_cap.match_count);
            try std.testing.expectEqual(ref_cap.newline_count, gpu_cap.newline_count);
            try std.testing.expectEqualSlices(u64, m_ref[0..@intCast(ref_cap.matches_written)], m_got[0..@intCast(gpu_cap.matches_written)]);
        }
    }

    // 4. >= 1 MiB scanNeonMt KMP cross-slice-boundary parity in .any / .outside_string / .inside_string
    const mt_len: usize = 1_152 * 1024;
    const mt_buf = try gpa.alloc(u8, mt_len);
    defer gpa.free(mt_buf);
    @memset(mt_buf, 'a');
    // Place quotes and newlines around slice boundaries so all quote modes are exercised.
    const pcores: usize = @max(@as(usize, simd.pcoreCount()), 1);
    const slice_sz: usize = mt_len / pcores;
    const mt_pat = try gpa.alloc(u8, 2001);
    defer gpa.free(mt_pat);
    @memset(mt_pat, 'a');
    mt_pat[0] = 'S';
    mt_pat[1000] = 'M';
    mt_pat[2000] = 'E';
    // Match strictly crossing the first worker boundary (when pcores > 1) and one inside quotes.
    const cross_off = if (pcores > 1 and slice_sz > 500) slice_sz - 500 else 10_000;
    @memcpy(mt_buf[cross_off .. cross_off + mt_pat.len], mt_pat);
    const q_start = 4096;
    mt_buf[q_start] = '"';
    @memcpy(mt_buf[q_start + 1 .. q_start + 1 + mt_pat.len], mt_pat);
    mt_buf[q_start + 1 + mt_pat.len] = '"';
    mt_buf[q_start + 2 + mt_pat.len] = '\n';

    for ([_]types.QuoteMode{ .any, .outside_string, .inside_string }) |qm| {
        const opts_mt = types.ScanOptions{
            .engine = .neon_mt,
            .quote_mode = qm,
            .pattern = mt_pat,
            .collect_newlines = false,
            .collect_matches = true,
        };
        const ref_mt = scalar.scan(mt_buf, opts_mt, .{ .match_offsets = &m_ref });
        const got_mt = try simd.scanNeonMt(gpa, mt_buf, opts_mt, .{ .match_offsets = &m_got });
        try std.testing.expectEqual(ref_mt.match_count, got_mt.match_count);
        try std.testing.expectEqual(ref_mt.newline_count, got_mt.newline_count);
        try std.testing.expectEqualSlices(u64, m_ref[0..@intCast(ref_mt.matches_written)], m_got[0..@intCast(got_mt.matches_written)]);
    }
}
