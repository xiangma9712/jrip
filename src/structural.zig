const std = @import("std");

/// Decodes a JSON string payload (without surrounding quotes) into a newly allocated UTF-8 slice.
pub fn unescapeString(allocator: std.mem.Allocator, raw: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, raw.len);

    var i: usize = 0;
    while (i < raw.len) : (i += 1) {
        const b = raw[i];
        if (b != '\\') {
            try out.append(allocator, b);
            continue;
        }
        i += 1;
        if (i >= raw.len) return error.InvalidEscape;
        switch (raw[i]) {
            '"' => try out.append(allocator, '"'),
            '\\' => try out.append(allocator, '\\'),
            '/' => try out.append(allocator, '/'),
            'b' => try out.append(allocator, 0x08),
            'f' => try out.append(allocator, 0x0C),
            'n' => try out.append(allocator, '\n'),
            'r' => try out.append(allocator, '\r'),
            't' => try out.append(allocator, '\t'),
            'u' => {
                if (i + 4 >= raw.len) return error.InvalidEscape;
                const cp = std.fmt.parseInt(u21, raw[i + 1 .. i + 5], 16) catch return error.InvalidEscape;
                i += 4;
                var utf8_buf: [4]u8 = undefined;
                const n = std.unicode.utf8Encode(cp, &utf8_buf) catch return error.InvalidEscape;
                try out.appendSlice(allocator, utf8_buf[0..n]);
            },
            else => return error.InvalidEscape,
        }
    }
    return try out.toOwnedSlice(allocator);
}

/// Zero-allocation equality check between a raw JSON string payload (which may contain escapes
/// like `\u0074` or `\"`) and an unescaped target key.
fn keyEquals(raw: []const u8, target: []const u8) bool {
    if (std.mem.indexOfScalar(u8, raw, '\\') == null) {
        return std.mem.eql(u8, raw, target);
    }
    var i: usize = 0;
    var t: usize = 0;
    while (i < raw.len) : (i += 1) {
        if (raw[i] != '\\') {
            if (t >= target.len or raw[i] != target[t]) return false;
            t += 1;
            continue;
        }
        i += 1;
        if (i >= raw.len) return false;
        const ch = raw[i];
        switch (ch) {
            '"', '\\', '/' => {
                if (t >= target.len or target[t] != ch) return false;
                t += 1;
            },
            'b' => {
                if (t >= target.len or target[t] != 0x08) return false;
                t += 1;
            },
            'f' => {
                if (t >= target.len or target[t] != 0x0C) return false;
                t += 1;
            },
            'n' => {
                if (t >= target.len or target[t] != '\n') return false;
                t += 1;
            },
            'r' => {
                if (t >= target.len or target[t] != '\r') return false;
                t += 1;
            },
            't' => {
                if (t >= target.len or target[t] != '\t') return false;
                t += 1;
            },
            'u' => {
                if (i + 4 >= raw.len) return false;
                const cp = std.fmt.parseInt(u21, raw[i + 1 .. i + 5], 16) catch return false;
                i += 4;
                var utf8_buf: [4]u8 = undefined;
                const n = std.unicode.utf8Encode(cp, &utf8_buf) catch return false;
                if (t + n > target.len or !std.mem.eql(u8, target[t .. t + n], utf8_buf[0..n])) return false;
                t += n;
            },
            else => return false,
        }
    }
    return t == target.len;
}

fn readStringAtBounded(data: []const u8, off: usize, line_end: usize) ?[]const u8 {
    if (off >= line_end or data[off] != '"') return null;
    var i = off + 1;
    var esc = false;
    while (i < line_end) : (i += 1) {
        const b = data[i];
        if (b == '\n') return null;
        if (esc) {
            esc = false;
            continue;
        }
        if (b == '\\') {
            esc = true;
            continue;
        }
        if (b == '"') return data[off + 1 .. i];
    }
    return null;
}

fn readScalarAtBounded(data: []const u8, off: usize, line_end: usize) []const u8 {
    var i = off;
    while (i < line_end and (data[i] == ' ' or data[i] == '\t' or data[i] == '\r')) : (i += 1) {}
    const start = i;
    while (i < line_end) : (i += 1) {
        const b = data[i];
        if (b == ',' or b == '}' or b == ']' or b == ' ' or b == '\t' or b == '\r' or b == '\n') break;
    }
    return data[start..i];
}

/// Finds the token index of the matching closing `}` or `]` for the container token at `open_idx`.
fn findMatchingClose(data: []const u8, tokens: []const u64, open_idx: usize, line_end: usize) ?usize {
    if (open_idx >= tokens.len) return null;
    const open_off: usize = @intCast(tokens[open_idx]);
    if (open_off >= line_end) return null;
    const open_b = data[open_off];
    if (open_b != '{' and open_b != '[') return null;

    var depth: usize = 0;
    var i = open_idx;
    while (i < tokens.len) : (i += 1) {
        const off: usize = @intCast(tokens[i]);
        if (off >= line_end) break;
        const b = data[off];
        if (b == '{' or b == '[') {
            depth += 1;
        } else if (b == '}' or b == ']') {
            if (depth == 0) return null;
            depth -= 1;
            if (depth == 0) return i;
        }
    }
    return null;
}

/// Nesting-aware zero-DOM On-Demand cursor over a single JSON object (bounded to `line_end`).
///
/// Only matches direct child keys at depth 0 of this object (nested keys inside sub-objects
/// or arrays do NOT shadow top-level keys). Works both when Stage 1 ran with
/// `include_scalars = true` and `include_scalars = false`.
pub const RecordView = struct {
    data: []const u8,
    tokens: []const u64,
    line_end: usize,

    fn findFieldTokenSpan(self: RecordView, key: []const u8) ?struct {
        val_tok_idx: usize,
        colon_off: usize,
        val_slice: []const u8,
        is_object: bool,
        is_array: bool,
        close_tok_idx: usize,
    } {
        if (self.tokens.len < 2) return null;
        var idx: usize = 0;
        const root_off: usize = @intCast(self.tokens[0]);
        if (root_off >= self.line_end or self.data[root_off] != '{') return null;
        idx = 1;

        while (idx < self.tokens.len) {
            const k_off: usize = @intCast(self.tokens[idx]);
            if (k_off >= self.line_end) break;
            const kb = self.data[k_off];
            if (kb == '}') break;
            if (kb == ',') {
                idx += 1;
                continue;
            }
            if (kb != '"') {
                idx += 1;
                continue;
            }

            if (idx + 1 >= self.tokens.len) break;
            const c_off: usize = @intCast(self.tokens[idx + 1]);
            if (c_off >= self.line_end or self.data[c_off] != ':') {
                idx += 1;
                continue;
            }

            const k_raw = readStringAtBounded(self.data, k_off, self.line_end) orelse {
                idx += 2;
                continue;
            };
            const matched = keyEquals(k_raw, key);
            const v_idx = idx + 2;

            // Determine value end / next sibling token index even when include_scalars = false
            var next_idx = v_idx;
            if (v_idx < self.tokens.len) {
                const v_off: usize = @intCast(self.tokens[v_idx]);
                if (v_off < self.line_end) {
                    const vb = self.data[v_off];
                    if (vb == '{' or vb == '[') {
                        const close_idx = findMatchingClose(self.data, self.tokens, v_idx, self.line_end) orelse return null;
                        if (matched) {
                            const close_off: usize = @intCast(self.tokens[close_idx]);
                            return .{
                                .val_tok_idx = v_idx,
                                .colon_off = c_off,
                                .val_slice = self.data[v_off .. close_off + 1],
                                .is_object = (vb == '{'),
                                .is_array = (vb == '['),
                                .close_tok_idx = close_idx,
                            };
                        }
                        next_idx = close_idx + 1;
                        idx = next_idx;
                        continue;
                    } else if (vb == '"') {
                        if (matched) {
                            const str_val = readStringAtBounded(self.data, v_off, self.line_end) orelse return null;
                            return .{
                                .val_tok_idx = v_idx,
                                .colon_off = c_off,
                                .val_slice = str_val,
                                .is_object = false,
                                .is_array = false,
                                .close_tok_idx = v_idx,
                            };
                        }
                        idx = v_idx + 1;
                        continue;
                    } else if (vb == ',' or vb == '}') {
                        // Stage 1 ran with include_scalars = false: scalar lies between `:` and `,`/`}`.
                        if (matched) {
                            return .{
                                .val_tok_idx = v_idx,
                                .colon_off = c_off,
                                .val_slice = readScalarAtBounded(self.data, c_off + 1, self.line_end),
                                .is_object = false,
                                .is_array = false,
                                .close_tok_idx = v_idx,
                            };
                        }
                        idx = v_idx;
                        continue;
                    } else {
                        if (matched) {
                            return .{
                                .val_tok_idx = v_idx,
                                .colon_off = c_off,
                                .val_slice = readScalarAtBounded(self.data, v_off, self.line_end),
                                .is_object = false,
                                .is_array = false,
                                .close_tok_idx = v_idx,
                            };
                        }
                        idx = v_idx + 1;
                        continue;
                    }
                }
            }
            if (matched) {
                return .{
                    .val_tok_idx = v_idx,
                    .colon_off = c_off,
                    .val_slice = readScalarAtBounded(self.data, c_off + 1, self.line_end),
                    .is_object = false,
                    .is_array = false,
                    .close_tok_idx = v_idx,
                };
            }
            break;
        }
        return null;
    }

    /// Finds the raw byte slice of the value for the first direct child key matching `key`.
    /// - String values: returns unquoted raw string slice (escape sequences intact).
    /// - Object / array values: returns the complete balanced JSON slice `{...}` / `[...]`.
    /// - Scalar values (numbers, bool, null): returns the trimmed token slice (works even
    ///   when Stage 1 ran with `include_scalars = false`).
    pub fn findField(self: RecordView, key: []const u8) ?[]const u8 {
        const hit = self.findFieldTokenSpan(key) orelse return null;
        return hit.val_slice;
    }

    /// Returns a nested `ObjectView` for direct child key `key` if its value is a JSON object.
    pub fn findObject(self: RecordView, key: []const u8) ?RecordView {
        const hit = self.findFieldTokenSpan(key) orelse return null;
        if (!hit.is_object) return null;
        return .{
            .data = self.data,
            .tokens = self.tokens[hit.val_tok_idx .. hit.close_tok_idx + 1],
            .line_end = self.line_end,
        };
    }

    /// Returns an `ArrayView` for direct child key `key` if its value is a JSON array.
    pub fn findArray(self: RecordView, key: []const u8) ?ArrayView {
        const hit = self.findFieldTokenSpan(key) orelse return null;
        if (!hit.is_array) return null;
        return ArrayView.init(self.data, self.tokens[hit.val_tok_idx .. hit.close_tok_idx + 1], self.line_end);
    }
};

pub const ObjectView = RecordView;

/// Zero-allocation iterator over elements of a JSON array token slice.
pub const ArrayView = struct {
    data: []const u8,
    tokens: []const u64,
    line_end: usize,
    idx: usize,
    prev_delim_off: usize,

    pub fn init(data: []const u8, tokens: []const u64, line_end: usize) ArrayView {
        const open_off: usize = if (tokens.len > 0) @intCast(tokens[0]) else 0;
        return .{
            .data = data,
            .tokens = tokens,
            .line_end = line_end,
            .idx = if (tokens.len > 0 and open_off < line_end and data[open_off] == '[') 1 else tokens.len,
            .prev_delim_off = open_off,
        };
    }

    pub fn next(self: *ArrayView) ?[]const u8 {
        while (self.idx < self.tokens.len) {
            const off: usize = @intCast(self.tokens[self.idx]);
            if (off >= self.line_end) return null;
            const b = self.data[off];
            if (b == ']') {
                // Handle scalar right before `]` when include_scalars = false
                const s = readScalarAtBounded(self.data, self.prev_delim_off + 1, self.line_end);
                self.prev_delim_off = off;
                self.idx = self.tokens.len;
                if (s.len > 0) return s;
                return null;
            }
            if (b == ',') {
                // Scalar element between prev_delim_off and this `,` when include_scalars = false
                const s = readScalarAtBounded(self.data, self.prev_delim_off + 1, self.line_end);
                self.prev_delim_off = off;
                self.idx += 1;
                if (s.len > 0) return s;
                continue;
            }
            if (b == '{' or b == '[') {
                const close_idx = findMatchingClose(self.data, self.tokens, self.idx, self.line_end) orelse return null;
                const close_off: usize = @intCast(self.tokens[close_idx]);
                self.idx = close_idx + 1;
                self.prev_delim_off = close_off;
                // Consume optional following comma so next call doesn't re-read closing brace
                if (self.idx < self.tokens.len) {
                    const noff: usize = @intCast(self.tokens[self.idx]);
                    if (noff < self.line_end and self.data[noff] == ',') {
                        self.prev_delim_off = noff;
                        self.idx += 1;
                    }
                }
                return self.data[off .. close_off + 1];
            }
            if (b == '"') {
                const str_val = readStringAtBounded(self.data, off, self.line_end) orelse return null;
                self.idx += 1;
                self.prev_delim_off = off + str_val.len + 1;
                if (self.idx < self.tokens.len) {
                    const noff: usize = @intCast(self.tokens[self.idx]);
                    if (noff < self.line_end and self.data[noff] == ',') {
                        self.prev_delim_off = noff;
                        self.idx += 1;
                    }
                }
                return str_val;
            }
            // Explicit scalar start token (include_scalars = true)
            const s = readScalarAtBounded(self.data, off, self.line_end);
            self.idx += 1;
            self.prev_delim_off = off + s.len;
            if (self.idx < self.tokens.len) {
                const noff: usize = @intCast(self.tokens[self.idx]);
                if (noff < self.line_end and self.data[noff] == ',') {
                    self.prev_delim_off = noff;
                    self.idx += 1;
                }
            }
            return s;
        }
        return null;
    }
};

pub const StructuralCursor = struct {
    data: []const u8,
    offsets: []const u64,
    pos: usize = 0,

    pub fn init(data: []const u8, offsets: []const u64) StructuralCursor {
        return .{ .data = data, .offsets = offsets, .pos = 0 };
    }

    /// Advances to the next JSONL record bounded by `\n` structural tokens.
    pub fn nextLine(self: *StructuralCursor) ?RecordView {
        if (self.pos >= self.offsets.len) return null;
        const start = self.pos;
        var i = start;
        while (i < self.offsets.len) : (i += 1) {
            const off: usize = @intCast(self.offsets[i]);
            if (off < self.data.len and self.data[off] == '\n') {
                self.pos = i + 1;
                return .{
                    .data = self.data,
                    .tokens = self.offsets[start..i],
                    .line_end = off,
                };
            }
        }
        self.pos = self.offsets.len;
        return .{
            .data = self.data,
            .tokens = self.offsets[start..self.offsets.len],
            .line_end = self.data.len,
        };
    }
};

test "StructuralCursor respects nesting depth, nested objects, arrays, escapes, and include_scalars=false" {
    const dispatcher = @import("dispatcher.zig");
    const gpa = std.testing.allocator;

    const sample =
        "{\"meta\":{\"id\":\"wrong\"},\"id\":\"right\",\"tool\":\"Read\",\"is_error\":false,\"usage\":{\"input_tokens\":1234},\"items\":[10,\"two\",{\"k\":3}],\"\\u0074ag\":\"ok\"}\n" ++
        "{\"tool\":\"Edit\",\"is_error\":true,\"usage\":{\"input_tokens\":567}}\n";

    // 1. With include_scalars = true
    {
        var idx = try dispatcher.indexStage1Owned(gpa, sample, .{
            .engine = .neon,
            .include_scalars = true,
            .collect_offsets = true,
        });
        defer idx.deinit();

        var cur = StructuralCursor.init(sample, idx.structural_offsets);

        const rec1 = cur.nextLine().?;
        // Top-level "id" MUST NOT be shadowed by nested meta.id!
        try std.testing.expectEqualStrings("right", rec1.findField("id").?);
        try std.testing.expectEqualStrings("wrong", rec1.findObject("meta").?.findField("id").?);
        try std.testing.expectEqualStrings("Read", rec1.findField("tool").?);
        try std.testing.expectEqualStrings("false", rec1.findField("is_error").?);
        // Balanced composite object slice
        try std.testing.expectEqualStrings("{\"input_tokens\":1234}", rec1.findField("usage").?);
        try std.testing.expectEqualStrings("1234", rec1.findObject("usage").?.findField("input_tokens").?);
        // Direct lookup for nested-only key must return null
        try std.testing.expect(rec1.findField("input_tokens") == null);
        // Escape-aware key matching (\u0074ag == "tag")
        try std.testing.expectEqualStrings("ok", rec1.findField("tag").?);

        // Array iteration
        var arr = rec1.findArray("items").?;
        try std.testing.expectEqualStrings("10", arr.next().?);
        try std.testing.expectEqualStrings("two", arr.next().?);
        try std.testing.expectEqualStrings("{\"k\":3}", arr.next().?);
        try std.testing.expect(arr.next() == null);

        const rec2 = cur.nextLine().?;
        try std.testing.expectEqualStrings("Edit", rec2.findField("tool").?);
        try std.testing.expectEqualStrings("true", rec2.findField("is_error").?);
        try std.testing.expectEqualStrings("567", rec2.findObject("usage").?.findField("input_tokens").?);
        try std.testing.expect(cur.nextLine() == null);
    }

    // 2. With include_scalars = false (scalar fallback)
    {
        const sc_sample = "{\"a\": 123, \"b\": true, \"c\": null, \"arr\": [1, 2, 3]}\n";
        var idx = try dispatcher.indexStage1Owned(gpa, sc_sample, .{
            .engine = .neon,
            .include_scalars = false,
            .collect_offsets = true,
        });
        defer idx.deinit();

        var cur = StructuralCursor.init(sc_sample, idx.structural_offsets);
        const rec = cur.nextLine().?;
        try std.testing.expectEqualStrings("123", rec.findField("a").?);
        try std.testing.expectEqualStrings("true", rec.findField("b").?);
        try std.testing.expectEqualStrings("null", rec.findField("c").?);

        var arr = rec.findArray("arr").?;
        try std.testing.expectEqualStrings("1", arr.next().?);
        try std.testing.expectEqualStrings("2", arr.next().?);
        try std.testing.expectEqualStrings("3", arr.next().?);
        try std.testing.expect(arr.next() == null);
    }

    // 3. Unescaped string helper
    {
        const dec = try unescapeString(gpa, "hello \\\"world\\\"\\n\\u0041");
        defer gpa.free(dec);
        try std.testing.expectEqualStrings("hello \"world\"\nA", dec);
    }

    // 4. Malformed unclosed quote MUST NOT read across `\n` into line 2
    {
        const bad = "{\"k\":\"unclosed\n{\"k\":\"line2\"}\n";
        var idx = try dispatcher.indexStage1Owned(gpa, bad, .{
            .engine = .neon,
            .include_scalars = true,
            .collect_offsets = true,
        });
        defer idx.deinit();

        var cur = StructuralCursor.init(bad, idx.structural_offsets);
        const rec1 = cur.nextLine().?;
        try std.testing.expect(rec1.findField("k") == null);
        const rec2 = cur.nextLine().?;
        try std.testing.expectEqualStrings("line2", rec2.findField("k").?);
    }
}
