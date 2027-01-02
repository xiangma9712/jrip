const std = @import("std");

pub const ValueKind = enum {
    string,
    number,
    bool,
    null,
    object,
    array,
};

pub const Value = struct {
    kind: ValueKind,
    raw: []const u8,
};

fn classifyScalar(raw: []const u8) ValueKind {
    if (std.mem.eql(u8, raw, "null")) return .null;
    if (std.mem.eql(u8, raw, "true") or std.mem.eql(u8, raw, "false")) return .bool;
    return .number;
}

/// Strict RFC 8259 JSON number validation (`-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?`).
pub fn isValidJsonNumber(raw: []const u8) bool {
    if (raw.len == 0) return false;
    var i: usize = 0;
    if (raw[i] == '-') {
        i += 1;
        if (i >= raw.len) return false;
    }
    if (raw[i] == '0') {
        i += 1;
    } else if (raw[i] >= '1' and raw[i] <= '9') {
        i += 1;
        while (i < raw.len and raw[i] >= '0' and raw[i] <= '9') : (i += 1) {}
    } else {
        return false;
    }
    if (i < raw.len and raw[i] == '.') {
        i += 1;
        if (i >= raw.len or raw[i] < '0' or raw[i] > '9') return false;
        while (i < raw.len and raw[i] >= '0' and raw[i] <= '9') : (i += 1) {}
    }
    if (i < raw.len and (raw[i] == 'e' or raw[i] == 'E')) {
        i += 1;
        if (i < raw.len and (raw[i] == '+' or raw[i] == '-')) i += 1;
        if (i >= raw.len or raw[i] < '0' or raw[i] > '9') return false;
        while (i < raw.len and raw[i] >= '0' and raw[i] <= '9') : (i += 1) {}
    }
    return i == raw.len;
}

fn parseHex4(s: []const u8) !u16 {
    if (s.len != 4) return error.InvalidEscape;
    var val: u16 = 0;
    for (s) |c| {
        const d: u16 = switch (c) {
            '0'...'9' => c - '0',
            'a'...'f' => c - 'a' + 10,
            'A'...'F' => c - 'A' + 10,
            else => return error.InvalidEscape,
        };
        val = (val << 4) | d;
    }
    return val;
}

/// Decodes a `\uXXXX` (and optional UTF-16 surrogate pair `\uYYYY`) starting at `raw[i]`
/// where `raw[i] == 'u'`. Updates `i` to the index of the last consumed byte.
fn decodeUnicodeEscape(raw: []const u8, i: *usize, utf8_buf: *[4]u8) !usize {
    if (i.* + 4 >= raw.len) return error.InvalidEscape;
    const hi = try parseHex4(raw[i.* + 1 .. i.* + 5]);
    i.* += 4;
    var cp: u21 = hi;
    if (hi >= 0xD800 and hi <= 0xDBFF) {
        // High surrogate must be immediately followed by a low surrogate `\uDC00..\uDFFF`.
        if (i.* + 6 >= raw.len or raw[i.* + 1] != '\\' or raw[i.* + 2] != 'u') {
            return error.InvalidEscape;
        }
        const lo = try parseHex4(raw[i.* + 3 .. i.* + 7]);
        if (lo < 0xDC00 or lo > 0xDFFF) return error.InvalidEscape;
        i.* += 6;
        cp = 0x10000 + ((@as(u21, hi - 0xD800) << 10) | @as(u21, lo - 0xDC00));
    } else if (hi >= 0xDC00 and hi <= 0xDFFF) {
        // Unpaired low surrogate is invalid UTF-8 / JSON.
        return error.InvalidEscape;
    }
    return std.unicode.utf8Encode(cp, utf8_buf) catch return error.InvalidEscape;
}

/// Decodes a JSON string payload (without surrounding quotes) into a newly allocated UTF-8 slice.
/// Properly decodes UTF-16 surrogate pairs (e.g. `\uD83D\uDE00` -> `😀`).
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
                var utf8_buf: [4]u8 = undefined;
                const n = try decodeUnicodeEscape(raw, &i, &utf8_buf);
                try out.appendSlice(allocator, utf8_buf[0..n]);
            },
            else => return error.InvalidEscape,
        }
    }
    return try out.toOwnedSlice(allocator);
}

/// Zero-allocation equality check between a raw JSON string payload (which may contain escapes
/// like `\u0074`, `\"`, or UTF-16 surrogate pairs) and an unescaped target key.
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
                var utf8_buf: [4]u8 = undefined;
                const n = decodeUnicodeEscape(raw, &i, &utf8_buf) catch return false;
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
/// Verifies container kind (`{` matches `}`, `[` matches `]`) so malformed inputs like `[1}` return null.
fn findMatchingClose(data: []const u8, tokens: []const u64, open_idx: usize, line_end: usize) ?usize {
    if (open_idx >= tokens.len) return null;
    const open_off: usize = @intCast(tokens[open_idx]);
    if (open_off >= line_end) return null;
    const open_b = data[open_off];
    if (open_b != '{' and open_b != '[') return null;

    var stack: [256]u8 = undefined;
    var depth: usize = 0;
    var i = open_idx;
    while (i < tokens.len) : (i += 1) {
        const off: usize = @intCast(tokens[i]);
        if (off >= line_end) break;
        const b = data[off];
        if (b == '{' or b == '[') {
            if (depth >= stack.len) return null;
            stack[depth] = if (b == '{') '}' else ']';
            depth += 1;
        } else if (b == '}' or b == ']') {
            if (depth == 0 or stack[depth - 1] != b) return null;
            depth -= 1;
            if (depth == 0) return i;
        }
    }
    return null;
}

/// Nesting-aware zero-DOM On-Demand cursor over a single JSON object (bounded to `line_end`).
///
/// Only matches direct child keys at depth 0 of this object (nested keys inside sub-objects
/// or arrays do NOT shadow top-level keys). Works both when indexing ran with
/// `include_scalars = true` and `include_scalars = false`.
pub const RecordView = struct {
    data: []const u8,
    tokens: []const u64,
    line_end: usize,

    fn findFieldTokenSpan(self: RecordView, key: []const u8) ?struct {
        val_tok_idx: usize,
        colon_off: usize,
        val_kind: ValueKind,
        val_slice: []const u8,
        close_tok_idx: usize,
    } {
        if (self.tokens.len < 2) return null;
        const root_off: usize = @intCast(self.tokens[0]);
        if (root_off >= self.line_end or self.data[root_off] != '{') return null;
        var idx: usize = 1;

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
                                .val_kind = if (vb == '{') .object else .array,
                                .val_slice = self.data[v_off .. close_off + 1],
                                .close_tok_idx = close_idx,
                            };
                        }
                        idx = close_idx + 1;
                        continue;
                    } else if (vb == '"') {
                        if (matched) {
                            const str_val = readStringAtBounded(self.data, v_off, self.line_end) orelse return null;
                            return .{
                                .val_tok_idx = v_idx,
                                .colon_off = c_off,
                                .val_kind = .string,
                                .val_slice = str_val,
                                .close_tok_idx = v_idx,
                            };
                        }
                        idx = v_idx + 1;
                        continue;
                    } else if (vb == ',' or vb == '}') {
                        if (matched) {
                            const s = readScalarAtBounded(self.data, c_off + 1, self.line_end);
                            return .{
                                .val_tok_idx = v_idx,
                                .colon_off = c_off,
                                .val_kind = classifyScalar(s),
                                .val_slice = s,
                                .close_tok_idx = v_idx,
                            };
                        }
                        idx = v_idx;
                        continue;
                    } else {
                        if (matched) {
                            const s = readScalarAtBounded(self.data, v_off, self.line_end);
                            return .{
                                .val_tok_idx = v_idx,
                                .colon_off = c_off,
                                .val_kind = classifyScalar(s),
                                .val_slice = s,
                                .close_tok_idx = v_idx,
                            };
                        }
                        idx = v_idx + 1;
                        continue;
                    }
                }
            }
            if (matched) {
                const s = readScalarAtBounded(self.data, c_off + 1, self.line_end);
                return .{
                    .val_tok_idx = v_idx,
                    .colon_off = c_off,
                    .val_kind = classifyScalar(s),
                    .val_slice = s,
                    .close_tok_idx = v_idx,
                };
            }
            break;
        }
        return null;
    }

    /// Finds the typed value (`kind` + raw slice) for the first direct child key matching `key`.
    pub fn findValue(self: RecordView, key: []const u8) ?Value {
        const hit = self.findFieldTokenSpan(key) orelse return null;
        return .{ .kind = hit.val_kind, .raw = hit.val_slice };
    }

    /// Finds the raw byte slice of the value for the first direct child key matching `key`.
    /// Prefer `findValue` when the caller needs to distinguish strings like `"123"` from numbers.
    pub fn findField(self: RecordView, key: []const u8) ?[]const u8 {
        const v = self.findValue(key) orelse return null;
        return v.raw;
    }

    /// Returns a nested `ObjectView` for direct child key `key` if its value is a JSON object.
    pub fn findObject(self: RecordView, key: []const u8) ?RecordView {
        const hit = self.findFieldTokenSpan(key) orelse return null;
        if (hit.val_kind != .object) return null;
        return .{
            .data = self.data,
            .tokens = self.tokens[hit.val_tok_idx .. hit.close_tok_idx + 1],
            .line_end = self.line_end,
        };
    }

    /// Returns an `ArrayView` for direct child key `key` if its value is a JSON array.
    pub fn findArray(self: RecordView, key: []const u8) ?ArrayView {
        const hit = self.findFieldTokenSpan(key) orelse return null;
        if (hit.val_kind != .array) return null;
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

    pub fn nextValue(self: *ArrayView) ?Value {
        while (self.idx < self.tokens.len) {
            const off: usize = @intCast(self.tokens[self.idx]);
            if (off >= self.line_end) return null;
            const b = self.data[off];
            if (b == ']') {
                const s: []const u8 = if (self.prev_delim_off + 1 < off)
                    readScalarAtBounded(self.data, self.prev_delim_off + 1, off)
                else
                    "";
                self.prev_delim_off = off;
                self.idx = self.tokens.len;
                if (s.len > 0) return .{ .kind = classifyScalar(s), .raw = s };
                return null;
            }
            if (b == ',') {
                const s: []const u8 = if (self.prev_delim_off + 1 < off)
                    readScalarAtBounded(self.data, self.prev_delim_off + 1, off)
                else
                    "";
                self.prev_delim_off = off;
                self.idx += 1;
                if (s.len > 0) return .{ .kind = classifyScalar(s), .raw = s };
                continue;
            }
            if (b == '{' or b == '[') {
                const close_idx = findMatchingClose(self.data, self.tokens, self.idx, self.line_end) orelse return null;
                const close_off: usize = @intCast(self.tokens[close_idx]);
                self.idx = close_idx + 1;
                self.prev_delim_off = close_off;
                if (self.idx < self.tokens.len) {
                    const noff: usize = @intCast(self.tokens[self.idx]);
                    if (noff < self.line_end and self.data[noff] == ',') {
                        self.prev_delim_off = noff;
                        self.idx += 1;
                    }
                }
                return .{ .kind = if (b == '{') .object else .array, .raw = self.data[off .. close_off + 1] };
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
                return .{ .kind = .string, .raw = str_val };
            }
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
            return .{ .kind = classifyScalar(s), .raw = s };
        }
        return null;
    }

    pub fn next(self: *ArrayView) ?[]const u8 {
        const v = self.nextValue() orelse return null;
        return v.raw;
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

test "StructuralCursor respects nesting depth, ValueKind, UTF-16 surrogates, arrays, escapes, and include_scalars=false" {
    const dispatcher = @import("dispatcher.zig");
    const gpa = std.testing.allocator;

    const sample =
        "{\"meta\":{\"inner\":{\"x\":1},\"id\":\"wrong\"},\"id\":\"right\",\"tool\":\"Read\",\"is_error\":false,\"usage\":{\"input_tokens\":1234},\"items\":[10,{\"k\":3},[1,2],\"two\"],\"\\u0074ag\":\"ok\",\"s_num\":\"123\",\"s_bool\":\"true\",\"s_null\":\"null\",\"s_obj\":\"{x}\",\"\\uD83D\\uDE00\":\"smile\"}\n" ++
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
        try std.testing.expectEqualStrings("right", rec1.findField("id").?);
        try std.testing.expectEqualStrings("wrong", rec1.findObject("meta").?.findField("id").?);
        try std.testing.expectEqualStrings("Read", rec1.findField("tool").?);
        try std.testing.expectEqualStrings("false", rec1.findField("is_error").?);
        try std.testing.expectEqualStrings("{\"input_tokens\":1234}", rec1.findField("usage").?);
        try std.testing.expectEqualStrings("1234", rec1.findObject("usage").?.findField("input_tokens").?);
        try std.testing.expect(rec1.findField("input_tokens") == null);
        try std.testing.expectEqualStrings("ok", rec1.findField("tag").?);
        try std.testing.expectEqualStrings("smile", rec1.findField("😀").?);

        // ValueKind distinguishes stringified scalars from true JSON scalars
        try std.testing.expectEqual(ValueKind.string, rec1.findValue("s_num").?.kind);
        try std.testing.expectEqualStrings("123", rec1.findValue("s_num").?.raw);
        try std.testing.expectEqual(ValueKind.string, rec1.findValue("s_bool").?.kind);
        try std.testing.expectEqual(ValueKind.string, rec1.findValue("s_null").?.kind);
        try std.testing.expectEqual(ValueKind.string, rec1.findValue("s_obj").?.kind);
        try std.testing.expectEqual(ValueKind.bool, rec1.findValue("is_error").?.kind);
        try std.testing.expectEqual(ValueKind.object, rec1.findValue("usage").?.kind);
        try std.testing.expectEqual(ValueKind.number, rec1.findObject("usage").?.findValue("input_tokens").?.kind);

        var arr = rec1.findArray("items").?;
        const a0 = arr.nextValue().?;
        try std.testing.expectEqual(ValueKind.number, a0.kind);
        try std.testing.expectEqualStrings("10", a0.raw);
        const a1 = arr.nextValue().?;
        try std.testing.expectEqual(ValueKind.object, a1.kind);
        try std.testing.expectEqualStrings("{\"k\":3}", a1.raw);
        const a2 = arr.nextValue().?;
        try std.testing.expectEqual(ValueKind.array, a2.kind);
        try std.testing.expectEqualStrings("[1,2]", a2.raw);
        const a3 = arr.nextValue().?;
        try std.testing.expectEqual(ValueKind.string, a3.kind);
        try std.testing.expectEqualStrings("two", a3.raw);
        try std.testing.expect(arr.nextValue() == null);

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
        try std.testing.expectEqual(ValueKind.number, rec.findValue("a").?.kind);
        try std.testing.expectEqualStrings("123", rec.findField("a").?);
        try std.testing.expectEqual(ValueKind.bool, rec.findValue("b").?.kind);
        try std.testing.expectEqualStrings("true", rec.findField("b").?);
        try std.testing.expectEqual(ValueKind.null, rec.findValue("c").?.kind);
        try std.testing.expectEqualStrings("null", rec.findField("c").?);

        var arr = rec.findArray("arr").?;
        try std.testing.expectEqualStrings("1", arr.next().?);
        try std.testing.expectEqualStrings("2", arr.next().?);
        try std.testing.expectEqualStrings("3", arr.next().?);
        try std.testing.expect(arr.next() == null);
    }

    // 3. Unescaped string helper including UTF-16 surrogate pairs & invalid surrogates
    {
        const dec = try unescapeString(gpa, "hello \\\"world\\\"\\n\\u0041 \\uD83D\\uDE00");
        defer gpa.free(dec);
        try std.testing.expectEqualStrings("hello \"world\"\nA 😀", dec);
        try std.testing.expectError(error.InvalidEscape, unescapeString(gpa, "\\uD83D"));
        try std.testing.expectError(error.InvalidEscape, unescapeString(gpa, "\\uDE00"));
        try std.testing.expectError(error.InvalidEscape, unescapeString(gpa, "\\uD83D\\u0041"));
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

        // Direct RecordView with line_end spanning past '\n' must still reject unclosed quote at '\n'.
        const raw_rec: RecordView = .{
            .data = bad,
            .tokens = idx.structural_offsets,
            .line_end = bad.len,
        };
        try std.testing.expect(raw_rec.findField("k") == null);
    }

    // 5. Mismatched brackets (`[1}`, `{1]`), strict RFC 8259 \uXXXX hex, wrong-type views, and isValidJsonNumber
    {
        try std.testing.expectError(error.InvalidEscape, unescapeString(gpa, "\\u+041"));
        try std.testing.expectError(error.InvalidEscape, unescapeString(gpa, "\\u00_1"));
        try std.testing.expectError(error.InvalidEscape, unescapeString(gpa, "\\u004"));
        try std.testing.expect(isValidJsonNumber("0"));
        try std.testing.expect(isValidJsonNumber("-0.0"));
        try std.testing.expect(isValidJsonNumber("3.14159e-10"));
        try std.testing.expect(isValidJsonNumber("42E+3"));
        try std.testing.expect(!isValidJsonNumber(""));
        try std.testing.expect(!isValidJsonNumber("01"));
        try std.testing.expect(!isValidJsonNumber("-"));
        try std.testing.expect(!isValidJsonNumber("1."));
        try std.testing.expect(!isValidJsonNumber("tru"));
        try std.testing.expect(!isValidJsonNumber("1e"));

        const mismatched = "{\"a\":[1}\n{\"b\":{1]}\n{\"obj\":{},\"arr\":[]}\n";
        var idx = try dispatcher.indexStage1Owned(gpa, mismatched, .{
            .engine = .neon,
            .include_scalars = true,
            .collect_offsets = true,
        });
        defer idx.deinit();

        var cur = StructuralCursor.init(mismatched, idx.structural_offsets);
        const r1 = cur.nextLine().?;
        try std.testing.expect(r1.findValue("a") == null);
        const r2 = cur.nextLine().?;
        try std.testing.expect(r2.findValue("b") == null);
        const r3 = cur.nextLine().?;
        try std.testing.expect(r3.findObject("arr") == null);
        try std.testing.expect(r3.findArray("obj") == null);
        try std.testing.expectEqualStrings("{}", r3.findValue("obj").?.raw);
        try std.testing.expectEqualStrings("[]", r3.findValue("arr").?.raw);
    }

    // 6. ArrayView.nextValue must not read past ']' on malformed trailing bytes
    {
        const bad_arr = "{\"a\":[1,2]x}\n{\"a\":[1,2]\"z\":3}\n{\"a\":[]}\n{\"a\":[1,]}\n";
        var idx = try dispatcher.indexStage1Owned(gpa, bad_arr, .{
            .engine = .neon,
            .include_scalars = true,
            .collect_offsets = true,
        });
        defer idx.deinit();

        var cur = StructuralCursor.init(bad_arr, idx.structural_offsets);

        var a1 = cur.nextLine().?.findArray("a").?;
        try std.testing.expectEqualStrings("1", a1.nextValue().?.raw);
        try std.testing.expectEqualStrings("2", a1.nextValue().?.raw);
        try std.testing.expect(a1.nextValue() == null);

        var a2 = cur.nextLine().?.findArray("a").?;
        try std.testing.expectEqualStrings("1", a2.nextValue().?.raw);
        try std.testing.expectEqualStrings("2", a2.nextValue().?.raw);
        try std.testing.expect(a2.nextValue() == null);

        var a3 = cur.nextLine().?.findArray("a").?;
        try std.testing.expect(a3.nextValue() == null);

        var a4 = cur.nextLine().?.findArray("a").?;
        try std.testing.expectEqualStrings("1", a4.nextValue().?.raw);
        try std.testing.expect(a4.nextValue() == null);
    }
}
