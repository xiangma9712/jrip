const std = @import("std");

/// Zero-DOM `simdjson` On-Demand style cursor over a Stage 1 structural offset index.
///
/// Jumps directly across `{ } [ ] : ,`, opening `"`, scalar starts, and `\n`
/// token offsets without deserializing records or scanning inside giant string payloads.
pub const RecordView = struct {
    data: []const u8,
    tokens: []const u64,

    fn readStringAt(self: RecordView, off: usize) ?[]const u8 {
        if (off >= self.data.len or self.data[off] != '"') return null;
        var i = off + 1;
        var esc = false;
        while (i < self.data.len) : (i += 1) {
            const b = self.data[i];
            if (esc) {
                esc = false;
                continue;
            }
            if (b == '\\') {
                esc = true;
                continue;
            }
            if (b == '"') return self.data[off + 1 .. i];
        }
        return null;
    }

    fn readScalarAt(self: RecordView, off: usize) []const u8 {
        var i = off;
        while (i < self.data.len) : (i += 1) {
            const b = self.data[i];
            if (b == ',' or b == '}' or b == ']' or b == ' ' or b == '\t' or b == '\r' or b == '\n') break;
        }
        return self.data[off..i];
    }

    /// Finds the raw byte slice of the value for the first matching object key `key`
    /// anywhere in this JSONL record (ignoring occurrences inside string literals because
    /// Stage 1 only emits structural keys outside strings).
    /// Returns unquoted string contents for string values, or the raw token slice for
    /// numbers/booleans/null (requires `include_scalars = true` in Stage 1 for non-strings).
    pub fn findField(self: RecordView, key: []const u8) ?[]const u8 {
        var idx: usize = 0;
        while (idx + 2 < self.tokens.len) : (idx += 1) {
            const k_off: usize = @intCast(self.tokens[idx]);
            if (k_off >= self.data.len or self.data[k_off] != '"') continue;
            const c_off: usize = @intCast(self.tokens[idx + 1]);
            if (c_off >= self.data.len or self.data[c_off] != ':') continue;

            const k_val = self.readStringAt(k_off) orelse continue;
            if (!std.mem.eql(u8, k_val, key)) continue;

            const v_off: usize = @intCast(self.tokens[idx + 2]);
            if (v_off >= self.data.len) return null;
            return if (self.data[v_off] == '"')
                self.readStringAt(v_off)
            else
                self.readScalarAt(v_off);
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
                return .{ .data = self.data, .tokens = self.offsets[start..i] };
            }
        }
        self.pos = self.offsets.len;
        return .{ .data = self.data, .tokens = self.offsets[start..self.offsets.len] };
    }
};

test "StructuralCursor extracts fields on-demand while ignoring escaped fake keys" {
    const dispatcher = @import("dispatcher.zig");
    const gpa = std.testing.allocator;

    const sample =
        "{\"tool\":\"Read\",\"is_error\":false,\"content\":\"fake \\\"input_tokens\\\":999999\",\"usage\":{\"input_tokens\":1234}}\n" ++
        "{\"tool\":\"Edit\",\"is_error\":true,\"usage\":{\"input_tokens\":567}}\n";

    var idx = try dispatcher.indexStage1Owned(gpa, sample, .{
        .engine = .neon,
        .include_scalars = true,
        .collect_offsets = true,
    });
    defer idx.deinit();

    var cur = StructuralCursor.init(sample, idx.structural_offsets);

    const rec1 = cur.nextLine().?;
    try std.testing.expectEqualStrings("Read", rec1.findField("tool").?);
    try std.testing.expectEqualStrings("false", rec1.findField("is_error").?);
    try std.testing.expectEqualStrings("1234", rec1.findField("input_tokens").?);

    const rec2 = cur.nextLine().?;
    try std.testing.expectEqualStrings("Edit", rec2.findField("tool").?);
    try std.testing.expectEqualStrings("true", rec2.findField("is_error").?);
    try std.testing.expectEqualStrings("567", rec2.findField("input_tokens").?);

    try std.testing.expect(cur.nextLine() == null);
}
