//! `jrip` — Apple Silicon-native Unified Memory Structured Byte Scanner.
//!
//! Zero-copy `mmap` (16KB page-aligned) -> Filter-First parallel bitmask scanning
//! across ARM64 NEON and Metal GPU compute shaders without full JSON deserialization.

pub const types = @import("types.zig");
pub const mmap = @import("mmap.zig");
pub const scalar = @import("scalar.zig");
pub const simd = @import("simd.zig");
pub const quote_state = @import("quote_state.zig");
pub const batch = @import("batch.zig");
pub const metal = @import("metal.zig");
pub const dispatcher = @import("dispatcher.zig");

pub const Engine = types.Engine;
pub const QuoteMode = types.QuoteMode;
pub const ScanOptions = types.ScanOptions;
pub const ScanOutput = types.ScanOutput;
pub const ScanStats = types.ScanStats;
pub const OwnedScanResult = types.OwnedScanResult;
pub const MultiMatch = types.MultiMatch;
pub const MultiScanOptions = types.MultiScanOptions;
pub const MultiScanOutput = types.MultiScanOutput;
pub const MultiScanStats = types.MultiScanStats;
pub const OwnedMultiScanResult = types.OwnedMultiScanResult;
pub const MappedFile = mmap.MappedFile;
pub const MapOptions = mmap.MapOptions;
pub const BatchArena = batch.BatchArena;

pub const scanBuffer = dispatcher.scanBuffer;
pub const scanBufferOwned = dispatcher.scanBufferOwned;
pub const scanFileOwned = dispatcher.scanFileOwned;
pub const scanMulti = dispatcher.scanMulti;
pub const scanMultiOwned = dispatcher.scanMultiOwned;
pub const resolveEngine = dispatcher.resolveEngine;
pub const extractEnclosingLine = types.extractEnclosingLine;
pub const nowNs = dispatcher.nowNs;

test {
    _ = types;
    _ = mmap;
    _ = scalar;
    _ = simd;
    _ = quote_state;
    _ = batch;
    _ = metal;
    _ = dispatcher;
}
