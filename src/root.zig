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
pub const structural = @import("structural.zig");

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
pub const IndexOptions = types.Stage1Options;
pub const IndexOutput = types.Stage1Output;
pub const IndexStats = types.Stage1Stats;
pub const OwnedIndexResult = types.OwnedStage1Result;
pub const Stage1Options = types.Stage1Options;
pub const Stage1Output = types.Stage1Output;
pub const Stage1Stats = types.Stage1Stats;
pub const OwnedStage1Result = types.OwnedStage1Result;
pub const LineSpan = types.LineSpan;
pub const StructuralCursor = structural.StructuralCursor;
pub const RecordView = structural.RecordView;
pub const ValueKind = structural.ValueKind;
pub const Value = structural.Value;
pub const MappedFile = mmap.MappedFile;
pub const MapOptions = mmap.MapOptions;
pub const BatchArena = batch.BatchArena;

pub const scanBuffer = dispatcher.scanBuffer;
pub const scanBufferOwned = dispatcher.scanBufferOwned;
pub const scanFileOwned = dispatcher.scanFileOwned;
pub const scanMulti = dispatcher.scanMulti;
pub const scanMultiOwned = dispatcher.scanMultiOwned;
pub const indexStructure = dispatcher.indexStage1;
pub const indexStructureOwned = dispatcher.indexStage1Owned;
pub const indexStage1 = dispatcher.indexStage1;
pub const indexStage1Owned = dispatcher.indexStage1Owned;
pub const resolveEngine = dispatcher.resolveEngine;
pub const extractEnclosingLine = types.extractEnclosingLine;
pub const extractEnclosingLineSpan = types.extractEnclosingLineSpan;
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
    _ = structural;
    _ = @import("verify.zig");
}
