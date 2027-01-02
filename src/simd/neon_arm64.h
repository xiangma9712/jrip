#ifndef JRIP_NEON_ARM64_H
#define JRIP_NEON_ARM64_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct jrip_neon_result {
    uint64_t newline_count;
    uint64_t newlines_written;
    uint64_t match_count;
    uint64_t matches_written;
    uint32_t truncated;
} jrip_neon_result_t;

/**
 * Returns the number of performance cores (P-cores) on Apple Silicon via sysctl
 * (`hw.perflevel0.physicalcpu`), or online logical CPU count elsewhere (clamped 1..16).
 */
uint32_t jrip_neon_pcore_count(void);

/**
 * Hand-tuned ARM64 NEON 64-byte-per-iteration scanner using simdjson-style
 * `neon_movemask_bulk` (4x16B `vld1q_u8` + `vceqq_u8` + `vpaddq_u8` bitmask pack)
 * and a 2-byte (first & last byte) NEON prefilter for pattern matching.
 */
void jrip_neon_scan_phase1(
    const uint8_t *data,
    size_t len,
    const uint8_t *pattern,
    size_t pattern_len,
    uint32_t collect_newlines,
    uint64_t *out_newline_offsets,
    size_t newline_cap,
    uint32_t collect_matches,
    uint64_t *out_match_offsets,
    size_t match_cap,
    jrip_neon_result_t *out_res
);

/**
 * Multi-core P-core ARM64 NEON Phase 1 scanner (VLDB '26 style chunk-parallel scan).
 * Uses a persistent pthread worker pool pinned to QOS_CLASS_USER_INITIATED on macOS
 * to saturate Unified Memory bandwidth without GPU dispatch overhead.
 * Falls back to single-threaded `jrip_neon_scan_phase1` for buffers < 512 KiB.
 */
void jrip_neon_scan_phase1_mt(
    const uint8_t *data,
    size_t len,
    const uint8_t *pattern,
    size_t pattern_len,
    uint32_t collect_newlines,
    uint64_t *out_newline_offsets,
    size_t newline_cap,
    uint32_t collect_matches,
    uint64_t *out_match_offsets,
    size_t match_cap,
    jrip_neon_result_t *out_res
);

/**
 * Hand-tuned ARM64 NEON + PMULL (`vmull_p64`) Phase 2 quote-aware scanner.
 * `quote_mode`: 1 = outside_string, 2 = inside_string.
 */
void jrip_neon_scan_phase2(
    const uint8_t *data,
    size_t len,
    const uint8_t *pattern,
    size_t pattern_len,
    uint32_t quote_mode,
    uint32_t collect_newlines,
    uint64_t *out_newline_offsets,
    size_t newline_cap,
    uint32_t collect_matches,
    uint64_t *out_match_offsets,
    size_t match_cap,
    jrip_neon_result_t *out_res
);

/**
 * Multi-core P-core ARM64 NEON + PMULL Phase 2 scanner.
 * Partitions input on `\n` boundaries so every P-core worker starts at exact
 * state `(in_quote = 0, odd_bs = 0)` — single-pass with zero Pass 1 overhead.
 */
void jrip_neon_scan_phase2_mt(
    const uint8_t *data,
    size_t len,
    const uint8_t *pattern,
    size_t pattern_len,
    uint32_t quote_mode,
    uint32_t collect_newlines,
    uint64_t *out_newline_offsets,
    size_t newline_cap,
    uint32_t collect_matches,
    uint64_t *out_match_offsets,
    size_t match_cap,
    jrip_neon_result_t *out_res
);

typedef struct jrip_multi_match {
    uint64_t offset;
    uint32_t pattern_id;
    uint32_t _pad;
} jrip_multi_match_t;

/**
 * Single-pass multi-pattern ARM64 NEON scanner using 4-instruction `vqtbl1q_u8`
 * nibble-LUT prefilter (up to 32 patterns). Supports Phase 1 (`quote_mode == 0`)
 * and PMULL Phase 2 (`quote_mode == 1` outside, `2` inside).
 */
void jrip_neon_scan_multi(
    const uint8_t *data,
    size_t len,
    const uint8_t *const *patterns,
    const size_t *pattern_lens,
    uint32_t num_patterns,
    uint32_t quote_mode,
    uint32_t collect_newlines,
    uint64_t *out_newline_offsets,
    size_t newline_cap,
    uint32_t collect_matches,
    jrip_multi_match_t *out_matches,
    size_t match_cap,
    uint64_t *out_pattern_counts,
    jrip_neon_result_t *out_res
);

/**
 * Multi-core P-core ARM64 NEON single-pass multi-pattern scanner.
 */
void jrip_neon_scan_multi_mt(
    const uint8_t *data,
    size_t len,
    const uint8_t *const *patterns,
    const size_t *pattern_lens,
    uint32_t num_patterns,
    uint32_t quote_mode,
    uint32_t collect_newlines,
    uint64_t *out_newline_offsets,
    size_t newline_cap,
    uint32_t collect_matches,
    jrip_multi_match_t *out_matches,
    size_t match_cap,
    uint64_t *out_pattern_counts,
    jrip_neon_result_t *out_res
);

typedef struct jrip_stage1_result {
    uint64_t newline_count;
    uint64_t newlines_written;
    uint64_t structural_count;
    uint64_t structurals_written;
    uint32_t truncated;
} jrip_stage1_result_t;

/** Exported Stage 1 nibble-LUT classifier tables for formal proof correspondence. */
extern const uint8_t jrip_stage1_lo_cls[16];
extern const uint8_t jrip_stage1_hi_cls[16];

/**
 * JSONL Stage 1 structural indexer (ARM64 NEON `vqtbl1q_u8` + `PMULL`).
 * Marks `{ } [ ] : ,`, opening `"`, record-boundary `\n`, and optionally non-string scalar starts.
 */
void jrip_neon_index_stage1(
    const uint8_t *data,
    size_t len,
    uint32_t include_scalars,
    uint32_t collect_offsets,
    uint64_t *out_structural_offsets,
    size_t structural_cap,
    uint64_t *out_newline_offsets,
    size_t newline_cap,
    jrip_stage1_result_t *out_res
);

/**
 * Multi-core P-core ARM64 NEON + PMULL Stage 1 structural indexer.
 * Splits on `\n` boundaries so every worker starts at exact state `(0, 0, prev_was_delim = 1)`.
 */
void jrip_neon_index_stage1_mt(
    const uint8_t *data,
    size_t len,
    uint32_t include_scalars,
    uint32_t collect_offsets,
    uint64_t *out_structural_offsets,
    size_t structural_cap,
    uint64_t *out_newline_offsets,
    size_t newline_cap,
    jrip_stage1_result_t *out_res
);

/**
 * Joins all persistent worker threads and frees per-slot scratch buffers.
 * Safe to call repeatedly; subsequent MT scans transparently re-spawn workers.
 */
void jrip_neon_shutdown(void);

#ifdef __cplusplus
}
#endif

#endif /* JRIP_NEON_ARM64_H */
