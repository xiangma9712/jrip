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

#ifdef __cplusplus
}
#endif

#endif /* JRIP_NEON_ARM64_H */
