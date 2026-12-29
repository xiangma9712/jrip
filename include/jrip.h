#ifndef JRIP_H
#define JRIP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Execution backend selection for jrip_scan_buffer / jrip_scan_file. */
typedef enum jrip_engine {
    JRIP_ENGINE_AUTO = 0,
    JRIP_ENGINE_SCALAR = 1,
    JRIP_ENGINE_SIMD = 2,
    JRIP_ENGINE_NEON = 3,
    JRIP_ENGINE_METAL = 4,
    JRIP_ENGINE_NEON_MT = 5,
} jrip_engine_t;

/** Filter mode for pattern matching with respect to JSON string quote state (Phase 2). */
typedef enum jrip_quote_mode {
    JRIP_QUOTE_ANY = 0,          /**< Phase 1: raw byte match regardless of quote state */
    JRIP_QUOTE_OUTSIDE_STR = 1,  /**< Phase 2: only match outside JSON string literals */
    JRIP_QUOTE_INSIDE_STR = 2,   /**< Phase 2: only match inside JSON string literals */
} jrip_quote_mode_t;

typedef struct jrip_scan_options {
    jrip_engine_t engine;
    jrip_quote_mode_t quote_mode;
    const uint8_t *pattern;
    size_t pattern_len;
    uint32_t collect_newlines;   /**< Non-zero to write newline byte offsets into out_newline_offsets */
    uint32_t collect_matches;    /**< Non-zero to write match byte offsets into out_match_offsets */
    size_t gpu_threshold_bytes;  /**< 0 uses default threshold (256 MiB) when engine == AUTO */
} jrip_scan_options_t;

typedef struct jrip_scan_stats {
    uint64_t bytes_scanned;
    uint64_t newline_count;
    uint64_t match_count;
    uint64_t newlines_written;
    uint64_t matches_written;
    uint64_t elapsed_ns;
    uint32_t engine_used;
    uint32_t truncated;          /**< Non-zero if output buffer capacity was exceeded */
} jrip_scan_stats_t;

/**
 * Scan an in-memory buffer for newlines and optional pattern byte offsets.
 *
 * For zero-copy Metal execution on Apple Silicon, `data` should be 16KB page-aligned
 * and backed by a 16KB-rounded mapping (`mapped_len` multiple of 16384).
 *
 * Returns 0 on success, non-zero on error.
 */
int jrip_scan_buffer(
    const uint8_t *data,
    size_t len,
    size_t mapped_len,
    const jrip_scan_options_t *opts,
    uint64_t *out_newline_offsets,
    size_t newline_cap,
    uint64_t *out_match_offsets,
    size_t match_cap,
    jrip_scan_stats_t *out_stats
);

/**
 * Memory-map a file (16KB aligned on macOS ARM64) and scan it zero-copy.
 * `cold_hint`: if non-zero, requests F_NOCACHE (macOS) / POSIX_FADV_DONTNEED (Linux).
 *
 * Returns 0 on success, non-zero on error.
 */
int jrip_scan_file(
    const char *path,
    uint32_t cold_hint,
    const jrip_scan_options_t *opts,
    uint64_t *out_newline_offsets,
    size_t newline_cap,
    uint64_t *out_match_offsets,
    size_t match_cap,
    jrip_scan_stats_t *out_stats
);

/** Returns 1 if Metal GPU backend is compiled and a Metal device is available, else 0. */
int jrip_metal_available(void);

#ifdef __cplusplus
}
#endif

#endif /* JRIP_H */
