#ifndef JRIP_H
#define JRIP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Error codes returned by jrip C ABI functions (0 = success, negative = error). */
typedef enum jrip_error {
    JRIP_OK = 0,
    JRIP_ERR_INVALID_ARG = -1,
    JRIP_ERR_IO = -2,
    JRIP_ERR_OOM = -3,
    JRIP_ERR_UNSUPPORTED = -4,
    JRIP_ERR_GPU = -5
} jrip_error_t;

/** Execution backend selection for jrip scan and index APIs. */
typedef enum jrip_engine {
    JRIP_ENGINE_AUTO = 0,
    JRIP_ENGINE_SCALAR = 1,
    JRIP_ENGINE_SIMD = 2,
    JRIP_ENGINE_NEON = 3,
    JRIP_ENGINE_METAL = 4,
    JRIP_ENGINE_NEON_MT = 5
} jrip_engine_t;

/** Filter mode for matching relative to JSON string literal boundaries. */
typedef enum jrip_quote_mode {
    JRIP_QUOTE_ANY = 0,          /**< Match raw bytes regardless of JSON string boundaries */
    JRIP_QUOTE_OUTSIDE_STR = 1,  /**< Only match outside JSON string literals (keys/values) */
    JRIP_QUOTE_INSIDE_STR = 2    /**< Only match inside JSON string literals (e.g. secret scanning) */
} jrip_quote_mode_t;

typedef struct jrip_scan_options {
    uint32_t engine;             /**< JRIP_ENGINE_* value */
    uint32_t quote_mode;         /**< JRIP_QUOTE_* value */
    const uint8_t *pattern;
    size_t pattern_len;
    uint32_t collect_newlines;   /**< Non-zero to write newline byte offsets into out_newline_offsets */
    uint32_t collect_matches;    /**< Non-zero to write match byte offsets into out_match_offsets */
    size_t gpu_threshold_bytes;  /**< 0 uses default threshold (256 MiB) when engine == JRIP_ENGINE_AUTO */
} jrip_scan_options_t;

typedef struct jrip_scan_stats {
    uint64_t bytes_scanned;
    uint64_t newline_count;
    uint64_t match_count;
    uint64_t newlines_written;
    uint64_t matches_written;
    uint64_t elapsed_ns;
    uint64_t gpu_kernel_ns;
    uint32_t engine_used;
    uint32_t truncated;          /**< Non-zero if output buffer capacity was exceeded */
    uint32_t used_zero_copy;     /**< Non-zero if Metal used zero-copy MTLBuffer */
    uint32_t _pad;
} jrip_scan_stats_t;

typedef struct jrip_multi_match {
    uint64_t offset;
    uint32_t pattern_id;
    uint32_t _pad;
} jrip_multi_match_t;

typedef struct jrip_multi_scan_options {
    uint32_t engine;             /**< JRIP_ENGINE_* value */
    uint32_t quote_mode;         /**< JRIP_QUOTE_* value */
    const uint8_t *const *patterns;
    const size_t *pattern_lens;
    size_t num_patterns;         /**< 0..32 simultaneous patterns (>32 returns JRIP_ERR_INVALID_ARG) */
    uint32_t collect_newlines;
    uint32_t collect_matches;
    size_t gpu_threshold_bytes;  /**< 0 uses default threshold (256 MiB) when engine == JRIP_ENGINE_AUTO */
} jrip_multi_scan_options_t;

typedef struct jrip_index_options {
    uint32_t engine;             /**< JRIP_ENGINE_* value */
    uint32_t include_scalars;    /**< Non-zero to also mark first byte of numbers/bool/null */
    uint32_t collect_offsets;    /**< Non-zero to write structural/newline offsets */
} jrip_index_options_t;

typedef struct jrip_index_stats {
    uint64_t bytes_scanned;
    uint64_t newline_count;
    uint64_t structural_count;
    uint64_t newlines_written;
    uint64_t structurals_written;
    uint64_t elapsed_ns;
    uint32_t engine_used;
    uint32_t truncated;
} jrip_index_stats_t;

/**
 * Thread-safety & zero-copy contract:
 * - All API functions are thread-safe. Calls to `neon-mt` and `metal` are internally
 *   serialized by global mutexes (`g_mt_mutex` / `g_pool_mutex`).
 * - For zero-copy Metal execution on macOS Apple Silicon:
 *     1. `data` must be 16 KiB (vm_page_size) aligned.
 *     2. `mapped_len` must be >= `len` and a non-zero multiple of 16384.
 *     3. The mapping must be `PROT_READ | PROT_WRITE` (e.g. `MAP_PRIVATE` on an
 *        `O_RDONLY` fd, or anonymous `mmap`), otherwise Metal falls back to copying.
 *     4. Callers MUST invoke `jrip_evict_buffer(data, mapped_len)` before `munmap`
 *        whenever `mapped_len > 0` was passed, to prevent stale GPU mappings and
 *        ABA virtual-address reuse bugs.
 * - On Metal GPU truncation (`truncated != 0`), the written offsets represent an
 *   arbitrary subset of size `*_written` rather than a deterministic prefix.
 */

/**
 * Scan an in-memory buffer for newlines and optional pattern byte offsets.
 *
 * Returns JRIP_OK (0) on success, or a negative `jrip_error_t` code on error.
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
 * Memory-map a file (16 KiB aligned on macOS ARM64) and scan it zero-copy.
 * `cold_hint`: if non-zero, requests F_NOCACHE (macOS) / POSIX_FADV_DONTNEED (Linux).
 * Automatically evicts the cached Metal zero-copy buffer before unmapping.
 *
 * Returns JRIP_OK (0) on success, or a negative `jrip_error_t` code on error.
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

/**
 * Single-pass multi-pattern scan (up to 32 patterns simultaneously).
 * Uses a 2-byte Teddy NEON prefilter on ARM64 (with optional quote-aware filtering)
 * or a SWAR multi-pattern kernel on Metal GPU (raw byte matching).
 *
 * `out_pattern_counts` (optional): array of length >= `opts->num_patterns`.
 * Returns JRIP_OK (0) on success, or a negative `jrip_error_t` code on error.
 */
int jrip_scan_multi(
    const uint8_t *data,
    size_t len,
    size_t mapped_len,
    const jrip_multi_scan_options_t *opts,
    uint64_t *out_newline_offsets,
    size_t newline_cap,
    jrip_multi_match_t *out_matches,
    size_t match_cap,
    uint64_t *out_pattern_counts,
    jrip_scan_stats_t *out_stats
);

/**
 * Structural JSONL indexer (newline-delimited; does not validate UTF-8).
 * Marks `{ } [ ] : ,`, opening `"`, record-boundary `\n`, and optionally
 * the first byte of non-string scalars (numbers, true, false, null).
 *
 * Returns JRIP_OK (0) on success, or a negative `jrip_error_t` code on error.
 */
int jrip_index_structure(
    const uint8_t *data,
    size_t len,
    const jrip_index_options_t *opts,
    uint64_t *out_structural_offsets,
    size_t structural_cap,
    uint64_t *out_newline_offsets,
    size_t newline_cap,
    jrip_index_stats_t *out_stats
);

/**
 * Evict any cached zero-copy Metal buffer overlapping `[data, data + mapped_len)`.
 * Callers passing `mapped_len > 0` MUST invoke this before `munmap`.
 */
void jrip_evict_buffer(const void *data, size_t mapped_len);

/** Evict all cached zero-copy Metal buffers and release scratch pools. */
void jrip_metal_clear_cache(void);

/**
 * Join persistent worker threads, free NEON scratch pools, and clear Metal caches.
 * Safe to call multiple times and safe to resume scanning afterwards.
 */
void jrip_shutdown(void);

/** Returns 1 if Metal GPU backend is compiled and a Metal device is available, else 0. */
int jrip_metal_available(void);

/** Returns the active Apple GPU device name (e.g. "Apple M1"), or "unavailable". */
const char *jrip_metal_device_name(void);

/** Returns detected performance core (P-core) count on Apple Silicon, or online CPUs. */
uint32_t jrip_pcore_count(void);

/** Returns the NUL-terminated semantic version string of libjrip. */
const char *jrip_version(void);

/** Returns a human-readable static string describing a `jrip_error_t` code. */
const char *jrip_strerror(int err);

#ifdef __cplusplus
}
#endif

#endif /* JRIP_H */
