#ifndef JRIP_METAL_BRIDGE_H
#define JRIP_METAL_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct jrip_metal_result {
    uint64_t newline_count;
    uint64_t newlines_written;
    uint64_t match_count;
    uint64_t matches_written;
    uint64_t gpu_kernel_ns;
    uint32_t truncated;
    uint32_t used_zero_copy;
} jrip_metal_result_t;

/**
 * Maximum input size supported by a single Metal GPU dispatch under 32-bit atomic counters
 * (4 GiB minus 64 KiB, 16 KiB aligned). Inputs above this size return -5.
 */
#define JRIP_METAL_MAX_BYTES ((size_t)0xFFFF0000u)

/**
 * Maximum single-pattern length dispatched to Metal GPU to avoid O(N*M) watchdog stalls.
 * Longer patterns return -5 so `.auto` falls back to linear-time KMP on CPU.
 */
#define JRIP_METAL_MAX_PATTERN_BYTES ((size_t)4096u)

/**
 * Initialize singleton Metal device, command queue, and compiled compute pipeline
 * from the embedded MSL source string. Thread-safe and idempotent.
 * Returns 0 on success, -1 if unavailable/compile failed, -2 on allocation failure.
 */
int jrip_metal_init(const char *msl_source, size_t msl_len);

/** Returns 1 if Metal GPU is initialized and ready, else 0. */
int jrip_metal_is_available(void);

/** Returns the active Apple GPU device name (e.g. "Apple M3 Max"), or "unavailable". */
const char *jrip_metal_bridge_device_name(void);

/**
 * Dispatch Phase 1 newline + pattern byte-offset scan on Metal GPU.
 *
 * When `data` is vm_page_size (16KB) aligned and `mapped_len` is a non-zero multiple
 * of vm_page_size, uses zero-copy `newBufferWithBytesNoCopy:MTLResourceStorageModeShared`.
 *
 * Returns 0 on success:
 *   -1: Metal unavailable
 *   -2: Buffer allocation failure
 *   -3: GPU command buffer error
 *   -4: Invalid argument or integer overflow
 *   -5: Input exceeds 32-bit GPU atomic counter limit (JRIP_METAL_MAX_BYTES)
 */
int jrip_metal_scan_phase1(
    const uint8_t *data,
    size_t valid_len,
    size_t mapped_len,
    const uint8_t *pattern,
    size_t pattern_len,
    uint32_t collect_newlines,
    uint64_t *out_newline_offsets,
    size_t newline_cap,
    uint32_t collect_matches,
    uint64_t *out_match_offsets,
    size_t match_cap,
    jrip_metal_result_t *out_res
);

/**
 * Dispatch Phase 2 quote-aware scan (Pass 1 -> Prefix Scan -> Pass 2) on Metal GPU
 * inside a single MTLCommandBuffer (zero CPU-GPU round-trips between passes).
 * `quote_mode`: 1 = outside_string, 2 = inside_string.
 */
int jrip_metal_scan_phase2(
    const uint8_t *data,
    size_t valid_len,
    size_t mapped_len,
    const uint8_t *pattern,
    size_t pattern_len,
    uint32_t quote_mode,
    uint32_t collect_newlines,
    uint64_t *out_newline_offsets,
    size_t newline_cap,
    uint32_t collect_matches,
    uint64_t *out_match_offsets,
    size_t match_cap,
    jrip_metal_result_t *out_res
);

typedef struct jrip_metal_multi_match {
    uint64_t offset;
    uint32_t pattern_id;
    uint32_t _pad;
} jrip_metal_multi_match_t;

/**
 * Dispatch single-pass multi-pattern Phase 1 scan (up to 32 patterns) on Metal GPU.
 * Reuses the persistent 16-slot LRU zero-copy MTLBuffer cache.
 */
int jrip_metal_scan_multi(
    const uint8_t *data,
    size_t valid_len,
    size_t mapped_len,
    const uint8_t *const *patterns,
    const size_t *pattern_lens,
    uint32_t num_patterns,
    uint32_t collect_newlines,
    uint64_t *out_newline_offsets,
    size_t newline_cap,
    uint32_t collect_matches,
    jrip_metal_multi_match_t *out_matches,
    size_t match_cap,
    uint64_t *out_pattern_counts,
    jrip_metal_result_t *out_res
);

/**
 * Evict any cached zero-copy MTLBuffer overlapping `[data, data + mapped_len)` before
 * `munmap` to avoid stale GPU mappings or ABA virtual-address reuse bugs.
 * If `mapped_len == 0`, evicts exact base-pointer matches only.
 */
void jrip_metal_evict_buffer(const void *data, size_t mapped_len);

/**
 * Evict all cached zero-copy MTLBuffer entries.
 */
void jrip_metal_bridge_clear_cache(void);

#ifdef __cplusplus
}
#endif

#endif /* JRIP_METAL_BRIDGE_H */
