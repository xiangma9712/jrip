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
 * Initialize singleton Metal device, command queue, and compiled compute pipeline
 * from the embedded MSL source string. Safe to call multiple times (idempotent).
 * Returns 0 on success, non-zero if Metal GPU is unavailable or shader failed to compile.
 */
int jrip_metal_init(const char *msl_source, size_t msl_len);

/** Returns 1 if Metal GPU is initialized and ready, else 0. */
int jrip_metal_is_available(void);

/** Returns the active Apple GPU device name (e.g. "Apple M3 Max"), or "unavailable". */
const char *jrip_metal_device_name(void);

/**
 * Dispatch Phase 1 newline + pattern byte-offset scan on Metal GPU.
 *
 * When `data` is vm_page_size (16KB) aligned and `mapped_len` is a non-zero multiple
 * of vm_page_size, uses zero-copy `newBufferWithBytesNoCopy:MTLResourceStorageModeShared`.
 *
 * Returns 0 on success, non-zero on error.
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
 * Evict any cached zero-copy MTLBuffer wrapping `data` before `munmap` to avoid
 * stale GPU mappings or ABA virtual-address reuse bugs.
 */
void jrip_metal_evict_buffer(const void *data, size_t mapped_len);

#ifdef __cplusplus
}
#endif

#endif /* JRIP_METAL_BRIDGE_H */
