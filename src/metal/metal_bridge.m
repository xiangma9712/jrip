#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/vm_page_size.h>
#include <pthread.h>
#include <stdatomic.h>
#include <string.h>
#include <stdio.h>

#include "metal_bridge.h"

typedef struct {
    uint64_t valid_len;
    uint32_t pattern_len;
    uint32_t collect_newlines;
    uint32_t collect_matches;
    uint32_t newline_cap;
    uint32_t match_cap;
    uint32_t quote_mode;
} JripParamsHost;

typedef struct {
    uint32_t newline_count;
    uint32_t match_count;
    uint32_t newlines_written;
    uint32_t matches_written;
    uint32_t truncated;
} JripAtomicStatsHost;

typedef struct {
    uint32_t num_patterns;
    uint32_t unique_first_count;
    uint32_t has_len1;
    uint32_t unique_second_count;
    uint32_t unique_first_bytes[8];
    uint32_t unique_second_bytes[8];
    uint32_t offsets[32];
    uint32_t lengths[32];
    uint32_t first_byte_mask[256];
    uint8_t pat_bytes[2048];
} JripMultiPatTableHost;

typedef struct {
    uint32_t newline_count;
    uint32_t match_count;
    uint32_t newlines_written;
    uint32_t matches_written;
    uint32_t truncated;
    uint32_t pattern_counts[32];
} JripMultiStatsHost;

#define JRIP_INPUT_CACHE_SLOTS 16

static id<MTLDevice> g_device = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLComputePipelineState> g_phase1_pipeline = nil;
static id<MTLComputePipelineState> g_quote_pass1_pipeline = nil;
static id<MTLComputePipelineState> g_quote_prefix_pipeline = nil;
static id<MTLComputePipelineState> g_phase2_pipeline = nil;
static id<MTLComputePipelineState> g_multi_phase1_pipeline = nil;
static pthread_mutex_t g_pool_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t g_metal_atfork_once = PTHREAD_ONCE_INIT;
static _Atomic int g_in_forked_child = 0;
static id<MTLBuffer> g_stats_buf = nil;
static id<MTLBuffer> g_multi_stats_buf = nil;
static id<MTLBuffer> g_multi_pat_buf = nil;
static id<MTLBuffer> g_dummy_buf = nil;
static id<MTLBuffer> g_pat_buf = nil;
static size_t g_pat_cap = 0;
static id<MTLBuffer> g_nl_buf = nil;
static size_t g_nl_cap_bytes = 0;
static id<MTLBuffer> g_m_buf = nil;
static size_t g_m_cap_bytes = 0;
static id<MTLBuffer> g_trans_buf = nil;
static id<MTLBuffer> g_entry_buf = nil;
static size_t g_chunk_cap_bytes = 0;
static const void *g_cache_ptrs[JRIP_INPUT_CACHE_SLOTS];
static size_t g_cache_lens[JRIP_INPUT_CACHE_SLOTS];
static id<MTLBuffer> g_cache_bufs[JRIP_INPUT_CACHE_SLOTS];
static uint64_t g_cache_last_use[JRIP_INPUT_CACHE_SLOTS];
static uint64_t g_cache_clock = 0;
static char g_device_name[128] = "unavailable";
static int g_initialized = 0;
static _Atomic int g_ready = 0;

static void metal_atfork_prepare(void) {
    if (atomic_load_explicit(&g_in_forked_child, memory_order_relaxed) != 0) return;
    pthread_mutex_lock(&g_pool_mutex);
}

static void metal_atfork_parent(void) {
    if (atomic_load_explicit(&g_in_forked_child, memory_order_relaxed) != 0) return;
    pthread_mutex_unlock(&g_pool_mutex);
}

static void metal_atfork_child(void) {
    /* Async-signal-safe only: reset mutex and mark Metal permanently disabled in forked child.
     * Never call ObjC/ARC or free() after fork(). */
    pthread_mutex_init(&g_pool_mutex, NULL);
    atomic_store_explicit(&g_in_forked_child, 1, memory_order_relaxed);
    atomic_store_explicit(&g_ready, 0, memory_order_relaxed);
}

static void metal_register_atfork(void) {
    pthread_atfork(metal_atfork_prepare, metal_atfork_parent, metal_atfork_child);
}

static void evict_overlapping_locked(const void *data, size_t mapped_len) {
    if (data == NULL) return;
    uintptr_t req_start = (uintptr_t)data;
    uintptr_t req_end = (req_start > UINTPTR_MAX - mapped_len) ? UINTPTR_MAX : (req_start + mapped_len);
    for (int i = 0; i < JRIP_INPUT_CACHE_SLOTS; ++i) {
        if (g_cache_bufs[i] == nil) continue;
        int match = 0;
        if (mapped_len == 0) {
            match = (g_cache_ptrs[i] == data);
        } else {
            uintptr_t s_start = (uintptr_t)g_cache_ptrs[i];
            uintptr_t s_len = (uintptr_t)g_cache_lens[i];
            uintptr_t s_end = (s_start > UINTPTR_MAX - s_len) ? UINTPTR_MAX : (s_start + s_len);
            match = (s_start < req_end && req_start < s_end);
        }
        if (match) {
            g_cache_bufs[i] = nil;
            g_cache_ptrs[i] = NULL;
            g_cache_lens[i] = 0;
            g_cache_last_use[i] = 0;
        }
    }
}

int jrip_metal_init(const char *msl_source, size_t msl_len) {
    if (atomic_load_explicit(&g_in_forked_child, memory_order_acquire) != 0) {
        return -1;
    }
    if (atomic_load_explicit(&g_ready, memory_order_acquire) != 0) {
        return 0;
    }

    pthread_once(&g_metal_atfork_once, metal_register_atfork);
    pthread_mutex_lock(&g_pool_mutex);
    if (atomic_load_explicit(&g_ready, memory_order_relaxed) != 0) {
        pthread_mutex_unlock(&g_pool_mutex);
        return 0;
    }
    if (g_initialized) {
        pthread_mutex_unlock(&g_pool_mutex);
        return -1;
    }

    int rc = 0;
    @autoreleasepool {
        do {
            g_device = MTLCreateSystemDefaultDevice();
            if (g_device == nil) {
                g_initialized = 1; /* permanent: no Metal device */
                rc = -1;
                break;
            }

            const char *name_utf8 = [[g_device name] UTF8String];
            if (name_utf8 != NULL) {
                strncpy(g_device_name, name_utf8, sizeof(g_device_name) - 1);
                g_device_name[sizeof(g_device_name) - 1] = '\0';
            }

            g_queue = [g_device newCommandQueue];
            if (g_queue == nil) {
                rc = -2; /* transient: allow retry */
                break;
            }

            NSString *src = [[NSString alloc] initWithBytes:msl_source
                                                     length:msl_len
                                                   encoding:NSUTF8StringEncoding];
            if (src == nil) {
                rc = -2; /* transient allocation failure */
                break;
            }

            NSError *err = nil;
            MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
            id<MTLLibrary> lib = [g_device newLibraryWithSource:src options:opts error:&err];
            if (lib == nil) {
                if (err != nil) {
                    fprintf(stderr, "jrip metal compile error: %s\n", [[err localizedDescription] UTF8String]);
                }
                g_initialized = 1; /* permanent: MSL compile failure */
                rc = -4;
                break;
            }

            id<MTLFunction> fn_phase1 = [lib newFunctionWithName:@"jrip_scan_phase1"];
            if (fn_phase1 == nil) {
                g_initialized = 1;
                rc = -5;
                break;
            }
            g_phase1_pipeline = [g_device newComputePipelineStateWithFunction:fn_phase1 error:&err];
            if (g_phase1_pipeline == nil) {
                if (err != nil) {
                    fprintf(stderr, "jrip metal pipeline error: %s\n", [[err localizedDescription] UTF8String]);
                }
                g_initialized = 1;
                rc = -6;
                break;
            }

            id<MTLFunction> fn_q1 = [lib newFunctionWithName:@"jrip_quote_pass1"];
            if (fn_q1 != nil) {
                g_quote_pass1_pipeline = [g_device newComputePipelineStateWithFunction:fn_q1 error:&err];
                if (g_quote_pass1_pipeline == nil && err != nil) {
                    fprintf(stderr, "jrip metal quote_pass1 pipeline error: %s\n", [[err localizedDescription] UTF8String]);
                }
            }
            id<MTLFunction> fn_qpre = [lib newFunctionWithName:@"jrip_quote_prefix_scan"];
            if (fn_qpre != nil) {
                g_quote_prefix_pipeline = [g_device newComputePipelineStateWithFunction:fn_qpre error:&err];
                if (g_quote_prefix_pipeline == nil && err != nil) {
                    fprintf(stderr, "jrip metal quote_prefix pipeline error: %s\n", [[err localizedDescription] UTF8String]);
                }
            }
            id<MTLFunction> fn_p2 = [lib newFunctionWithName:@"jrip_scan_phase2"];
            if (fn_p2 != nil) {
                g_phase2_pipeline = [g_device newComputePipelineStateWithFunction:fn_p2 error:&err];
                if (g_phase2_pipeline == nil && err != nil) {
                    fprintf(stderr, "jrip metal phase2 pipeline error: %s\n", [[err localizedDescription] UTF8String]);
                }
            }
            id<MTLFunction> fn_mp1 = [lib newFunctionWithName:@"jrip_scan_multi_phase1"];
            if (fn_mp1 != nil) {
                g_multi_phase1_pipeline = [g_device newComputePipelineStateWithFunction:fn_mp1 error:&err];
                if (g_multi_phase1_pipeline == nil && err != nil) {
                    fprintf(stderr, "jrip metal multi_phase1 pipeline error: %s\n", [[err localizedDescription] UTF8String]);
                }
            }

            g_stats_buf = [g_device newBufferWithLength:sizeof(JripAtomicStatsHost)
                                                options:MTLResourceStorageModeShared];
            g_multi_stats_buf = [g_device newBufferWithLength:sizeof(JripMultiStatsHost)
                                                      options:MTLResourceStorageModeShared];
            g_multi_pat_buf = [g_device newBufferWithLength:sizeof(JripMultiPatTableHost)
                                                    options:MTLResourceStorageModeShared];
            g_dummy_buf = [g_device newBufferWithLength:64
                                                options:MTLResourceStorageModeShared];
            g_pat_cap = 4096;
            g_pat_buf = [g_device newBufferWithLength:g_pat_cap
                                              options:MTLResourceStorageModeShared];
            if (g_stats_buf == nil || g_dummy_buf == nil || g_pat_buf == nil ||
                g_multi_stats_buf == nil || g_multi_pat_buf == nil) {
                rc = -2; /* transient buffer OOM: allow retry */
                break;
            }

            g_initialized = 1;
            atomic_store_explicit(&g_ready, 1, memory_order_release);
        } while (0);
    }
    pthread_mutex_unlock(&g_pool_mutex);
    return rc;
}

int jrip_metal_is_available(void) {
    return (atomic_load_explicit(&g_ready, memory_order_acquire) != 0) ? 1 : 0;
}

const char *jrip_metal_bridge_device_name(void) {
    if (atomic_load_explicit(&g_ready, memory_order_acquire) == 0) {
        return "unavailable";
    }
    return g_device_name;
}

void jrip_metal_evict_buffer(const void *data, size_t mapped_len) {
    if (data == NULL) return;
    if (atomic_load_explicit(&g_in_forked_child, memory_order_acquire) != 0) return;
    pthread_once(&g_metal_atfork_once, metal_register_atfork);
    pthread_mutex_lock(&g_pool_mutex);
    evict_overlapping_locked(data, mapped_len);
    pthread_mutex_unlock(&g_pool_mutex);
}

static void release_oversized_metal_scratch_locked(void) {
    const size_t max_scratch_bytes = 16u * 1024u * 1024u;
    if (g_nl_cap_bytes > max_scratch_bytes) {
        g_nl_buf = nil;
        g_nl_cap_bytes = 0;
    }
    if (g_m_cap_bytes > max_scratch_bytes) {
        g_m_buf = nil;
        g_m_cap_bytes = 0;
    }
    if (g_chunk_cap_bytes > max_scratch_bytes) {
        g_trans_buf = nil;
        g_entry_buf = nil;
        g_chunk_cap_bytes = 0;
    }
}

void jrip_metal_bridge_clear_cache(void) {
    if (atomic_load_explicit(&g_in_forked_child, memory_order_acquire) != 0) return;
    pthread_once(&g_metal_atfork_once, metal_register_atfork);
    pthread_mutex_lock(&g_pool_mutex);
    for (int i = 0; i < JRIP_INPUT_CACHE_SLOTS; ++i) {
        g_cache_bufs[i] = nil;
        g_cache_ptrs[i] = NULL;
        g_cache_lens[i] = 0;
        g_cache_last_use[i] = 0;
    }
    g_nl_buf = nil;
    g_nl_cap_bytes = 0;
    g_m_buf = nil;
    g_m_cap_bytes = 0;
    g_trans_buf = nil;
    g_entry_buf = nil;
    g_chunk_cap_bytes = 0;
    pthread_mutex_unlock(&g_pool_mutex);
}

static int jrip_metal_scan_impl(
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
) {
    memset(out_res, 0, sizeof(*out_res));
    if (atomic_load_explicit(&g_ready, memory_order_acquire) == 0 ||
        g_device == nil || g_queue == nil || g_phase1_pipeline == nil) {
        return -1;
    }
    if (quote_mode != 0 && (g_quote_pass1_pipeline == nil || g_quote_prefix_pipeline == nil || g_phase2_pipeline == nil)) {
        return -1;
    }
    if (valid_len == 0) {
        return 0;
    }
    if (valid_len > JRIP_METAL_MAX_BYTES) {
        return -5;
    }
    if (pattern_len > JRIP_METAL_MAX_PATTERN_BYTES) {
        return -5;
    }

    @autoreleasepool {
        pthread_mutex_lock(&g_pool_mutex);
        int rc = 0;
        do {
            const size_t ps = (size_t)vm_page_size; /* 16384 on Apple Silicon */
            uintptr_t addr = (uintptr_t)data;
            BOOL can_nocopy = (data != NULL) &&
                              ((addr % ps) == 0) &&
                              (mapped_len >= valid_len) &&
                              (mapped_len > 0) &&
                              ((mapped_len % ps) == 0);

            id<MTLBuffer> input_buf = nil;
            if (can_nocopy) {
                g_cache_clock++;
                int hit_idx = -1;
                int evict_idx = 0;
                uint64_t oldest = UINT64_MAX;
                for (int i = 0; i < JRIP_INPUT_CACHE_SLOTS; ++i) {
                    if (g_cache_ptrs[i] == data && g_cache_lens[i] == mapped_len && g_cache_bufs[i] != nil) {
                        hit_idx = i;
                        break;
                    }
                    if (g_cache_bufs[i] == nil) {
                        evict_idx = i;
                        oldest = 0;
                    } else if (g_cache_last_use[i] < oldest) {
                        oldest = g_cache_last_use[i];
                        evict_idx = i;
                    }
                }
                if (hit_idx >= 0) {
                    input_buf = g_cache_bufs[hit_idx];
                    g_cache_last_use[hit_idx] = g_cache_clock;
                    out_res->used_zero_copy = 1;
                } else {
                    input_buf = [g_device newBufferWithBytesNoCopy:(void *)data
                                                            length:mapped_len
                                                           options:MTLResourceStorageModeShared
                                                       deallocator:nil];
                    if (input_buf != nil) {
                        evict_overlapping_locked(data, mapped_len);
                        g_cache_ptrs[evict_idx] = data;
                        g_cache_lens[evict_idx] = mapped_len;
                        g_cache_bufs[evict_idx] = input_buf;
                        g_cache_last_use[evict_idx] = g_cache_clock;
                        out_res->used_zero_copy = 1;
                    }
                }
            }
            if (input_buf == nil) {
                /* Fallback for non-page-aligned or non-writable mappings */
                input_buf = [g_device newBufferWithBytes:data
                                                  length:valid_len
                                                 options:MTLResourceStorageModeShared];
                if (input_buf == nil) {
                    rc = -2;
                    break;
                }
                out_res->used_zero_copy = 0;
            }

            if (pattern_len > g_pat_cap) {
                size_t new_cap = pattern_len < 4096 ? 4096 : pattern_len;
                id<MTLBuffer> next_pat = [g_device newBufferWithLength:new_cap
                                                               options:MTLResourceStorageModeShared];
                if (next_pat == nil) {
                    rc = -2;
                    break;
                }
                g_pat_buf = next_pat;
                g_pat_cap = new_cap;
            }
            if (pattern_len > 0 && pattern != NULL) {
                memcpy([g_pat_buf contents], pattern, pattern_len);
            } else {
                memset([g_pat_buf contents], 0, 4);
            }

            memset([g_stats_buf contents], 0, sizeof(JripAtomicStatsHost));

            BOOL want_nl = (collect_newlines && out_newline_offsets != NULL && newline_cap > 0);
            BOOL want_m = (collect_matches && out_match_offsets != NULL && match_cap > 0);
            size_t eff_nl_cap = want_nl ? (newline_cap > (size_t)UINT32_MAX ? (size_t)UINT32_MAX : newline_cap) : 0;
            size_t eff_m_cap = want_m ? (match_cap > (size_t)UINT32_MAX ? (size_t)UINT32_MAX : match_cap) : 0;

            id<MTLBuffer> nl_buf = g_dummy_buf;
            if (want_nl) {
                size_t nl_bytes = 0;
                if (__builtin_mul_overflow(eff_nl_cap, sizeof(uint64_t), &nl_bytes)) {
                    rc = -4;
                    break;
                }
                if (g_nl_buf == nil || nl_bytes > g_nl_cap_bytes) {
                    if (nl_bytes > (size_t)[g_device maxBufferLength]) {
                        rc = -5;
                        break;
                    }
                    id<MTLBuffer> next_nl = [g_device newBufferWithLength:nl_bytes
                                                                  options:MTLResourceStorageModeShared];
                    if (next_nl == nil) {
                        rc = -2;
                        break;
                    }
                    g_nl_buf = next_nl;
                    g_nl_cap_bytes = nl_bytes;
                }
                nl_buf = g_nl_buf;
            }

            id<MTLBuffer> m_buf = g_dummy_buf;
            if (want_m) {
                size_t m_bytes = 0;
                if (__builtin_mul_overflow(eff_m_cap, sizeof(uint64_t), &m_bytes)) {
                    rc = -4;
                    break;
                }
                if (g_m_buf == nil || m_bytes > g_m_cap_bytes) {
                    if (m_bytes > (size_t)[g_device maxBufferLength]) {
                        rc = -5;
                        break;
                    }
                    id<MTLBuffer> next_m = [g_device newBufferWithLength:m_bytes
                                                                 options:MTLResourceStorageModeShared];
                    if (next_m == nil) {
                        rc = -2;
                        break;
                    }
                    g_m_buf = next_m;
                    g_m_cap_bytes = m_bytes;
                }
                m_buf = g_m_buf;
            }

            JripParamsHost params;
            params.valid_len = (uint64_t)valid_len;
            params.pattern_len = (uint32_t)pattern_len;
            params.collect_newlines = want_nl ? 1u : 0u;
            params.collect_matches = want_m ? 1u : 0u;
            params.newline_cap = (uint32_t)eff_nl_cap;
            params.match_cap = (uint32_t)eff_m_cap;
            params.quote_mode = quote_mode;

            id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
            if (cmd == nil) {
                rc = -3;
                break;
            }
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (enc == nil) {
                rc = -3;
                break;
            }

            if (quote_mode == 0u) {
                [enc setComputePipelineState:g_phase1_pipeline];
                [enc setBuffer:input_buf offset:0 atIndex:0];
                [enc setBuffer:g_pat_buf offset:0 atIndex:1];
                [enc setBytes:&params length:sizeof(params) atIndex:2];
                [enc setBuffer:g_stats_buf offset:0 atIndex:3];
                [enc setBuffer:nl_buf offset:0 atIndex:4];
                [enc setBuffer:m_buf offset:0 atIndex:5];

                /* Each 32-wide SIMD-group processes 2048 bytes (4 iterations x 512B = 64B/thread). */
                const NSUInteger num_sg = (NSUInteger)((valid_len + 2047u) / 2048u);
                const NSUInteger num_threads = num_sg * 32u;
                NSUInteger tg_width = [g_phase1_pipeline maxTotalThreadsPerThreadgroup];
                if (tg_width > 256) tg_width = 256;
                if (tg_width > num_threads) tg_width = num_threads;
                if (tg_width == 0) tg_width = 32;
                if (tg_width > 32) tg_width = (tg_width / 32u) * 32u;

                [enc dispatchThreads:MTLSizeMake(num_threads, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(tg_width, 1, 1)];
            } else {
                const uint32_t num_chunks = (uint32_t)((valid_len + 4095u) / 4096u);
                const size_t chunk_bytes = (size_t)num_chunks;
                if (g_trans_buf == nil || g_entry_buf == nil || chunk_bytes > g_chunk_cap_bytes) {
                    size_t new_cap = chunk_bytes < 4096 ? 4096 : chunk_bytes;
                    id<MTLBuffer> next_t = [g_device newBufferWithLength:new_cap options:MTLResourceStorageModeShared];
                    id<MTLBuffer> next_e = [g_device newBufferWithLength:new_cap options:MTLResourceStorageModeShared];
                    if (next_t == nil || next_e == nil) {
                        [enc endEncoding];
                        rc = -2;
                        break;
                    }
                    g_trans_buf = next_t;
                    g_entry_buf = next_e;
                    g_chunk_cap_bytes = new_cap;
                }

                uint64_t vlen64 = (uint64_t)valid_len;
                NSUInteger q1_tg = [g_quote_pass1_pipeline maxTotalThreadsPerThreadgroup];
                if (q1_tg > 256) q1_tg = 256;
                if (q1_tg > num_chunks) q1_tg = num_chunks;
                if (q1_tg == 0) q1_tg = 1;

                /* Pass 1: per-4KiB-chunk 4-state transition tables */
                [enc setComputePipelineState:g_quote_pass1_pipeline];
                [enc setBuffer:input_buf offset:0 atIndex:0];
                [enc setBytes:&vlen64 length:sizeof(vlen64) atIndex:1];
                [enc setBuffer:g_trans_buf offset:0 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(num_chunks, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(q1_tg, 1, 1)];

                /* Prefix Scan: single 256-thread threadgroup (implicit barrier in serial encoder) */
                if ([g_quote_prefix_pipeline maxTotalThreadsPerThreadgroup] < 256) {
                    [enc endEncoding];
                    rc = -3;
                    break;
                }
                [enc setComputePipelineState:g_quote_prefix_pipeline];
                [enc setBuffer:g_trans_buf offset:0 atIndex:0];
                [enc setBytes:&num_chunks length:sizeof(num_chunks) atIndex:1];
                [enc setBuffer:g_entry_buf offset:0 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(256, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                /* Pass 2: quote-filtered scan with exact entry states */
                const NSUInteger num_sg = (NSUInteger)((num_chunks + 31u) / 32u);
                const NSUInteger num_threads = num_sg * 32u;
                NSUInteger p2_tg = [g_phase2_pipeline maxTotalThreadsPerThreadgroup];
                if (p2_tg > 256) p2_tg = 256;
                if (p2_tg > num_threads) p2_tg = num_threads;
                if (p2_tg == 0) p2_tg = 32;
                if (p2_tg > 32) p2_tg = (p2_tg / 32u) * 32u;

                [enc setComputePipelineState:g_phase2_pipeline];
                [enc setBuffer:input_buf offset:0 atIndex:0];
                [enc setBuffer:g_pat_buf offset:0 atIndex:1];
                [enc setBytes:&params length:sizeof(params) atIndex:2];
                [enc setBuffer:g_stats_buf offset:0 atIndex:3];
                [enc setBuffer:nl_buf offset:0 atIndex:4];
                [enc setBuffer:m_buf offset:0 atIndex:5];
                [enc setBuffer:g_entry_buf offset:0 atIndex:6];
                [enc dispatchThreads:MTLSizeMake(num_threads, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(p2_tg, 1, 1)];
            }

            [enc endEncoding];

            [cmd commit];
            [cmd waitUntilCompleted];

            if ([cmd status] != MTLCommandBufferStatusCompleted) {
                rc = -3;
                break;
            }

            double gpu_start = [cmd GPUStartTime];
            double gpu_end = [cmd GPUEndTime];
            if (gpu_end > gpu_start) {
                out_res->gpu_kernel_ns = (uint64_t)((gpu_end - gpu_start) * 1e9);
            }

            const JripAtomicStatsHost *st = (const JripAtomicStatsHost *)[g_stats_buf contents];
            out_res->newline_count = (uint64_t)st->newline_count;
            out_res->match_count = (uint64_t)st->match_count;
            out_res->newlines_written = (uint64_t)st->newlines_written;
            out_res->matches_written = (uint64_t)st->matches_written;
            out_res->truncated = st->truncated;

            if (params.collect_newlines && out_res->newlines_written > 0) {
                size_t n = (size_t)out_res->newlines_written;
                if (n > newline_cap) n = newline_cap;
                memcpy(out_newline_offsets, [nl_buf contents], n * sizeof(uint64_t));
            }
            if (params.collect_matches && out_res->matches_written > 0) {
                size_t n = (size_t)out_res->matches_written;
                if (n > match_cap) n = match_cap;
                memcpy(out_match_offsets, [m_buf contents], n * sizeof(uint64_t));
            }
        } while (0);
        release_oversized_metal_scratch_locked();
        pthread_mutex_unlock(&g_pool_mutex);
        return rc;
    }
}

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
) {
    return jrip_metal_scan_impl(
        data, valid_len, mapped_len,
        pattern, pattern_len, 0u,
        collect_newlines, out_newline_offsets, newline_cap,
        collect_matches, out_match_offsets, match_cap,
        out_res
    );
}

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
) {
    return jrip_metal_scan_impl(
        data, valid_len, mapped_len,
        pattern, pattern_len, quote_mode,
        collect_newlines, out_newline_offsets, newline_cap,
        collect_matches, out_match_offsets, match_cap,
        out_res
    );
}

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
) {
    memset(out_res, 0, sizeof(*out_res));
    if (num_patterns > 32) {
        return -4;
    }
    if (out_pattern_counts != NULL) {
        memset(out_pattern_counts, 0, num_patterns * sizeof(uint64_t));
    }
    if (atomic_load_explicit(&g_ready, memory_order_acquire) == 0 ||
        g_device == nil || g_queue == nil || g_multi_phase1_pipeline == nil || g_multi_pat_buf == nil || g_multi_stats_buf == nil) {
        return -1;
    }
    if (valid_len == 0) {
        return 0;
    }
    if (valid_len > JRIP_METAL_MAX_BYTES) {
        return -5;
    }
    if (num_patterns > 0 && pattern_lens != NULL) {
        for (uint32_t p = 0; p < num_patterns; ++p) {
            if (pattern_lens[p] > JRIP_METAL_MAX_PATTERN_BYTES) {
                return -5;
            }
        }
    }

    @autoreleasepool {
        pthread_mutex_lock(&g_pool_mutex);
        int rc = 0;
        do {
            const size_t ps = (size_t)vm_page_size;
            uintptr_t addr = (uintptr_t)data;
            BOOL can_nocopy = (data != NULL) &&
                              ((addr % ps) == 0) &&
                              (mapped_len >= valid_len) &&
                              (mapped_len > 0) &&
                              ((mapped_len % ps) == 0);

            id<MTLBuffer> input_buf = nil;
            if (can_nocopy) {
                g_cache_clock++;
                int hit_idx = -1;
                int evict_idx = 0;
                uint64_t oldest = UINT64_MAX;
                for (int i = 0; i < JRIP_INPUT_CACHE_SLOTS; ++i) {
                    if (g_cache_ptrs[i] == data && g_cache_lens[i] == mapped_len && g_cache_bufs[i] != nil) {
                        hit_idx = i;
                        break;
                    }
                    if (g_cache_bufs[i] == nil) {
                        evict_idx = i;
                        oldest = 0;
                    } else if (g_cache_last_use[i] < oldest) {
                        oldest = g_cache_last_use[i];
                        evict_idx = i;
                    }
                }
                if (hit_idx >= 0) {
                    input_buf = g_cache_bufs[hit_idx];
                    g_cache_last_use[hit_idx] = g_cache_clock;
                    out_res->used_zero_copy = 1;
                } else {
                    input_buf = [g_device newBufferWithBytesNoCopy:(void *)data
                                                            length:mapped_len
                                                           options:MTLResourceStorageModeShared
                                                       deallocator:nil];
                    if (input_buf != nil) {
                        evict_overlapping_locked(data, mapped_len);
                        g_cache_ptrs[evict_idx] = data;
                        g_cache_lens[evict_idx] = mapped_len;
                        g_cache_bufs[evict_idx] = input_buf;
                        g_cache_last_use[evict_idx] = g_cache_clock;
                        out_res->used_zero_copy = 1;
                    }
                }
            }
            if (input_buf == nil) {
                input_buf = [g_device newBufferWithBytes:data
                                                  length:valid_len
                                                 options:MTLResourceStorageModeShared];
                if (input_buf == nil) {
                    rc = -2;
                    break;
                }
                out_res->used_zero_copy = 0;
            }

            /* Pack pattern table into constant-cached Metal buffer */
            JripMultiPatTableHost *tbl = (JripMultiPatTableHost *)[g_multi_pat_buf contents];
            memset(tbl, 0, sizeof(*tbl));
            tbl->num_patterns = num_patterns;
            uint32_t byte_off = 0;
            uint32_t ufc = 0;
            uint32_t usc = 0;
            uint32_t has_len1 = 0;
            uint8_t second_seen[256];
            memset(second_seen, 0, sizeof(second_seen));
            for (uint32_t p = 0; p < num_patterns; ++p) {
                size_t plen = pattern_lens[p];
                if (plen == 0 || patterns[p] == NULL) continue;
                if (plen > sizeof(tbl->pat_bytes) || byte_off > sizeof(tbl->pat_bytes) - plen) {
                    rc = -4;
                    break;
                }
                tbl->offsets[p] = byte_off;
                tbl->lengths[p] = (uint32_t)plen;
                memcpy(tbl->pat_bytes + byte_off, patterns[p], plen);
                byte_off += (uint32_t)plen;
                uint8_t fb = patterns[p][0];
                if (tbl->first_byte_mask[fb] == 0u) {
                    if (ufc < 8u) {
                        tbl->unique_first_bytes[ufc] = (uint32_t)fb;
                    }
                    ufc++;
                }
                tbl->first_byte_mask[fb] |= (1u << p);
                if (plen == 1) {
                    has_len1 = 1u;
                } else {
                    uint8_t sb = patterns[p][1];
                    if (second_seen[sb] == 0) {
                        second_seen[sb] = 1;
                        if (usc < 8u) {
                            tbl->unique_second_bytes[usc] = (uint32_t)sb;
                        }
                        usc++;
                    }
                }
            }
            if (rc != 0) break;
            tbl->unique_first_count = ufc;
            tbl->has_len1 = has_len1;
            tbl->unique_second_count = usc;

            /* Guarantee 32-bit atomic match_count cannot overflow: valid_len * max_per_byte <= JRIP_METAL_MAX_BYTES */
            uint32_t max_per_byte = 1u;
            for (int b = 0; b < 256; ++b) {
                uint32_t pc = (uint32_t)__builtin_popcount(tbl->first_byte_mask[b]);
                if (pc > max_per_byte) max_per_byte = pc;
            }
            if (valid_len > (JRIP_METAL_MAX_BYTES / (size_t)max_per_byte)) {
                rc = -5;
                break;
            }

            memset([g_multi_stats_buf contents], 0, sizeof(JripMultiStatsHost));

            BOOL want_nl = (collect_newlines && out_newline_offsets != NULL && newline_cap > 0);
            BOOL want_m = (collect_matches && out_matches != NULL && match_cap > 0);
            size_t eff_nl_cap = want_nl ? (newline_cap > (size_t)UINT32_MAX ? (size_t)UINT32_MAX : newline_cap) : 0;
            size_t eff_m_cap = want_m ? (match_cap > (size_t)UINT32_MAX ? (size_t)UINT32_MAX : match_cap) : 0;

            id<MTLBuffer> nl_buf = g_dummy_buf;
            if (want_nl) {
                size_t nl_bytes = 0;
                if (__builtin_mul_overflow(eff_nl_cap, sizeof(uint64_t), &nl_bytes)) {
                    rc = -4;
                    break;
                }
                if (g_nl_buf == nil || nl_bytes > g_nl_cap_bytes) {
                    if (nl_bytes > (size_t)[g_device maxBufferLength]) {
                        rc = -5;
                        break;
                    }
                    id<MTLBuffer> next_nl = [g_device newBufferWithLength:nl_bytes options:MTLResourceStorageModeShared];
                    if (next_nl == nil) {
                        rc = -2;
                        break;
                    }
                    g_nl_buf = next_nl;
                    g_nl_cap_bytes = nl_bytes;
                }
                nl_buf = g_nl_buf;
            }

            id<MTLBuffer> m_buf = g_dummy_buf;
            if (want_m) {
                size_t m_bytes = 0;
                if (__builtin_mul_overflow(eff_m_cap, sizeof(jrip_metal_multi_match_t), &m_bytes)) {
                    rc = -4;
                    break;
                }
                if (g_m_buf == nil || m_bytes > g_m_cap_bytes) {
                    if (m_bytes > (size_t)[g_device maxBufferLength]) {
                        rc = -5;
                        break;
                    }
                    id<MTLBuffer> next_m = [g_device newBufferWithLength:m_bytes options:MTLResourceStorageModeShared];
                    if (next_m == nil) {
                        rc = -2;
                        break;
                    }
                    g_m_buf = next_m;
                    g_m_cap_bytes = m_bytes;
                }
                m_buf = g_m_buf;
            }

            JripParamsHost params;
            params.valid_len = (uint64_t)valid_len;
            params.pattern_len = num_patterns;
            params.collect_newlines = want_nl ? 1u : 0u;
            params.collect_matches = want_m ? 1u : 0u;
            params.newline_cap = (uint32_t)eff_nl_cap;
            params.match_cap = (uint32_t)eff_m_cap;
            params.quote_mode = 0u;

            id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
            if (cmd == nil) {
                rc = -3;
                break;
            }
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (enc == nil) {
                rc = -3;
                break;
            }
            [enc setComputePipelineState:g_multi_phase1_pipeline];
            [enc setBuffer:input_buf offset:0 atIndex:0];
            [enc setBuffer:g_multi_pat_buf offset:0 atIndex:1];
            [enc setBytes:&params length:sizeof(params) atIndex:2];
            [enc setBuffer:g_multi_stats_buf offset:0 atIndex:3];
            [enc setBuffer:nl_buf offset:0 atIndex:4];
            [enc setBuffer:m_buf offset:0 atIndex:5];

            const NSUInteger num_sg = (NSUInteger)((valid_len + 2047u) / 2048u);
            const NSUInteger num_threads = num_sg * 32u;
            NSUInteger tg_width = [g_multi_phase1_pipeline maxTotalThreadsPerThreadgroup];
            if (tg_width > 256) tg_width = 256;
            if (tg_width > num_threads) tg_width = num_threads;
            if (tg_width == 0) tg_width = 32;
            if (tg_width > 32) tg_width = (tg_width / 32u) * 32u;

            [enc dispatchThreads:MTLSizeMake(num_threads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg_width, 1, 1)];
            [enc endEncoding];

            [cmd commit];
            [cmd waitUntilCompleted];

            if ([cmd status] != MTLCommandBufferStatusCompleted) {
                rc = -3;
                break;
            }

            double gpu_start = [cmd GPUStartTime];
            double gpu_end = [cmd GPUEndTime];
            if (gpu_end > gpu_start) {
                out_res->gpu_kernel_ns = (uint64_t)((gpu_end - gpu_start) * 1e9);
            }

            const JripMultiStatsHost *st = (const JripMultiStatsHost *)[g_multi_stats_buf contents];
            out_res->newline_count = (uint64_t)st->newline_count;
            out_res->match_count = (uint64_t)st->match_count;
            out_res->newlines_written = (uint64_t)st->newlines_written;
            out_res->matches_written = (uint64_t)st->matches_written;
            out_res->truncated = st->truncated;
            if (out_pattern_counts != NULL) {
                for (uint32_t p = 0; p < num_patterns; ++p) {
                    out_pattern_counts[p] = (uint64_t)st->pattern_counts[p];
                }
            }

            if (want_nl && out_res->newlines_written > 0) {
                size_t n = (size_t)out_res->newlines_written;
                if (n > newline_cap) n = newline_cap;
                memcpy(out_newline_offsets, [nl_buf contents], n * sizeof(uint64_t));
            }
            if (want_m && out_res->matches_written > 0) {
                size_t n = (size_t)out_res->matches_written;
                if (n > match_cap) n = match_cap;
                memcpy(out_matches, [m_buf contents], n * sizeof(jrip_metal_multi_match_t));
            }
        } while (0);
        release_oversized_metal_scratch_locked();
        pthread_mutex_unlock(&g_pool_mutex);
        return rc;
    }
}
