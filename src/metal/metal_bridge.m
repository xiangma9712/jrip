#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/vm_page_size.h>
#include <pthread.h>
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
    uint32_t _pad;
} JripParamsHost;

typedef struct {
    uint32_t newline_count;
    uint32_t match_count;
    uint32_t newlines_written;
    uint32_t matches_written;
    uint32_t truncated;
} JripAtomicStatsHost;

#define JRIP_INPUT_CACHE_SLOTS 16

static id<MTLDevice> g_device = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLComputePipelineState> g_phase1_pipeline = nil;
static id<MTLComputePipelineState> g_quote_pass1_pipeline = nil;
static pthread_mutex_t g_pool_mutex = PTHREAD_MUTEX_INITIALIZER;
static id<MTLBuffer> g_stats_buf = nil;
static id<MTLBuffer> g_dummy_buf = nil;
static id<MTLBuffer> g_pat_buf = nil;
static size_t g_pat_cap = 0;
static id<MTLBuffer> g_nl_buf = nil;
static size_t g_nl_cap_bytes = 0;
static id<MTLBuffer> g_m_buf = nil;
static size_t g_m_cap_bytes = 0;
static const void *g_cache_ptrs[JRIP_INPUT_CACHE_SLOTS];
static size_t g_cache_lens[JRIP_INPUT_CACHE_SLOTS];
static id<MTLBuffer> g_cache_bufs[JRIP_INPUT_CACHE_SLOTS];
static uint64_t g_cache_last_use[JRIP_INPUT_CACHE_SLOTS];
static uint64_t g_cache_clock = 0;
static char g_device_name[128] = "unavailable";
static int g_initialized = 0;

int jrip_metal_init(const char *msl_source, size_t msl_len) {
    if (g_initialized) {
        return (g_phase1_pipeline != nil) ? 0 : -1;
    }

    @autoreleasepool {
        g_initialized = 1;
        g_device = MTLCreateSystemDefaultDevice();
        if (g_device == nil) {
            return -1;
        }

        const char *name_utf8 = [[g_device name] UTF8String];
        if (name_utf8 != NULL) {
            strncpy(g_device_name, name_utf8, sizeof(g_device_name) - 1);
            g_device_name[sizeof(g_device_name) - 1] = '\0';
        }

        g_queue = [g_device newCommandQueue];
        if (g_queue == nil) {
            return -2;
        }

        NSString *src = [[NSString alloc] initWithBytes:msl_source
                                                 length:msl_len
                                               encoding:NSUTF8StringEncoding];
        if (src == nil) {
            return -3;
        }

        NSError *err = nil;
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> lib = [g_device newLibraryWithSource:src options:opts error:&err];
        if (lib == nil) {
            if (err != nil) {
                fprintf(stderr, "jrip metal compile error: %s\n", [[err localizedDescription] UTF8String]);
            }
            return -4;
        }

        id<MTLFunction> fn_phase1 = [lib newFunctionWithName:@"jrip_scan_phase1"];
        if (fn_phase1 == nil) {
            return -5;
        }
        g_phase1_pipeline = [g_device newComputePipelineStateWithFunction:fn_phase1 error:&err];
        if (g_phase1_pipeline == nil) {
            if (err != nil) {
                fprintf(stderr, "jrip metal pipeline error: %s\n", [[err localizedDescription] UTF8String]);
            }
            return -6;
        }

        id<MTLFunction> fn_q1 = [lib newFunctionWithName:@"jrip_quote_pass1"];
        if (fn_q1 != nil) {
            g_quote_pass1_pipeline = [g_device newComputePipelineStateWithFunction:fn_q1 error:&err];
        }

        g_stats_buf = [g_device newBufferWithLength:sizeof(JripAtomicStatsHost)
                                            options:MTLResourceStorageModeShared];
        g_dummy_buf = [g_device newBufferWithLength:64
                                            options:MTLResourceStorageModeShared];
        g_pat_cap = 4096;
        g_pat_buf = [g_device newBufferWithLength:g_pat_cap
                                          options:MTLResourceStorageModeShared];
        if (g_stats_buf == nil || g_dummy_buf == nil || g_pat_buf == nil) {
            return -7;
        }

        return 0;
    }
}

int jrip_metal_is_available(void) {
    return (g_device != nil && g_phase1_pipeline != nil) ? 1 : 0;
}

const char *jrip_metal_device_name(void) {
    return g_device_name;
}

void jrip_metal_evict_buffer(const void *data, size_t mapped_len) {
    (void)mapped_len;
    if (data == NULL) return;
    pthread_mutex_lock(&g_pool_mutex);
    for (int i = 0; i < JRIP_INPUT_CACHE_SLOTS; ++i) {
        if (g_cache_ptrs[i] == data) {
            g_cache_bufs[i] = nil;
            g_cache_ptrs[i] = NULL;
            g_cache_lens[i] = 0;
            g_cache_last_use[i] = 0;
        }
    }
    pthread_mutex_unlock(&g_pool_mutex);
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
    memset(out_res, 0, sizeof(*out_res));
    if (g_device == nil || g_queue == nil || g_phase1_pipeline == nil) {
        return -1;
    }
    if (valid_len == 0) {
        return 0;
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

            id<MTLBuffer> nl_buf = g_dummy_buf;
            if (want_nl) {
                const size_t nl_bytes = newline_cap * sizeof(uint64_t);
                if (g_nl_buf == nil || nl_bytes > g_nl_cap_bytes) {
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
                const size_t m_bytes = match_cap * sizeof(uint64_t);
                if (g_m_buf == nil || m_bytes > g_m_cap_bytes) {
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
            params.newline_cap = (uint32_t)(newline_cap > UINT32_MAX ? UINT32_MAX : newline_cap);
            params.match_cap = (uint32_t)(match_cap > UINT32_MAX ? UINT32_MAX : match_cap);
            params._pad = 0;

            id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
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

            MTLSize grid = MTLSizeMake(num_threads, 1, 1);
            MTLSize tg = MTLSizeMake(tg_width, 1, 1);
            [enc dispatchThreads:grid threadsPerThreadgroup:tg];
            [enc endEncoding];

            [cmd commit];
            [cmd waitUntilCompleted];

            if ([cmd status] == MTLCommandBufferStatusError) {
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
        pthread_mutex_unlock(&g_pool_mutex);
        return rc;
    }
}
