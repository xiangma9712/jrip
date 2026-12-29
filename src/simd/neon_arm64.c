#include "neon_arm64.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifdef __APPLE__
#include <sys/qos.h>
#include <sys/sysctl.h>
#endif

#define JRIP_MAX_WORKERS 16
#define JRIP_MT_MIN_BYTES (512u * 1024u)

uint32_t jrip_neon_pcore_count(void) {
    int n = 0;
#ifdef __APPLE__
    size_t sz = sizeof(n);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &n, &sz, NULL, 0) != 0 || n <= 0) {
        n = 0;
    }
#endif
    if (n <= 0) {
        long onln = sysconf(_SC_NPROCESSORS_ONLN);
        n = (onln > 0) ? (int)onln : 1;
    }
    if (n < 1) n = 1;
    if (n > JRIP_MAX_WORKERS) n = JRIP_MAX_WORKERS;
    return (uint32_t)n;
}

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>

/*
 * Pack four 16-byte comparison masks (0xFF / 0x00 per lane) into a single
 * 64-bit bitmask where bit `i` (0..63) corresponds to byte `i` of the 64B block.
 *
 * This is the classic ARM64 NEON bulk movemask sequence (`vandq` + 3x `vpaddq`),
 * amortizing horizontal reduction across 64 bytes (4 NEON registers) per step.
 */
static inline uint64_t neon_movemask_bulk(
    uint8x16_t p0,
    uint8x16_t p1,
    uint8x16_t p2,
    uint8x16_t p3
) {
    static const uint8_t bit_mask_arr[16] = {
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80
    };
    const uint8x16_t bit_mask = vld1q_u8(bit_mask_arr);
    uint8x16_t t0 = vandq_u8(p0, bit_mask);
    uint8x16_t t1 = vandq_u8(p1, bit_mask);
    uint8x16_t t2 = vandq_u8(p2, bit_mask);
    uint8x16_t t3 = vandq_u8(p3, bit_mask);
    uint8x16_t sum0 = vpaddq_u8(t0, t1);
    uint8x16_t sum1 = vpaddq_u8(t2, t3);
    sum0 = vpaddq_u8(sum0, sum1);
    sum0 = vpaddq_u8(sum0, sum0);
    return vgetq_lane_u64(vreinterpretq_u64_u8(sum0), 0);
}

static void jrip_neon_scan_phase1_slice(
    const uint8_t *data,
    size_t start,
    size_t end,
    size_t total_len,
    const uint8_t *pattern,
    size_t pattern_len,
    uint32_t collect_newlines,
    uint64_t *out_newline_offsets,
    size_t newline_cap,
    uint32_t collect_matches,
    uint64_t *out_match_offsets,
    size_t match_cap,
    jrip_neon_result_t *out_res
) {
    uint64_t nl_count = 0;
    uint64_t nl_written = 0;
    uint64_t m_count = 0;
    uint64_t m_written = 0;
    uint32_t truncated = 0;

    const int do_collect_nl = (collect_newlines != 0 && out_newline_offsets != NULL && newline_cap > 0);
    const int do_collect_m = (collect_matches != 0 && out_match_offsets != NULL && match_cap > 0);
    const uint8x16_t v_nl = vdupq_n_u8('\n');

    size_t i = start;

    if (pattern_len == 0) {
        /* Fast newline-only path: 64 bytes per iteration with 4-way NEON loads. */
        while (i + 64 <= end) {
            uint8x16_t b0 = vld1q_u8(data + i);
            uint8x16_t b1 = vld1q_u8(data + i + 16);
            uint8x16_t b2 = vld1q_u8(data + i + 32);
            uint8x16_t b3 = vld1q_u8(data + i + 48);

            uint8x16_t eq0 = vceqq_u8(b0, v_nl);
            uint8x16_t eq1 = vceqq_u8(b1, v_nl);
            uint8x16_t eq2 = vceqq_u8(b2, v_nl);
            uint8x16_t eq3 = vceqq_u8(b3, v_nl);

            if (!do_collect_nl) {
                /* Sum lane counts without extracting individual bit positions. */
                uint8x16_t c01 = vaddq_u8(vshrq_n_u8(eq0, 7), vshrq_n_u8(eq1, 7));
                uint8x16_t c23 = vaddq_u8(vshrq_n_u8(eq2, 7), vshrq_n_u8(eq3, 7));
                nl_count += (uint64_t)vaddvq_u8(vaddq_u8(c01, c23));
            } else {
                uint64_t nl_mask = neon_movemask_bulk(eq0, eq1, eq2, eq3);
                nl_count += (uint64_t)__builtin_popcountll(nl_mask);
                while (nl_mask != 0) {
                    unsigned tz = (unsigned)__builtin_ctzll(nl_mask);
                    if (nl_written < newline_cap) {
                        out_newline_offsets[nl_written++] = (uint64_t)(i + tz);
                    } else {
                        truncated = 1;
                    }
                    nl_mask &= (nl_mask - 1);
                }
            }
            i += 64;
        }
    } else {
        /* Combined newline + 2-byte NEON prefiltered pattern scanner. */
        const uint8_t first_b = pattern[0];
        const uint8_t last_b = pattern[pattern_len - 1];
        const uint8x16_t v_first = vdupq_n_u8(first_b);
        const uint8x16_t v_last = vdupq_n_u8(last_b);
        const size_t last_off = pattern_len - 1;

        while (i + 64 <= end) {
            uint8x16_t b0 = vld1q_u8(data + i);
            uint8x16_t b1 = vld1q_u8(data + i + 16);
            uint8x16_t b2 = vld1q_u8(data + i + 32);
            uint8x16_t b3 = vld1q_u8(data + i + 48);

            uint8x16_t n0 = vceqq_u8(b0, v_nl);
            uint8x16_t n1 = vceqq_u8(b1, v_nl);
            uint8x16_t n2 = vceqq_u8(b2, v_nl);
            uint8x16_t n3 = vceqq_u8(b3, v_nl);

            if (!do_collect_nl) {
                uint8x16_t c01 = vaddq_u8(vshrq_n_u8(n0, 7), vshrq_n_u8(n1, 7));
                uint8x16_t c23 = vaddq_u8(vshrq_n_u8(n2, 7), vshrq_n_u8(n3, 7));
                nl_count += (uint64_t)vaddvq_u8(vaddq_u8(c01, c23));
            } else {
                uint64_t nl_mask = neon_movemask_bulk(n0, n1, n2, n3);
                nl_count += (uint64_t)__builtin_popcountll(nl_mask);
                while (nl_mask != 0) {
                    unsigned tz = (unsigned)__builtin_ctzll(nl_mask);
                    if (nl_written < newline_cap) {
                        out_newline_offsets[nl_written++] = (uint64_t)(i + tz);
                    } else {
                        truncated = 1;
                    }
                    nl_mask &= (nl_mask - 1);
                }
            }

            uint8x16_t f0 = vceqq_u8(b0, v_first);
            uint8x16_t f1 = vceqq_u8(b1, v_first);
            uint8x16_t f2 = vceqq_u8(b2, v_first);
            uint8x16_t f3 = vceqq_u8(b3, v_first);

            uint64_t cand_mask = 0;
            if (pattern_len > 1 && i + 64 + last_off <= total_len) {
                /* 2-byte SIMD prefilter: match first AND last byte in lockstep (may peek across chunk end safely up to total_len) */
                uint8x16_t l0 = vceqq_u8(vld1q_u8(data + i + last_off), v_last);
                uint8x16_t l1 = vceqq_u8(vld1q_u8(data + i + 16 + last_off), v_last);
                uint8x16_t l2 = vceqq_u8(vld1q_u8(data + i + 32 + last_off), v_last);
                uint8x16_t l3 = vceqq_u8(vld1q_u8(data + i + 48 + last_off), v_last);

                uint8x16_t p0 = vandq_u8(f0, l0);
                uint8x16_t p1 = vandq_u8(f1, l1);
                uint8x16_t p2 = vandq_u8(f2, l2);
                uint8x16_t p3 = vandq_u8(f3, l3);

                /* Quick zero skip: avoid movemask if all 64 candidates are 0 */
                uint8x16_t any = vorrq_u8(vorrq_u8(p0, p1), vorrq_u8(p2, p3));
                if (vmaxvq_u8(any) != 0) {
                    cand_mask = neon_movemask_bulk(p0, p1, p2, p3);
                }
            } else {
                uint8x16_t any = vorrq_u8(vorrq_u8(f0, f1), vorrq_u8(f2, f3));
                if (vmaxvq_u8(any) != 0) {
                    cand_mask = neon_movemask_bulk(f0, f1, f2, f3);
                }
            }

            while (cand_mask != 0) {
                unsigned tz = (unsigned)__builtin_ctzll(cand_mask);
                size_t pos = i + tz;
                if (pos + pattern_len <= total_len) {
                    if (pattern_len <= 2 ||
                        (data[pos + last_off] == last_b &&
                         memcmp(data + pos + 1, pattern + 1, pattern_len - 2) == 0)) {
                        if (pattern_len != 2 || data[pos + 1] == last_b) {
                            if (do_collect_m) {
                                if (m_written < match_cap) {
                                    out_match_offsets[m_written++] = (uint64_t)pos;
                                } else {
                                    truncated = 1;
                                }
                            }
                            m_count++;
                        }
                    }
                }
                cand_mask &= (cand_mask - 1);
            }

            i += 64;
        }
    }

    /* Scalar tail (< 64 bytes within [start, end)) */
    for (; i < end; i++) {
        uint8_t b = data[i];
        if (b == '\n') {
            if (do_collect_nl) {
                if (nl_written < newline_cap) {
                    out_newline_offsets[nl_written++] = (uint64_t)i;
                } else {
                    truncated = 1;
                }
            }
            nl_count++;
        }
        if (pattern_len > 0 && b == pattern[0] && i + pattern_len <= total_len) {
            if (pattern_len == 1 ||
                (data[i + pattern_len - 1] == pattern[pattern_len - 1] &&
                 memcmp(data + i, pattern, pattern_len) == 0)) {
                if (do_collect_m) {
                    if (m_written < match_cap) {
                        out_match_offsets[m_written++] = (uint64_t)i;
                    } else {
                        truncated = 1;
                    }
                }
                m_count++;
            }
        }
    }

    out_res->newline_count = nl_count;
    out_res->newlines_written = nl_written;
    out_res->match_count = m_count;
    out_res->matches_written = m_written;
    out_res->truncated = truncated;
}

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
) {
    jrip_neon_scan_phase1_slice(
        data, 0, len, len,
        pattern, pattern_len,
        collect_newlines, out_newline_offsets, newline_cap,
        collect_matches, out_match_offsets, match_cap,
        out_res
    );
}

/* ---- Persistent P-core worker pool (VLDB '26 style chunk-parallel NEON) ---- */

typedef struct __attribute__((aligned(64))) {
    const uint8_t *data;
    size_t start;
    size_t end;
    size_t total_len;
    const uint8_t *pattern;
    size_t pattern_len;
    uint32_t collect_newlines;
    uint32_t collect_matches;
    uint64_t *nl_buf;
    size_t nl_cap;
    uint64_t *m_buf;
    size_t m_cap;
    jrip_neon_result_t res;
    uint64_t seen_gen;
    uint32_t worker_idx;
} JripMtSlot;

static pthread_mutex_t g_mt_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_work_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_work_cv = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_done_cv = PTHREAD_COND_INITIALIZER;
static uint64_t g_generation = 0;
static uint32_t g_pool_threads = 0;   /* number of spawned background workers (slots 1..g_pool_threads) */
static uint32_t g_active_workers = 0;
static uint32_t g_workers_done = 0;
static JripMtSlot g_slots[JRIP_MAX_WORKERS];

static int ensure_scratch_buf(uint64_t **buf, size_t *cap, size_t needed) {
    if (needed == 0) return 0;
    if (*buf != NULL && *cap >= needed) return 0;
    uint64_t *next = (uint64_t *)realloc(*buf, needed * sizeof(uint64_t));
    if (next == NULL) return -1;
    *buf = next;
    *cap = needed;
    return 0;
}

static void *jrip_mt_worker_main(void *arg) {
    JripMtSlot *slot = (JripMtSlot *)arg;
#ifdef __APPLE__
    /* Pin to Apple Silicon P-cores via QoS class to avoid E-core stragglers. */
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif

    for (;;) {
        pthread_mutex_lock(&g_work_mutex);
        while (g_generation == slot->seen_gen) {
            pthread_cond_wait(&g_work_cv, &g_work_mutex);
        }
        uint64_t my_gen = g_generation;
        pthread_mutex_unlock(&g_work_mutex);

        if (slot->data != NULL && slot->end > slot->start) {
            jrip_neon_scan_phase1_slice(
                slot->data,
                slot->start,
                slot->end,
                slot->total_len,
                slot->pattern,
                slot->pattern_len,
                slot->collect_newlines,
                slot->collect_newlines ? slot->nl_buf : NULL,
                slot->collect_newlines ? slot->nl_cap : 0,
                slot->collect_matches,
                slot->collect_matches ? slot->m_buf : NULL,
                slot->collect_matches ? slot->m_cap : 0,
                &slot->res
            );
        } else {
            memset(&slot->res, 0, sizeof(slot->res));
        }

        pthread_mutex_lock(&g_work_mutex);
        slot->seen_gen = my_gen;
        g_workers_done++;
        if (g_workers_done == g_active_workers) {
            pthread_cond_signal(&g_done_cv);
        }
        pthread_mutex_unlock(&g_work_mutex);
    }
    return NULL;
}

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
) {
    uint32_t num_threads = jrip_neon_pcore_count();
    if (len < JRIP_MT_MIN_BYTES || num_threads <= 1) {
        jrip_neon_scan_phase1(
            data, len, pattern, pattern_len,
            collect_newlines, out_newline_offsets, newline_cap,
            collect_matches, out_match_offsets, match_cap,
            out_res
        );
        return;
    }

    const int do_collect_nl = (collect_newlines != 0 && out_newline_offsets != NULL && newline_cap > 0);
    const int do_collect_m = (collect_matches != 0 && out_match_offsets != NULL && match_cap > 0);

    pthread_mutex_lock(&g_mt_mutex);

    /* Ensure num_threads - 1 persistent worker threads are spawned. */
    uint32_t needed_workers = num_threads - 1;
    while (g_pool_threads < needed_workers) {
        uint32_t idx = g_pool_threads + 1;
        g_slots[idx].worker_idx = idx;
        g_slots[idx].seen_gen = g_generation;
        pthread_t th;
        if (pthread_create(&th, NULL, jrip_mt_worker_main, &g_slots[idx]) != 0) {
            num_threads = g_pool_threads + 1;
            break;
        }
        pthread_detach(th);
        g_pool_threads++;
    }

    if (num_threads <= 1) {
        pthread_mutex_unlock(&g_mt_mutex);
        jrip_neon_scan_phase1(
            data, len, pattern, pattern_len,
            collect_newlines, out_newline_offsets, newline_cap,
            collect_matches, out_match_offsets, match_cap,
            out_res
        );
        return;
    }

    /* Partition [0, len) into T contiguous 64-byte-aligned slices. */
    size_t chunk_raw = (len + num_threads - 1) / num_threads;
    size_t chunk_aligned = (chunk_raw + 63u) & ~(size_t)63u;
    if (chunk_aligned == 0) chunk_aligned = 64u;

    size_t init_nl_cap = 0;
    if (do_collect_nl) {
        init_nl_cap = (newline_cap / num_threads) * 2u;
        if (init_nl_cap < 8192u) init_nl_cap = 8192u;
        if (init_nl_cap > newline_cap) init_nl_cap = newline_cap;
    }
    size_t init_m_cap = 0;
    if (do_collect_m) {
        init_m_cap = (match_cap / num_threads) * 2u;
        if (init_m_cap < 8192u) init_m_cap = 8192u;
        if (init_m_cap > match_cap) init_m_cap = match_cap;
    }

    for (uint32_t w = 0; w < num_threads; ++w) {
        JripMtSlot *slot = &g_slots[w];
        size_t s = (size_t)w * chunk_aligned;
        if (s > len) s = len;
        size_t e = (w + 1 == num_threads) ? len : (s + chunk_aligned);
        if (e > len) e = len;

        slot->data = data;
        slot->start = s;
        slot->end = e;
        slot->total_len = len;
        slot->pattern = pattern;
        slot->pattern_len = pattern_len;
        slot->collect_newlines = do_collect_nl ? 1u : 0u;
        slot->collect_matches = do_collect_m ? 1u : 0u;
        memset(&slot->res, 0, sizeof(slot->res));

        if (do_collect_nl) {
            if (ensure_scratch_buf(&slot->nl_buf, &slot->nl_cap, init_nl_cap) != 0) {
                pthread_mutex_unlock(&g_mt_mutex);
                jrip_neon_scan_phase1(
                    data, len, pattern, pattern_len,
                    collect_newlines, out_newline_offsets, newline_cap,
                    collect_matches, out_match_offsets, match_cap,
                    out_res
                );
                return;
            }
        }
        if (do_collect_m) {
            if (ensure_scratch_buf(&slot->m_buf, &slot->m_cap, init_m_cap) != 0) {
                pthread_mutex_unlock(&g_mt_mutex);
                jrip_neon_scan_phase1(
                    data, len, pattern, pattern_len,
                    collect_newlines, out_newline_offsets, newline_cap,
                    collect_matches, out_match_offsets, match_cap,
                    out_res
                );
                return;
            }
        }
    }
    for (uint32_t w = num_threads; w <= g_pool_threads; ++w) {
        g_slots[w].data = NULL;
        g_slots[w].start = 0;
        g_slots[w].end = 0;
    }

    /* Wake background workers 1..g_pool_threads */
    pthread_mutex_lock(&g_work_mutex);
    g_active_workers = g_pool_threads;
    g_workers_done = 0;
    g_generation++;
    pthread_cond_broadcast(&g_work_cv);
    pthread_mutex_unlock(&g_work_mutex);

    /* Main thread executes slice 0 concurrently */
    JripMtSlot *slot0 = &g_slots[0];
    if (slot0->end > slot0->start) {
        jrip_neon_scan_phase1_slice(
            slot0->data,
            slot0->start,
            slot0->end,
            slot0->total_len,
            slot0->pattern,
            slot0->pattern_len,
            slot0->collect_newlines,
            slot0->collect_newlines ? slot0->nl_buf : NULL,
            slot0->collect_newlines ? slot0->nl_cap : 0,
            slot0->collect_matches,
            slot0->collect_matches ? slot0->m_buf : NULL,
            slot0->collect_matches ? slot0->m_cap : 0,
            &slot0->res
        );
    }

    /* Wait for all background workers */
    pthread_mutex_lock(&g_work_mutex);
    while (g_workers_done < g_active_workers) {
        pthread_cond_wait(&g_done_cv, &g_work_mutex);
    }
    pthread_mutex_unlock(&g_work_mutex);

    /* Retry only slices whose local scratch buffer overflowed */
    for (uint32_t w = 0; w < num_threads; ++w) {
        JripMtSlot *slot = &g_slots[w];
        if (!slot->res.truncated) continue;
        int need_retry = 0;
        if (do_collect_nl && slot->res.newline_count > slot->nl_cap) {
            if (ensure_scratch_buf(&slot->nl_buf, &slot->nl_cap, (size_t)slot->res.newline_count) == 0) {
                need_retry = 1;
            }
        }
        if (do_collect_m && slot->res.match_count > slot->m_cap) {
            if (ensure_scratch_buf(&slot->m_buf, &slot->m_cap, (size_t)slot->res.match_count) == 0) {
                need_retry = 1;
            }
        }
        if (need_retry && slot->end > slot->start) {
            jrip_neon_scan_phase1_slice(
                slot->data,
                slot->start,
                slot->end,
                slot->total_len,
                slot->pattern,
                slot->pattern_len,
                slot->collect_newlines,
                slot->collect_newlines ? slot->nl_buf : NULL,
                slot->collect_newlines ? slot->nl_cap : 0,
                slot->collect_matches,
                slot->collect_matches ? slot->m_buf : NULL,
                slot->collect_matches ? slot->m_cap : 0,
                &slot->res
            );
        }
    }

    /* Merge results in slice order -> strictly ascending offsets with zero sort cost */
    uint64_t total_nl = 0;
    uint64_t nl_written = 0;
    uint64_t total_m = 0;
    uint64_t m_written = 0;
    uint32_t truncated = 0;

    for (uint32_t w = 0; w < num_threads; ++w) {
        const JripMtSlot *slot = &g_slots[w];
        total_nl += slot->res.newline_count;
        total_m += slot->res.match_count;
        if (slot->res.truncated) truncated = 1;

        if (do_collect_nl && slot->res.newlines_written > 0) {
            size_t avail = (nl_written < newline_cap) ? (newline_cap - (size_t)nl_written) : 0;
            size_t to_copy = (size_t)slot->res.newlines_written;
            if (to_copy > avail) {
                to_copy = avail;
                truncated = 1;
            }
            if (to_copy > 0) {
                memcpy(out_newline_offsets + nl_written, slot->nl_buf, to_copy * sizeof(uint64_t));
                nl_written += (uint64_t)to_copy;
            }
        }
        if (do_collect_m && slot->res.matches_written > 0) {
            size_t avail = (m_written < match_cap) ? (match_cap - (size_t)m_written) : 0;
            size_t to_copy = (size_t)slot->res.matches_written;
            if (to_copy > avail) {
                to_copy = avail;
                truncated = 1;
            }
            if (to_copy > 0) {
                memcpy(out_match_offsets + m_written, slot->m_buf, to_copy * sizeof(uint64_t));
                m_written += (uint64_t)to_copy;
            }
        }
    }

    pthread_mutex_unlock(&g_mt_mutex);

    out_res->newline_count = total_nl;
    out_res->newlines_written = nl_written;
    out_res->match_count = total_m;
    out_res->matches_written = m_written;
    out_res->truncated = truncated;
}

#else

/* Fallback stubs if compiled without aarch64 */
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
) {
    (void)data; (void)len; (void)pattern; (void)pattern_len;
    (void)collect_newlines; (void)out_newline_offsets; (void)newline_cap;
    (void)collect_matches; (void)out_match_offsets; (void)match_cap;
    memset(out_res, 0, sizeof(*out_res));
}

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
) {
    jrip_neon_scan_phase1(
        data, len, pattern, pattern_len,
        collect_newlines, out_newline_offsets, newline_cap,
        collect_matches, out_match_offsets, match_cap,
        out_res
    );
}

#endif
