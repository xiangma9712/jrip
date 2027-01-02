#include "neon_arm64.h"

#include <pthread.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifdef __APPLE__
#include <sys/qos.h>
#include <sys/sysctl.h>
#endif

#define JRIP_MAX_WORKERS 16
#define JRIP_MT_MIN_BYTES (512u * 1024u)

/* Exported Stage 1 nibble-LUT classifier tables (also verified by src/verify.zig). */
const uint8_t jrip_stage1_lo_cls[16] = {
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x02, 0x0A, 0x10, 0x04, 0x12, 0x00, 0x00
};
const uint8_t jrip_stage1_hi_cls[16] = {
    0x02, 0x00, 0x05, 0x08, 0x00, 0x10, 0x00, 0x10,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00
};

static __attribute__((noinline, cold)) int jrip_memeq_cold(
    const uint8_t *a,
    const uint8_t *b,
    size_t n
) {
    return memcmp(a, b, n) == 0;
}

static inline __attribute__((always_inline)) int jrip_memeq_inline(
    const uint8_t *a,
    const uint8_t *b,
    size_t n
) {
    if (n <= 16) {
        size_t i = 0;
        while (i + 8 <= n) {
            uint64_t va, vb;
            memcpy(&va, a + i, 8);
            memcpy(&vb, b + i, 8);
            if (va != vb) return 0;
            i += 8;
        }
        while (i < n) {
            if (a[i] != b[i]) return 0;
            i++;
        }
        return 1;
    }
    return jrip_memeq_cold(a, b, n);
}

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

/*
 * Strict O(N + M) Knuth-Morris-Pratt fallback for long patterns (>= 64 bytes).
 * Eliminates adversarial O(N * M) verification worst-cases while preserving exact
 * quote-mode and newline-counting semantics across slice boundaries.
 */
static int jrip_kmp_scan_slice(
    const uint8_t *data,
    size_t start,
    size_t end,
    size_t total_len,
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
) {
    uint64_t nl_count = 0;
    uint64_t nl_written = 0;
    uint64_t m_count = 0;
    uint64_t m_written = 0;
    uint32_t truncated = 0;

    const int do_collect_nl = (collect_newlines != 0 && out_newline_offsets != NULL && newline_cap > 0);
    const int do_collect_m = (collect_matches != 0 && out_match_offsets != NULL && match_cap > 0);

    if (start >= end || pattern_len == 0) {
        out_res->newline_count = 0;
        out_res->newlines_written = 0;
        out_res->match_count = 0;
        out_res->matches_written = 0;
        out_res->truncated = 0;
        return 0;
    }

    if (pattern_len > total_len - start) {
        for (size_t i = start; i < end; ++i) {
            if (data[i] == '\n') {
                if (do_collect_nl) {
                    if (nl_written < newline_cap) {
                        out_newline_offsets[nl_written++] = (uint64_t)i;
                    } else {
                        truncated = 1;
                    }
                }
                nl_count++;
            }
        }
        out_res->newline_count = nl_count;
        out_res->newlines_written = nl_written;
        out_res->match_count = 0;
        out_res->matches_written = 0;
        out_res->truncated = truncated;
        return 0;
    }

    size_t lps_bytes = 0;
    if (__builtin_mul_overflow(pattern_len, sizeof(size_t), &lps_bytes)) return -1;
    size_t *lps = (size_t *)malloc(lps_bytes);
    if (lps == NULL) return -1;
    uint8_t *q_ring = NULL;
    if (quote_mode != 0) {
        q_ring = (uint8_t *)malloc(pattern_len);
        if (q_ring == NULL) {
            free(lps);
            return -1;
        }
    }

    /* Build KMP LPS table in O(M) */
    lps[0] = 0;
    size_t len = 0;
    for (size_t i = 1; i < pattern_len; ) {
        if (pattern[i] == pattern[len]) {
            lps[i++] = ++len;
        } else if (len != 0) {
            len = lps[len - 1];
        } else {
            lps[i++] = 0;
        }
    }

    const size_t scan_end = (pattern_len > 0 && end <= total_len && total_len - end >= pattern_len - 1)
                                ? (end + pattern_len - 1)
                                : total_len;
    size_t j = 0;
    uint64_t in_q = 0;
    uint64_t odd_bs = 0;

    for (size_t i = start; i < scan_end; ++i) {
        const uint8_t b = data[i];
        if (i < end && b == '\n') {
            if (do_collect_nl) {
                if (nl_written < newline_cap) {
                    out_newline_offsets[nl_written++] = (uint64_t)i;
                } else {
                    truncated = 1;
                }
            }
            nl_count++;
        }

        if (quote_mode != 0) {
            q_ring[i % pattern_len] = (uint8_t)(in_q & 1ULL);
            if (b == '\n') {
                in_q = 0;
                odd_bs = 0;
            } else if (b == '\\') {
                odd_bs = (in_q != 0) ? (odd_bs ^ 1ULL) : 0ULL;
            } else if (b == '"') {
                if (odd_bs == 0) in_q ^= 1ULL;
                odd_bs = 0;
            } else {
                odd_bs = 0;
            }
        }

        while (j > 0 && b != pattern[j]) {
            j = lps[j - 1];
        }
        if (b == pattern[j]) {
            j++;
            if (j == pattern_len) {
                const size_t ms = i + 1 - pattern_len;
                if (ms >= start && ms < end) {
                    int accept = 1;
                    if (quote_mode != 0) {
                        const uint8_t pre_in_q = q_ring[ms % pattern_len];
                        accept = (data[ms] != '\n') &&
                                 ((quote_mode == 2) ? (pre_in_q != 0) : (pre_in_q == 0));
                    }
                    if (accept) {
                        if (do_collect_m) {
                            if (m_written < match_cap) {
                                out_match_offsets[m_written++] = (uint64_t)ms;
                            } else {
                                truncated = 1;
                            }
                        }
                        m_count++;
                    }
                }
                j = lps[j - 1];
            }
        }
    }

    free(q_ring);
    free(lps);

    out_res->newline_count = nl_count;
    out_res->newlines_written = nl_written;
    out_res->match_count = m_count;
    out_res->matches_written = m_written;
    out_res->truncated = truncated;
    return 0;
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
    if (pattern_len >= 64u) {
        if (jrip_kmp_scan_slice(
                data, start, end, total_len, pattern, pattern_len, 0u,
                collect_newlines, out_newline_offsets, newline_cap,
                collect_matches, out_match_offsets, match_cap, out_res
            ) == 0) {
            return;
        }
    }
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
            if (pattern_len > 1 && total_len >= i + 64 && (total_len - (i + 64)) >= last_off) {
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
                if (pattern_len <= total_len - pos) {
                    if (pattern_len <= 2 ||
                        (data[pos + last_off] == last_b &&
                         data[pos + (pattern_len >> 1)] == pattern[pattern_len >> 1] &&
                         jrip_memeq_inline(data + pos + 1, pattern + 1, pattern_len - 2))) {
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
        if (pattern_len > 0 && b == pattern[0] && pattern_len <= total_len - i) {
            if (pattern_len == 1 ||
                (data[i + pattern_len - 1] == pattern[pattern_len - 1] &&
                 jrip_memeq_inline(data + i, pattern, pattern_len))) {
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

typedef struct __attribute__((aligned(128))) {
    const uint8_t *data;
    size_t start;
    size_t end;
    size_t total_len;
    const uint8_t *pattern;
    size_t pattern_len;
    uint32_t collect_newlines;
    uint32_t collect_matches;
    uint32_t stage1_collect_s;
    uint32_t stage1_collect_nl;
    uint32_t quote_mode; /* 0 = any (Phase 1), 1 = outside_string, 2 = inside_string */
    uint32_t is_multi;
    const uint8_t *const *patterns;
    const size_t *pattern_lens;
    uint32_t num_patterns;
    uint64_t *nl_buf;
    size_t nl_cap;
    uint64_t *m_buf;
    size_t m_cap;
    jrip_multi_match_t *mm_buf;
    size_t mm_cap;
    uint64_t pat_counts[32];
    jrip_neon_result_t res;
    uint64_t seen_gen;
    uint32_t worker_idx;
} JripMtSlot;

static pthread_once_t g_atfork_once = PTHREAD_ONCE_INIT;
static pthread_mutex_t g_mt_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_work_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_work_cv = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_done_cv = PTHREAD_COND_INITIALIZER;
static uint64_t g_generation = 0;
static uint32_t g_pool_threads = 0;   /* number of spawned background workers (slots 1..g_pool_threads) */
static uint32_t g_active_workers = 0;
static uint32_t g_workers_done = 0;
static int g_shutdown_requested = 0;
static pthread_t g_worker_threads[JRIP_MAX_WORKERS];
static JripMtSlot g_slots[JRIP_MAX_WORKERS];

static void jrip_mt_atfork_prepare(void) {
    pthread_mutex_lock(&g_mt_mutex);
    pthread_mutex_lock(&g_work_mutex);
}

static void jrip_mt_atfork_parent(void) {
    pthread_mutex_unlock(&g_work_mutex);
    pthread_mutex_unlock(&g_mt_mutex);
}

static void jrip_mt_atfork_child(void) {
    pthread_mutex_init(&g_mt_mutex, NULL);
    pthread_mutex_init(&g_work_mutex, NULL);
    pthread_cond_init(&g_work_cv, NULL);
    pthread_cond_init(&g_done_cv, NULL);
    g_pool_threads = 0;
    g_active_workers = 0;
    g_workers_done = 0;
    g_generation = 0;
    g_shutdown_requested = 0;
    /* Do NOT call free() in child handler (async-signal-safe); simply drop stale pointers. */
    for (uint32_t w = 0; w < JRIP_MAX_WORKERS; ++w) {
        g_slots[w].nl_buf = NULL;
        g_slots[w].nl_cap = 0;
        g_slots[w].m_buf = NULL;
        g_slots[w].m_cap = 0;
        g_slots[w].mm_buf = NULL;
        g_slots[w].mm_cap = 0;
        g_slots[w].seen_gen = 0;
    }
}

static void jrip_mt_register_atfork(void) {
    pthread_atfork(jrip_mt_atfork_prepare, jrip_mt_atfork_parent, jrip_mt_atfork_child);
}

static int ensure_scratch_buf(uint64_t **buf, size_t *cap, size_t needed) {
    if (needed == 0) return 0;
    if (*buf != NULL && *cap >= needed) return 0;
    size_t bytes = 0;
    if (__builtin_mul_overflow(needed, sizeof(uint64_t), &bytes)) return -1;
    uint64_t *next = (uint64_t *)realloc(*buf, bytes);
    if (next == NULL) return -1;
    *buf = next;
    *cap = needed;
    return 0;
}

static size_t compute_init_mt_cap(size_t cap, uint32_t num_threads, size_t min_cap) {
    size_t half = cap / num_threads;
    size_t init_cap = (half > SIZE_MAX / 2u) ? cap : (half * 2u);
    if (init_cap < min_cap) init_cap = min_cap;
    if (init_cap > cap) init_cap = cap;
    return init_cap;
}

static void release_oversized_scratch(uint32_t num_threads) {
    const size_t max_u64_cap = 524288u; /* 4 MiB per worker slot */
    const size_t max_mm_cap = 262144u;  /* 4 MiB per worker slot */
    for (uint32_t w = 0; w < num_threads; ++w) {
        JripMtSlot *slot = &g_slots[w];
        if (slot->nl_cap > max_u64_cap) {
            free(slot->nl_buf);
            slot->nl_buf = NULL;
            slot->nl_cap = 0;
        }
        if (slot->m_cap > max_u64_cap) {
            free(slot->m_buf);
            slot->m_buf = NULL;
            slot->m_cap = 0;
        }
        if (slot->mm_cap > max_mm_cap) {
            free(slot->mm_buf);
            slot->mm_buf = NULL;
            slot->mm_cap = 0;
        }
    }
}

/* ---- Phase 2: Branchless ARM64 NEON + PMULL (`vmull_p64`) Quote Parity ---- */

static inline uint64_t prefix_xor_64(uint64_t m) {
#ifdef __ARM_FEATURE_CRYPTO
    return (uint64_t)vmull_p64((poly64_t)m, (poly64_t)~0ULL);
#else
    m ^= m << 1;
    m ^= m << 2;
    m ^= m << 4;
    m ^= m << 8;
    m ^= m << 16;
    m ^= m << 32;
    return m;
#endif
}

/*
 * Computes bitmask of bytes escaped by an odd run of preceding backslashes,
 * propagating carry across 64-byte boundaries via `prev_escaped_io`.
 * Exact for every non-backslash byte (including `"` and `\n`).
 */
static inline uint64_t find_escaped_64(uint64_t bs_mask, uint64_t *prev_escaped_io) {
    const uint64_t EVEN_BITS = 0x5555555555555555ULL;
    const uint64_t ODD_BITS  = 0xAAAAAAAAAAAAAAAAULL;
    uint64_t prev_escaped = *prev_escaped_io;
    uint64_t bs = bs_mask & ~prev_escaped;
    uint64_t start_edges = bs & ~(bs << 1);
    uint64_t even_starts = start_edges & EVEN_BITS;
    uint64_t odd_starts  = start_edges & ODD_BITS;
    uint64_t even_carries = bs + even_starts;
    uint64_t odd_carries = 0;
    bool ends_odd_bs = __builtin_add_overflow(bs, odd_starts, &odd_carries);
    *prev_escaped_io = ends_odd_bs ? 1ULL : 0ULL;
    uint64_t escaped = ((even_carries & ODD_BITS) | (odd_carries & EVEN_BITS)) & ~bs;
    escaped |= (prev_escaped & ~bs_mask);
    return escaped;
}

static __attribute__((noinline, cold)) void jrip_neon_phase2_scalar_range(
    const uint8_t *data,
    size_t start,
    size_t end,
    size_t total_len,
    const uint8_t *pattern,
    size_t pattern_len,
    uint32_t quote_mode,
    uint32_t do_collect_nl,
    uint64_t *out_newline_offsets,
    size_t newline_cap,
    uint32_t do_collect_m,
    uint64_t *out_match_offsets,
    size_t match_cap,
    uint64_t *in_quote_io,
    uint64_t *prev_escaped_io,
    uint64_t *nl_count_io,
    uint64_t *nl_written_io,
    uint64_t *m_count_io,
    uint64_t *m_written_io,
    uint32_t *truncated_io
) {
    uint64_t in_q = *in_quote_io;
    uint64_t odd_bs = *prev_escaped_io;
    const uint8_t first_b = (pattern_len > 0) ? pattern[0] : 0;
    const uint8_t last_b = (pattern_len > 0) ? pattern[pattern_len - 1] : 0;
    const size_t last_off = (pattern_len > 0) ? (pattern_len - 1) : 0;

    for (size_t i = start; i < end; ++i) {
        const uint8_t b = data[i];
        const uint64_t pre_in_q = in_q;

        if (b == '\n') {
            if (do_collect_nl) {
                if (*nl_written_io < newline_cap) {
                    out_newline_offsets[(*nl_written_io)++] = (uint64_t)i;
                } else {
                    *truncated_io = 1;
                }
            }
            (*nl_count_io)++;
            if (quote_mode != 0) {
                in_q = 0;
                odd_bs = 0;
                continue;
            }
        }

        if (pattern_len > 0 && b == first_b && pattern_len <= total_len - i) {
            const bool want = (quote_mode == 2) ? (pre_in_q != 0) : (pre_in_q == 0);
            if (want && (pattern_len == 1 ||
                         (data[i + last_off] == last_b &&
                          memcmp(data + i, pattern, pattern_len) == 0))) {
                if (do_collect_m) {
                    if (*m_written_io < match_cap) {
                        out_match_offsets[(*m_written_io)++] = (uint64_t)i;
                    } else {
                        *truncated_io = 1;
                    }
                }
                (*m_count_io)++;
            }
        }

        if (b == '\\') {
            odd_bs = (in_q != 0) ? (odd_bs ^ 1ULL) : 0ULL;
        } else if (b == '"') {
            if (odd_bs == 0) {
                in_q ^= 1ULL;
            }
            odd_bs = 0;
        } else {
            odd_bs = 0;
        }
    }

    *in_quote_io = in_q;
    *prev_escaped_io = odd_bs;
}

static void jrip_neon_scan_phase2_slice(
    const uint8_t *data,
    size_t start,
    size_t end,
    size_t total_len,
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
) {
    if (pattern_len >= 64u) {
        if (jrip_kmp_scan_slice(
                data, start, end, total_len, pattern, pattern_len, quote_mode,
                collect_newlines, out_newline_offsets, newline_cap,
                collect_matches, out_match_offsets, match_cap, out_res
            ) == 0) {
            return;
        }
    }
    uint64_t nl_count = 0;
    uint64_t nl_written = 0;
    uint64_t m_count = 0;
    uint64_t m_written = 0;
    uint32_t truncated = 0;

    const int do_collect_nl = (collect_newlines != 0 && out_newline_offsets != NULL && newline_cap > 0);
    const int do_collect_m = (collect_matches != 0 && out_match_offsets != NULL && match_cap > 0);

    const uint8x16_t v_nl = vdupq_n_u8('\n');
    const uint8x16_t v_q  = vdupq_n_u8('"');
    const uint8x16_t v_bs = vdupq_n_u8('\\');

    const uint8_t first_b = (pattern_len > 0) ? pattern[0] : 0;
    const uint8_t last_b  = (pattern_len > 0) ? pattern[pattern_len - 1] : 0;
    const uint8x16_t v_first = vdupq_n_u8(first_b);
    const uint8x16_t v_last  = vdupq_n_u8(last_b);
    const size_t last_off = (pattern_len > 0) ? (pattern_len - 1) : 0;

    uint64_t in_quote = 0;
    uint64_t prev_escaped = 0;

    size_t i = start;
    while (i + 64 <= end) {
        uint8x16_t b0 = vld1q_u8(data + i);
        uint8x16_t b1 = vld1q_u8(data + i + 16);
        uint8x16_t b2 = vld1q_u8(data + i + 32);
        uint8x16_t b3 = vld1q_u8(data + i + 48);

        uint8x16_t n0 = vceqq_u8(b0, v_nl);
        uint8x16_t n1 = vceqq_u8(b1, v_nl);
        uint8x16_t n2 = vceqq_u8(b2, v_nl);
        uint8x16_t n3 = vceqq_u8(b3, v_nl);
        uint64_t nl_mask = 0;
        {
            uint8x16_t any_n = vorrq_u8(vorrq_u8(n0, n1), vorrq_u8(n2, n3));
            if (vmaxvq_u8(any_n) != 0) {
                nl_mask = neon_movemask_bulk(n0, n1, n2, n3);
            }
        }

        uint8x16_t q0 = vceqq_u8(b0, v_q);
        uint8x16_t q1 = vceqq_u8(b1, v_q);
        uint8x16_t q2 = vceqq_u8(b2, v_q);
        uint8x16_t q3 = vceqq_u8(b3, v_q);
        uint64_t q_mask = 0;
        {
            uint8x16_t any_q = vorrq_u8(vorrq_u8(q0, q1), vorrq_u8(q2, q3));
            if (vmaxvq_u8(any_q) != 0) {
                q_mask = neon_movemask_bulk(q0, q1, q2, q3);
            }
        }

        uint8x16_t s0 = vceqq_u8(b0, v_bs);
        uint8x16_t s1 = vceqq_u8(b1, v_bs);
        uint8x16_t s2 = vceqq_u8(b2, v_bs);
        uint8x16_t s3 = vceqq_u8(b3, v_bs);
        uint64_t bs_mask = 0;
        uint8x16_t any_bs = vorrq_u8(vorrq_u8(s0, s1), vorrq_u8(s2, s3));
        if (vmaxvq_u8(any_bs) != 0) {
            bs_mask = neon_movemask_bulk(s0, s1, s2, s3);
        }

        const uint64_t saved_in_quote = in_quote;
        const uint64_t saved_prev_escaped = prev_escaped;

        uint64_t escaped = 0;
        if (bs_mask != 0 || prev_escaped != 0) {
            escaped = find_escaped_64(bs_mask, &prev_escaped);
        }
        const uint64_t unescaped_q = q_mask & ~escaped;
        const uint64_t post_in_quote = prefix_xor_64(unescaped_q) ^ (in_quote ? ~0ULL : 0ULL);

        /* Exact malformed-JSONL guard: unclosed quote hitting `\n` or stray `\` outside string */
        if (__builtin_expect(((nl_mask & (post_in_quote | escaped)) | (bs_mask & ~post_in_quote)) != 0, 0)) {
            in_quote = saved_in_quote;
            prev_escaped = saved_prev_escaped;
            jrip_neon_phase2_scalar_range(
                data, i, i + 64, total_len,
                pattern, pattern_len, quote_mode,
                (uint32_t)do_collect_nl, out_newline_offsets, newline_cap,
                (uint32_t)do_collect_m, out_match_offsets, match_cap,
                &in_quote, &prev_escaped,
                &nl_count, &nl_written, &m_count, &m_written, &truncated
            );
            i += 64;
            continue;
        }

        const uint64_t pre_in_quote = post_in_quote ^ unescaped_q;
        in_quote = (post_in_quote >> 63) & 1ULL;

        if (nl_mask != 0) {
            if (!do_collect_nl) {
                nl_count += (uint64_t)__builtin_popcountll(nl_mask);
            } else {
                uint64_t nm = nl_mask;
                nl_count += (uint64_t)__builtin_popcountll(nm);
                while (nm != 0) {
                    unsigned tz = (unsigned)__builtin_ctzll(nm);
                    if (nl_written < newline_cap) {
                        out_newline_offsets[nl_written++] = (uint64_t)(i + tz);
                    } else {
                        truncated = 1;
                    }
                    nm &= (nm - 1);
                }
            }
        }

        if (pattern_len > 0) {
            const uint64_t quote_filter = ((quote_mode == 2) ? pre_in_quote : ~pre_in_quote) & ~nl_mask;
            if (quote_filter != 0) {
                uint8x16_t f0 = vceqq_u8(b0, v_first);
                uint8x16_t f1 = vceqq_u8(b1, v_first);
                uint8x16_t f2 = vceqq_u8(b2, v_first);
                uint8x16_t f3 = vceqq_u8(b3, v_first);

                uint64_t cand_mask = 0;
                if (pattern_len > 1 && total_len >= i + 64 && (total_len - (i + 64)) >= last_off) {
                    uint8x16_t l0 = vceqq_u8(vld1q_u8(data + i + last_off), v_last);
                    uint8x16_t l1 = vceqq_u8(vld1q_u8(data + i + 16 + last_off), v_last);
                    uint8x16_t l2 = vceqq_u8(vld1q_u8(data + i + 32 + last_off), v_last);
                    uint8x16_t l3 = vceqq_u8(vld1q_u8(data + i + 48 + last_off), v_last);

                    uint8x16_t p0 = vandq_u8(f0, l0);
                    uint8x16_t p1 = vandq_u8(f1, l1);
                    uint8x16_t p2 = vandq_u8(f2, l2);
                    uint8x16_t p3 = vandq_u8(f3, l3);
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

                cand_mask &= quote_filter;
                while (cand_mask != 0) {
                    unsigned tz = (unsigned)__builtin_ctzll(cand_mask);
                    size_t pos = i + tz;
                    if (pattern_len <= total_len - pos) {
                        if (pattern_len <= 2 ||
                            (data[pos + last_off] == last_b &&
                             data[pos + (pattern_len >> 1)] == pattern[pattern_len >> 1] &&
                             jrip_memeq_inline(data + pos + 1, pattern + 1, pattern_len - 2))) {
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
            }
        }

        i += 64;
    }

    if (i < end) {
        jrip_neon_phase2_scalar_range(
            data, i, end, total_len,
            pattern, pattern_len, quote_mode,
            (uint32_t)do_collect_nl, out_newline_offsets, newline_cap,
            (uint32_t)do_collect_m, out_match_offsets, match_cap,
            &in_quote, &prev_escaped,
            &nl_count, &nl_written, &m_count, &m_written, &truncated
        );
    }

    out_res->newline_count = nl_count;
    out_res->newlines_written = nl_written;
    out_res->match_count = m_count;
    out_res->matches_written = m_written;
    out_res->truncated = truncated;
}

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
) {
    jrip_neon_scan_phase2_slice(
        data, 0, len, len,
        pattern, pattern_len, quote_mode,
        collect_newlines, out_newline_offsets, newline_cap,
        collect_matches, out_match_offsets, match_cap,
        out_res
    );
}

static int ensure_mm_buf(jrip_multi_match_t **buf, size_t *cap, size_t needed) {
    if (needed == 0) return 0;
    if (*buf != NULL && *cap >= needed) return 0;
    size_t bytes = 0;
    if (__builtin_mul_overflow(needed, sizeof(jrip_multi_match_t), &bytes)) return -1;
    jrip_multi_match_t *next = (jrip_multi_match_t *)realloc(*buf, bytes);
    if (next == NULL) return -1;
    *buf = next;
    *cap = needed;
    return 0;
}

/* ---- Multi-Pattern 1-Pass Scanner (`vqtbl1q_u8` nibble-LUT prefilter) ---- */

static __attribute__((noinline, cold)) void jrip_neon_multi_scalar_range(
    const uint8_t *data,
    size_t start,
    size_t end,
    size_t total_len,
    const uint8_t *const *patterns,
    const size_t *pattern_lens,
    uint32_t num_patterns,
    const uint32_t first_byte_mask[256],
    uint32_t quote_mode,
    uint32_t do_collect_nl,
    uint64_t *out_newline_offsets,
    size_t newline_cap,
    uint32_t do_collect_m,
    jrip_multi_match_t *out_matches,
    size_t match_cap,
    uint64_t *pat_counts,
    uint64_t *in_quote_io,
    uint64_t *prev_escaped_io,
    uint64_t *nl_count_io,
    uint64_t *nl_written_io,
    uint64_t *m_count_io,
    uint64_t *m_written_io,
    uint32_t *truncated_io
) {
    uint64_t in_q = *in_quote_io;
    uint64_t odd_bs = *prev_escaped_io;
    (void)num_patterns;

    for (size_t i = start; i < end; ++i) {
        const uint8_t b = data[i];
        const uint64_t pre_in_q = in_q;

        if (b == '\n') {
            if (do_collect_nl) {
                if (*nl_written_io < newline_cap) {
                    out_newline_offsets[(*nl_written_io)++] = (uint64_t)i;
                } else {
                    *truncated_io = 1;
                }
            }
            (*nl_count_io)++;
            if (quote_mode != 0) {
                in_q = 0;
                odd_bs = 0;
                continue;
            }
        }

        uint32_t pm = first_byte_mask[b];
        if (pm != 0) {
            bool want = (quote_mode == 0) ||
                        ((quote_mode == 2) ? (pre_in_q != 0) : (pre_in_q == 0));
            if (want) {
                while (pm != 0) {
                    unsigned p = (unsigned)__builtin_ctz(pm);
                    pm &= (pm - 1u);
                    size_t plen = pattern_lens[p];
                    if (plen == 0 || plen > total_len - i) continue;
                    const uint8_t *pat = patterns[p];
                    if (plen == 1 || (data[i + plen - 1] == pat[plen - 1] &&
                                      data[i + (plen >> 1)] == pat[plen >> 1] &&
                                      jrip_memeq_inline(data + i, pat, plen))) {
                        if (do_collect_m) {
                            if (*m_written_io < match_cap) {
                                out_matches[*m_written_io].offset = (uint64_t)i;
                                out_matches[*m_written_io].pattern_id = p;
                                out_matches[*m_written_io]._pad = 0;
                                (*m_written_io)++;
                            } else {
                                *truncated_io = 1;
                            }
                        }
                        if (pat_counts != NULL) pat_counts[p]++;
                        (*m_count_io)++;
                    }
                }
            }
        }

        if (quote_mode != 0) {
            if (b == '\\') {
                odd_bs = (in_q != 0) ? (odd_bs ^ 1ULL) : 0ULL;
            } else if (b == '"') {
                if (odd_bs == 0) {
                    in_q ^= 1ULL;
                }
                odd_bs = 0;
            } else {
                odd_bs = 0;
            }
        }
    }

    *in_quote_io = in_q;
    *prev_escaped_io = odd_bs;
}

static void jrip_neon_scan_multi_slice(
    const uint8_t *data,
    size_t start,
    size_t end,
    size_t total_len,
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
) {
    uint32_t np = (num_patterns > 32u) ? 32u : num_patterns;
    uint64_t local_counts[32];
    memset(local_counts, 0, sizeof(local_counts));

    uint32_t first_byte_mask[256];
    memset(first_byte_mask, 0, sizeof(first_byte_mask));
    uint8_t lo_lut[16];
    uint8_t hi_lut[16];
    uint8_t lo1_lut[16];
    uint8_t hi1_lut[16];
    memset(lo_lut, 0, sizeof(lo_lut));
    memset(hi_lut, 0, sizeof(hi_lut));
    memset(lo1_lut, 0, sizeof(lo1_lut));
    memset(hi1_lut, 0, sizeof(hi1_lut));
    bool has_len1 = false;

    for (uint32_t p = 0; p < np; ++p) {
        if (pattern_lens[p] == 0 || patterns[p] == NULL) continue;
        uint8_t fb = patterns[p][0];
        first_byte_mask[fb] |= (1u << p);
        uint8_t bucket = (uint8_t)(1u << (p & 7u));
        lo_lut[fb & 0x0Fu] |= bucket;
        hi_lut[(fb >> 4) & 0x0Fu] |= bucket;
        if (pattern_lens[p] == 1) {
            has_len1 = true;
        } else {
            uint8_t sb = patterns[p][1];
            lo1_lut[sb & 0x0Fu] |= bucket;
            hi1_lut[(sb >> 4) & 0x0Fu] |= bucket;
        }
    }

    const uint8x16_t v_lo = vld1q_u8(lo_lut);
    const uint8x16_t v_hi = vld1q_u8(hi_lut);
    const uint8x16_t v_lo1 = vld1q_u8(lo1_lut);
    const uint8x16_t v_hi1 = vld1q_u8(hi1_lut);
    const uint8x16_t v_0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t v_nl = vdupq_n_u8('\n');
    const uint8x16_t v_q  = vdupq_n_u8('"');
    const uint8x16_t v_bs = vdupq_n_u8('\\');

    uint64_t nl_count = 0;
    uint64_t nl_written = 0;
    uint64_t m_count = 0;
    uint64_t m_written = 0;
    uint32_t truncated = 0;
    uint64_t in_quote = 0;
    uint64_t prev_escaped = 0;

    const int do_collect_nl = (collect_newlines != 0 && out_newline_offsets != NULL && newline_cap > 0);
    const int do_collect_m = (collect_matches != 0 && out_matches != NULL && match_cap > 0);

    size_t i = start;
    while (i + 64 <= end) {
        uint8x16_t b0 = vld1q_u8(data + i);
        uint8x16_t b1 = vld1q_u8(data + i + 16);
        uint8x16_t b2 = vld1q_u8(data + i + 32);
        uint8x16_t b3 = vld1q_u8(data + i + 48);

        uint8x16_t n0 = vceqq_u8(b0, v_nl);
        uint8x16_t n1 = vceqq_u8(b1, v_nl);
        uint8x16_t n2 = vceqq_u8(b2, v_nl);
        uint8x16_t n3 = vceqq_u8(b3, v_nl);
        uint64_t nl_mask = 0;
        if (vmaxvq_u8(vorrq_u8(vorrq_u8(n0, n1), vorrq_u8(n2, n3))) != 0) {
            nl_mask = neon_movemask_bulk(n0, n1, n2, n3);
        }

        uint64_t quote_filter = ~0ULL;
        if (quote_mode != 0) {
            uint8x16_t q0 = vceqq_u8(b0, v_q);
            uint8x16_t q1 = vceqq_u8(b1, v_q);
            uint8x16_t q2 = vceqq_u8(b2, v_q);
            uint8x16_t q3 = vceqq_u8(b3, v_q);
            uint64_t q_mask = 0;
            if (vmaxvq_u8(vorrq_u8(vorrq_u8(q0, q1), vorrq_u8(q2, q3))) != 0) {
                q_mask = neon_movemask_bulk(q0, q1, q2, q3);
            }

            uint8x16_t s0 = vceqq_u8(b0, v_bs);
            uint8x16_t s1 = vceqq_u8(b1, v_bs);
            uint8x16_t s2 = vceqq_u8(b2, v_bs);
            uint8x16_t s3 = vceqq_u8(b3, v_bs);
            uint64_t bs_mask = 0;
            if (vmaxvq_u8(vorrq_u8(vorrq_u8(s0, s1), vorrq_u8(s2, s3))) != 0) {
                bs_mask = neon_movemask_bulk(s0, s1, s2, s3);
            }

            const uint64_t saved_q = in_quote;
            const uint64_t saved_bs = prev_escaped;
            uint64_t escaped = 0;
            if (bs_mask != 0 || prev_escaped != 0) {
                escaped = find_escaped_64(bs_mask, &prev_escaped);
            }
            const uint64_t unescaped_q = q_mask & ~escaped;
            const uint64_t post_in_quote = prefix_xor_64(unescaped_q) ^ (in_quote ? ~0ULL : 0ULL);

            if (__builtin_expect(((nl_mask & (post_in_quote | escaped)) | (bs_mask & ~post_in_quote)) != 0, 0)) {
                in_quote = saved_q;
                prev_escaped = saved_bs;
                jrip_neon_multi_scalar_range(
                    data, i, i + 64, total_len,
                    patterns, pattern_lens, np, first_byte_mask, quote_mode,
                    (uint32_t)do_collect_nl, out_newline_offsets, newline_cap,
                    (uint32_t)do_collect_m, out_matches, match_cap,
                    local_counts, &in_quote, &prev_escaped,
                    &nl_count, &nl_written, &m_count, &m_written, &truncated
                );
                i += 64;
                continue;
            }

            const uint64_t pre_in_quote = post_in_quote ^ unescaped_q;
            in_quote = (post_in_quote >> 63) & 1ULL;
            quote_filter = ((quote_mode == 2) ? pre_in_quote : ~pre_in_quote) & ~nl_mask;
        }

        if (nl_mask != 0) {
            if (!do_collect_nl) {
                nl_count += (uint64_t)__builtin_popcountll(nl_mask);
            } else {
                uint64_t nm = nl_mask;
                nl_count += (uint64_t)__builtin_popcountll(nm);
                while (nm != 0) {
                    unsigned tz = (unsigned)__builtin_ctzll(nm);
                    if (nl_written < newline_cap) {
                        out_newline_offsets[nl_written++] = (uint64_t)(i + tz);
                    } else {
                        truncated = 1;
                    }
                    nm &= (nm - 1);
                }
            }
        }

        if (np > 0 && quote_filter != 0) {
            uint8x16_t f0 = vandq_u8(vqtbl1q_u8(v_lo, vandq_u8(b0, v_0f)), vqtbl1q_u8(v_hi, vshrq_n_u8(b0, 4)));
            uint8x16_t f1 = vandq_u8(vqtbl1q_u8(v_lo, vandq_u8(b1, v_0f)), vqtbl1q_u8(v_hi, vshrq_n_u8(b1, 4)));
            uint8x16_t f2 = vandq_u8(vqtbl1q_u8(v_lo, vandq_u8(b2, v_0f)), vqtbl1q_u8(v_hi, vshrq_n_u8(b2, 4)));
            uint8x16_t f3 = vandq_u8(vqtbl1q_u8(v_lo, vandq_u8(b3, v_0f)), vqtbl1q_u8(v_hi, vshrq_n_u8(b3, 4)));

            uint8x16_t h0, h1, h2, h3;
            if (!has_len1 && i + 65 <= total_len) {
                /* 2-byte Teddy prefilter: intersect byte-0 and byte-1 nibble-LUT bucket masks.
                 * Uses `vextq_u8` for zero extra loads on b0..b2. */
                uint8x16_t s0 = vextq_u8(b0, b1, 1);
                uint8x16_t s1 = vextq_u8(b1, b2, 1);
                uint8x16_t s2 = vextq_u8(b2, b3, 1);
                uint8x16_t s3 = vld1q_u8(data + i + 49);

                uint8x16_t g0 = vandq_u8(vqtbl1q_u8(v_lo1, vandq_u8(s0, v_0f)), vqtbl1q_u8(v_hi1, vshrq_n_u8(s0, 4)));
                uint8x16_t g1 = vandq_u8(vqtbl1q_u8(v_lo1, vandq_u8(s1, v_0f)), vqtbl1q_u8(v_hi1, vshrq_n_u8(s1, 4)));
                uint8x16_t g2 = vandq_u8(vqtbl1q_u8(v_lo1, vandq_u8(s2, v_0f)), vqtbl1q_u8(v_hi1, vshrq_n_u8(s2, 4)));
                uint8x16_t g3 = vandq_u8(vqtbl1q_u8(v_lo1, vandq_u8(s3, v_0f)), vqtbl1q_u8(v_hi1, vshrq_n_u8(s3, 4)));

                h0 = vandq_u8(f0, g0);
                h1 = vandq_u8(f1, g1);
                h2 = vandq_u8(f2, g2);
                h3 = vandq_u8(f3, g3);
            } else {
                h0 = f0;
                h1 = f1;
                h2 = f2;
                h3 = f3;
            }

            if (vmaxvq_u8(vorrq_u8(vorrq_u8(h0, h1), vorrq_u8(h2, h3))) != 0) {
                uint64_t cand_mask = neon_movemask_bulk(
                    vtstq_u8(h0, h0),
                    vtstq_u8(h1, h1),
                    vtstq_u8(h2, h2),
                    vtstq_u8(h3, h3)
                ) & quote_filter;

                while (cand_mask != 0) {
                    unsigned tz = (unsigned)__builtin_ctzll(cand_mask);
                    cand_mask &= (cand_mask - 1);
                    size_t pos = i + tz;
                    uint32_t pm = first_byte_mask[data[pos]];
                    while (pm != 0) {
                        unsigned p = (unsigned)__builtin_ctz(pm);
                        pm &= (pm - 1u);
                        size_t plen = pattern_lens[p];
                        if (plen == 0 || plen > total_len - pos) continue;
                        const uint8_t *pat = patterns[p];
                        if (plen == 1 || (data[pos + plen - 1] == pat[plen - 1] &&
                                          data[pos + (plen >> 1)] == pat[plen >> 1] &&
                                          jrip_memeq_inline(data + pos, pat, plen))) {
                            if (do_collect_m) {
                                if (m_written < match_cap) {
                                    out_matches[m_written].offset = (uint64_t)pos;
                                    out_matches[m_written].pattern_id = p;
                                    out_matches[m_written]._pad = 0;
                                    m_written++;
                                } else {
                                    truncated = 1;
                                }
                            }
                            local_counts[p]++;
                            m_count++;
                        }
                    }
                }
            }
        }

        i += 64;
    }

    if (i < end) {
        jrip_neon_multi_scalar_range(
            data, i, end, total_len,
            patterns, pattern_lens, np, first_byte_mask, quote_mode,
            (uint32_t)do_collect_nl, out_newline_offsets, newline_cap,
            (uint32_t)do_collect_m, out_matches, match_cap,
            local_counts, &in_quote, &prev_escaped,
            &nl_count, &nl_written, &m_count, &m_written, &truncated
        );
    }

    if (out_pattern_counts != NULL) {
        for (uint32_t p = 0; p < np; ++p) {
            out_pattern_counts[p] = local_counts[p];
        }
    }
    out_res->newline_count = nl_count;
    out_res->newlines_written = nl_written;
    out_res->match_count = m_count;
    out_res->matches_written = m_written;
    out_res->truncated = truncated;
}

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
) {
    jrip_neon_scan_multi_slice(
        data, 0, len, len,
        patterns, pattern_lens, num_patterns, quote_mode,
        collect_newlines, out_newline_offsets, newline_cap,
        collect_matches, out_matches, match_cap,
        out_pattern_counts, out_res
    );
}

static void jrip_neon_index_stage1_slice(
    const uint8_t *data,
    size_t start,
    size_t end,
    uint32_t include_scalars,
    uint32_t collect_offsets,
    uint64_t *out_structural_offsets,
    size_t structural_cap,
    uint64_t *out_newline_offsets,
    size_t newline_cap,
    jrip_stage1_result_t *out_res
);

static void *jrip_mt_worker_main(void *arg) {
    JripMtSlot *slot = (JripMtSlot *)arg;
#ifdef __APPLE__
    /* Pin to Apple Silicon P-cores via QoS class to avoid E-core stragglers. */
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif

    for (;;) {
        pthread_mutex_lock(&g_work_mutex);
        while (g_generation == slot->seen_gen && !g_shutdown_requested) {
            pthread_cond_wait(&g_work_cv, &g_work_mutex);
        }
        if (g_shutdown_requested) {
            pthread_mutex_unlock(&g_work_mutex);
            return NULL;
        }
        uint64_t my_gen = g_generation;
        pthread_mutex_unlock(&g_work_mutex);

        if (slot->data != NULL && slot->end > slot->start) {
            if (slot->is_multi == 2u) {
                jrip_stage1_result_t sres;
                jrip_neon_index_stage1_slice(
                    slot->data,
                    slot->start,
                    slot->end,
                    slot->collect_matches,   /* include_scalars */
                    slot->collect_newlines,  /* collect_offsets */
                    (slot->stage1_collect_s && slot->m_cap > 0) ? slot->m_buf : NULL,
                    slot->stage1_collect_s ? slot->m_cap : 0,
                    (slot->stage1_collect_nl && slot->nl_cap > 0) ? slot->nl_buf : NULL,
                    slot->stage1_collect_nl ? slot->nl_cap : 0,
                    &sres
                );
                slot->res.newline_count = sres.newline_count;
                slot->res.newlines_written = sres.newlines_written;
                slot->res.match_count = sres.structural_count;
                slot->res.matches_written = sres.structurals_written;
                slot->res.truncated = sres.truncated;
            } else if (slot->is_multi == 1u) {
                jrip_neon_scan_multi_slice(
                    slot->data,
                    slot->start,
                    slot->end,
                    slot->total_len,
                    slot->patterns,
                    slot->pattern_lens,
                    slot->num_patterns,
                    slot->quote_mode,
                    slot->collect_newlines,
                    slot->collect_newlines ? slot->nl_buf : NULL,
                    slot->collect_newlines ? slot->nl_cap : 0,
                    slot->collect_matches,
                    slot->collect_matches ? slot->mm_buf : NULL,
                    slot->collect_matches ? slot->mm_cap : 0,
                    slot->pat_counts,
                    &slot->res
                );
            } else if (slot->quote_mode == 0) {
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
                jrip_neon_scan_phase2_slice(
                    slot->data,
                    slot->start,
                    slot->end,
                    slot->total_len,
                    slot->pattern,
                    slot->pattern_len,
                    slot->quote_mode,
                    slot->collect_newlines,
                    slot->collect_newlines ? slot->nl_buf : NULL,
                    slot->collect_newlines ? slot->nl_cap : 0,
                    slot->collect_matches,
                    slot->collect_matches ? slot->m_buf : NULL,
                    slot->collect_matches ? slot->m_cap : 0,
                    &slot->res
                );
            }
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

static void jrip_neon_scan_mt_impl(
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
) {
    uint32_t num_threads = jrip_neon_pcore_count();
    if (len < JRIP_MT_MIN_BYTES || num_threads <= 1) {
        if (quote_mode == 0) {
            jrip_neon_scan_phase1(
                data, len, pattern, pattern_len,
                collect_newlines, out_newline_offsets, newline_cap,
                collect_matches, out_match_offsets, match_cap,
                out_res
            );
        } else {
            jrip_neon_scan_phase2(
                data, len, pattern, pattern_len, quote_mode,
                collect_newlines, out_newline_offsets, newline_cap,
                collect_matches, out_match_offsets, match_cap,
                out_res
            );
        }
        return;
    }

    const int do_collect_nl = (collect_newlines != 0 && out_newline_offsets != NULL && newline_cap > 0);
    const int do_collect_m = (collect_matches != 0 && out_match_offsets != NULL && match_cap > 0);

    pthread_once(&g_atfork_once, jrip_mt_register_atfork);
    pthread_mutex_lock(&g_mt_mutex);

    /* Ensure num_threads - 1 persistent worker threads are spawned. */
    uint32_t needed_workers = num_threads - 1;
    while (g_pool_threads < needed_workers) {
        uint32_t idx = g_pool_threads + 1;
        g_slots[idx].worker_idx = idx;
        g_slots[idx].seen_gen = g_generation;
        if (pthread_create(&g_worker_threads[idx], NULL, jrip_mt_worker_main, &g_slots[idx]) != 0) {
            num_threads = g_pool_threads + 1;
            break;
        }
        g_pool_threads++;
    }

    if (num_threads <= 1) {
        pthread_mutex_unlock(&g_mt_mutex);
        if (quote_mode == 0) {
            jrip_neon_scan_phase1(
                data, len, pattern, pattern_len,
                collect_newlines, out_newline_offsets, newline_cap,
                collect_matches, out_match_offsets, match_cap,
                out_res
            );
        } else {
            jrip_neon_scan_phase2(
                data, len, pattern, pattern_len, quote_mode,
                collect_newlines, out_newline_offsets, newline_cap,
                collect_matches, out_match_offsets, match_cap,
                out_res
            );
        }
        return;
    }

    /* Partition [0, len) into T slices (64B-aligned for Phase 1, newline-aligned for Phase 2). */
    size_t bounds[JRIP_MAX_WORKERS + 1];
    bounds[0] = 0;
    bounds[num_threads] = len;
    if (quote_mode == 0) {
        size_t chunk_raw = (len + num_threads - 1) / num_threads;
        size_t chunk_aligned = (chunk_raw + 63u) & ~(size_t)63u;
        if (chunk_aligned == 0) chunk_aligned = 64u;
        for (uint32_t w = 1; w < num_threads; ++w) {
            size_t b = (size_t)w * chunk_aligned;
            bounds[w] = (b > len) ? len : b;
        }
    } else {
        for (uint32_t w = 1; w < num_threads; ++w) {
            size_t target = (len / num_threads) * (size_t)w;
            if (target < bounds[w - 1]) target = bounds[w - 1];
            if (target >= len) {
                bounds[w] = len;
                continue;
            }
            const void *nl = memchr(data + target, '\n', len - target);
            if (nl != NULL) {
                bounds[w] = (size_t)((const uint8_t *)nl - data) + 1u;
            } else {
                bounds[w] = len;
            }
        }
    }

    size_t init_nl_cap = do_collect_nl ? compute_init_mt_cap(newline_cap, num_threads, 8192u) : 0;
    size_t init_m_cap = do_collect_m ? compute_init_mt_cap(match_cap, num_threads, 8192u) : 0;

    for (uint32_t w = 0; w < num_threads; ++w) {
        JripMtSlot *slot = &g_slots[w];
        slot->data = data;
        slot->start = bounds[w];
        slot->end = bounds[w + 1];
        slot->total_len = len;
        slot->pattern = pattern;
        slot->pattern_len = pattern_len;
        slot->quote_mode = quote_mode;
        slot->is_multi = 0u;
        slot->collect_newlines = do_collect_nl ? 1u : 0u;
        slot->collect_matches = do_collect_m ? 1u : 0u;
        memset(&slot->res, 0, sizeof(slot->res));

        if (do_collect_nl) {
            if (ensure_scratch_buf(&slot->nl_buf, &slot->nl_cap, init_nl_cap) != 0) {
                pthread_mutex_unlock(&g_mt_mutex);
                if (quote_mode == 0) {
                    jrip_neon_scan_phase1(data, len, pattern, pattern_len, collect_newlines, out_newline_offsets, newline_cap, collect_matches, out_match_offsets, match_cap, out_res);
                } else {
                    jrip_neon_scan_phase2(data, len, pattern, pattern_len, quote_mode, collect_newlines, out_newline_offsets, newline_cap, collect_matches, out_match_offsets, match_cap, out_res);
                }
                return;
            }
        }
        if (do_collect_m) {
            if (ensure_scratch_buf(&slot->m_buf, &slot->m_cap, init_m_cap) != 0) {
                pthread_mutex_unlock(&g_mt_mutex);
                if (quote_mode == 0) {
                    jrip_neon_scan_phase1(data, len, pattern, pattern_len, collect_newlines, out_newline_offsets, newline_cap, collect_matches, out_match_offsets, match_cap, out_res);
                } else {
                    jrip_neon_scan_phase2(data, len, pattern, pattern_len, quote_mode, collect_newlines, out_newline_offsets, newline_cap, collect_matches, out_match_offsets, match_cap, out_res);
                }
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
        if (quote_mode == 0) {
            jrip_neon_scan_phase1_slice(
                slot0->data, slot0->start, slot0->end, slot0->total_len,
                slot0->pattern, slot0->pattern_len,
                slot0->collect_newlines,
                slot0->collect_newlines ? slot0->nl_buf : NULL,
                slot0->collect_newlines ? slot0->nl_cap : 0,
                slot0->collect_matches,
                slot0->collect_matches ? slot0->m_buf : NULL,
                slot0->collect_matches ? slot0->m_cap : 0,
                &slot0->res
            );
        } else {
            jrip_neon_scan_phase2_slice(
                slot0->data, slot0->start, slot0->end, slot0->total_len,
                slot0->pattern, slot0->pattern_len, slot0->quote_mode,
                slot0->collect_newlines,
                slot0->collect_newlines ? slot0->nl_buf : NULL,
                slot0->collect_newlines ? slot0->nl_cap : 0,
                slot0->collect_matches,
                slot0->collect_matches ? slot0->m_buf : NULL,
                slot0->collect_matches ? slot0->m_cap : 0,
                &slot0->res
            );
        }
    }

    /* Wait for all background workers */
    pthread_mutex_lock(&g_work_mutex);
    while (g_workers_done < g_active_workers) {
        pthread_cond_wait(&g_done_cv, &g_work_mutex);
    }
    pthread_mutex_unlock(&g_work_mutex);

    /* Retry only slices whose local scratch buffer overflowed (capped at remaining caller cap) */
    size_t rem_nl = do_collect_nl ? newline_cap : 0;
    size_t rem_m = do_collect_m ? match_cap : 0;
    for (uint32_t w = 0; w < num_threads; ++w) {
        JripMtSlot *slot = &g_slots[w];
        if (slot->res.truncated) {
            int need_retry = 0;
            size_t want_nl = (size_t)slot->res.newline_count;
            if (want_nl > rem_nl) want_nl = rem_nl;
            size_t want_m = (size_t)slot->res.match_count;
            if (want_m > rem_m) want_m = rem_m;
            if (do_collect_nl && want_nl > slot->nl_cap) {
                if (ensure_scratch_buf(&slot->nl_buf, &slot->nl_cap, want_nl) == 0) {
                    need_retry = 1;
                }
            }
            if (do_collect_m && want_m > slot->m_cap) {
                if (ensure_scratch_buf(&slot->m_buf, &slot->m_cap, want_m) == 0) {
                    need_retry = 1;
                }
            }
            if (need_retry && slot->end > slot->start) {
                if (quote_mode == 0) {
                    jrip_neon_scan_phase1_slice(
                        slot->data, slot->start, slot->end, slot->total_len,
                        slot->pattern, slot->pattern_len,
                        slot->collect_newlines,
                        slot->collect_newlines ? slot->nl_buf : NULL,
                        slot->collect_newlines ? slot->nl_cap : 0,
                        slot->collect_matches,
                        slot->collect_matches ? slot->m_buf : NULL,
                        slot->collect_matches ? slot->m_cap : 0,
                        &slot->res
                    );
                } else {
                    jrip_neon_scan_phase2_slice(
                        slot->data, slot->start, slot->end, slot->total_len,
                        slot->pattern, slot->pattern_len, slot->quote_mode,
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
        }
        if (do_collect_nl) {
            size_t consumed = (size_t)slot->res.newlines_written;
            rem_nl = (consumed < rem_nl) ? (rem_nl - consumed) : 0;
        }
        if (do_collect_m) {
            size_t consumed = (size_t)slot->res.matches_written;
            rem_m = (consumed < rem_m) ? (rem_m - consumed) : 0;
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

    release_oversized_scratch(num_threads);
    pthread_mutex_unlock(&g_mt_mutex);

    out_res->newline_count = total_nl;
    out_res->newlines_written = nl_written;
    out_res->match_count = total_m;
    out_res->matches_written = m_written;
    out_res->truncated = truncated;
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
    jrip_neon_scan_mt_impl(
        data, len, pattern, pattern_len, 0u,
        collect_newlines, out_newline_offsets, newline_cap,
        collect_matches, out_match_offsets, match_cap,
        out_res
    );
}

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
) {
    jrip_neon_scan_mt_impl(
        data, len, pattern, pattern_len, quote_mode,
        collect_newlines, out_newline_offsets, newline_cap,
        collect_matches, out_match_offsets, match_cap,
        out_res
    );
}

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
) {
    uint32_t np = (num_patterns > 32u) ? 32u : num_patterns;
    uint32_t num_threads = jrip_neon_pcore_count();
    if (len < JRIP_MT_MIN_BYTES || num_threads <= 1) {
        jrip_neon_scan_multi(
            data, len, patterns, pattern_lens, np, quote_mode,
            collect_newlines, out_newline_offsets, newline_cap,
            collect_matches, out_matches, match_cap,
            out_pattern_counts, out_res
        );
        return;
    }

    const int do_collect_nl = (collect_newlines != 0 && out_newline_offsets != NULL && newline_cap > 0);
    const int do_collect_m = (collect_matches != 0 && out_matches != NULL && match_cap > 0);

    pthread_once(&g_atfork_once, jrip_mt_register_atfork);
    pthread_mutex_lock(&g_mt_mutex);

    uint32_t needed_workers = num_threads - 1;
    while (g_pool_threads < needed_workers) {
        uint32_t idx = g_pool_threads + 1;
        g_slots[idx].worker_idx = idx;
        g_slots[idx].seen_gen = g_generation;
        if (pthread_create(&g_worker_threads[idx], NULL, jrip_mt_worker_main, &g_slots[idx]) != 0) {
            num_threads = g_pool_threads + 1;
            break;
        }
        g_pool_threads++;
    }

    if (num_threads <= 1) {
        pthread_mutex_unlock(&g_mt_mutex);
        jrip_neon_scan_multi(
            data, len, patterns, pattern_lens, np, quote_mode,
            collect_newlines, out_newline_offsets, newline_cap,
            collect_matches, out_matches, match_cap,
            out_pattern_counts, out_res
        );
        return;
    }

    size_t bounds[JRIP_MAX_WORKERS + 1];
    bounds[0] = 0;
    bounds[num_threads] = len;
    if (quote_mode == 0) {
        size_t chunk_raw = (len + num_threads - 1) / num_threads;
        size_t chunk_aligned = (chunk_raw + 63u) & ~(size_t)63u;
        if (chunk_aligned == 0) chunk_aligned = 64u;
        for (uint32_t w = 1; w < num_threads; ++w) {
            size_t b = (size_t)w * chunk_aligned;
            bounds[w] = (b > len) ? len : b;
        }
    } else {
        for (uint32_t w = 1; w < num_threads; ++w) {
            size_t target = (len / num_threads) * (size_t)w;
            if (target < bounds[w - 1]) target = bounds[w - 1];
            if (target >= len) {
                bounds[w] = len;
                continue;
            }
            const void *nl = memchr(data + target, '\n', len - target);
            bounds[w] = (nl != NULL) ? ((size_t)((const uint8_t *)nl - data) + 1u) : len;
        }
    }

    size_t init_nl_cap = do_collect_nl ? compute_init_mt_cap(newline_cap, num_threads, 8192u) : 0;
    size_t init_mm_cap = do_collect_m ? compute_init_mt_cap(match_cap, num_threads, 8192u) : 0;

    for (uint32_t w = 0; w < num_threads; ++w) {
        JripMtSlot *slot = &g_slots[w];
        slot->data = data;
        slot->start = bounds[w];
        slot->end = bounds[w + 1];
        slot->total_len = len;
        slot->patterns = patterns;
        slot->pattern_lens = pattern_lens;
        slot->num_patterns = np;
        slot->quote_mode = quote_mode;
        slot->is_multi = 1u;
        slot->collect_newlines = do_collect_nl ? 1u : 0u;
        slot->collect_matches = do_collect_m ? 1u : 0u;
        memset(slot->pat_counts, 0, sizeof(slot->pat_counts));
        memset(&slot->res, 0, sizeof(slot->res));

        if (do_collect_nl && ensure_scratch_buf(&slot->nl_buf, &slot->nl_cap, init_nl_cap) != 0) {
            pthread_mutex_unlock(&g_mt_mutex);
            jrip_neon_scan_multi(data, len, patterns, pattern_lens, np, quote_mode, collect_newlines, out_newline_offsets, newline_cap, collect_matches, out_matches, match_cap, out_pattern_counts, out_res);
            return;
        }
        if (do_collect_m && ensure_mm_buf(&slot->mm_buf, &slot->mm_cap, init_mm_cap) != 0) {
            pthread_mutex_unlock(&g_mt_mutex);
            jrip_neon_scan_multi(data, len, patterns, pattern_lens, np, quote_mode, collect_newlines, out_newline_offsets, newline_cap, collect_matches, out_matches, match_cap, out_pattern_counts, out_res);
            return;
        }
    }
    for (uint32_t w = num_threads; w <= g_pool_threads; ++w) {
        g_slots[w].data = NULL;
        g_slots[w].start = 0;
        g_slots[w].end = 0;
    }

    pthread_mutex_lock(&g_work_mutex);
    g_active_workers = g_pool_threads;
    g_workers_done = 0;
    g_generation++;
    pthread_cond_broadcast(&g_work_cv);
    pthread_mutex_unlock(&g_work_mutex);

    JripMtSlot *slot0 = &g_slots[0];
    if (slot0->end > slot0->start) {
        jrip_neon_scan_multi_slice(
            slot0->data, slot0->start, slot0->end, slot0->total_len,
            slot0->patterns, slot0->pattern_lens, slot0->num_patterns, slot0->quote_mode,
            slot0->collect_newlines,
            slot0->collect_newlines ? slot0->nl_buf : NULL,
            slot0->collect_newlines ? slot0->nl_cap : 0,
            slot0->collect_matches,
            slot0->collect_matches ? slot0->mm_buf : NULL,
            slot0->collect_matches ? slot0->mm_cap : 0,
            slot0->pat_counts,
            &slot0->res
        );
    }

    pthread_mutex_lock(&g_work_mutex);
    while (g_workers_done < g_active_workers) {
        pthread_cond_wait(&g_done_cv, &g_work_mutex);
    }
    pthread_mutex_unlock(&g_work_mutex);

    size_t rem_nl = do_collect_nl ? newline_cap : 0;
    size_t rem_m = do_collect_m ? match_cap : 0;
    for (uint32_t w = 0; w < num_threads; ++w) {
        JripMtSlot *slot = &g_slots[w];
        if (slot->res.truncated) {
            int need_retry = 0;
            size_t want_nl = (size_t)slot->res.newline_count;
            if (want_nl > rem_nl) want_nl = rem_nl;
            size_t want_m = (size_t)slot->res.match_count;
            if (want_m > rem_m) want_m = rem_m;
            if (do_collect_nl && want_nl > slot->nl_cap) {
                if (ensure_scratch_buf(&slot->nl_buf, &slot->nl_cap, want_nl) == 0) need_retry = 1;
            }
            if (do_collect_m && want_m > slot->mm_cap) {
                if (ensure_mm_buf(&slot->mm_buf, &slot->mm_cap, want_m) == 0) need_retry = 1;
            }
            if (need_retry && slot->end > slot->start) {
                jrip_neon_scan_multi_slice(
                    slot->data, slot->start, slot->end, slot->total_len,
                    slot->patterns, slot->pattern_lens, slot->num_patterns, slot->quote_mode,
                    slot->collect_newlines,
                    slot->collect_newlines ? slot->nl_buf : NULL,
                    slot->collect_newlines ? slot->nl_cap : 0,
                    slot->collect_matches,
                    slot->collect_matches ? slot->mm_buf : NULL,
                    slot->collect_matches ? slot->mm_cap : 0,
                    slot->pat_counts,
                    &slot->res
                );
            }
        }
        if (do_collect_nl) {
            size_t consumed = (size_t)slot->res.newlines_written;
            rem_nl = (consumed < rem_nl) ? (rem_nl - consumed) : 0;
        }
        if (do_collect_m) {
            size_t consumed = (size_t)slot->res.matches_written;
            rem_m = (consumed < rem_m) ? (rem_m - consumed) : 0;
        }
    }

    if (out_pattern_counts != NULL) {
        memset(out_pattern_counts, 0, np * sizeof(uint64_t));
    }
    uint64_t total_nl = 0, nl_written = 0, total_m = 0, m_written = 0;
    uint32_t truncated = 0;
    for (uint32_t w = 0; w < num_threads; ++w) {
        const JripMtSlot *slot = &g_slots[w];
        total_nl += slot->res.newline_count;
        total_m += slot->res.match_count;
        if (slot->res.truncated) truncated = 1;
        if (out_pattern_counts != NULL) {
            for (uint32_t p = 0; p < np; ++p) {
                out_pattern_counts[p] += slot->pat_counts[p];
            }
        }
        if (do_collect_nl && slot->res.newlines_written > 0) {
            size_t avail = (nl_written < newline_cap) ? (newline_cap - (size_t)nl_written) : 0;
            size_t to_copy = (size_t)slot->res.newlines_written;
            if (to_copy > avail) { to_copy = avail; truncated = 1; }
            if (to_copy > 0) {
                memcpy(out_newline_offsets + nl_written, slot->nl_buf, to_copy * sizeof(uint64_t));
                nl_written += (uint64_t)to_copy;
            }
        }
        if (do_collect_m && slot->res.matches_written > 0) {
            size_t avail = (m_written < match_cap) ? (match_cap - (size_t)m_written) : 0;
            size_t to_copy = (size_t)slot->res.matches_written;
            if (to_copy > avail) { to_copy = avail; truncated = 1; }
            if (to_copy > 0) {
                memcpy(out_matches + m_written, slot->mm_buf, to_copy * sizeof(jrip_multi_match_t));
                m_written += (uint64_t)to_copy;
            }
        }
    }

    release_oversized_scratch(num_threads);
    pthread_mutex_unlock(&g_mt_mutex);

    out_res->newline_count = total_nl;
    out_res->newlines_written = nl_written;
    out_res->match_count = total_m;
    out_res->matches_written = m_written;
    out_res->truncated = truncated;
}

/* ---- Stage 1 simdjson-compatible Structural Indexer (vqtbl1q_u8 + PMULL) ---- */

static __attribute__((noinline, cold)) void jrip_stage1_scalar_range(
    const uint8_t *data,
    size_t start,
    size_t end,
    uint32_t include_scalars,
    uint32_t do_collect_s,
    uint64_t *out_structural_offsets,
    size_t structural_cap,
    uint32_t do_collect_nl,
    uint64_t *out_newline_offsets,
    size_t newline_cap,
    uint64_t *in_quote_io,
    uint64_t *prev_escaped_io,
    uint64_t *prev_was_delim_io,
    uint64_t *nl_count_io,
    uint64_t *nl_written_io,
    uint64_t *s_count_io,
    uint64_t *s_written_io,
    uint32_t *truncated_io
) {
    uint64_t in_q = *in_quote_io;
    uint64_t odd_bs = *prev_escaped_io;
    uint64_t prev_delim = *prev_was_delim_io;

    for (size_t i = start; i < end; ++i) {
        const uint8_t b = data[i];
        const uint64_t pre_in_q = in_q;

        if (b == '\n') {
            if (do_collect_nl) {
                if (*nl_written_io < newline_cap) {
                    out_newline_offsets[(*nl_written_io)++] = (uint64_t)i;
                } else {
                    *truncated_io = 1;
                }
            }
            (*nl_count_io)++;
            if (do_collect_s) {
                if (*s_written_io < structural_cap) {
                    out_structural_offsets[(*s_written_io)++] = (uint64_t)i;
                } else {
                    *truncated_io = 1;
                }
            }
            (*s_count_io)++;
            in_q = 0;
            odd_bs = 0;
            prev_delim = 1;
            continue;
        }

        const bool is_op = (b == '{' || b == '}' || b == '[' || b == ']' || b == ':' || b == ',');
        const bool is_ws = (b == ' ' || b == '\t' || b == '\r');
        const bool is_open_q = (pre_in_q == 0 && b == '"');
        const bool is_scalar_start = (include_scalars != 0) && (pre_in_q == 0) && (prev_delim != 0) &&
                                     !is_op && !is_ws && (b != '"');

        if ((pre_in_q == 0 && is_op) || is_open_q || is_scalar_start) {
            if (do_collect_s) {
                if (*s_written_io < structural_cap) {
                    out_structural_offsets[(*s_written_io)++] = (uint64_t)i;
                } else {
                    *truncated_io = 1;
                }
            }
            (*s_count_io)++;
        }

        prev_delim = ((pre_in_q == 0) && (is_op || is_ws)) ? 1ULL : 0ULL;

        if (b == '\\') {
            odd_bs = (in_q != 0) ? (odd_bs ^ 1ULL) : 0ULL;
        } else if (b == '"') {
            if (odd_bs == 0) in_q ^= 1ULL;
            odd_bs = 0;
        } else {
            odd_bs = 0;
        }
    }

    *in_quote_io = in_q;
    *prev_escaped_io = odd_bs;
    *prev_was_delim_io = prev_delim;
}

static void jrip_neon_index_stage1_slice(
    const uint8_t *data,
    size_t start,
    size_t end,
    uint32_t include_scalars,
    uint32_t collect_offsets,
    uint64_t *out_structural_offsets,
    size_t structural_cap,
    uint64_t *out_newline_offsets,
    size_t newline_cap,
    jrip_stage1_result_t *out_res
) {
    /*
     * Zero-false-positive simdjson-style byte classifier via two 16B vqtbl1q_u8 LUTs:
     *   0x01: ' ' (0x20)
     *   0x02: '\t' (0x09), '\n' (0x0A), '\r' (0x0D)
     *   0x04: ',' (0x2C)
     *   0x08: ':' (0x3A)
     *   0x10: '[' (0x5B), ']' (0x5D), '{' (0x7B), '}' (0x7D)
     */
    const uint8x16_t v_lo_cls = vld1q_u8(jrip_stage1_lo_cls);
    const uint8x16_t v_hi_cls = vld1q_u8(jrip_stage1_hi_cls);
    const uint8x16_t v_0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t v_op_bits = vdupq_n_u8(0x1Cu);
    const uint8x16_t v_ws_bits = vdupq_n_u8(0x03u);
    const uint8x16_t v_nl = vdupq_n_u8('\n');
    const uint8x16_t v_q  = vdupq_n_u8('"');
    const uint8x16_t v_bs = vdupq_n_u8('\\');

    const uint32_t do_collect_s = (collect_offsets != 0 && out_structural_offsets != NULL && structural_cap > 0) ? 1u : 0u;
    const uint32_t do_collect_nl = (collect_offsets != 0 && out_newline_offsets != NULL && newline_cap > 0) ? 1u : 0u;

    uint64_t in_quote = 0;
    uint64_t prev_escaped = 0;
    uint64_t prev_was_delim = 1;

    uint64_t nl_count = 0;
    uint64_t nl_written = 0;
    uint64_t s_count = 0;
    uint64_t s_written = 0;
    uint32_t truncated = 0;

    size_t i = start;
    while (i + 64 <= end) {
        uint8x16_t b0 = vld1q_u8(data + i);
        uint8x16_t b1 = vld1q_u8(data + i + 16);
        uint8x16_t b2 = vld1q_u8(data + i + 32);
        uint8x16_t b3 = vld1q_u8(data + i + 48);

        uint8x16_t n0 = vceqq_u8(b0, v_nl);
        uint8x16_t n1 = vceqq_u8(b1, v_nl);
        uint8x16_t n2 = vceqq_u8(b2, v_nl);
        uint8x16_t n3 = vceqq_u8(b3, v_nl);
        uint64_t nl_mask = 0;
        if (vmaxvq_u8(vorrq_u8(vorrq_u8(n0, n1), vorrq_u8(n2, n3))) != 0) {
            nl_mask = neon_movemask_bulk(n0, n1, n2, n3);
        }

        uint8x16_t q0 = vceqq_u8(b0, v_q);
        uint8x16_t q1 = vceqq_u8(b1, v_q);
        uint8x16_t q2 = vceqq_u8(b2, v_q);
        uint8x16_t q3 = vceqq_u8(b3, v_q);
        uint64_t q_mask = 0;
        if (vmaxvq_u8(vorrq_u8(vorrq_u8(q0, q1), vorrq_u8(q2, q3))) != 0) {
            q_mask = neon_movemask_bulk(q0, q1, q2, q3);
        }

        uint8x16_t s0 = vceqq_u8(b0, v_bs);
        uint8x16_t s1 = vceqq_u8(b1, v_bs);
        uint8x16_t s2 = vceqq_u8(b2, v_bs);
        uint8x16_t s3 = vceqq_u8(b3, v_bs);
        uint64_t bs_mask = 0;
        if (vmaxvq_u8(vorrq_u8(vorrq_u8(s0, s1), vorrq_u8(s2, s3))) != 0) {
            bs_mask = neon_movemask_bulk(s0, s1, s2, s3);
        }

        const uint64_t saved_q = in_quote;
        const uint64_t saved_bs = prev_escaped;
        const uint64_t saved_delim = prev_was_delim;

        uint64_t escaped = 0;
        if (bs_mask != 0 || prev_escaped != 0) {
            escaped = find_escaped_64(bs_mask, &prev_escaped);
        }
        const uint64_t unescaped_q = q_mask & ~escaped;
        const uint64_t post_in_quote = prefix_xor_64(unescaped_q) ^ (in_quote ? ~0ULL : 0ULL);

        if (__builtin_expect(((nl_mask & (post_in_quote | escaped)) | (bs_mask & ~post_in_quote)) != 0, 0)) {
            in_quote = saved_q;
            prev_escaped = saved_bs;
            prev_was_delim = saved_delim;
            jrip_stage1_scalar_range(
                data, i, i + 64, include_scalars,
                do_collect_s, out_structural_offsets, structural_cap,
                do_collect_nl, out_newline_offsets, newline_cap,
                &in_quote, &prev_escaped, &prev_was_delim,
                &nl_count, &nl_written, &s_count, &s_written, &truncated
            );
            i += 64;
            continue;
        }

        const uint64_t pre_in_quote = post_in_quote ^ unescaped_q;
        in_quote = (post_in_quote >> 63) & 1ULL;

        /* Skip LUT classification entirely when all 64 bytes are inside string literals (except `\n`). */
        uint64_t struct_mask = nl_mask;
        if ((~pre_in_quote) != 0) {
            uint8x16_t c0 = vandq_u8(vqtbl1q_u8(v_lo_cls, vandq_u8(b0, v_0f)), vqtbl1q_u8(v_hi_cls, vshrq_n_u8(b0, 4)));
            uint8x16_t c1 = vandq_u8(vqtbl1q_u8(v_lo_cls, vandq_u8(b1, v_0f)), vqtbl1q_u8(v_hi_cls, vshrq_n_u8(b1, 4)));
            uint8x16_t c2 = vandq_u8(vqtbl1q_u8(v_lo_cls, vandq_u8(b2, v_0f)), vqtbl1q_u8(v_hi_cls, vshrq_n_u8(b2, 4)));
            uint8x16_t c3 = vandq_u8(vqtbl1q_u8(v_lo_cls, vandq_u8(b3, v_0f)), vqtbl1q_u8(v_hi_cls, vshrq_n_u8(b3, 4)));

            uint64_t op_mask = neon_movemask_bulk(
                vtstq_u8(c0, v_op_bits),
                vtstq_u8(c1, v_op_bits),
                vtstq_u8(c2, v_op_bits),
                vtstq_u8(c3, v_op_bits)
            );
            struct_mask |= ((op_mask | unescaped_q) & ~pre_in_quote);

            if (include_scalars != 0) {
                uint64_t ws_mask = neon_movemask_bulk(
                    vtstq_u8(c0, v_ws_bits),
                    vtstq_u8(c1, v_ws_bits),
                    vtstq_u8(c2, v_ws_bits),
                    vtstq_u8(c3, v_ws_bits)
                );
                uint64_t delim = (op_mask | ws_mask) & ~pre_in_quote;
                uint64_t follows_delim = (delim << 1) | prev_was_delim;
                uint64_t scalar_bytes = ~(op_mask | ws_mask | unescaped_q | pre_in_quote);
                struct_mask |= (scalar_bytes & follows_delim);
                prev_was_delim = (delim >> 63) & 1ULL;
            }
        } else if (include_scalars != 0) {
            prev_was_delim = 0;
        }

        if (nl_mask != 0) {
            if (!do_collect_nl) {
                nl_count += (uint64_t)__builtin_popcountll(nl_mask);
            } else {
                uint64_t nm = nl_mask;
                nl_count += (uint64_t)__builtin_popcountll(nm);
                while (nm != 0) {
                    unsigned tz = (unsigned)__builtin_ctzll(nm);
                    if (nl_written < newline_cap) {
                        out_newline_offsets[nl_written++] = (uint64_t)(i + tz);
                    } else {
                        truncated = 1;
                    }
                    nm &= (nm - 1);
                }
            }
        }

        if (struct_mask != 0) {
            if (!do_collect_s) {
                s_count += (uint64_t)__builtin_popcountll(struct_mask);
            } else {
                uint64_t sm = struct_mask;
                s_count += (uint64_t)__builtin_popcountll(sm);
                while (sm != 0) {
                    unsigned tz = (unsigned)__builtin_ctzll(sm);
                    if (s_written < structural_cap) {
                        out_structural_offsets[s_written++] = (uint64_t)(i + tz);
                    } else {
                        truncated = 1;
                    }
                    sm &= (sm - 1);
                }
            }
        }

        i += 64;
    }

    if (i < end) {
        jrip_stage1_scalar_range(
            data, i, end, include_scalars,
            do_collect_s, out_structural_offsets, structural_cap,
            do_collect_nl, out_newline_offsets, newline_cap,
            &in_quote, &prev_escaped, &prev_was_delim,
            &nl_count, &nl_written, &s_count, &s_written, &truncated
        );
    }

    out_res->newline_count = nl_count;
    out_res->newlines_written = nl_written;
    out_res->structural_count = s_count;
    out_res->structurals_written = s_written;
    out_res->truncated = truncated;
}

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
) {
    jrip_neon_index_stage1_slice(
        data, 0, len, include_scalars, collect_offsets,
        out_structural_offsets, structural_cap,
        out_newline_offsets, newline_cap,
        out_res
    );
}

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
) {
    uint32_t num_threads = jrip_neon_pcore_count();
    if (len < JRIP_MT_MIN_BYTES || num_threads <= 1) {
        jrip_neon_index_stage1(
            data, len, include_scalars, collect_offsets,
            out_structural_offsets, structural_cap,
            out_newline_offsets, newline_cap,
            out_res
        );
        return;
    }

    const int do_collect_s = (collect_offsets != 0 && out_structural_offsets != NULL && structural_cap > 0);
    const int do_collect_nl = (collect_offsets != 0 && out_newline_offsets != NULL && newline_cap > 0);

    pthread_once(&g_atfork_once, jrip_mt_register_atfork);
    pthread_mutex_lock(&g_mt_mutex);

    uint32_t needed_workers = num_threads - 1;
    while (g_pool_threads < needed_workers) {
        uint32_t idx = g_pool_threads + 1;
        g_slots[idx].worker_idx = idx;
        g_slots[idx].seen_gen = g_generation;
        if (pthread_create(&g_worker_threads[idx], NULL, jrip_mt_worker_main, &g_slots[idx]) != 0) {
            num_threads = g_pool_threads + 1;
            break;
        }
        g_pool_threads++;
    }

    if (num_threads <= 1) {
        pthread_mutex_unlock(&g_mt_mutex);
        jrip_neon_index_stage1(
            data, len, include_scalars, collect_offsets,
            out_structural_offsets, structural_cap,
            out_newline_offsets, newline_cap,
            out_res
        );
        return;
    }

    /* Partition [0, len) on newline boundaries so every worker starts at exact state (0, 0, delim=1). */
    size_t bounds[JRIP_MAX_WORKERS + 1];
    bounds[0] = 0;
    bounds[num_threads] = len;
    for (uint32_t w = 1; w < num_threads; ++w) {
        size_t target = (len / num_threads) * (size_t)w;
        if (target < bounds[w - 1]) target = bounds[w - 1];
        if (target >= len) {
            bounds[w] = len;
            continue;
        }
        const void *nl = memchr(data + target, '\n', len - target);
        bounds[w] = (nl != NULL) ? ((size_t)((const uint8_t *)nl - data) + 1u) : len;
    }

    size_t init_s_cap = do_collect_s ? compute_init_mt_cap(structural_cap, num_threads, 16384u) : 0;
    size_t init_nl_cap = do_collect_nl ? compute_init_mt_cap(newline_cap, num_threads, 8192u) : 0;

    for (uint32_t w = 0; w < num_threads; ++w) {
        JripMtSlot *slot = &g_slots[w];
        slot->data = data;
        slot->start = bounds[w];
        slot->end = bounds[w + 1];
        slot->total_len = len;
        slot->is_multi = 2u;
        slot->collect_matches = include_scalars;
        slot->collect_newlines = (do_collect_s || do_collect_nl) ? 1u : 0u;
        slot->stage1_collect_s = do_collect_s ? 1u : 0u;
        slot->stage1_collect_nl = do_collect_nl ? 1u : 0u;
        memset(&slot->res, 0, sizeof(slot->res));

        if (do_collect_s && ensure_scratch_buf(&slot->m_buf, &slot->m_cap, init_s_cap) != 0) {
            pthread_mutex_unlock(&g_mt_mutex);
            jrip_neon_index_stage1(data, len, include_scalars, collect_offsets, out_structural_offsets, structural_cap, out_newline_offsets, newline_cap, out_res);
            return;
        }
        if (do_collect_nl && ensure_scratch_buf(&slot->nl_buf, &slot->nl_cap, init_nl_cap) != 0) {
            pthread_mutex_unlock(&g_mt_mutex);
            jrip_neon_index_stage1(data, len, include_scalars, collect_offsets, out_structural_offsets, structural_cap, out_newline_offsets, newline_cap, out_res);
            return;
        }
    }
    for (uint32_t w = num_threads; w <= g_pool_threads; ++w) {
        g_slots[w].data = NULL;
        g_slots[w].start = 0;
        g_slots[w].end = 0;
    }

    pthread_mutex_lock(&g_work_mutex);
    g_active_workers = g_pool_threads;
    g_workers_done = 0;
    g_generation++;
    pthread_cond_broadcast(&g_work_cv);
    pthread_mutex_unlock(&g_work_mutex);

    JripMtSlot *slot0 = &g_slots[0];
    if (slot0->end > slot0->start) {
        jrip_stage1_result_t sres;
        jrip_neon_index_stage1_slice(
            slot0->data, slot0->start, slot0->end,
            slot0->collect_matches,
            slot0->collect_newlines,
            do_collect_s ? slot0->m_buf : NULL,
            do_collect_s ? slot0->m_cap : 0,
            do_collect_nl ? slot0->nl_buf : NULL,
            do_collect_nl ? slot0->nl_cap : 0,
            &sres
        );
        slot0->res.newline_count = sres.newline_count;
        slot0->res.newlines_written = sres.newlines_written;
        slot0->res.match_count = sres.structural_count;
        slot0->res.matches_written = sres.structurals_written;
        slot0->res.truncated = sres.truncated;
    }

    pthread_mutex_lock(&g_work_mutex);
    while (g_workers_done < g_active_workers) {
        pthread_cond_wait(&g_done_cv, &g_work_mutex);
    }
    pthread_mutex_unlock(&g_work_mutex);

    size_t rem_s = do_collect_s ? structural_cap : 0;
    size_t rem_nl = do_collect_nl ? newline_cap : 0;
    for (uint32_t w = 0; w < num_threads; ++w) {
        JripMtSlot *slot = &g_slots[w];
        if (slot->res.truncated) {
            int need_retry = 0;
            size_t want_s = (size_t)slot->res.match_count;
            if (want_s > rem_s) want_s = rem_s;
            size_t want_nl = (size_t)slot->res.newline_count;
            if (want_nl > rem_nl) want_nl = rem_nl;
            if (do_collect_s && want_s > slot->m_cap) {
                if (ensure_scratch_buf(&slot->m_buf, &slot->m_cap, want_s) == 0) need_retry = 1;
            }
            if (do_collect_nl && want_nl > slot->nl_cap) {
                if (ensure_scratch_buf(&slot->nl_buf, &slot->nl_cap, want_nl) == 0) need_retry = 1;
            }
            if (need_retry && slot->end > slot->start) {
                jrip_stage1_result_t sres;
                jrip_neon_index_stage1_slice(
                    slot->data, slot->start, slot->end,
                    slot->collect_matches,
                    slot->collect_newlines,
                    do_collect_s ? slot->m_buf : NULL,
                    do_collect_s ? slot->m_cap : 0,
                    do_collect_nl ? slot->nl_buf : NULL,
                    do_collect_nl ? slot->nl_cap : 0,
                    &sres
                );
                slot->res.newline_count = sres.newline_count;
                slot->res.newlines_written = sres.newlines_written;
                slot->res.match_count = sres.structural_count;
                slot->res.matches_written = sres.structurals_written;
                slot->res.truncated = sres.truncated;
            }
        }
        if (do_collect_s) {
            size_t consumed = (size_t)slot->res.matches_written;
            rem_s = (consumed < rem_s) ? (rem_s - consumed) : 0;
        }
        if (do_collect_nl) {
            size_t consumed = (size_t)slot->res.newlines_written;
            rem_nl = (consumed < rem_nl) ? (rem_nl - consumed) : 0;
        }
    }

    uint64_t total_nl = 0, nl_written = 0, total_s = 0, s_written = 0;
    uint32_t truncated = 0;
    for (uint32_t w = 0; w < num_threads; ++w) {
        const JripMtSlot *slot = &g_slots[w];
        total_nl += slot->res.newline_count;
        total_s += slot->res.match_count;
        if (slot->res.truncated) truncated = 1;
        if (do_collect_nl && slot->res.newlines_written > 0) {
            size_t avail = (nl_written < newline_cap) ? (newline_cap - (size_t)nl_written) : 0;
            size_t to_copy = (size_t)slot->res.newlines_written;
            if (to_copy > avail) { to_copy = avail; truncated = 1; }
            if (to_copy > 0) {
                memcpy(out_newline_offsets + nl_written, slot->nl_buf, to_copy * sizeof(uint64_t));
                nl_written += (uint64_t)to_copy;
            }
        }
        if (do_collect_s && slot->res.matches_written > 0) {
            size_t avail = (s_written < structural_cap) ? (structural_cap - (size_t)s_written) : 0;
            size_t to_copy = (size_t)slot->res.matches_written;
            if (to_copy > avail) { to_copy = avail; truncated = 1; }
            if (to_copy > 0) {
                memcpy(out_structural_offsets + s_written, slot->m_buf, to_copy * sizeof(uint64_t));
                s_written += (uint64_t)to_copy;
            }
        }
    }

    release_oversized_scratch(num_threads);
    pthread_mutex_unlock(&g_mt_mutex);

    out_res->newline_count = total_nl;
    out_res->newlines_written = nl_written;
    out_res->structural_count = total_s;
    out_res->structurals_written = s_written;
    out_res->truncated = truncated;
}

void jrip_neon_shutdown(void) {
    pthread_once(&g_atfork_once, jrip_mt_register_atfork);
    pthread_mutex_lock(&g_mt_mutex);
    if (g_pool_threads > 0) {
        pthread_mutex_lock(&g_work_mutex);
        g_shutdown_requested = 1;
        pthread_cond_broadcast(&g_work_cv);
        pthread_mutex_unlock(&g_work_mutex);

        for (uint32_t idx = 1; idx <= g_pool_threads; ++idx) {
            pthread_join(g_worker_threads[idx], NULL);
        }
        g_pool_threads = 0;
        g_active_workers = 0;
        g_workers_done = 0;
        g_shutdown_requested = 0;
    }
    for (uint32_t w = 0; w < JRIP_MAX_WORKERS; ++w) {
        free(g_slots[w].nl_buf);
        free(g_slots[w].m_buf);
        free(g_slots[w].mm_buf);
        g_slots[w].nl_buf = NULL;
        g_slots[w].nl_cap = 0;
        g_slots[w].m_buf = NULL;
        g_slots[w].m_cap = 0;
        g_slots[w].mm_buf = NULL;
        g_slots[w].mm_cap = 0;
        g_slots[w].seen_gen = 0;
    }
    g_generation = 0;
    pthread_mutex_unlock(&g_mt_mutex);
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
) {
    (void)data; (void)len; (void)pattern; (void)pattern_len; (void)quote_mode;
    (void)collect_newlines; (void)out_newline_offsets; (void)newline_cap;
    (void)collect_matches; (void)out_match_offsets; (void)match_cap;
    memset(out_res, 0, sizeof(*out_res));
}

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
) {
    jrip_neon_scan_phase2(
        data, len, pattern, pattern_len, quote_mode,
        collect_newlines, out_newline_offsets, newline_cap,
        collect_matches, out_match_offsets, match_cap,
        out_res
    );
}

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
) {
    (void)data; (void)len; (void)patterns; (void)pattern_lens; (void)num_patterns;
    (void)quote_mode; (void)collect_newlines; (void)out_newline_offsets; (void)newline_cap;
    (void)collect_matches; (void)out_matches; (void)match_cap; (void)out_pattern_counts;
    memset(out_res, 0, sizeof(*out_res));
}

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
) {
    jrip_neon_scan_multi(
        data, len, patterns, pattern_lens, num_patterns, quote_mode,
        collect_newlines, out_newline_offsets, newline_cap,
        collect_matches, out_matches, match_cap,
        out_pattern_counts, out_res
    );
}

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
) {
    (void)data; (void)len; (void)include_scalars; (void)collect_offsets;
    (void)out_structural_offsets; (void)structural_cap;
    (void)out_newline_offsets; (void)newline_cap;
    memset(out_res, 0, sizeof(*out_res));
}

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
) {
    jrip_neon_index_stage1(
        data, len, include_scalars, collect_offsets,
        out_structural_offsets, structural_cap,
        out_newline_offsets, newline_cap,
        out_res
    );
}

void jrip_neon_shutdown(void) {}

#endif
