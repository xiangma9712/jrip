#include "neon_arm64.h"

#include <string.h>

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
    uint64_t nl_count = 0;
    uint64_t nl_written = 0;
    uint64_t m_count = 0;
    uint64_t m_written = 0;
    uint32_t truncated = 0;

    const int do_collect_nl = (collect_newlines != 0 && out_newline_offsets != NULL && newline_cap > 0);
    const int do_collect_m = (collect_matches != 0 && out_match_offsets != NULL && match_cap > 0);
    const uint8x16_t v_nl = vdupq_n_u8('\n');

    size_t i = 0;

    if (pattern_len == 0) {
        /* Fast newline-only path: 64 bytes per iteration with 4-way NEON loads. */
        while (i + 64 <= len) {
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

        while (i + 64 <= len) {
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
            if (pattern_len > 1 && i + 64 + last_off <= len) {
                /* 2-byte SIMD prefilter: match first AND last byte in lockstep */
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
                if (pos + pattern_len <= len) {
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

    /* Scalar tail (< 64 bytes) */
    for (; i < len; i++) {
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
        if (pattern_len > 0 && b == pattern[0] && i + pattern_len <= len) {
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

#else

/* Fallback stub if compiled without aarch64 */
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

#endif
