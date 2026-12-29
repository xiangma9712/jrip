#include <metal_stdlib>
using namespace metal;

struct JripParams {
    uint64_t valid_len;
    uint32_t pattern_len;
    uint32_t collect_newlines;
    uint32_t collect_matches;
    uint32_t newline_cap;
    uint32_t match_cap;
    uint32_t _pad;
};

struct JripAtomicStats {
    atomic_uint newline_count;
    atomic_uint match_count;
    atomic_uint newlines_written;
    atomic_uint matches_written;
    atomic_uint truncated;
};

/*
 * Exact carry-free SWAR byte-equality test across 4 packed bytes in a uint32_t.
 * Returns 0x80 for each matching byte and 0x00 for each non-matching byte.
 */
static inline uint32_t swar_eq_exact(uint32_t w, uint32_t splat) {
    uint32_t x = w ^ splat;
    uint32_t lo = (x & 0x7F7F7F7Fu) + 0x7F7F7F7Fu;
    return ~(lo | x | 0x7F7F7F7Fu);
}

/*
 * Pack the MSBs (bit 7, 15, 23, 31) of an exact SWAR mask into bits 0..3.
 * Carry-free: lower byte sums never exceed 14 < 256.
 */
static inline uint32_t pack4_msb(uint32_t m) {
    return (((m >> 7u) * 0x01020408u) >> 24u) & 0xFu;
}

/*
 * Phase 1 Apple Silicon Metal Compute Kernel (Coalesced uint4 + Exact SWAR):
 * - Each 32-wide SIMD-group scans 2048 bytes across 4 iterations (512B/iter).
 * - Within each iteration, lane `l` loads a 128-bit `uint4` at
 *   `tile_base + k * 512 + l * 16`, keeping memory accesses coalesced across
 *   all 32 threads in the SIMD-group directly on zero-copy Unified Memory.
 * - Counts use exact SWAR + `popcount`, and bitmasks are packed only when needed.
 * - Offset emission keeps `simd_sum(written_here)` outside per-lane value
 *   branches so all 32 lanes execute SIMD-group collectives uniformly.
 */
kernel void jrip_scan_phase1(
    device const uchar *data [[buffer(0)]],
    device const uchar *pattern [[buffer(1)]],
    constant JripParams &params [[buffer(2)]],
    device JripAtomicStats *stats [[buffer(3)]],
    device uint64_t *newline_offsets [[buffer(4)]],
    device uint64_t *match_offsets [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint sg_idx = gid >> 5u;
    const uint lane = gid & 31u;
    const uint64_t tile_base = uint64_t(sg_idx) * 2048ul;
    const uint64_t valid_len = params.valid_len;
    const uint32_t pat_len = params.pattern_len;

    const uchar first_b = (pat_len > 0u) ? pattern[0] : 0u;
    const uchar last_b = (pat_len > 0u) ? pattern[pat_len - 1u] : 0u;
    const uint64_t last_off = (pat_len > 0u) ? uint64_t(pat_len - 1u) : 0ul;

    const uint32_t splat_nl = 0x0A0A0A0Au;
    const uint32_t splat_first = uint32_t(first_b) * 0x01010101u;

    uint32_t local_nl = 0u;
    uint32_t local_m = 0u;
    uint32_t nl_bits[4] = {0u, 0u, 0u, 0u};
    uint32_t m_bits[4] = {0u, 0u, 0u, 0u};

    for (uint k = 0u; k < 4u; ++k) {
        const uint64_t pos0 = tile_base + uint64_t(k) * 512ul + uint64_t(lane) * 16ul;
        if (pos0 + 16ul <= valid_len) {
            uint4 vec = *reinterpret_cast<device const uint4 *>(data + pos0);

            uint32_t n0 = swar_eq_exact(vec.x, splat_nl);
            uint32_t n1 = swar_eq_exact(vec.y, splat_nl);
            uint32_t n2 = swar_eq_exact(vec.z, splat_nl);
            uint32_t n3 = swar_eq_exact(vec.w, splat_nl);

            local_nl += popcount(n0) + popcount(n1) + popcount(n2) + popcount(n3);
            if (params.collect_newlines != 0u && (n0 | n1 | n2 | n3) != 0u) {
                nl_bits[k] = pack4_msb(n0) | (pack4_msb(n1) << 4u) |
                             (pack4_msb(n2) << 8u) | (pack4_msb(n3) << 12u);
            }

            if (pat_len > 0u) {
                uint32_t c0 = swar_eq_exact(vec.x, splat_first);
                uint32_t c1 = swar_eq_exact(vec.y, splat_first);
                uint32_t c2 = swar_eq_exact(vec.z, splat_first);
                uint32_t c3 = swar_eq_exact(vec.w, splat_first);

                if ((c0 | c1 | c2 | c3) != 0u) {
                    uint32_t cmask = pack4_msb(c0) | (pack4_msb(c1) << 4u) |
                                     (pack4_msb(c2) << 8u) | (pack4_msb(c3) << 12u);
                    while (cmask != 0u) {
                        uint b = ctz(cmask);
                        uint64_t pos = pos0 + uint64_t(b);
                        if (pos + uint64_t(pat_len) <= valid_len) {
                            bool ok = true;
                            if (pat_len > 1u) {
                                if (data[pos + last_off] != last_b) {
                                    ok = false;
                                } else {
                                    for (uint j = 1u; j + 1u < pat_len; ++j) {
                                        if (data[pos + j] != pattern[j]) {
                                            ok = false;
                                            break;
                                        }
                                    }
                                }
                            }
                            if (ok) {
                                m_bits[k] |= (1u << b);
                                local_m++;
                            }
                        }
                        cmask &= (cmask - 1u);
                    }
                }
            }
        } else if (pos0 < valid_len) {
            /* Tail block (< 16 valid bytes): strictly bounded by valid_len so trailing 16KB page zeros are ignored. */
            const uint rem = uint(valid_len - pos0);
            for (uint b = 0u; b < rem; ++b) {
                const uint64_t pos = pos0 + uint64_t(b);
                const uchar ch = data[pos];
                if (ch == '\n') {
                    local_nl++;
                    if (params.collect_newlines != 0u) {
                        nl_bits[k] |= (1u << b);
                    }
                }
                if (pat_len > 0u && ch == first_b && pos + uint64_t(pat_len) <= valid_len) {
                    bool ok = true;
                    if (pat_len > 1u) {
                        if (data[pos + last_off] != last_b) {
                            ok = false;
                        } else {
                            for (uint j = 1u; j + 1u < pat_len; ++j) {
                                if (data[pos + j] != pattern[j]) {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                    }
                    if (ok) {
                        m_bits[k] |= (1u << b);
                        local_m++;
                    }
                }
            }
        }
    }

    /* ---- SIMD-group aggregated newline counting & offset output ---- */
    const uint32_t sg_nl_total = simd_sum(local_nl);
    const uint32_t sg_nl_prefix = simd_prefix_exclusive_sum(local_nl);

    uint32_t sg_nl_base = 0u;
    if (sg_nl_total > 0u) {
        if (simd_is_first()) {
            sg_nl_base = atomic_fetch_add_explicit(&stats->newline_count, sg_nl_total, memory_order_relaxed);
        }
        sg_nl_base = simd_broadcast_first(sg_nl_base);

        if (params.collect_newlines != 0u) {
            uint32_t dst = sg_nl_base + sg_nl_prefix;
            uint32_t written_here = 0u;
            if (local_nl > 0u) {
                for (uint k = 0u; k < 4u; ++k) {
                    uint32_t bits = nl_bits[k];
                    const uint64_t base_k = tile_base + uint64_t(k) * 512ul + uint64_t(lane) * 16ul;
                    while (bits != 0u) {
                        uint b = ctz(bits);
                        if (dst < params.newline_cap) {
                            newline_offsets[dst] = base_k + uint64_t(b);
                            written_here++;
                        } else {
                            atomic_store_explicit(&stats->truncated, 1u, memory_order_relaxed);
                        }
                        dst++;
                        bits &= (bits - 1u);
                    }
                }
            }
            uint32_t sg_written = simd_sum(written_here);
            if (sg_written > 0u && simd_is_first()) {
                atomic_fetch_add_explicit(&stats->newlines_written, sg_written, memory_order_relaxed);
            }
        }
    }

    /* ---- SIMD-group aggregated pattern match counting & offset output ---- */
    const uint32_t sg_m_total = simd_sum(local_m);
    const uint32_t sg_m_prefix = simd_prefix_exclusive_sum(local_m);

    uint32_t sg_m_base = 0u;
    if (sg_m_total > 0u) {
        if (simd_is_first()) {
            sg_m_base = atomic_fetch_add_explicit(&stats->match_count, sg_m_total, memory_order_relaxed);
        }
        sg_m_base = simd_broadcast_first(sg_m_base);

        if (params.collect_matches != 0u) {
            uint32_t dst = sg_m_base + sg_m_prefix;
            uint32_t written_here = 0u;
            if (local_m > 0u) {
                for (uint k = 0u; k < 4u; ++k) {
                    uint32_t bits = m_bits[k];
                    const uint64_t base_k = tile_base + uint64_t(k) * 512ul + uint64_t(lane) * 16ul;
                    while (bits != 0u) {
                        uint b = ctz(bits);
                        if (dst < params.match_cap) {
                            match_offsets[dst] = base_k + uint64_t(b);
                            written_here++;
                        } else {
                            atomic_store_explicit(&stats->truncated, 1u, memory_order_relaxed);
                        }
                        dst++;
                        bits &= (bits - 1u);
                    }
                }
            }
            uint32_t sg_written = simd_sum(written_here);
            if (sg_written > 0u && simd_is_first()) {
                atomic_fetch_add_explicit(&stats->matches_written, sg_written, memory_order_relaxed);
            }
        }
    }
}

/*
 * Phase 2 Pass 1 Foundation Kernel:
 * Computes the exact 4-state transition table (packed into 1 byte: 4 x 2-bit exit states)
 * for each 4096-byte chunk in parallel, handling quote parity, backslash runs, and
 * JSONL newline resets.
 *
 * State encoding (2 bits): bit 0 = in_quote, bit 1 = odd_backslash.
 */
static inline uchar step_quote_state(uchar st, uchar b) {
    if (b == '\n') return 0u;
    uchar in_q = st & 1u;
    uchar odd_bs = (st >> 1u) & 1u;
    if (b == '\\') {
        uchar next_bs = (in_q != 0u) ? (odd_bs ^ 1u) : 0u;
        return in_q | (next_bs << 1u);
    }
    if (b == '"') {
        uchar next_q = (odd_bs == 0u) ? (in_q ^ 1u) : in_q;
        return next_q;
    }
    return in_q;
}

kernel void jrip_quote_pass1(
    device const uchar *data [[buffer(0)]],
    constant uint64_t &valid_len [[buffer(1)]],
    device uchar *chunk_transitions [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint64_t chunk_size = 4096ul;
    const uint64_t start = uint64_t(gid) * chunk_size;
    if (start >= valid_len) return;
    const uint64_t end = min(start + chunk_size, valid_len);

    uchar s0 = 0u, s1 = 1u, s2 = 2u, s3 = 3u;
    for (uint64_t i = start; i < end; ++i) {
        uchar b = data[i];
        s0 = step_quote_state(s0, b);
        s1 = step_quote_state(s1, b);
        s2 = step_quote_state(s2, b);
        s3 = step_quote_state(s3, b);
    }
    chunk_transitions[gid] = (s0 & 3u) | ((s1 & 3u) << 2u) | ((s2 & 3u) << 4u) | ((s3 & 3u) << 6u);
}
