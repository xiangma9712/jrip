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
 * Phase 1 Apple Silicon Metal Compute Kernel:
 * - Each thread processes 64 bytes (`base = gid * 64`) directly from the
 *   zero-copy `mmap` Unified Memory buffer (`MTLResourceStorageModeShared`).
 * - Uses 128-bit coalesced vector loads (`uchar4` / `uint4`) on full 64B blocks.
 * - Uses 32-bit native Apple GPU ALU bitmasks (`nl_lo`, `nl_hi`) + `popcount`/`ctz`.
 * - Aggregates counts per 32-wide Apple GPU SIMD-group via `simd_sum` and
 *   `simd_prefix_exclusive_sum`, reducing global atomic traffic by 32x.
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
    const uint64_t base = uint64_t(gid) * 64ul;
    const uint64_t valid_len = params.valid_len;
    const uint32_t pat_len = params.pattern_len;

    uint32_t nl_lo = 0;
    uint32_t nl_hi = 0;
    uint32_t match_lo = 0;
    uint32_t match_hi = 0;

    if (base < valid_len) {
        const uchar first_b = (pat_len > 0) ? pattern[0] : 0;
        const uchar last_b = (pat_len > 0) ? pattern[pat_len - 1] : 0;
        const uint64_t last_off = (pat_len > 0) ? uint64_t(pat_len - 1) : 0ul;

        if (base + 64ul <= valid_len) {
            /* Fast path: coalesced 16x uchar4 loads for a full 64-byte block. */
            device const uchar4 *vec_ptr = reinterpret_cast<device const uchar4 *>(data + base);
            for (uint w = 0; w < 16; ++w) {
                uchar4 v = vec_ptr[w];
                uint shift_base = (w & 7u) * 4u;

                uint32_t nbits =
                    (uint32_t(v.x == '\n') << (shift_base + 0u)) |
                    (uint32_t(v.y == '\n') << (shift_base + 1u)) |
                    (uint32_t(v.z == '\n') << (shift_base + 2u)) |
                    (uint32_t(v.w == '\n') << (shift_base + 3u));

                if (w < 8) {
                    nl_lo |= nbits;
                } else {
                    nl_hi |= nbits;
                }

                if (pat_len > 0) {
                    uint32_t cbits =
                        (uint32_t(v.x == first_b) << (shift_base + 0u)) |
                        (uint32_t(v.y == first_b) << (shift_base + 1u)) |
                        (uint32_t(v.z == first_b) << (shift_base + 2u)) |
                        (uint32_t(v.w == first_b) << (shift_base + 3u));

                    while (cbits != 0u) {
                        uint bit = ctz(cbits);
                        uint lane = (w < 8) ? bit : (32u + bit);
                        uint64_t pos = base + uint64_t(lane);
                        if (pos + uint64_t(pat_len) <= valid_len) {
                            bool ok = true;
                            if (pat_len > 1) {
                                if (data[pos + last_off] != last_b) {
                                    ok = false;
                                } else {
                                    for (uint k = 1; k + 1 < pat_len; ++k) {
                                        if (data[pos + k] != pattern[k]) {
                                            ok = false;
                                            break;
                                        }
                                    }
                                }
                            }
                            if (ok) {
                                if (lane < 32u) {
                                    match_lo |= (1u << lane);
                                } else {
                                    match_hi |= (1u << (lane - 32u));
                                }
                            }
                        }
                        cbits &= (cbits - 1u);
                    }
                }
            }
        } else {
            /* Tail block (< 64 valid bytes): strictly bounded by valid_len so trailing 16KB page zeros are ignored. */
            const uint rem = uint(valid_len - base);
            for (uint lane = 0; lane < rem; ++lane) {
                const uint64_t pos = base + uint64_t(lane);
                const uchar b = data[pos];
                if (b == '\n') {
                    if (lane < 32u) nl_lo |= (1u << lane);
                    else nl_hi |= (1u << (lane - 32u));
                }
                if (pat_len > 0 && b == first_b && pos + uint64_t(pat_len) <= valid_len) {
                    bool ok = true;
                    if (pat_len > 1) {
                        if (data[pos + last_off] != last_b) {
                            ok = false;
                        } else {
                            for (uint k = 1; k + 1 < pat_len; ++k) {
                                if (data[pos + k] != pattern[k]) {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                    }
                    if (ok) {
                        if (lane < 32u) match_lo |= (1u << lane);
                        else match_hi |= (1u << (lane - 32u));
                    }
                }
            }
        }
    }

    /* ---- SIMD-group aggregated newline counting & offset output ---- */
    const uint32_t local_nl = popcount(nl_lo) + popcount(nl_hi);
    const uint32_t sg_nl_total = simd_sum(local_nl);
    const uint32_t sg_nl_prefix = simd_prefix_exclusive_sum(local_nl);

    uint32_t sg_nl_base = 0;
    if (sg_nl_total > 0u) {
        if (simd_is_first()) {
            sg_nl_base = atomic_fetch_add_explicit(&stats->newline_count, sg_nl_total, memory_order_relaxed);
        }
        sg_nl_base = simd_broadcast_first(sg_nl_base);

        if (params.collect_newlines != 0u && local_nl > 0u) {
            uint32_t dst = sg_nl_base + sg_nl_prefix;
            uint32_t written_here = 0;
            uint32_t bits = nl_lo;
            while (bits != 0u) {
                uint b = ctz(bits);
                if (dst < params.newline_cap) {
                    newline_offsets[dst] = base + uint64_t(b);
                    written_here++;
                } else {
                    atomic_store_explicit(&stats->truncated, 1u, memory_order_relaxed);
                }
                dst++;
                bits &= (bits - 1u);
            }
            bits = nl_hi;
            while (bits != 0u) {
                uint b = ctz(bits);
                if (dst < params.newline_cap) {
                    newline_offsets[dst] = base + 32ul + uint64_t(b);
                    written_here++;
                } else {
                    atomic_store_explicit(&stats->truncated, 1u, memory_order_relaxed);
                }
                dst++;
                bits &= (bits - 1u);
            }
            uint32_t sg_written = simd_sum(written_here);
            if (sg_written > 0u && simd_is_first()) {
                atomic_fetch_add_explicit(&stats->newlines_written, sg_written, memory_order_relaxed);
            }
        }
    }

    /* ---- SIMD-group aggregated pattern match counting & offset output ---- */
    const uint32_t local_m = popcount(match_lo) + popcount(match_hi);
    const uint32_t sg_m_total = simd_sum(local_m);
    const uint32_t sg_m_prefix = simd_prefix_exclusive_sum(local_m);

    uint32_t sg_m_base = 0;
    if (sg_m_total > 0u) {
        if (simd_is_first()) {
            sg_m_base = atomic_fetch_add_explicit(&stats->match_count, sg_m_total, memory_order_relaxed);
        }
        sg_m_base = simd_broadcast_first(sg_m_base);

        if (params.collect_matches != 0u && local_m > 0u) {
            uint32_t dst = sg_m_base + sg_m_prefix;
            uint32_t written_here = 0;
            uint32_t bits = match_lo;
            while (bits != 0u) {
                uint b = ctz(bits);
                if (dst < params.match_cap) {
                    match_offsets[dst] = base + uint64_t(b);
                    written_here++;
                } else {
                    atomic_store_explicit(&stats->truncated, 1u, memory_order_relaxed);
                }
                dst++;
                bits &= (bits - 1u);
            }
            bits = match_hi;
            while (bits != 0u) {
                uint b = ctz(bits);
                if (dst < params.match_cap) {
                    match_offsets[dst] = base + 32ul + uint64_t(b);
                    written_here++;
                } else {
                    atomic_store_explicit(&stats->truncated, 1u, memory_order_relaxed);
                }
                dst++;
                bits &= (bits - 1u);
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
