#include <metal_stdlib>
using namespace metal;

struct JripParams {
    uint64_t valid_len;
    uint32_t pattern_len;
    uint32_t collect_newlines;
    uint32_t collect_matches;
    uint32_t newline_cap;
    uint32_t match_cap;
    uint32_t quote_mode;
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
                                if (data[pos + last_off] != last_b ||
                                    (pat_len > 2u && data[pos + (pat_len >> 1u)] != pattern[pat_len >> 1u])) {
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
                        if (data[pos + last_off] != last_b ||
                            data[pos + (pat_len >> 1u)] != pattern[pat_len >> 1u]) {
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
                        if (dst >= sg_nl_base && dst < params.newline_cap) {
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
                        if (dst >= sg_m_base && dst < params.match_cap) {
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

static inline uchar apply_trans(uchar t, uchar s) {
    return (t >> (s * 2u)) & 3u;
}

static inline uchar compose_trans(uchar a, uchar b) {
    uchar r0 = apply_trans(b, apply_trans(a, 0u));
    uchar r1 = apply_trans(b, apply_trans(a, 1u));
    uchar r2 = apply_trans(b, apply_trans(a, 2u));
    uchar r3 = apply_trans(b, apply_trans(a, 3u));
    return r0 | (r1 << 2u) | (r2 << 4u) | (r3 << 6u);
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

    const uint32_t splat_nl = 0x0A0A0A0Au;
    const uint32_t splat_q  = 0x22222222u;
    const uint32_t splat_bs = 0x5C5C5C5Cu;

    uchar s0 = 0u, s1 = 1u, s2 = 2u, s3 = 3u;
    bool collapsed = false;
    uint64_t i = start;

    while (i + 16ul <= end) {
        uint4 vec = *reinterpret_cast<device const uint4 *>(data + i);
        uint32_t sp =
            swar_eq_exact(vec.x, splat_nl) | swar_eq_exact(vec.x, splat_q) | swar_eq_exact(vec.x, splat_bs) |
            swar_eq_exact(vec.y, splat_nl) | swar_eq_exact(vec.y, splat_q) | swar_eq_exact(vec.y, splat_bs) |
            swar_eq_exact(vec.z, splat_nl) | swar_eq_exact(vec.z, splat_q) | swar_eq_exact(vec.z, splat_bs) |
            swar_eq_exact(vec.w, splat_nl) | swar_eq_exact(vec.w, splat_q) | swar_eq_exact(vec.w, splat_bs);
        if (sp == 0u) {
            s0 &= 1u;
            if (!collapsed) {
                s1 &= 1u;
                s2 &= 1u;
                s3 &= 1u;
            }
            i += 16ul;
            continue;
        }
        const uint32_t words[4] = {vec.x, vec.y, vec.z, vec.w};
        for (uint w = 0u; w < 4u; ++w) {
            uint32_t word = words[w];
            for (uint byte_i = 0u; byte_i < 4u; ++byte_i) {
                uchar ch = uchar((word >> (byte_i * 8u)) & 0xFFu);
                s0 = step_quote_state(s0, ch);
                if (!collapsed) {
                    s1 = step_quote_state(s1, ch);
                    s2 = step_quote_state(s2, ch);
                    s3 = step_quote_state(s3, ch);
                    if (s0 == s1 && s1 == s2 && s2 == s3) {
                        collapsed = true;
                    }
                }
            }
        }
        i += 16ul;
    }

    for (; i < end; ++i) {
        uchar ch = data[i];
        s0 = step_quote_state(s0, ch);
        if (!collapsed) {
            s1 = step_quote_state(s1, ch);
            s2 = step_quote_state(s2, ch);
            s3 = step_quote_state(s3, ch);
            if (s0 == s1 && s1 == s2 && s2 == s3) {
                collapsed = true;
            }
        }
    }

    if (collapsed) {
        chunk_transitions[gid] = (s0 & 3u) | ((s0 & 3u) << 2u) | ((s0 & 3u) << 4u) | ((s0 & 3u) << 6u);
    } else {
        chunk_transitions[gid] = (s0 & 3u) | ((s1 & 3u) << 2u) | ((s2 & 3u) << 4u) | ((s3 & 3u) << 6u);
    }
}

/*
 * Phase 2 Prefix Scan Kernel (single threadgroup of 256 threads):
 * Composes 4-state transition bytes across all chunks in O(N/256) parallel steps
 * and emits exact entry state `entry_states[c]` for every 4096B chunk `c`.
 */
kernel void jrip_quote_prefix_scan(
    device const uchar *chunk_transitions [[buffer(0)]],
    constant uint32_t &num_chunks [[buffer(1)]],
    device uchar *entry_states [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup uchar tg_trans[256];
    threadgroup uchar tg_entry[256];

    const uint32_t per = (num_chunks + 255u) >> 8u;
    const uint32_t s = tid * per;
    const uint32_t e = min(s + per, num_chunks);

    uchar acc = 0xE4u; /* identity transition */
    for (uint32_t j = s; j < e; ++j) {
        acc = compose_trans(acc, chunk_transitions[j]);
    }
    tg_trans[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uchar cur = 0u;
        for (uint32_t j = 0u; j < 256u; ++j) {
            tg_entry[j] = cur;
            cur = apply_trans(tg_trans[j], cur);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uchar cur = tg_entry[tid];
    for (uint32_t j = s; j < e; ++j) {
        entry_states[j] = cur;
        cur = apply_trans(chunk_transitions[j], cur);
    }
}

/*
 * Phase 2 Pass 2 Kernel:
 * Each thread processes one 4096B chunk starting from its exact `entry_states[gid]`,
 * skipping 16-byte blocks with no `\n`, `"`, `\`, or `first_b` via SWAR.
 * Caches up to 16 local match offsets per thread to avoid re-scanning low-selectivity chunks.
 */
kernel void jrip_scan_phase2(
    device const uchar *data [[buffer(0)]],
    device const uchar *pattern [[buffer(1)]],
    constant JripParams &params [[buffer(2)]],
    device JripAtomicStats *stats [[buffer(3)]],
    device uint64_t *newline_offsets [[buffer(4)]],
    device uint64_t *match_offsets [[buffer(5)]],
    device const uchar *entry_states [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint64_t chunk_size = 4096ul;
    const uint64_t valid_len = params.valid_len;
    const uint32_t num_chunks = uint32_t((valid_len + chunk_size - 1ul) / chunk_size);
    const uint32_t pat_len = params.pattern_len;

    const uchar first_b = (pat_len > 0u) ? pattern[0] : 0u;
    const uchar last_b  = (pat_len > 0u) ? pattern[pat_len - 1u] : 0u;
    const uint64_t last_off = (pat_len > 0u) ? uint64_t(pat_len - 1u) : 0ul;
    const bool want_inside = (params.quote_mode == 2u);

    const uint32_t splat_nl    = 0x0A0A0A0Au;
    const uint32_t splat_q     = 0x22222222u;
    const uint32_t splat_bs    = 0x5C5C5C5Cu;
    const uint32_t splat_first = uint32_t(first_b) * 0x01010101u;

    uint32_t local_nl = 0u;
    uint32_t local_m = 0u;
    uint16_t fast_m[16];

    const uint64_t chunk_base = uint64_t(gid) * chunk_size;
    const uint64_t chunk_end = (gid < num_chunks) ? min(chunk_base + chunk_size, valid_len) : chunk_base;

    if (gid < num_chunks) {
        uchar st = entry_states[gid];
        uint64_t i = chunk_base;

        while (i + 16ul <= chunk_end) {
            uint4 vec = *reinterpret_cast<device const uint4 *>(data + i);
            uint32_t sp =
                swar_eq_exact(vec.x, splat_nl) | swar_eq_exact(vec.x, splat_q) | swar_eq_exact(vec.x, splat_bs) |
                swar_eq_exact(vec.y, splat_nl) | swar_eq_exact(vec.y, splat_q) | swar_eq_exact(vec.y, splat_bs) |
                swar_eq_exact(vec.z, splat_nl) | swar_eq_exact(vec.z, splat_q) | swar_eq_exact(vec.z, splat_bs) |
                swar_eq_exact(vec.w, splat_nl) | swar_eq_exact(vec.w, splat_q) | swar_eq_exact(vec.w, splat_bs);
            if (pat_len > 0u) {
                sp |= swar_eq_exact(vec.x, splat_first) | swar_eq_exact(vec.y, splat_first) |
                      swar_eq_exact(vec.z, splat_first) | swar_eq_exact(vec.w, splat_first);
            }
            if (sp == 0u) {
                st &= 1u;
                i += 16ul;
                continue;
            }
            const uint32_t words[4] = {vec.x, vec.y, vec.z, vec.w};
            for (uint w = 0u; w < 4u; ++w) {
                uint32_t word = words[w];
                for (uint byte_i = 0u; byte_i < 4u; ++byte_i) {
                    const uint64_t pos = i + uint64_t(w * 4u + byte_i);
                    const uchar ch = uchar((word >> (byte_i * 8u)) & 0xFFu);
                    const bool pre_in_q = ((st & 1u) != 0u);
                    if (ch == '\n') {
                        local_nl++;
                        st = 0u;
                        continue;
                    }
                    if (pat_len > 0u && ch == first_b && (pre_in_q == want_inside) && pos + uint64_t(pat_len) <= valid_len) {
                        bool ok = true;
                        if (pat_len > 1u) {
                            if (data[pos + last_off] != last_b ||
                                data[pos + (pat_len >> 1u)] != pattern[pat_len >> 1u]) {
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
                            if (local_m < 16u) {
                                fast_m[local_m] = uint16_t(pos - chunk_base);
                            }
                            local_m++;
                        }
                    }
                    st = step_quote_state(st, ch);
                }
            }
            i += 16ul;
        }

        for (; i < chunk_end; ++i) {
            const uchar ch = data[i];
            const bool pre_in_q = ((st & 1u) != 0u);
            if (ch == '\n') {
                local_nl++;
                st = 0u;
                continue;
            }
            if (pat_len > 0u && ch == first_b && (pre_in_q == want_inside) && i + uint64_t(pat_len) <= valid_len) {
                bool ok = true;
                if (pat_len > 1u) {
                    if (data[i + last_off] != last_b ||
                        (pat_len > 2u && data[i + (pat_len >> 1u)] != pattern[pat_len >> 1u])) {
                        ok = false;
                    } else {
                        for (uint j = 1u; j + 1u < pat_len; ++j) {
                            if (data[i + j] != pattern[j]) {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
                if (ok) {
                    if (local_m < 16u) {
                        fast_m[local_m] = uint16_t(i - chunk_base);
                    }
                    local_m++;
                }
            }
            st = step_quote_state(st, ch);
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
                for (uint64_t pos = chunk_base; pos < chunk_end; ++pos) {
                    if (data[pos] == '\n') {
                        if (dst >= sg_nl_base && dst < params.newline_cap) {
                            newline_offsets[dst] = pos;
                            written_here++;
                        } else {
                            atomic_store_explicit(&stats->truncated, 1u, memory_order_relaxed);
                        }
                        dst++;
                    }
                }
            }
            uint32_t sg_written = simd_sum(written_here);
            if (sg_written > 0u && simd_is_first()) {
                atomic_fetch_add_explicit(&stats->newlines_written, sg_written, memory_order_relaxed);
            }
        }
    }

    /* ---- SIMD-group aggregated match counting & offset output ---- */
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
            if (local_m > 0u && local_m <= 16u) {
                for (uint32_t r = 0u; r < local_m; ++r) {
                    if (dst >= sg_m_base && dst < params.match_cap) {
                        match_offsets[dst] = chunk_base + uint64_t(fast_m[r]);
                        written_here++;
                    } else {
                        atomic_store_explicit(&stats->truncated, 1u, memory_order_relaxed);
                    }
                    dst++;
                }
            } else if (local_m > 16u) {
                uchar st = entry_states[gid];
                for (uint64_t pos = chunk_base; pos < chunk_end; ++pos) {
                    const uchar ch = data[pos];
                    const bool pre_in_q = ((st & 1u) != 0u);
                    if (ch == '\n') {
                        st = 0u;
                        continue;
                    }
                    if (pat_len > 0u && ch == first_b && (pre_in_q == want_inside) && pos + uint64_t(pat_len) <= valid_len) {
                        bool ok = true;
                        if (pat_len > 1u) {
                            if (data[pos + last_off] != last_b ||
                                data[pos + (pat_len >> 1u)] != pattern[pat_len >> 1u]) {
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
                            if (dst >= sg_m_base && dst < params.match_cap) {
                                match_offsets[dst] = pos;
                                written_here++;
                            } else {
                                atomic_store_explicit(&stats->truncated, 1u, memory_order_relaxed);
                            }
                            dst++;
                        }
                    }
                    st = step_quote_state(st, ch);
                }
            }
            uint32_t sg_written = simd_sum(written_here);
            if (sg_written > 0u && simd_is_first()) {
                atomic_fetch_add_explicit(&stats->matches_written, sg_written, memory_order_relaxed);
            }
        }
    }
}

/* ---- Phase 1 Multi-Pattern 1-Pass Scanner (up to 32 patterns) ---- */

struct JripMultiPatTable {
    uint32_t num_patterns;
    uint32_t unique_first_count;
    uint32_t has_len1;
    uint32_t unique_second_count;
    uint32_t unique_first_bytes[8];
    uint32_t unique_second_bytes[8];
    uint32_t offsets[32];
    uint32_t lengths[32];
    uint32_t first_byte_mask[256];
    uchar pat_bytes[2048];
};

struct JripMultiMatch {
    uint64_t offset;
    uint32_t pattern_id;
    uint32_t _pad;
};

struct JripMultiStats {
    atomic_uint newline_count;
    atomic_uint match_count;
    atomic_uint newlines_written;
    atomic_uint matches_written;
    atomic_uint truncated;
    atomic_uint pattern_counts[32];
};

static inline bool multi_match_at(
    device const uchar *data,
    uint64_t valid_len,
    uint64_t pos,
    constant JripMultiPatTable &pats,
    uint p
) {
    uint plen = pats.lengths[p];
    if (plen == 0u || pos + uint64_t(plen) > valid_len) return false;
    uint poff = pats.offsets[p];
    if (plen > 1u) {
        if (data[pos + uint64_t(plen - 1u)] != pats.pat_bytes[poff + plen - 1u] ||
            data[pos + uint64_t(plen >> 1u)] != pats.pat_bytes[poff + (plen >> 1u)]) {
            return false;
        }
        for (uint j = 1u; j + 1u < plen; ++j) {
            if (data[pos + uint64_t(j)] != pats.pat_bytes[poff + j]) {
                return false;
            }
        }
    }
    return true;
}

kernel void jrip_scan_multi_phase1(
    device const uchar *data [[buffer(0)]],
    constant JripMultiPatTable &pats [[buffer(1)]],
    constant JripParams &params [[buffer(2)]],
    device JripMultiStats *stats [[buffer(3)]],
    device uint64_t *newline_offsets [[buffer(4)]],
    device JripMultiMatch *matches [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint sg_idx = gid >> 5u;
    const uint lane = gid & 31u;
    const uint64_t tile_base = uint64_t(sg_idx) * 2048ul;
    const uint64_t valid_len = params.valid_len;
    const uint32_t splat_nl = 0x0A0A0A0Au;
    const uint ufc = pats.unique_first_count;

    uint32_t local_nl = 0u;
    uint32_t nl_bits[4] = {0u, 0u, 0u, 0u};
    uint32_t local_m = 0u;
    uint32_t local_counts[32];
    for (uint p = 0u; p < 32u; ++p) local_counts[p] = 0u;
    uint16_t fast_rel[16];
    uchar fast_pid[16];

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

            if (pats.num_patterns > 0u) {
                uint32_t cmask = 0u;
                if (ufc <= 8u) {
                    uint32_t c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u;
                    for (uint u = 0u; u < ufc; ++u) {
                        uint32_t sp = pats.unique_first_bytes[u] * 0x01010101u;
                        c0 |= swar_eq_exact(vec.x, sp);
                        c1 |= swar_eq_exact(vec.y, sp);
                        c2 |= swar_eq_exact(vec.z, sp);
                        c3 |= swar_eq_exact(vec.w, sp);
                    }
                    if ((c0 | c1 | c2 | c3) != 0u) {
                        uint32_t c_first = pack4_msb(c0) | (pack4_msb(c1) << 4u) |
                                           (pack4_msb(c2) << 8u) | (pack4_msb(c3) << 12u);
                        if (pats.has_len1 == 0u && pats.unique_second_count <= 8u) {
                            uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
                            const uint usc = pats.unique_second_count;
                            for (uint u = 0u; u < usc; ++u) {
                                uint32_t sp2 = pats.unique_second_bytes[u] * 0x01010101u;
                                d0 |= swar_eq_exact(vec.x, sp2);
                                d1 |= swar_eq_exact(vec.y, sp2);
                                d2 |= swar_eq_exact(vec.z, sp2);
                                d3 |= swar_eq_exact(vec.w, sp2);
                            }
                            uint32_t c_second = pack4_msb(d0) | (pack4_msb(d1) << 4u) |
                                                (pack4_msb(d2) << 8u) | (pack4_msb(d3) << 12u);
                            /* Keep bit 15 conservatively so matches starting on byte 15 are verified across 16B boundary. */
                            cmask = c_first & ((c_second >> 1u) | 0x8000u);
                        } else {
                            cmask = c_first;
                        }
                    }
                } else {
                    cmask = 0xFFFFu;
                }

                while (cmask != 0u) {
                    uint b = ctz(cmask);
                    cmask &= (cmask - 1u);
                    uint64_t pos = pos0 + uint64_t(b);
                    uint32_t pm = pats.first_byte_mask[data[pos]];
                    while (pm != 0u) {
                        uint p = ctz(pm);
                        pm &= (pm - 1u);
                        if (multi_match_at(data, valid_len, pos, pats, p)) {
                            local_counts[p]++;
                            if (local_m < 16u) {
                                fast_rel[local_m] = uint16_t(pos - tile_base);
                                fast_pid[local_m] = uchar(p);
                            }
                            local_m++;
                        }
                    }
                }
            }
        } else if (pos0 < valid_len) {
            const uint rem = uint(valid_len - pos0);
            for (uint b = 0u; b < rem; ++b) {
                uint64_t pos = pos0 + uint64_t(b);
                uchar ch = data[pos];
                if (ch == '\n') {
                    local_nl++;
                    if (params.collect_newlines != 0u) {
                        nl_bits[k] |= (1u << b);
                    }
                }
                if (pats.num_patterns > 0u) {
                    uint32_t pm = pats.first_byte_mask[ch];
                    while (pm != 0u) {
                        uint p = ctz(pm);
                        pm &= (pm - 1u);
                        if (multi_match_at(data, valid_len, pos, pats, p)) {
                            local_counts[p]++;
                            if (local_m < 16u) {
                                fast_rel[local_m] = uint16_t(pos - tile_base);
                                fast_pid[local_m] = uchar(p);
                            }
                            local_m++;
                        }
                    }
                }
            }
        }
    }

    /* SIMD-group uniform reduction for per-pattern counts (up to 32x fewer atomics). */
    for (uint p = 0u; p < pats.num_patterns; ++p) {
        uint32_t sg_p = simd_sum(local_counts[p]);
        if (sg_p > 0u && simd_is_first()) {
            atomic_fetch_add_explicit(&stats->pattern_counts[p], sg_p, memory_order_relaxed);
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
                        if (dst >= sg_nl_base && dst < params.newline_cap) {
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

    /* ---- SIMD-group aggregated match counting & offset output ---- */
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
            if (local_m > 0u && local_m <= 16u) {
                for (uint32_t r = 0u; r < local_m; ++r) {
                    if (dst >= sg_m_base && dst < params.match_cap) {
                        matches[dst].offset = tile_base + uint64_t(fast_rel[r]);
                        matches[dst].pattern_id = uint32_t(fast_pid[r]);
                        matches[dst]._pad = 0u;
                        written_here++;
                    } else {
                        atomic_store_explicit(&stats->truncated, 1u, memory_order_relaxed);
                    }
                    dst++;
                }
            } else if (local_m > 16u) {
                for (uint k = 0u; k < 4u; ++k) {
                    const uint64_t pos0 = tile_base + uint64_t(k) * 512ul + uint64_t(lane) * 16ul;
                    if (pos0 >= valid_len) break;
                    const uint rem = (pos0 + 16ul <= valid_len) ? 16u : uint(valid_len - pos0);
                    for (uint b = 0u; b < rem; ++b) {
                        uint64_t pos = pos0 + uint64_t(b);
                        uint32_t pm = pats.first_byte_mask[data[pos]];
                        while (pm != 0u) {
                            uint p = ctz(pm);
                            pm &= (pm - 1u);
                            if (multi_match_at(data, valid_len, pos, pats, p)) {
                                if (dst >= sg_m_base && dst < params.match_cap) {
                                    matches[dst].offset = pos;
                                    matches[dst].pattern_id = p;
                                    matches[dst]._pad = 0u;
                                    written_here++;
                                } else {
                                    atomic_store_explicit(&stats->truncated, 1u, memory_order_relaxed);
                                }
                                dst++;
                            }
                        }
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
