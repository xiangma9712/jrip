#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE
#define _DARWIN_C_SOURCE

#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "jrip.h"

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            fprintf(stderr, "c_abi_test FAILED at line %d: %s\n", __LINE__, #cond); \
            exit(1);                                                             \
        }                                                                        \
    } while (0)

#if defined(__LP64__)
_Static_assert(sizeof(jrip_scan_options_t) == 40, "jrip_scan_options_t size mismatch");
_Static_assert(offsetof(jrip_scan_options_t, pattern) == 8, "pattern offset mismatch");
_Static_assert(offsetof(jrip_scan_options_t, gpu_threshold_bytes) == 32, "gpu_threshold_bytes offset mismatch");
_Static_assert(sizeof(jrip_scan_stats_t) == 72, "jrip_scan_stats_t size mismatch");
_Static_assert(offsetof(jrip_scan_stats_t, engine_used) == 56, "engine_used offset mismatch");
_Static_assert(sizeof(jrip_multi_match_t) == 16, "jrip_multi_match_t size mismatch");
_Static_assert(offsetof(jrip_multi_match_t, pattern_id) == 8, "pattern_id offset mismatch");
_Static_assert(sizeof(jrip_multi_scan_options_t) == 48, "jrip_multi_scan_options_t size mismatch");
_Static_assert(sizeof(jrip_index_options_t) == 12, "jrip_index_options_t size mismatch");
_Static_assert(sizeof(jrip_index_stats_t) == 56, "jrip_index_stats_t size mismatch");
#endif

typedef struct {
    const uint8_t *data;
    size_t len;
    size_t mapped_len;
    uint64_t expect_nl;
    uint64_t expect_m;
    int test_metal;
    int ok;
} thread_ctx_t;

static void *worker_mt_fn(void *arg) {
    thread_ctx_t *ctx = (thread_ctx_t *)arg;
    const uint8_t *pat = (const uint8_t *)"input_tokens";
    jrip_scan_options_t opts = {
        .engine = JRIP_ENGINE_NEON_MT,
        .quote_mode = JRIP_QUOTE_ANY,
        .pattern = pat,
        .pattern_len = strlen((const char *)pat),
        .collect_newlines = 1,
        .collect_matches = 1,
        .gpu_threshold_bytes = 0,
    };
    uint64_t nl_tiny[16];
    uint64_t m_tiny[16];
    jrip_scan_stats_t st;
    for (int i = 0; i < 4; ++i) {
        opts.engine = (i % 2 == 0) ? JRIP_ENGINE_NEON_MT : JRIP_ENGINE_NEON;
        opts.quote_mode = (i == 3) ? JRIP_QUOTE_OUTSIDE_STR : JRIP_QUOTE_ANY;
        if (jrip_scan_buffer(ctx->data, ctx->len, ctx->mapped_len, &opts, nl_tiny, 16, m_tiny, 16, &st) != JRIP_OK) {
            ctx->ok = 0;
            return NULL;
        }
        if (st.newline_count != ctx->expect_nl || st.truncated != 1u) {
            ctx->ok = 0;
            return NULL;
        }
        if (opts.quote_mode == JRIP_QUOTE_ANY && st.match_count != ctx->expect_m) {
            ctx->ok = 0;
            return NULL;
        }
        if (ctx->test_metal && i == 1) {
            jrip_scan_options_t mopts = opts;
            mopts.engine = JRIP_ENGINE_METAL;
            mopts.quote_mode = JRIP_QUOTE_ANY;
            if (jrip_scan_buffer(ctx->data, ctx->len, ctx->mapped_len, &mopts, nl_tiny, 16, m_tiny, 16, &st) != JRIP_OK) {
                ctx->ok = 0;
                return NULL;
            }
            if (st.newline_count != ctx->expect_nl || st.match_count != ctx->expect_m) {
                ctx->ok = 0;
                return NULL;
            }
        }
    }
    ctx->ok = 1;
    return NULL;
}

static void *worker_metal_evict_fn(void *arg) {
    thread_ctx_t *ctx = (thread_ctx_t *)arg;
    const uint8_t *pat = (const uint8_t *)"input_tokens";
    jrip_scan_options_t opts = {
        .engine = JRIP_ENGINE_METAL,
        .quote_mode = JRIP_QUOTE_ANY,
        .pattern = pat,
        .pattern_len = strlen((const char *)pat),
        .collect_newlines = 0,
        .collect_matches = 0,
        .gpu_threshold_bytes = 0,
    };
    jrip_scan_stats_t st;
    for (int i = 0; i < 6; ++i) {
        if (jrip_scan_buffer(ctx->data, ctx->len, ctx->mapped_len, &opts, NULL, 0, NULL, 0, &st) != JRIP_OK) {
            ctx->ok = 0;
            return NULL;
        }
        if (st.newline_count != ctx->expect_nl || st.match_count != ctx->expect_m) {
            ctx->ok = 0;
            return NULL;
        }
        if (i % 2 == 0) {
            jrip_evict_buffer(ctx->data, ctx->mapped_len);
        } else {
            jrip_metal_clear_cache();
        }
    }
    ctx->ok = 1;
    return NULL;
}

static void *worker_fn(void *arg) {
    thread_ctx_t *ctx = (thread_ctx_t *)arg;
    (void)jrip_metal_available();
    const uint8_t *pat = (const uint8_t *)"input_tokens";
    jrip_scan_options_t opts = {
        .engine = JRIP_ENGINE_AUTO,
        .quote_mode = JRIP_QUOTE_ANY,
        .pattern = pat,
        .pattern_len = strlen((const char *)pat),
        .collect_newlines = 0,
        .collect_matches = 0,
        .gpu_threshold_bytes = 0,
    };
    jrip_scan_stats_t st;
    for (int i = 0; i < 8; ++i) {
        if (jrip_scan_buffer(ctx->data, ctx->len, 0, &opts, NULL, 0, NULL, 0, &st) != JRIP_OK) {
            ctx->ok = 0;
            return NULL;
        }
        if (st.newline_count != 2u || st.match_count != 3u) {
            ctx->ok = 0;
            return NULL;
        }
    }
    ctx->ok = 1;
    return NULL;
}

int main(void) {
    CHECK(strcmp(jrip_version(), "0.2.1") == 0);
    CHECK(jrip_pcore_count() >= 1u);
    CHECK(strcmp(jrip_strerror(JRIP_OK), "ok") == 0);
    CHECK(strcmp(jrip_strerror(JRIP_ERR_INVALID_ARG), "invalid argument") == 0);
    int metal_ok = jrip_metal_available();
    CHECK(metal_ok == 0 || metal_ok == 1);
    CHECK(jrip_metal_device_name() != NULL);

    const char *sample =
        "{\"tool\":\"Read\",\"usage\":{\"input_tokens\":100},\"text\":\"fake \\\"input_tokens\\\" sk-proj-SECRET1234\"}\n"
        "{\"tool\":\"Edit\",\"is_error\":true,\"usage\":{\"input_tokens\":250},\"k\":\"ghp_FAKE000000000000\"}\n";
    const size_t len = strlen(sample);

    /* 1. Phase 1 single-pattern scan + truncation check */
    {
        const uint8_t *pat = (const uint8_t *)"input_tokens";
        jrip_scan_options_t opts = {
            .engine = JRIP_ENGINE_AUTO,
            .quote_mode = JRIP_QUOTE_ANY,
            .pattern = pat,
            .pattern_len = strlen((const char *)pat),
            .collect_newlines = 1,
            .collect_matches = 1,
            .gpu_threshold_bytes = 0,
        };
        uint64_t nl[8];
        uint64_t m[8];
        jrip_scan_stats_t st;
        CHECK(jrip_scan_buffer((const uint8_t *)sample, len, 0, &opts, nl, 8, m, 8, &st) == JRIP_OK);
        CHECK(st.newline_count == 2u);
        CHECK(st.match_count == 3u);
        CHECK(st.newlines_written == 2u);
        CHECK(st.matches_written == 3u);
        CHECK(st.truncated == 0u);

        /* Truncated output buffer must set truncated flag while keeping exact counts */
        uint64_t m_tiny[1];
        CHECK(jrip_scan_buffer((const uint8_t *)sample, len, 0, &opts, nl, 8, m_tiny, 1, &st) == JRIP_OK);
        CHECK(st.match_count == 3u);
        CHECK(st.matches_written == 1u);
        CHECK(st.truncated == 1u);

        /* Invalid / NULL argument validation */
        CHECK(jrip_scan_buffer((const uint8_t *)sample, len, 0, NULL, NULL, 0, NULL, 0, &st) == JRIP_ERR_INVALID_ARG);
        CHECK(jrip_scan_buffer(NULL, 10, 0, &opts, NULL, 0, NULL, 0, &st) == JRIP_ERR_INVALID_ARG);
        CHECK(jrip_scan_buffer((const uint8_t *)sample, len, 0, &opts, NULL, 4, NULL, 0, &st) == JRIP_ERR_INVALID_ARG);
        CHECK(jrip_scan_buffer((const uint8_t *)sample, len, 0, &opts, NULL, 0, NULL, 4, &st) == JRIP_ERR_INVALID_ARG);

        jrip_scan_options_t bad_opts = opts;
        bad_opts.engine = 99u;
        CHECK(jrip_scan_buffer((const uint8_t *)sample, len, 0, &bad_opts, NULL, 0, NULL, 0, &st) == JRIP_ERR_INVALID_ARG);
        bad_opts = opts;
        bad_opts.pattern = NULL;
        bad_opts.pattern_len = 5;
        CHECK(jrip_scan_buffer((const uint8_t *)sample, len, 0, &bad_opts, NULL, 0, NULL, 0, &st) == JRIP_ERR_INVALID_ARG);

        /* jrip_scan_file on a temp file */
        char tmp_path[] = "/tmp/jrip_c_abi_test_XXXXXX";
        int fd = mkstemp(tmp_path);
        CHECK(fd >= 0);
        ssize_t w = write(fd, sample, len);
        CHECK(w == (ssize_t)len);
        close(fd);
        CHECK(jrip_scan_file(tmp_path, 0, &opts, nl, 8, m, 8, &st) == JRIP_OK);
        CHECK(st.newline_count == 2u && st.match_count == 3u);
        unlink(tmp_path);
    }

    /* 2. Phase 2 quote-aware scan (outside & inside strings) */
    {
        const uint8_t *pat = (const uint8_t *)"\"input_tokens\"";
        jrip_scan_options_t opts_out = {
            .engine = JRIP_ENGINE_AUTO,
            .quote_mode = JRIP_QUOTE_OUTSIDE_STR,
            .pattern = pat,
            .pattern_len = strlen((const char *)pat),
            .collect_newlines = 0,
            .collect_matches = 1,
            .gpu_threshold_bytes = 0,
        };
        uint64_t m[8];
        jrip_scan_stats_t st;
        CHECK(jrip_scan_buffer((const uint8_t *)sample, len, 0, &opts_out, NULL, 0, m, 8, &st) == JRIP_OK);
        CHECK(st.match_count == 2u);

        const uint8_t *pat_in = (const uint8_t *)"sk-proj-";
        jrip_scan_options_t opts_in = {
            .engine = JRIP_ENGINE_AUTO,
            .quote_mode = JRIP_QUOTE_INSIDE_STR,
            .pattern = pat_in,
            .pattern_len = strlen((const char *)pat_in),
            .collect_newlines = 0,
            .collect_matches = 1,
            .gpu_threshold_bytes = 0,
        };
        CHECK(jrip_scan_buffer((const uint8_t *)sample, len, 0, &opts_in, NULL, 0, m, 8, &st) == JRIP_OK);
        CHECK(st.match_count == 1u);
    }

    /* 3. Multi-pattern 1-pass scan (Phase 1 & Phase 2 + >32 rejection) */
    {
        const uint8_t *pats[3] = {
            (const uint8_t *)"sk-proj-",
            (const uint8_t *)"ghp_",
            (const uint8_t *)"AKIA",
        };
        const size_t plens[3] = { 8, 4, 4 };
        jrip_multi_scan_options_t opts = {
            .engine = JRIP_ENGINE_AUTO,
            .quote_mode = JRIP_QUOTE_INSIDE_STR,
            .patterns = pats,
            .pattern_lens = plens,
            .num_patterns = 3,
            .collect_newlines = 1,
            .collect_matches = 1,
            .gpu_threshold_bytes = 0,
        };
        uint64_t nl[8];
        jrip_multi_match_t mm[8];
        uint64_t counts[3] = {0, 0, 0};
        jrip_scan_stats_t st;
        CHECK(jrip_scan_multi((const uint8_t *)sample, len, 0, &opts, nl, 8, mm, 8, counts, &st) == JRIP_OK);
        CHECK(st.newline_count == 2u);
        CHECK(st.match_count == 2u);
        CHECK(counts[0] == 1u);
        CHECK(counts[1] == 1u);
        CHECK(counts[2] == 0u);
        CHECK(mm[0].pattern_id == 0u);
        CHECK(mm[1].pattern_id == 1u);

        opts.quote_mode = JRIP_QUOTE_ANY;
        CHECK(jrip_scan_multi((const uint8_t *)sample, len, 0, &opts, nl, 8, mm, 8, counts, &st) == JRIP_OK);
        CHECK(st.match_count == 2u);

        /* Reject >32 patterns using real 33-element arrays (no OOB stack reads) */
        const uint8_t *pats33[33];
        size_t plens33[33];
        for (size_t i = 0; i < 33; ++i) {
            pats33[i] = (const uint8_t *)"sk-proj-";
            plens33[i] = 8;
        }
        jrip_multi_scan_options_t too_many = opts;
        too_many.patterns = pats33;
        too_many.pattern_lens = plens33;
        too_many.num_patterns = 33;
        CHECK(jrip_scan_multi((const uint8_t *)sample, len, 0, &too_many, nl, 8, mm, 8, counts, &st) == JRIP_ERR_INVALID_ARG);
    }

    /* 4. Structural JSONL index (with and without scalar starts) */
    {
        uint64_t s_off[64];
        uint64_t nl_off[8];
        jrip_index_stats_t st_no;
        jrip_index_stats_t st_yes;
        jrip_index_options_t opts_no = {
            .engine = JRIP_ENGINE_AUTO,
            .include_scalars = 0,
            .collect_offsets = 1,
        };
        jrip_index_options_t opts_yes = {
            .engine = JRIP_ENGINE_AUTO,
            .include_scalars = 1,
            .collect_offsets = 1,
        };
        CHECK(jrip_index_structure((const uint8_t *)sample, len, &opts_no, s_off, 64, nl_off, 8, &st_no) == JRIP_OK);
        CHECK(jrip_index_structure((const uint8_t *)sample, len, &opts_yes, s_off, 64, nl_off, 8, &st_yes) == JRIP_OK);
        CHECK(st_no.newline_count == 2u);
        CHECK(st_yes.newline_count == 2u);
        CHECK(st_yes.structural_count == st_no.structural_count + 3u); /* 100, true, 250 */
    }

    /* 5. Zero-copy mmap buffer + explicit eviction + ABA reuse safety */
    if (metal_ok) {
        const size_t mapped_len = 16384u;
        uint8_t *buf = (uint8_t *)mmap(NULL, mapped_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        CHECK(buf != MAP_FAILED);
        memcpy(buf, sample, len);

        const uint8_t *pat = (const uint8_t *)"input_tokens";
        jrip_scan_options_t opts = {
            .engine = JRIP_ENGINE_METAL,
            .quote_mode = JRIP_QUOTE_ANY,
            .pattern = pat,
            .pattern_len = strlen((const char *)pat),
            .collect_newlines = 0,
            .collect_matches = 0,
            .gpu_threshold_bytes = 0,
        };
        jrip_scan_stats_t st;
        CHECK(jrip_scan_buffer(buf, len, mapped_len, &opts, NULL, 0, NULL, 0, &st) == JRIP_OK);
        CHECK(st.newline_count == 2u && st.match_count == 3u);
        CHECK(st.used_zero_copy == 1u);

        jrip_evict_buffer(buf, mapped_len);
        /* Mutate after evict and re-scan to verify no stale cache entry */
        buf[0] = '\n';
        CHECK(jrip_scan_buffer(buf, len, mapped_len, &opts, NULL, 0, NULL, 0, &st) == JRIP_OK);
        CHECK(st.newline_count == 3u);

        jrip_evict_buffer(buf, mapped_len);
        jrip_metal_clear_cache();
        munmap(buf, mapped_len);
    }

    /* 6. Concurrent multi-threaded C ABI calls */
    {
        pthread_t threads[4];
        thread_ctx_t ctxs[4];
        for (int i = 0; i < 4; ++i) {
            ctxs[i].data = (const uint8_t *)sample;
            ctxs[i].len = len;
            ctxs[i].mapped_len = 0;
            ctxs[i].expect_nl = 2u;
            ctxs[i].expect_m = 3u;
            ctxs[i].test_metal = 0;
            ctxs[i].ok = 0;
            CHECK(pthread_create(&threads[i], NULL, worker_fn, &ctxs[i]) == 0);
        }
        for (int i = 0; i < 4; ++i) {
            CHECK(pthread_join(threads[i], NULL) == 0);
            CHECK(ctxs[i].ok == 1);
        }
    }

    /* 7. Missing edge-case & error-path coverage across all public C ABI functions */
    {
        const uint8_t *pat = (const uint8_t *)"input_tokens";
        jrip_scan_options_t s_opts = {
            .engine = JRIP_ENGINE_AUTO,
            .quote_mode = JRIP_QUOTE_ANY,
            .pattern = pat,
            .pattern_len = strlen((const char *)pat),
            .collect_newlines = 1,
            .collect_matches = 1,
            .gpu_threshold_bytes = 0,
        };
        jrip_scan_stats_t st;
        /* Empty buffer len == 0 */
        CHECK(jrip_scan_buffer(NULL, 0, 0, &s_opts, NULL, 0, NULL, 0, &st) == JRIP_OK);
        CHECK(st.bytes_scanned == 0u && st.newline_count == 0u && st.match_count == 0u);

        /* jrip_scan_file error paths */
        CHECK(jrip_scan_file(NULL, 0, &s_opts, NULL, 0, NULL, 0, &st) == JRIP_ERR_INVALID_ARG);
        CHECK(jrip_scan_file("/tmp/jrip_definitely_nonexistent_file_xyz", 0, &s_opts, NULL, 0, NULL, 0, &st) == JRIP_ERR_IO);
        CHECK(jrip_scan_file("/tmp", 0, &s_opts, NULL, 0, NULL, 0, &st) == JRIP_ERR_INVALID_ARG);
        {
            char long_path[8192];
            memset(long_path, 'a', sizeof(long_path) - 1);
            long_path[sizeof(long_path) - 1] = '\0';
            CHECK(jrip_scan_file(long_path, 0, &s_opts, NULL, 0, NULL, 0, &st) == JRIP_ERR_INVALID_ARG);
        }
        {
            char fifo_path[128];
            snprintf(fifo_path, sizeof(fifo_path), "/tmp/jrip_test_fifo_%ld", (long)getpid());
            unlink(fifo_path);
            if (mkfifo(fifo_path, 0600) == 0) {
                CHECK(jrip_scan_file(fifo_path, 0, &s_opts, NULL, 0, NULL, 0, &st) == JRIP_ERR_INVALID_ARG);
                unlink(fifo_path);
            }
        }

        /* jrip_scan_multi edge/error paths */
        const uint8_t *bad_pats[1] = { NULL };
        size_t bad_lens[1] = { 4 };
        jrip_multi_scan_options_t m_opts = {
            .engine = JRIP_ENGINE_AUTO,
            .quote_mode = JRIP_QUOTE_ANY,
            .patterns = NULL,
            .pattern_lens = NULL,
            .num_patterns = 0,
            .collect_newlines = 1,
            .collect_matches = 1,
            .gpu_threshold_bytes = 0,
        };
        uint64_t nl_arr[4];
        jrip_multi_match_t mm_arr[1];
        CHECK(jrip_scan_multi(NULL, 0, 0, &m_opts, NULL, 0, NULL, 0, NULL, NULL) == JRIP_OK);
        CHECK(jrip_scan_multi((const uint8_t *)sample, len, 0, NULL, NULL, 0, NULL, 0, NULL, &st) == JRIP_ERR_INVALID_ARG);
        CHECK(jrip_scan_multi((const uint8_t *)sample, len, 0, &m_opts, nl_arr, 4, NULL, 0, NULL, &st) == JRIP_OK);
        CHECK(st.newline_count == 2u && st.match_count == 0u);

        m_opts.num_patterns = 1;
        CHECK(jrip_scan_multi((const uint8_t *)sample, len, 0, &m_opts, NULL, 0, NULL, 0, NULL, &st) == JRIP_ERR_INVALID_ARG);
        m_opts.patterns = bad_pats;
        m_opts.pattern_lens = bad_lens;
        CHECK(jrip_scan_multi((const uint8_t *)sample, len, 0, &m_opts, NULL, 0, NULL, 0, NULL, &st) == JRIP_ERR_INVALID_ARG);

        const uint8_t *good_pats[2] = { (const uint8_t *)"input_tokens", (const uint8_t *)"sk-proj-" };
        size_t good_lens[2] = { 12, 8 };
        m_opts.patterns = good_pats;
        m_opts.pattern_lens = good_lens;
        m_opts.num_patterns = 2;
        m_opts.engine = 99u;
        CHECK(jrip_scan_multi((const uint8_t *)sample, len, 0, &m_opts, NULL, 0, NULL, 0, NULL, &st) == JRIP_ERR_INVALID_ARG);
        m_opts.engine = JRIP_ENGINE_AUTO;
        m_opts.quote_mode = 99u;
        CHECK(jrip_scan_multi((const uint8_t *)sample, len, 0, &m_opts, NULL, 0, NULL, 0, NULL, &st) == JRIP_ERR_INVALID_ARG);
        m_opts.quote_mode = JRIP_QUOTE_ANY;
        CHECK(jrip_scan_multi((const uint8_t *)sample, len, 0, &m_opts, NULL, 0, mm_arr, 1, NULL, &st) == JRIP_OK);
        CHECK(st.match_count == 4u && st.matches_written == 1u && st.truncated == 1u);

        /* jrip_index_structure edge/error paths */
        jrip_index_options_t i_opts = { .engine = JRIP_ENGINE_AUTO, .include_scalars = 1, .collect_offsets = 1 };
        jrip_index_stats_t ist;
        uint64_t s_tiny[2];
        CHECK(jrip_index_structure(NULL, 0, &i_opts, NULL, 0, NULL, 0, &ist) == JRIP_OK);
        CHECK(ist.bytes_scanned == 0u && ist.structural_count == 0u);
        CHECK(jrip_index_structure((const uint8_t *)sample, len, NULL, NULL, 0, NULL, 0, &ist) == JRIP_ERR_INVALID_ARG);
        CHECK(jrip_index_structure(NULL, 10, &i_opts, NULL, 0, NULL, 0, &ist) == JRIP_ERR_INVALID_ARG);
        i_opts.engine = 99u;
        CHECK(jrip_index_structure((const uint8_t *)sample, len, &i_opts, NULL, 0, NULL, 0, &ist) == JRIP_ERR_INVALID_ARG);
        i_opts.engine = JRIP_ENGINE_AUTO;
        CHECK(jrip_index_structure((const uint8_t *)sample, len, &i_opts, s_tiny, 2, NULL, 0, &ist) == JRIP_OK);
        CHECK(ist.structurals_written == 2u && ist.truncated == 1u);
    }

    /* 8. >= 1.125 MiB MT + 64B NEON + Metal + concurrent cache eviction stress test (for ASan/UBSan/TSan) */
    {
        const size_t mapped_len = 1152u * 1024u; /* multiple of 16 KiB, > 512 KiB JRIP_MT_MIN_BYTES */
        uint8_t *big = (uint8_t *)mmap(NULL, mapped_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        CHECK(big != MAP_FAILED);

        size_t pos = 0;
        uint64_t reps = 0;
        while (pos + len <= mapped_len) {
            memcpy(big + pos, sample, len);
            pos += len;
            reps++;
        }
        const size_t big_len = pos;
        const uint64_t expect_nl = reps * 2u;
        const uint64_t expect_m = reps * 3u;

        const uint8_t *pat = (const uint8_t *)"input_tokens";
        jrip_scan_options_t s_opts = {
            .engine = JRIP_ENGINE_NEON_MT,
            .quote_mode = JRIP_QUOTE_ANY,
            .pattern = pat,
            .pattern_len = strlen((const char *)pat),
            .collect_newlines = 1,
            .collect_matches = 1,
            .gpu_threshold_bytes = 0,
        };
        uint64_t nl_tiny[16];
        uint64_t m_tiny[16];
        jrip_scan_stats_t st;

        /* Phase 1 & Phase 2 (outside/inside) with NEON_MT and truncated caps */
        CHECK(jrip_scan_buffer(big, big_len, mapped_len, &s_opts, nl_tiny, 16, m_tiny, 16, &st) == JRIP_OK);
        CHECK(st.newline_count == expect_nl && st.match_count == expect_m && st.truncated == 1u);

        const uint8_t *qpat = (const uint8_t *)"\"input_tokens\"";
        s_opts.pattern = qpat;
        s_opts.pattern_len = strlen((const char *)qpat);
        s_opts.quote_mode = JRIP_QUOTE_OUTSIDE_STR;
        CHECK(jrip_scan_buffer(big, big_len, mapped_len, &s_opts, nl_tiny, 16, m_tiny, 16, &st) == JRIP_OK);
        CHECK(st.newline_count == expect_nl && st.match_count == reps * 2u && st.truncated == 1u);

        const uint8_t *in_pat = (const uint8_t *)"sk-proj-";
        s_opts.pattern = in_pat;
        s_opts.pattern_len = strlen((const char *)in_pat);
        s_opts.quote_mode = JRIP_QUOTE_INSIDE_STR;
        CHECK(jrip_scan_buffer(big, big_len, mapped_len, &s_opts, nl_tiny, 16, m_tiny, 16, &st) == JRIP_OK);
        CHECK(st.newline_count == expect_nl && st.match_count == reps && st.truncated == 1u);

        /* Multi-pattern NEON_MT (Phase 1 & Phase 2) + Metal */
        const uint8_t *pats[2] = { (const uint8_t *)"sk-proj-", (const uint8_t *)"ghp_" };
        const size_t plens[2] = { 8, 4 };
        uint64_t counts[2] = { 0, 0 };
        jrip_multi_match_t mm_tiny[16];
        jrip_multi_scan_options_t m_opts = {
            .engine = JRIP_ENGINE_NEON_MT,
            .quote_mode = JRIP_QUOTE_INSIDE_STR,
            .patterns = pats,
            .pattern_lens = plens,
            .num_patterns = 2,
            .collect_newlines = 1,
            .collect_matches = 1,
            .gpu_threshold_bytes = 0,
        };
        CHECK(jrip_scan_multi(big, big_len, mapped_len, &m_opts, nl_tiny, 16, mm_tiny, 16, counts, &st) == JRIP_OK);
        CHECK(st.newline_count == expect_nl && counts[0] == reps && counts[1] == reps && st.truncated == 1u);

        m_opts.quote_mode = JRIP_QUOTE_ANY;
        CHECK(jrip_scan_multi(big, big_len, mapped_len, &m_opts, nl_tiny, 16, mm_tiny, 16, counts, &st) == JRIP_OK);
        CHECK(st.newline_count == expect_nl && counts[0] == reps && counts[1] == reps && st.truncated == 1u);

        if (metal_ok) {
            m_opts.engine = JRIP_ENGINE_METAL;
            CHECK(jrip_scan_multi(big, big_len, mapped_len, &m_opts, nl_tiny, 16, mm_tiny, 16, counts, &st) == JRIP_OK);
            CHECK(st.newline_count == expect_nl && counts[0] == reps && counts[1] == reps);
        }

        /* Stage 1 NEON_MT with & without newline buffer + truncation */
        jrip_index_options_t i_opts = { .engine = JRIP_ENGINE_NEON_MT, .include_scalars = 1, .collect_offsets = 1 };
        jrip_index_stats_t ist;
        uint64_t s_tiny[16];
        CHECK(jrip_index_structure(big, big_len, &i_opts, s_tiny, 16, NULL, 0, &ist) == JRIP_OK);
        CHECK(ist.newline_count == expect_nl && ist.structurals_written == 16u && ist.truncated == 1u);
        CHECK(jrip_index_structure(big, big_len, &i_opts, s_tiny, 16, nl_tiny, 16, &ist) == JRIP_OK);
        CHECK(ist.newline_count == expect_nl && ist.newlines_written == 16u && ist.truncated == 1u);

        /* 4-thread concurrent NEON_MT + Metal + cache eviction stress */
        pthread_t threads[4];
        thread_ctx_t ctxs[4];
        for (int i = 0; i < 4; ++i) {
            ctxs[i].data = big;
            ctxs[i].len = big_len;
            ctxs[i].mapped_len = mapped_len;
            ctxs[i].expect_nl = expect_nl;
            ctxs[i].expect_m = expect_m;
            ctxs[i].test_metal = metal_ok;
            ctxs[i].ok = 0;
            void *(*fn)(void *) = (metal_ok && i >= 2) ? worker_metal_evict_fn : worker_mt_fn;
            CHECK(pthread_create(&threads[i], NULL, fn, &ctxs[i]) == 0);
        }
        for (int i = 0; i < 4; ++i) {
            CHECK(pthread_join(threads[i], NULL) == 0);
            CHECK(ctxs[i].ok == 1);
        }

        /* 9. fork() safety after MT worker pool is live (verifies pthread_atfork reset avoids deadlock) */
#if !defined(__SANITIZE_THREAD__) && !(defined(__has_feature) && __has_feature(thread_sanitizer))
        {
            pid_t pid = fork();
            CHECK(pid >= 0);
            if (pid == 0) {
                jrip_scan_options_t fopts = {
                    .engine = JRIP_ENGINE_NEON_MT,
                    .quote_mode = JRIP_QUOTE_ANY,
                    .pattern = (const uint8_t *)"input_tokens",
                    .pattern_len = 12,
                    .collect_newlines = 0,
                    .collect_matches = 0,
                    .gpu_threshold_bytes = 0,
                };
                jrip_scan_stats_t fst;
                int rc = jrip_scan_buffer(big, big_len, mapped_len, &fopts, NULL, 0, NULL, 0, &fst);
                if (rc != JRIP_OK || fst.newline_count != expect_nl || fst.match_count != expect_m) {
                    _exit(1);
                }
                if (jrip_metal_available() != 0) {
                    _exit(2);
                }
                /* Verify Metal pthread_atfork reset lets jrip_shutdown() return cleanly in forked child */
                jrip_shutdown();
                _exit(0);
            }
            int status = 0;
            CHECK(waitpid(pid, &status, 0) == pid);
            CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
        }
#endif

        jrip_evict_buffer(big, mapped_len);
        jrip_metal_clear_cache();

        /* 10. jrip_shutdown() + safe post-shutdown MT & Metal reuse */
        jrip_shutdown();
        jrip_shutdown(); /* idempotent */
        {
            jrip_scan_options_t ropts = {
                .engine = JRIP_ENGINE_NEON_MT,
                .quote_mode = JRIP_QUOTE_ANY,
                .pattern = (const uint8_t *)"input_tokens",
                .pattern_len = 12,
                .collect_newlines = 0,
                .collect_matches = 0,
                .gpu_threshold_bytes = 0,
            };
            jrip_scan_stats_t rst;
            CHECK(jrip_scan_buffer(big, big_len, mapped_len, &ropts, NULL, 0, NULL, 0, &rst) == JRIP_OK);
            CHECK(rst.newline_count == expect_nl && rst.match_count == expect_m);
        }
        /* Reject explicit Metal for jrip_index_structure */
        {
            jrip_index_options_t bad_idx = { .engine = JRIP_ENGINE_METAL, .include_scalars = 0, .collect_offsets = 0 };
            jrip_index_stats_t bist;
            CHECK(jrip_index_structure((const uint8_t *)sample, len, &bad_idx, NULL, 0, NULL, 0, &bist) == JRIP_ERR_UNSUPPORTED);
        }
        jrip_shutdown();
        munmap(big, mapped_len);
    }

    printf("c_abi_test: PASS (version=%s, p_cores=%u, metal=%d, gpu=%s)\n",
           jrip_version(), jrip_pcore_count(), metal_ok, jrip_metal_device_name());
    return 0;
}
