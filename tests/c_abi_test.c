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
    int ok;
} thread_ctx_t;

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
    CHECK(strcmp(jrip_version(), "0.1.0") == 0);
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
            ctxs[i].ok = 0;
            CHECK(pthread_create(&threads[i], NULL, worker_fn, &ctxs[i]) == 0);
        }
        for (int i = 0; i < 4; ++i) {
            CHECK(pthread_join(threads[i], NULL) == 0);
            CHECK(ctxs[i].ok == 1);
        }
    }

    printf("c_abi_test: PASS (version=%s, p_cores=%u, metal=%d, gpu=%s)\n",
           jrip_version(), jrip_pcore_count(), metal_ok, jrip_metal_device_name());
    return 0;
}
