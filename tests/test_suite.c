#define _POSIX_C_SOURCE 200809L

#include "mamba.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static uint64_t g_rng = 0x13579BDF2468ACE0ULL;

static double rand_sym(double scale) {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    double u = (double)((x * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0);
    return (2.0 * u - 1.0) * scale;
}

static int tests_run = 0;
static int tests_passed = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "  [FAIL] %s (line %d)\n", (msg), __LINE__); \
        return 0; \
    } \
} while (0)

static void run_test(const char *name, int (*fn)(void)) {
    tests_run++;
    if (fn()) {
        tests_passed++;
        printf("  [PASS] %s\n", name);
    } else {
        printf("  [FAIL] %s\n", name);
    }
}

static int test_blelloch_scan_parity(void) {
    const int lengths[] = {1, 7, 19, 64, 73};
    double max_err = 0.0;

    for (int li = 0; li < 5; ++li) {
        int T = lengths[li];
        double *a = (double *)malloc((size_t)T * sizeof(double));
        double *b = (double *)malloc((size_t)T * sizeof(double));
        double *h_seq = (double *)malloc((size_t)T * sizeof(double));
        double *h_par = (double *)malloc((size_t)T * sizeof(double));
        CHECK(a && b && h_seq && h_par, "malloc failed");

        for (int t = 0; t < T; ++t) {
            a[t] = 0.5 + 0.45 * rand_sym(1.0);
            b[t] = rand_sym(1.0);
        }
        double h = 0.0;
        for (int t = 0; t < T; ++t) {
            h = a[t] * h + b[t];
            h_seq[t] = h;
        }
        CHECK(mamba_associative_scan_f64(a, b, h_par, T) == 0, "scan failed");
        for (int t = 0; t < T; ++t) {
            double e = fabs(h_seq[t] - h_par[t]);
            if (e > max_err) max_err = e;
        }
        free(a); free(b); free(h_seq); free(h_par);
    }
    printf("         (Blelloch scan max_abs_err = %.3e)\n", max_err);
    CHECK(max_err < 1e-12, "Blelloch scan parity error >= 1e-12");
    return 1;
}

static int test_block_parallel_vs_sequential_parity(void) {
    const int T = 29, dm = 8, di = 16, ds = 6, dc = 4;
    mamba_block_t blk;
    CHECK(mamba_block_init(&blk, dm, di, ds, dc, 42) == 0, "init failed");

    double *X = (double *)malloc((size_t)T * (size_t)dm * sizeof(double));
    double *Y_seq = (double *)malloc((size_t)T * (size_t)dm * sizeof(double));
    double *Y_par = (double *)malloc((size_t)T * (size_t)dm * sizeof(double));
    for (int i = 0; i < T * dm; ++i) X[i] = rand_sym(0.8);

    mamba_cache_t c1, c2;
    CHECK(mamba_cache_alloc(&c1, &blk, T) == 0, "cache1 failed");
    CHECK(mamba_cache_alloc(&c2, &blk, T) == 0, "cache2 failed");

    CHECK(mamba_block_forward(&blk, X, T, 0, &c1, Y_seq) == 0, "fwd seq failed");
    CHECK(mamba_block_forward(&blk, X, T, 1, &c2, Y_par) == 0, "fwd par failed");

    double max_err = 0.0;
    for (int i = 0; i < T * dm; ++i) {
        double e = fabs(Y_seq[i] - Y_par[i]);
        if (e > max_err) max_err = e;
    }
    printf("         (S6 parallel vs sequential max_abs_err = %.3e)\n", max_err);

    mamba_cache_free(&c1); mamba_cache_free(&c2);
    mamba_block_free(&blk);
    free(X); free(Y_seq); free(Y_par);
    CHECK(max_err < 1e-12, "S6 parallel vs sequential mismatch");
    return 1;
}

static int test_o1_step_inference_parity(void) {
    const int T = 37, dm = 8, di = 16, ds = 6, dc = 4;
    mamba_block_t blk;
    CHECK(mamba_block_init(&blk, dm, di, ds, dc, 99) == 0, "init failed");

    double *X = (double *)malloc((size_t)T * (size_t)dm * sizeof(double));
    double *Y_full = (double *)malloc((size_t)T * (size_t)dm * sizeof(double));
    double *Y_step = (double *)malloc((size_t)T * (size_t)dm * sizeof(double));
    for (int i = 0; i < T * dm; ++i) X[i] = rand_sym(0.8);

    mamba_cache_t cache;
    mamba_step_state_t st;
    CHECK(mamba_cache_alloc(&cache, &blk, T) == 0, "cache failed");
    CHECK(mamba_step_state_init(&st, &blk) == 0, "step state failed");

    CHECK(mamba_block_forward(&blk, X, T, 0, &cache, Y_full) == 0, "fwd failed");
    for (int t = 0; t < T; ++t) {
        mamba_block_step(&blk, &st, X + (size_t)t * (size_t)dm, Y_step + (size_t)t * (size_t)dm);
    }

    double max_err = 0.0;
    for (int i = 0; i < T * dm; ++i) {
        double e = fabs(Y_full[i] - Y_step[i]);
        if (e > max_err) max_err = e;
    }
    printf("         (O(1) autoregressive step max_abs_err = %.3e, state = %zu B)\n",
           max_err, st.state_bytes);

    mamba_step_state_free(&st);
    mamba_cache_free(&cache);
    mamba_block_free(&blk);
    free(X); free(Y_full); free(Y_step);
    CHECK(max_err < 1e-12, "O(1) step parity mismatch");
    return 1;
}

static double eval_block_scalar_loss(
    const mamba_block_t *blk,
    const double *X,
    const double *W_loss,
    int T,
    mamba_cache_t *c,
    double *Y
) {
    mamba_block_forward(blk, X, T, 0, c, Y);
    double loss = 0.0;
    int n = T * blk->d_model;
    for (int i = 0; i < n; ++i) {
        loss += Y[i] * W_loss[i];
    }
    return loss;
}

static int test_block_finite_diff_grad_check(void) {
    const int T = 7, dm = 4, di = 6, ds = 4, dc = 3;
    const double eps = 3e-5;
    mamba_block_t blk;
    CHECK(mamba_block_init(&blk, dm, di, ds, dc, 2026) == 0, "init failed");

    int n_io = T * dm;
    double *X = (double *)malloc((size_t)n_io * sizeof(double));
    double *Y = (double *)malloc((size_t)n_io * sizeof(double));
    double *dY = (double *)malloc((size_t)n_io * sizeof(double));
    double *dX = (double *)malloc((size_t)n_io * sizeof(double));
    for (int i = 0; i < n_io; ++i) {
        X[i] = rand_sym(0.7);
        dY[i] = rand_sym(0.7);
    }

    mamba_cache_t cache;
    CHECK(mamba_cache_alloc(&cache, &blk, T) == 0, "cache failed");

    mamba_block_zero_grad(&blk);
    CHECK(mamba_block_forward(&blk, X, T, 0, &cache, Y) == 0, "fwd failed");
    CHECK(mamba_block_backward(&blk, &cache, dY, dX) == 0, "bwd failed");

    /* Check EVERY single parameter in blk.params */
    double max_rel_param = 0.0;
    for (size_t i = 0; i < blk.num_params; ++i) {
        double orig = blk.params[i];
        blk.params[i] = orig + eps;
        double lp = eval_block_scalar_loss(&blk, X, dY, T, &cache, Y);
        blk.params[i] = orig - eps;
        double lm = eval_block_scalar_loss(&blk, X, dY, T, &cache, Y);
        blk.params[i] = orig;

        double num = (lp - lm) / (2.0 * eps);
        double ana = blk.grads[i];
        double denom = fabs(num) + fabs(ana) + 1e-5;
        double rel = fabs(num - ana) / denom;
        if (rel > max_rel_param) max_rel_param = rel;
    }

    /* Check EVERY input element in X */
    double max_rel_x = 0.0;
    for (int i = 0; i < n_io; ++i) {
        double orig = X[i];
        X[i] = orig + eps;
        double lp = eval_block_scalar_loss(&blk, X, dY, T, &cache, Y);
        X[i] = orig - eps;
        double lm = eval_block_scalar_loss(&blk, X, dY, T, &cache, Y);
        X[i] = orig;

        double num = (lp - lm) / (2.0 * eps);
        double ana = dX[i];
        double denom = fabs(num) + fabs(ana) + 1e-5;
        double rel = fabs(num - ana) / denom;
        if (rel > max_rel_x) max_rel_x = rel;
    }

    printf("         (S6 Block grad-check across ALL %zu params: max_rel_err=%.3e; dX max_rel_err=%.3e)\n",
           blk.num_params, max_rel_param, max_rel_x);

    mamba_cache_free(&cache);
    mamba_block_free(&blk);
    free(X); free(Y); free(dY); free(dX);
    CHECK(max_rel_param < 1e-6, "S6 parameter grad-check failed");
    CHECK(max_rel_x < 1e-6, "S6 input dX grad-check failed");
    return 1;
}

static int test_lm_end_to_end_grad_check(void) {
    const int V = 6, dm = 4, di = 6, ds = 3, dc = 3, T = 8;
    const double eps = 3e-5;
    mamba_lm_t lm;
    CHECK(mamba_lm_init(&lm, V, dm, di, ds, dc, 777) == 0, "lm init failed");

    int tokens[8] = {1, 4, 2, 5, 0, 3, 5, 5};
    int targets[8] = {-1, -1, -1, 1, -1, -1, 4, 2};

    mamba_lm_zero_grad(&lm);
    mamba_lm_forward_backward(&lm, tokens, targets, T, NULL, NULL);

    /* Save analytical gradients */
    double *ana_blk = (double *)malloc(lm.block.num_params * sizeof(double));
    double *ana_emb = (double *)malloc((size_t)V * (size_t)dm * sizeof(double));
    double *ana_hd = (double *)malloc((size_t)dm * (size_t)V * sizeof(double));
    for (size_t i = 0; i < lm.block.num_params; ++i) ana_blk[i] = lm.block.grads[i];
    for (size_t i = 0; i < (size_t)V * (size_t)dm; ++i) ana_emb[i] = lm.gE_tok[i];
    for (size_t i = 0; i < (size_t)dm * (size_t)V; ++i) ana_hd[i] = lm.gW_head[i];

    double max_rel = 0.0;
    /* Spot-check 24 block params + all embeddings + all head weights */
    for (size_t i = 0; i < lm.block.num_params; i += (lm.block.num_params / 24 + 1)) {
        double orig = lm.block.params[i];
        lm.block.params[i] = orig + eps;
        double lp = mamba_lm_forward_backward(&lm, tokens, targets, T, NULL, NULL);
        lm.block.params[i] = orig - eps;
        double lm_v = mamba_lm_forward_backward(&lm, tokens, targets, T, NULL, NULL);
        lm.block.params[i] = orig;
        double num = (lp - lm_v) / (2.0 * eps);
        double rel = fabs(num - ana_blk[i]) / (fabs(num) + fabs(ana_blk[i]) + 1e-5);
        if (rel > max_rel) max_rel = rel;
    }
    for (size_t i = 0; i < (size_t)V * (size_t)dm; ++i) {
        double orig = lm.E_tok[i];
        lm.E_tok[i] = orig + eps;
        double lp = mamba_lm_forward_backward(&lm, tokens, targets, T, NULL, NULL);
        lm.E_tok[i] = orig - eps;
        double lm_v = mamba_lm_forward_backward(&lm, tokens, targets, T, NULL, NULL);
        lm.E_tok[i] = orig;
        double num = (lp - lm_v) / (2.0 * eps);
        double rel = fabs(num - ana_emb[i]) / (fabs(num) + fabs(ana_emb[i]) + 1e-5);
        if (rel > max_rel) max_rel = rel;
    }
    for (size_t i = 0; i < (size_t)dm * (size_t)V; ++i) {
        double orig = lm.W_head[i];
        lm.W_head[i] = orig + eps;
        double lp = mamba_lm_forward_backward(&lm, tokens, targets, T, NULL, NULL);
        lm.W_head[i] = orig - eps;
        double lm_v = mamba_lm_forward_backward(&lm, tokens, targets, T, NULL, NULL);
        lm.W_head[i] = orig;
        double num = (lp - lm_v) / (2.0 * eps);
        double rel = fabs(num - ana_hd[i]) / (fabs(num) + fabs(ana_hd[i]) + 1e-5);
        if (rel > max_rel) max_rel = rel;
    }

    printf("         (Full Mamba-LM Cross-Entropy grad-check max_rel_err = %.3e)\n", max_rel);
    free(ana_blk); free(ana_emb); free(ana_hd);
    mamba_lm_free(&lm);
    CHECK(max_rel < 1e-6, "Full Mamba-LM grad-check failed");
    return 1;
}

static int test_long_sequence_stability(void) {
    const int T = 512, dm = 8, di = 16, ds = 8, dc = 4;
    mamba_block_t blk;
    CHECK(mamba_block_init(&blk, dm, di, ds, dc, 31415) == 0, "init failed");
    double *X = (double *)malloc((size_t)T * (size_t)dm * sizeof(double));
    double *Y = (double *)malloc((size_t)T * (size_t)dm * sizeof(double));
    for (int i = 0; i < T * dm; ++i) X[i] = rand_sym(1.5);

    mamba_cache_t cache;
    CHECK(mamba_cache_alloc(&cache, &blk, T) == 0, "cache failed");
    CHECK(mamba_block_forward(&blk, X, T, 1, &cache, Y) == 0, "fwd failed");

    for (int i = 0; i < T * dm; ++i) {
        CHECK(isfinite(Y[i]), "Non-finite output in long sequence");
    }
    mamba_cache_free(&cache);
    mamba_block_free(&blk);
    free(X); free(Y);
    return 1;
}

int main(void) {
    printf("=== mamba-ssm-c99 Unit, Parallel Scan & Finite-Difference Grad-Check Suite ===\n");
    run_test("Blelloch Associative Parallel Prefix Scan Parity (T=1,7,19,64,73)", test_blelloch_scan_parity);
    run_test("Mamba S6 Block Parallel Scan vs Sequential Recurrence Parity", test_block_parallel_vs_sequential_parity);
    run_test("O(1)-State Autoregressive Step vs Full-Sequence Forward Parity", test_o1_step_inference_parity);
    run_test("Central Finite-Difference Grad-Check (ALL S6 Block Params + dX)", test_block_finite_diff_grad_check);
    run_test("End-to-End Mamba-LM Cross-Entropy Finite-Difference Grad-Check", test_lm_end_to_end_grad_check);
    run_test("Long-Sequence ZOH Stability (T=512, Parallel Scan, No NaN/Inf)", test_long_sequence_stability);

    printf("Result: %d / %d tests passed.\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
