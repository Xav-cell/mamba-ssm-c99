#define _POSIX_C_SOURCE 200809L

#include "mamba.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static uint64_t g_rng = 0x517CC1B727220A95ULL;

static uint32_t rng_u32(void) {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return (uint32_t)((x * 2685821657736338717ULL) >> 32);
}

static double rng_sym(double scale) {
    return (2.0 * ((double)rng_u32() / 4294967296.0) - 1.0) * scale;
}

/* =========================================================================
 * 1. Selective Copying / Variable-Gap Recall Benchmark
 *    Vocab: 0..5 = payload symbols, 6 = BLANK (noise), 7 = RECALL trigger.
 *    Each sequence has 2 payload symbols placed at random positions within
 *    a length-12 context padded with BLANK noise, followed by 2 RECALL tokens
 *    where the model must emit the 2 payload symbols in exact order!
 * ========================================================================= */

#define SC_NUM_SYMS 6
#define SC_BLANK    6
#define SC_RECALL   7
#define SC_VOCAB    8
#define SC_SEQ_LEN  14
#define SC_COPY_K   2

static void generate_selective_copy_sample(int *tokens, int *targets) {
    for (int t = 0; t < SC_SEQ_LEN; ++t) {
        tokens[t] = SC_BLANK;
        targets[t] = -1;
    }
    /* Choose 2 distinct sorted positions in [0, 9] for signal tokens */
    int p1 = (int)(rng_u32() % 5);           /* [0..4] */
    int p2 = p1 + 1 + (int)(rng_u32() % 5);  /* [p1+1..p1+5] <= 9 */
    int s1 = (int)(rng_u32() % SC_NUM_SYMS);
    int s2 = (int)(rng_u32() % SC_NUM_SYMS);

    tokens[p1] = s1;
    tokens[p2] = s2;
    tokens[SC_SEQ_LEN - 2] = SC_RECALL;
    tokens[SC_SEQ_LEN - 1] = SC_RECALL;
    targets[SC_SEQ_LEN - 2] = s1;
    targets[SC_SEQ_LEN - 1] = s2;
}

static void run_selective_copying_training(void) {
    const int n_train = 160;
    const int n_test = 60;
    const int epochs = 45;
    const int batch_size = 8;

    int train_tok[160][SC_SEQ_LEN], train_tgt[160][SC_SEQ_LEN];
    int test_tok[60][SC_SEQ_LEN], test_tgt[60][SC_SEQ_LEN];
    for (int i = 0; i < n_train; ++i) generate_selective_copy_sample(train_tok[i], train_tgt[i]);
    for (int i = 0; i < n_test; ++i) generate_selective_copy_sample(test_tok[i], test_tgt[i]);

    mamba_lm_t lm;
    if (mamba_lm_init(&lm, SC_VOCAB, 16, 32, 12, 4, 2026) != 0) {
        fprintf(stderr, "Failed to init Mamba LM\n");
        exit(1);
    }

    FILE *csv = fopen("results/selective_copy_train.csv", "w");
    if (!csv) exit(1);
    fprintf(csv, "epoch,train_loss,train_acc,test_loss,test_acc\n");

    printf("=== 1. LIVE SELECTIVE COPYING TRAINING (Mamba-LM, %zu params, %d epochs) ===\n",
           lm.total_params, epochs);
    printf("  %5s | %10s | %9s | %10s | %9s\n",
           "Epoch", "TrainLoss", "TrainAcc", "TestLoss", "TestAcc");
    printf("  -------------------------------------------------------\n");

    double t_start = mamba_now_ms();
    for (int ep = 1; ep <= epochs; ++ep) {
        double lr = (ep <= 30) ? 0.015 : 0.006;
        double tr_loss = 0.0;
        int tr_corr = 0, tr_cnt = 0;

        for (int b0 = 0; b0 < n_train; b0 += batch_size) {
            int b_end = (b0 + batch_size < n_train) ? (b0 + batch_size) : n_train;
            int b_sz = b_end - b0;
            mamba_lm_zero_grad(&lm);
            for (int i = b0; i < b_end; ++i) {
                tr_loss += mamba_lm_forward_backward(&lm, train_tok[i], train_tgt[i],
                                                     SC_SEQ_LEN, &tr_corr, &tr_cnt);
            }
            /* Average batch gradients */
            double inv_b = 1.0 / (double)b_sz;
            for (size_t k = 0; k < lm.block.num_params; ++k) lm.block.grads[k] *= inv_b;
            for (size_t k = 0; k < (size_t)SC_VOCAB * 16u; ++k) lm.gE_tok[k] *= inv_b;
            for (size_t k = 0; k < 16u * (size_t)SC_VOCAB; ++k) lm.gW_head[k] *= inv_b;
            for (size_t k = 0; k < (size_t)SC_VOCAB; ++k) lm.gb_head[k] *= inv_b;
            mamba_lm_adamw_step(&lm, lr, 1e-4, 2.0);
        }

        double te_loss = 0.0;
        int te_corr = 0, te_cnt = 0;
        for (int i = 0; i < n_test; ++i) {
            mamba_lm_zero_grad(&lm);
            te_loss += mamba_lm_forward_backward(&lm, test_tok[i], test_tgt[i],
                                                 SC_SEQ_LEN, &te_corr, &te_cnt);
        }

        double avg_tr_loss = tr_loss / (double)n_train;
        double avg_te_loss = te_loss / (double)n_test;
        double tr_acc = 100.0 * (double)tr_corr / (double)tr_cnt;
        double te_acc = 100.0 * (double)te_corr / (double)te_cnt;

        fprintf(csv, "%d,%.6f,%.2f,%.6f,%.2f\n", ep, avg_tr_loss, tr_acc, avg_te_loss, te_acc);
        if (ep == 1 || ep == 5 || ep == 10 || ep == 20 || ep == 30 || ep == epochs) {
            printf("  %5d | %10.4f | %8.2f%% | %10.4f | %8.2f%%\n",
                   ep, avg_tr_loss, tr_acc, avg_te_loss, te_acc);
        }
    }
    double train_ms = mamba_now_ms() - t_start;
    printf("  Training completed in %.1f ms.\n", train_ms);

    fclose(csv);
    mamba_lm_free(&lm);
}

/* =========================================================================
 * 2. O(N) Mamba S6 (O(1) State) vs O(N^2) Causal Self-Attention Scaling
 * ========================================================================= */

static void run_scaling_benchmark(void) {
    const int seq_lens[] = {64, 256, 512, 1024, 2048, 4096};
    const int num_lens = (int)(sizeof(seq_lens) / sizeof(seq_lens[0]));
    const int dm = 32, di = 64, ds = 16, dc = 4;

    mamba_block_t blk;
    mamba_step_state_t st;
    if (mamba_block_init(&blk, dm, di, ds, dc, 1234) != 0 ||
        mamba_step_state_init(&st, &blk) != 0) {
        fprintf(stderr, "Failed to init Mamba scaling block\n");
        exit(1);
    }

    FILE *csv = fopen("results/mamba_vs_attn.csv", "w");
    if (!csv) exit(1);
    fprintf(csv, "seq_len,mamba_ms,attn_ms,speedup_x,mamba_state_kb,attn_kv_kb,attn_scratch_kb\n");

    printf("\n=== 2. SCALING BENCHMARK: MAMBA S6 O(N) vs CAUSAL ATTENTION O(N^2) (d=%d, d_in=%d, d_st=%d) ===\n",
           dm, di, ds);
    printf("  %5s | %10s | %10s | %9s | %11s | %10s | %12s\n",
           "Seq N", "Mamba(ms)", "Attn(ms)", "Speedup", "MambaSt(KB)", "KV(KB)", "AttnScr(KB)");
    printf("  --------------------------------------------------------------------------------------------\n");

    for (int idx = 0; idx < num_lens; ++idx) {
        int N = seq_lens[idx];
        size_t nd = (size_t)N * (size_t)dm;
        double *X = (double *)malloc(nd * sizeof(double));
        double *K = (double *)malloc(nd * sizeof(double));
        double *V = (double *)malloc(nd * sizeof(double));
        double *Y_mamba = (double *)malloc(nd * sizeof(double));
        double *Y_attn = (double *)malloc(nd * sizeof(double));

        for (size_t i = 0; i < nd; ++i) {
            X[i] = rng_sym(0.5);
            K[i] = rng_sym(0.5);
            V[i] = rng_sym(0.5);
        }

        /* Mamba O(N) time with O(1) autoregressive state */
        mamba_step_state_reset(&st);
        double tm0 = mamba_now_ms();
        for (int t = 0; t < N; ++t) {
            mamba_block_step(&blk, &st, X + (size_t)t * (size_t)dm, Y_mamba + (size_t)t * (size_t)dm);
        }
        double mamba_ms = mamba_now_ms() - tm0;

        /* Causal Attention O(N^2) time with O(N) KV cache & O(N^2) score scratchpad */
        scaling_stats_t astat;
        causal_attention_f64(X, K, V, Y_attn, N, dm, &astat);

        double speedup = astat.elapsed_ms / mamba_ms;
        double m_kb = (double)st.state_bytes / 1024.0;
        double kv_kb = (double)astat.state_or_kv_bytes / 1024.0;
        double scr_kb = (double)astat.peak_scratch_bytes / 1024.0;

        printf("  %5d | %10.3f | %10.3f | %8.2fx | %11.2f | %10.1f | %12.1f\n",
               N, mamba_ms, astat.elapsed_ms, speedup, m_kb, kv_kb, scr_kb);

        fprintf(csv, "%d,%.4f,%.4f,%.3f,%.3f,%.2f,%.2f\n",
                N, mamba_ms, astat.elapsed_ms, speedup, m_kb, kv_kb, scr_kb);

        free(X); free(K); free(V); free(Y_mamba); free(Y_attn);
    }

    fclose(csv);
    mamba_step_state_free(&st);
    mamba_block_free(&blk);
}

int main(void) {
    run_selective_copying_training();
    run_scaling_benchmark();
    printf("\nSaved CSVs: results/selective_copy_train.csv, results/mamba_vs_attn.csv\n");
    return 0;
}
