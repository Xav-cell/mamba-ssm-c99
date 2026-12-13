#ifndef MAMBA_SSM_C99_H
#define MAMBA_SSM_C99_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * 1. Associative Parallel Prefix Scan (Blelloch-style Hillis/Blelloch Tree)
 *    Operator: (a2, b2) o (a1, b1) = (a2 * a1, a2 * b1 + b2)
 *    Computes h_t = a_t * h_{t-1} + b_t for t = 0..T-1 in O(log T) depth.
 * ========================================================================= */

int mamba_associative_scan_f64(
    const double *a,
    const double *b,
    double *h_out,
    int T
);

/* =========================================================================
 * 2. Selective State Space Model (Mamba / S6) Block (float64)
 * ========================================================================= */

typedef struct {
    int d_model;
    int d_inner;
    int d_state;
    int d_conv;

    /* Flat parameter buffer (all weights & biases contiguous for AdamW / grad-check) */
    size_t num_params;
    double *params;
    double *grads;

    /* Parameter views into params */
    double *W_u;     /* [d_model, d_inner] */
    double *b_u;     /* [d_inner] */
    double *W_z;     /* [d_model, d_inner] */
    double *b_z;     /* [d_inner] */
    double *W_conv;  /* [d_inner, d_conv] */
    double *b_conv;  /* [d_inner] */
    double *W_dt;    /* [d_inner, d_inner] */
    double *b_dt;    /* [d_inner] */
    double *W_B;     /* [d_inner, d_state] */
    double *W_C;     /* [d_inner, d_state] */
    double *A_log;   /* [d_inner, d_state] */
    double *D_skip;  /* [d_inner] */
    double *W_out;   /* [d_inner, d_model] */
    double *b_out;   /* [d_model] */

    /* Gradient views into grads */
    double *gW_u, *gb_u, *gW_z, *gb_z;
    double *gW_conv, *gb_conv;
    double *gW_dt, *gb_dt, *gW_B, *gW_C;
    double *gA_log, *gD_skip;
    double *gW_out, *gb_out;
} mamba_block_t;

/* Forward activation cache for exact analytical backpropagation */
typedef struct {
    int T;
    double *X;       /* [T, d_model] */
    double *U;       /* [T, d_inner] */
    double *Z;       /* [T, d_inner] */
    double *U_conv;  /* [T, d_inner] */
    double *X_ssm;   /* [T, d_inner] */
    double *dt_raw;  /* [T, d_inner] */
    double *dt;      /* [T, d_inner] */
    double *B;       /* [T, d_state] */
    double *C;       /* [T, d_state] */
    double *A_bar;   /* [T, d_inner, d_state] */
    double *H;       /* [T, d_inner, d_state] */
    double *Y_ssm;   /* [T, d_inner] */
    double *G;       /* [T, d_inner] */
} mamba_cache_t;

/* O(1)-memory autoregressive inference state (independent of sequence length N) */
typedef struct {
    int d_inner;
    int d_state;
    int d_conv;
    double *conv_buf; /* [d_inner, d_conv] sliding window */
    double *h_state;  /* [d_inner, d_state] recurrent state */
    size_t state_bytes;
} mamba_step_state_t;

int mamba_block_init(mamba_block_t *blk, int d_model, int d_inner, int d_state, int d_conv, uint64_t seed);
void mamba_block_free(mamba_block_t *blk);
void mamba_block_zero_grad(mamba_block_t *blk);

int mamba_cache_alloc(mamba_cache_t *cache, const mamba_block_t *blk, int T);
void mamba_cache_free(mamba_cache_t *cache);

/* Forward pass: use_parallel_scan=1 runs Blelloch associative scan, 0 runs sequential recurrence */
int mamba_block_forward(
    const mamba_block_t *blk,
    const double *X,
    int T,
    int use_parallel_scan,
    mamba_cache_t *cache,
    double *Y_out
);

/* Exact analytical backpropagation through S6, ZOH, SiLU, Conv1D, and projections */
int mamba_block_backward(
    mamba_block_t *blk,
    const mamba_cache_t *cache,
    const double *dY,
    double *dX_out
);

/* O(1)-state single-token autoregressive step */
int mamba_step_state_init(mamba_step_state_t *st, const mamba_block_t *blk);
void mamba_step_state_reset(mamba_step_state_t *st);
void mamba_step_state_free(mamba_step_state_t *st);
void mamba_block_step(
    const mamba_block_t *blk,
    mamba_step_state_t *st,
    const double *x_t,
    double *y_t
);

/* =========================================================================
 * 3. Mamba Sequence Model (Embedding + Residual Mamba Block + LM Head + AdamW)
 * ========================================================================= */

typedef struct {
    int vocab_size;
    int d_model;
    mamba_block_t block;
    double *E_tok;    /* [vocab_size, d_model] */
    double *W_head;   /* [d_model, vocab_size] */
    double *b_head;   /* [vocab_size] */
    double *gE_tok;
    double *gW_head;
    double *gb_head;

    /* AdamW moment buffers */
    size_t total_params;
    double *m1;
    double *m2;
    int adam_step;
} mamba_lm_t;

int mamba_lm_init(
    mamba_lm_t *lm,
    int vocab_size,
    int d_model,
    int d_inner,
    int d_state,
    int d_conv,
    uint64_t seed
);
void mamba_lm_free(mamba_lm_t *lm);
void mamba_lm_zero_grad(mamba_lm_t *lm);

/* Forward + masked cross-entropy loss + analytical backward.
 * Positions with targets[t] < 0 are ignored in loss (e.g., prompt/noise tokens). */
double mamba_lm_forward_backward(
    mamba_lm_t *lm,
    const int *tokens,
    const int *targets,
    int T,
    int *correct_out,
    int *counted_out
);

void mamba_lm_adamw_step(mamba_lm_t *lm, double lr, double weight_decay, double grad_clip);

/* =========================================================================
 * 4. O(N^2) Causal Self-Attention Baseline & Utilities
 * ========================================================================= */

typedef struct {
    double elapsed_ms;
    size_t state_or_kv_bytes;
    size_t peak_scratch_bytes;
} scaling_stats_t;

int causal_attention_f64(
    const double *Q,
    const double *K,
    const double *V,
    double *O,
    int seq_len,
    int d_model,
    scaling_stats_t *stats_out
);

double mamba_now_ms(void);

#ifdef __cplusplus
}
#endif

#endif /* MAMBA_SSM_C99_H */
