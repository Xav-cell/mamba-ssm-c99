#define _POSIX_C_SOURCE 200809L

#include "mamba.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

double mamba_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static double rng_next_u01(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return (double)((x * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0);
}

static void init_uniform(double *buf, size_t n, double limit, uint64_t *rng) {
    for (size_t i = 0; i < n; ++i) {
        buf[i] = (2.0 * rng_next_u01(rng) - 1.0) * limit;
    }
}

static inline double sigmoid_f64(double x) {
    if (x >= 0.0) {
        double e = exp(-x);
        return 1.0 / (1.0 + e);
    }
    double e = exp(x);
    return e / (1.0 + e);
}

static inline double silu_f64(double x) {
    return x * sigmoid_f64(x);
}

static inline double silu_grad_f64(double x) {
    double s = sigmoid_f64(x);
    return s * (1.0 + x * (1.0 - s));
}

static inline double softplus_f64(double x) {
    if (x > 30.0) return x;
    if (x < -30.0) return exp(x);
    return log1p(exp(x));
}

/* =========================================================================
 * 1. Blelloch-Style Associative Parallel Prefix Scan
 *    Binary operator: (a2, b2) o (a1, b1) = (a2 * a1, a2 * b1 + b2)
 *    Up-sweep (reduce) + Down-sweep over power-of-2 padded tree.
 * ========================================================================= */

int mamba_associative_scan_f64(const double *a, const double *b, double *h_out, int T) {
    if (!a || !b || !h_out || T <= 0) return -1;
    if (T == 1) {
        h_out[0] = b[0];
        return 0;
    }

    int P = 1;
    while (P < T) P <<= 1;

    double *ta = (double *)malloc((size_t)P * sizeof(double));
    double *tb = (double *)malloc((size_t)P * sizeof(double));
    if (!ta || !tb) {
        free(ta);
        free(tb);
        return -2;
    }

    for (int i = 0; i < T; ++i) {
        ta[i] = a[i];
        tb[i] = b[i];
    }
    /* Identity element (1, 0) for padding */
    for (int i = T; i < P; ++i) {
        ta[i] = 1.0;
        tb[i] = 0.0;
    }

    /* Up-sweep (reduction phase) */
    for (int stride = 1; stride < P; stride <<= 1) {
        int step = stride << 1;
        for (int idx = step - 1; idx < P; idx += step) {
            int left = idx - stride;
            double a1 = ta[left], b1 = tb[left];
            double a2 = ta[idx], b2 = tb[idx];
            ta[idx] = a2 * a1;
            tb[idx] = a2 * b1 + b2;
        }
    }

    /* Set root to identity (1, 0) for exclusive scan, then combine with input for inclusive */
    ta[P - 1] = 1.0;
    tb[P - 1] = 0.0;

    /* Down-sweep phase */
    for (int stride = P >> 1; stride >= 1; stride >>= 1) {
        int step = stride << 1;
        for (int idx = step - 1; idx < P; idx += step) {
            int left = idx - stride;
            double la = ta[left], lb = tb[left];
            double ra = ta[idx], rb = tb[idx];
            /* Left child receives parent */
            ta[left] = ra;
            tb[left] = rb;
            /* Right child receives old_left o parent */
            ta[idx] = la * ra;
            tb[idx] = la * rb + lb;
        }
    }

    /* Inclusive scan: h_t = a_t * exclusive_b[t] + b_t */
    for (int i = 0; i < T; ++i) {
        h_out[i] = a[i] * tb[i] + b[i];
    }

    free(ta);
    free(tb);
    return 0;
}

/* =========================================================================
 * 2. Mamba S6 Block Init / Free / Forward / Exact Analytical Backward
 * ========================================================================= */

static void bind_block_views(mamba_block_t *blk) {
    size_t dm = (size_t)blk->d_model;
    size_t di = (size_t)blk->d_inner;
    size_t ds = (size_t)blk->d_state;
    size_t dc = (size_t)blk->d_conv;

    double *p = blk->params;
    double *g = blk->grads;

    #define BIND(field, gfield, count) do { \
        blk->field = p; blk->gfield = g; p += (count); g += (count); \
    } while (0)

    BIND(W_u, gW_u, dm * di);
    BIND(b_u, gb_u, di);
    BIND(W_z, gW_z, dm * di);
    BIND(b_z, gb_z, di);
    BIND(W_conv, gW_conv, di * dc);
    BIND(b_conv, gb_conv, di);
    BIND(W_dt, gW_dt, di * di);
    BIND(b_dt, gb_dt, di);
    BIND(W_B, gW_B, di * ds);
    BIND(W_C, gW_C, di * ds);
    BIND(A_log, gA_log, di * ds);
    BIND(D_skip, gD_skip, di);
    BIND(W_out, gW_out, di * dm);
    BIND(b_out, gb_out, dm);

    #undef BIND
}

int mamba_block_init(mamba_block_t *blk, int d_model, int d_inner, int d_state, int d_conv, uint64_t seed) {
    if (!blk || d_model <= 0 || d_inner <= 0 || d_state <= 0 || d_conv <= 0) return -1;
    memset(blk, 0, sizeof(*blk));
    blk->d_model = d_model;
    blk->d_inner = d_inner;
    blk->d_state = d_state;
    blk->d_conv = d_conv;

    size_t dm = (size_t)d_model;
    size_t di = (size_t)d_inner;
    size_t ds = (size_t)d_state;
    size_t dc = (size_t)d_conv;

    blk->num_params =
        dm * di + di +
        dm * di + di +
        di * dc + di +
        di * di + di +
        di * ds + di * ds +
        di * ds + di +
        di * dm + dm;

    blk->params = (double *)calloc(blk->num_params, sizeof(double));
    blk->grads = (double *)calloc(blk->num_params, sizeof(double));
    if (!blk->params || !blk->grads) {
        mamba_block_free(blk);
        return -2;
    }
    bind_block_views(blk);

    uint64_t rng = seed ? seed : 0xCAFEBABE12345678ULL;
    init_uniform(blk->W_u, dm * di, sqrt(1.0 / (double)dm), &rng);
    init_uniform(blk->W_z, dm * di, sqrt(1.0 / (double)dm), &rng);
    init_uniform(blk->W_conv, di * dc, sqrt(1.0 / (double)dc), &rng);
    init_uniform(blk->W_dt, di * di, 0.25 * sqrt(1.0 / (double)di), &rng);
    for (size_t d = 0; d < di; ++d) {
        blk->b_dt[d] = -1.2; /* small initial step size dt ~ 0.26 */
    }
    init_uniform(blk->W_B, di * ds, sqrt(1.0 / (double)di), &rng);
    init_uniform(blk->W_C, di * ds, sqrt(1.0 / (double)di), &rng);
    /* S4D-Real initialization: A_{d,n} = -(n + 1) => A_log = log(n + 1) */
    for (size_t d = 0; d < di; ++d) {
        for (size_t n = 0; n < ds; ++n) {
            blk->A_log[d * ds + n] = log((double)(n + 1));
        }
        blk->D_skip[d] = 1.0;
    }
    init_uniform(blk->W_out, di * dm, sqrt(1.0 / (double)di), &rng);
    return 0;
}

void mamba_block_free(mamba_block_t *blk) {
    if (!blk) return;
    free(blk->params);
    free(blk->grads);
    memset(blk, 0, sizeof(*blk));
}

void mamba_block_zero_grad(mamba_block_t *blk) {
    if (blk && blk->grads) {
        memset(blk->grads, 0, blk->num_params * sizeof(double));
    }
}

int mamba_cache_alloc(mamba_cache_t *c, const mamba_block_t *blk, int T) {
    if (!c || !blk || T <= 0) return -1;
    memset(c, 0, sizeof(*c));
    c->T = T;
    size_t t = (size_t)T;
    size_t dm = (size_t)blk->d_model;
    size_t di = (size_t)blk->d_inner;
    size_t ds = (size_t)blk->d_state;

    c->X = (double *)calloc(t * dm, sizeof(double));
    c->U = (double *)calloc(t * di, sizeof(double));
    c->Z = (double *)calloc(t * di, sizeof(double));
    c->U_conv = (double *)calloc(t * di, sizeof(double));
    c->X_ssm = (double *)calloc(t * di, sizeof(double));
    c->dt_raw = (double *)calloc(t * di, sizeof(double));
    c->dt = (double *)calloc(t * di, sizeof(double));
    c->B = (double *)calloc(t * ds, sizeof(double));
    c->C = (double *)calloc(t * ds, sizeof(double));
    c->A_bar = (double *)calloc(t * di * ds, sizeof(double));
    c->H = (double *)calloc(t * di * ds, sizeof(double));
    c->Y_ssm = (double *)calloc(t * di, sizeof(double));
    c->G = (double *)calloc(t * di, sizeof(double));

    if (!c->X || !c->U || !c->Z || !c->U_conv || !c->X_ssm || !c->dt_raw ||
        !c->dt || !c->B || !c->C || !c->A_bar || !c->H || !c->Y_ssm || !c->G) {
        mamba_cache_free(c);
        return -2;
    }
    return 0;
}

void mamba_cache_free(mamba_cache_t *c) {
    if (!c) return;
    free(c->X); free(c->U); free(c->Z); free(c->U_conv); free(c->X_ssm);
    free(c->dt_raw); free(c->dt); free(c->B); free(c->C);
    free(c->A_bar); free(c->H); free(c->Y_ssm); free(c->G);
    memset(c, 0, sizeof(*c));
}

int mamba_block_forward(
    const mamba_block_t *blk,
    const double *X,
    int T,
    int use_parallel_scan,
    mamba_cache_t *c,
    double *Y_out
) {
    if (!blk || !X || !c || !Y_out || T <= 0 || c->T < T) return -1;
    const int dm = blk->d_model;
    const int di = blk->d_inner;
    const int ds = blk->d_state;
    const int dc = blk->d_conv;

    memcpy(c->X, X, (size_t)T * (size_t)dm * sizeof(double));

    /* 1. Input projections U = X W_u + b_u, Z = X W_z + b_z */
    for (int t = 0; t < T; ++t) {
        const double *xt = X + (size_t)t * (size_t)dm;
        double *ut = c->U + (size_t)t * (size_t)di;
        double *zt = c->Z + (size_t)t * (size_t)di;
        for (int d = 0; d < di; ++d) {
            double su = blk->b_u[d];
            double sz = blk->b_z[d];
            for (int m = 0; m < dm; ++m) {
                double xm = xt[m];
                su += xm * blk->W_u[(size_t)m * (size_t)di + (size_t)d];
                sz += xm * blk->W_z[(size_t)m * (size_t)di + (size_t)d];
            }
            ut[d] = su;
            zt[d] = sz;
        }
    }

    /* 2. Depthwise 1D causal convolution + SiLU */
    for (int t = 0; t < T; ++t) {
        double *uc = c->U_conv + (size_t)t * (size_t)di;
        double *xs = c->X_ssm + (size_t)t * (size_t)di;
        for (int d = 0; d < di; ++d) {
            double acc = blk->b_conv[d];
            for (int k = 0; k < dc; ++k) {
                int src_t = t - k;
                if (src_t >= 0) {
                    acc += blk->W_conv[(size_t)d * (size_t)dc + (size_t)k] *
                           c->U[(size_t)src_t * (size_t)di + (size_t)d];
                }
            }
            uc[d] = acc;
            xs[d] = silu_f64(acc);
        }
    }

    /* 3. Selective input-dependent parameters dt, B, C */
    for (int t = 0; t < T; ++t) {
        const double *xs = c->X_ssm + (size_t)t * (size_t)di;
        double *dtr = c->dt_raw + (size_t)t * (size_t)di;
        double *dtv = c->dt + (size_t)t * (size_t)di;
        double *bt = c->B + (size_t)t * (size_t)ds;
        double *ct = c->C + (size_t)t * (size_t)ds;

        for (int d = 0; d < di; ++d) {
            double s = blk->b_dt[d];
            for (int j = 0; j < di; ++j) {
                s += xs[j] * blk->W_dt[(size_t)j * (size_t)di + (size_t)d];
            }
            dtr[d] = s;
            dtv[d] = softplus_f64(s);
        }
        for (int n = 0; n < ds; ++n) {
            double sb = 0.0, sc = 0.0;
            for (int j = 0; j < di; ++j) {
                sb += xs[j] * blk->W_B[(size_t)j * (size_t)ds + (size_t)n];
                sc += xs[j] * blk->W_C[(size_t)j * (size_t)ds + (size_t)n];
            }
            bt[n] = sb;
            ct[n] = sc;
        }
    }

    /* 4. ZOH discretization & Selective SSM Recurrence (Parallel Scan or Sequential) */
    if (use_parallel_scan) {
        double *a_seq = (double *)malloc((size_t)T * sizeof(double));
        double *b_seq = (double *)malloc((size_t)T * sizeof(double));
        double *h_seq = (double *)malloc((size_t)T * sizeof(double));
        if (!a_seq || !b_seq || !h_seq) {
            free(a_seq); free(b_seq); free(h_seq);
            return -2;
        }
        for (int d = 0; d < di; ++d) {
            for (int n = 0; n < ds; ++n) {
                double A_dn = -exp(blk->A_log[(size_t)d * (size_t)ds + (size_t)n]);
                for (int t = 0; t < T; ++t) {
                    double dt_td = c->dt[(size_t)t * (size_t)di + (size_t)d];
                    double abar = exp(dt_td * A_dn);
                    double bbar_x = dt_td * c->B[(size_t)t * (size_t)ds + (size_t)n] *
                                    c->X_ssm[(size_t)t * (size_t)di + (size_t)d];
                    c->A_bar[((size_t)t * (size_t)di + (size_t)d) * (size_t)ds + (size_t)n] = abar;
                    a_seq[t] = abar;
                    b_seq[t] = bbar_x;
                }
                mamba_associative_scan_f64(a_seq, b_seq, h_seq, T);
                for (int t = 0; t < T; ++t) {
                    c->H[((size_t)t * (size_t)di + (size_t)d) * (size_t)ds + (size_t)n] = h_seq[t];
                }
            }
        }
        free(a_seq); free(b_seq); free(h_seq);
    } else {
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < di; ++d) {
                double dt_td = c->dt[(size_t)t * (size_t)di + (size_t)d];
                double x_td = c->X_ssm[(size_t)t * (size_t)di + (size_t)d];
                for (int n = 0; n < ds; ++n) {
                    double A_dn = -exp(blk->A_log[(size_t)d * (size_t)ds + (size_t)n]);
                    double abar = exp(dt_td * A_dn);
                    size_t idx = ((size_t)t * (size_t)di + (size_t)d) * (size_t)ds + (size_t)n;
                    double h_prev = (t > 0)
                        ? c->H[((size_t)(t - 1) * (size_t)di + (size_t)d) * (size_t)ds + (size_t)n]
                        : 0.0;
                    c->A_bar[idx] = abar;
                    c->H[idx] = abar * h_prev + dt_td * c->B[(size_t)t * (size_t)ds + (size_t)n] * x_td;
                }
            }
        }
    }

    /* 5. Readout Y_ssm, SiLU gate G = Y_ssm * SiLU(Z), and output projection */
    for (int t = 0; t < T; ++t) {
        const double *ct = c->C + (size_t)t * (size_t)ds;
        const double *xs = c->X_ssm + (size_t)t * (size_t)di;
        const double *zt = c->Z + (size_t)t * (size_t)di;
        double *ys = c->Y_ssm + (size_t)t * (size_t)di;
        double *gt = c->G + (size_t)t * (size_t)di;
        double *yt = Y_out + (size_t)t * (size_t)dm;

        for (int d = 0; d < di; ++d) {
            const double *htd = c->H + ((size_t)t * (size_t)di + (size_t)d) * (size_t)ds;
            double acc = blk->D_skip[d] * xs[d];
            for (int n = 0; n < ds; ++n) {
                acc += ct[n] * htd[n];
            }
            ys[d] = acc;
            gt[d] = acc * silu_f64(zt[d]);
        }

        for (int m = 0; m < dm; ++m) {
            double s = blk->b_out[m];
            for (int d = 0; d < di; ++d) {
                s += gt[d] * blk->W_out[(size_t)d * (size_t)dm + (size_t)m];
            }
            yt[m] = s;
        }
    }
    return 0;
}

int mamba_block_backward(
    mamba_block_t *blk,
    const mamba_cache_t *c,
    const double *dY,
    double *dX_out
) {
    if (!blk || !c || !dY || !dX_out) return -1;
    const int T = c->T;
    const int dm = blk->d_model;
    const int di = blk->d_inner;
    const int ds = blk->d_state;
    const int dc = blk->d_conv;

    double *dG = (double *)calloc((size_t)T * (size_t)di, sizeof(double));
    double *dZ = (double *)calloc((size_t)T * (size_t)di, sizeof(double));
    double *dY_ssm = (double *)calloc((size_t)T * (size_t)di, sizeof(double));
    double *dX_ssm = (double *)calloc((size_t)T * (size_t)di, sizeof(double));
    double *ddt = (double *)calloc((size_t)T * (size_t)di, sizeof(double));
    double *dB = (double *)calloc((size_t)T * (size_t)ds, sizeof(double));
    double *dC = (double *)calloc((size_t)T * (size_t)ds, sizeof(double));
    double *dU_conv = (double *)calloc((size_t)T * (size_t)di, sizeof(double));
    double *dU = (double *)calloc((size_t)T * (size_t)di, sizeof(double));
    double *dh_next = (double *)calloc((size_t)di * (size_t)ds, sizeof(double));

    if (!dG || !dZ || !dY_ssm || !dX_ssm || !ddt || !dB || !dC || !dU_conv || !dU || !dh_next) {
        free(dG); free(dZ); free(dY_ssm); free(dX_ssm); free(ddt);
        free(dB); free(dC); free(dU_conv); free(dU); free(dh_next);
        return -2;
    }

    /* 1. Backprop through output projection Y = G W_out + b_out */
    for (int t = 0; t < T; ++t) {
        const double *dyt = dY + (size_t)t * (size_t)dm;
        const double *gt = c->G + (size_t)t * (size_t)di;
        double *dgt = dG + (size_t)t * (size_t)di;

        for (int m = 0; m < dm; ++m) {
            blk->gb_out[m] += dyt[m];
        }
        for (int d = 0; d < di; ++d) {
            double s = 0.0;
            double gtd = gt[d];
            for (int m = 0; m < dm; ++m) {
                double dym = dyt[m];
                s += dym * blk->W_out[(size_t)d * (size_t)dm + (size_t)m];
                blk->gW_out[(size_t)d * (size_t)dm + (size_t)m] += gtd * dym;
            }
            dgt[d] = s;
        }
    }

    /* 2. Backprop through SiLU gate G = Y_ssm * SiLU(Z) */
    for (int t = 0; t < T; ++t) {
        for (int d = 0; d < di; ++d) {
            size_t idx = (size_t)t * (size_t)di + (size_t)d;
            double dg = dG[idx];
            double z = c->Z[idx];
            dY_ssm[idx] = dg * silu_f64(z);
            dZ[idx] = dg * c->Y_ssm[idx] * silu_grad_f64(z);
        }
    }

    /* 3. Reverse-time BPTT through Selective SSM Recurrence & ZOH Discretization */
    for (int t = T - 1; t >= 0; --t) {
        const double *ct = c->C + (size_t)t * (size_t)ds;
        const double *bt = c->B + (size_t)t * (size_t)ds;
        double *dct = dC + (size_t)t * (size_t)ds;
        double *dbt = dB + (size_t)t * (size_t)ds;

        for (int d = 0; d < di; ++d) {
            size_t td = (size_t)t * (size_t)di + (size_t)d;
            double dys = dY_ssm[td];
            double x_td = c->X_ssm[td];
            double dt_td = c->dt[td];

            blk->gD_skip[d] += dys * x_td;
            dX_ssm[td] += dys * blk->D_skip[d];

            for (int n = 0; n < ds; ++n) {
                size_t dn = (size_t)d * (size_t)ds + (size_t)n;
                size_t tdn = td * (size_t)ds + (size_t)n;

                double h_curr = c->H[tdn];
                double h_prev = (t > 0)
                    ? c->H[((size_t)(t - 1) * (size_t)di + (size_t)d) * (size_t)ds + (size_t)n]
                    : 0.0;
                double abar = c->A_bar[tdn];
                double A_dn = -exp(blk->A_log[dn]);

                /* Output readout y = sum_n C_n h_n */
                dct[n] += dys * h_curr;
                double dh = dys * ct[n] + dh_next[dn];

                /* h_t = abar * h_{t-1} + dt * B_n * x_td */
                double d_abar = dh * h_prev;
                double d_dt_from_A = d_abar * abar * A_dn;
                double d_A_dn = d_abar * abar * dt_td;
                /* A_dn = -exp(A_log) => dA_dn / dA_log = A_dn */
                blk->gA_log[dn] += d_A_dn * A_dn;

                ddt[td] += d_dt_from_A + dh * bt[n] * x_td;
                dbt[n] += dh * dt_td * x_td;
                dX_ssm[td] += dh * dt_td * bt[n];

                dh_next[dn] = dh * abar;
            }
        }
    }

    /* 4. Backprop through selective projections (dt_raw -> dt, B, C) into X_ssm */
    for (int t = 0; t < T; ++t) {
        const double *xs = c->X_ssm + (size_t)t * (size_t)di;
        double *dxs = dX_ssm + (size_t)t * (size_t)di;
        const double *dtr = c->dt_raw + (size_t)t * (size_t)di;
        const double *ddt_t = ddt + (size_t)t * (size_t)di;
        const double *dbt = dB + (size_t)t * (size_t)ds;
        const double *dct = dC + (size_t)t * (size_t)ds;

        for (int d = 0; d < di; ++d) {
            /* softplus'(x) = sigmoid(x) */
            double d_raw = ddt_t[d] * sigmoid_f64(dtr[d]);
            blk->gb_dt[d] += d_raw;
            for (int j = 0; j < di; ++j) {
                blk->gW_dt[(size_t)j * (size_t)di + (size_t)d] += xs[j] * d_raw;
                dxs[j] += d_raw * blk->W_dt[(size_t)j * (size_t)di + (size_t)d];
            }
        }
        for (int n = 0; n < ds; ++n) {
            double dbn = dbt[n];
            double dcn = dct[n];
            for (int j = 0; j < di; ++j) {
                blk->gW_B[(size_t)j * (size_t)ds + (size_t)n] += xs[j] * dbn;
                blk->gW_C[(size_t)j * (size_t)ds + (size_t)n] += xs[j] * dcn;
                dxs[j] += dbn * blk->W_B[(size_t)j * (size_t)ds + (size_t)n] +
                          dcn * blk->W_C[(size_t)j * (size_t)ds + (size_t)n];
            }
        }
    }

    /* 5. Backprop through SiLU & depthwise 1D causal convolution */
    for (int t = 0; t < T; ++t) {
        for (int d = 0; d < di; ++d) {
            size_t td = (size_t)t * (size_t)di + (size_t)d;
            double duc = dX_ssm[td] * silu_grad_f64(c->U_conv[td]);
            dU_conv[td] = duc;
            blk->gb_conv[d] += duc;
            for (int k = 0; k < dc; ++k) {
                int src_t = t - k;
                if (src_t >= 0) {
                    size_t src_idx = (size_t)src_t * (size_t)di + (size_t)d;
                    blk->gW_conv[(size_t)d * (size_t)dc + (size_t)k] += duc * c->U[src_idx];
                    dU[src_idx] += duc * blk->W_conv[(size_t)d * (size_t)dc + (size_t)k];
                }
            }
        }
    }

    /* 6. Backprop through input projections U and Z into X */
    memset(dX_out, 0, (size_t)T * (size_t)dm * sizeof(double));
    for (int t = 0; t < T; ++t) {
        const double *xt = c->X + (size_t)t * (size_t)dm;
        const double *dut = dU + (size_t)t * (size_t)di;
        const double *dzt = dZ + (size_t)t * (size_t)di;
        double *dxt = dX_out + (size_t)t * (size_t)dm;

        for (int d = 0; d < di; ++d) {
            blk->gb_u[d] += dut[d];
            blk->gb_z[d] += dzt[d];
        }
        for (int m = 0; m < dm; ++m) {
            double xm = xt[m];
            double sx = 0.0;
            for (int d = 0; d < di; ++d) {
                size_t md = (size_t)m * (size_t)di + (size_t)d;
                blk->gW_u[md] += xm * dut[d];
                blk->gW_z[md] += xm * dzt[d];
                sx += dut[d] * blk->W_u[md] + dzt[d] * blk->W_z[md];
            }
            dxt[m] = sx;
        }
    }

    free(dG); free(dZ); free(dY_ssm); free(dX_ssm); free(ddt);
    free(dB); free(dC); free(dU_conv); free(dU); free(dh_next);
    return 0;
}

/* =========================================================================
 * 3. O(1)-State Autoregressive Single-Token Inference Step
 * ========================================================================= */

int mamba_step_state_init(mamba_step_state_t *st, const mamba_block_t *blk) {
    if (!st || !blk) return -1;
    memset(st, 0, sizeof(*st));
    st->d_inner = blk->d_inner;
    st->d_state = blk->d_state;
    st->d_conv = blk->d_conv;
    size_t cb = (size_t)blk->d_inner * (size_t)blk->d_conv * sizeof(double);
    size_t hb = (size_t)blk->d_inner * (size_t)blk->d_state * sizeof(double);
    st->conv_buf = (double *)calloc((size_t)blk->d_inner * (size_t)blk->d_conv, sizeof(double));
    st->h_state = (double *)calloc((size_t)blk->d_inner * (size_t)blk->d_state, sizeof(double));
    if (!st->conv_buf || !st->h_state) {
        mamba_step_state_free(st);
        return -2;
    }
    st->state_bytes = cb + hb;
    return 0;
}

void mamba_step_state_reset(mamba_step_state_t *st) {
    if (!st) return;
    if (st->conv_buf) memset(st->conv_buf, 0, (size_t)st->d_inner * (size_t)st->d_conv * sizeof(double));
    if (st->h_state) memset(st->h_state, 0, (size_t)st->d_inner * (size_t)st->d_state * sizeof(double));
}

void mamba_step_state_free(mamba_step_state_t *st) {
    if (!st) return;
    free(st->conv_buf);
    free(st->h_state);
    memset(st, 0, sizeof(*st));
}

void mamba_block_step(
    const mamba_block_t *blk,
    mamba_step_state_t *st,
    const double *x_t,
    double *y_t
) {
    const int dm = blk->d_model;
    const int di = blk->d_inner;
    const int ds = blk->d_state;
    const int dc = blk->d_conv;

    double z_buf[256];
    double x_ssm[256];
    double g_buf[256];
    double B_buf[64];
    double C_buf[64];

    /* 1. Project u, z and shift causal conv1d ring buffer */
    for (int d = 0; d < di; ++d) {
        double su = blk->b_u[d];
        double sz = blk->b_z[d];
        for (int m = 0; m < dm; ++m) {
            double xm = x_t[m];
            su += xm * blk->W_u[(size_t)m * (size_t)di + (size_t)d];
            sz += xm * blk->W_z[(size_t)m * (size_t)di + (size_t)d];
        }
        z_buf[d] = sz;

        double *cb = st->conv_buf + (size_t)d * (size_t)dc;
        for (int k = dc - 1; k > 0; --k) {
            cb[k] = cb[k - 1];
        }
        cb[0] = su;

        double acc = blk->b_conv[d];
        for (int k = 0; k < dc; ++k) {
            acc += blk->W_conv[(size_t)d * (size_t)dc + (size_t)k] * cb[k];
        }
        x_ssm[d] = silu_f64(acc);
    }

    /* 2. Selective B, C */
    for (int n = 0; n < ds; ++n) {
        double sb = 0.0, sc = 0.0;
        for (int j = 0; j < di; ++j) {
            sb += x_ssm[j] * blk->W_B[(size_t)j * (size_t)ds + (size_t)n];
            sc += x_ssm[j] * blk->W_C[(size_t)j * (size_t)ds + (size_t)n];
        }
        B_buf[n] = sb;
        C_buf[n] = sc;
    }

    /* 3. Recurrent O(1) state update & readout */
    for (int d = 0; d < di; ++d) {
        double s_dt = blk->b_dt[d];
        for (int j = 0; j < di; ++j) {
            s_dt += x_ssm[j] * blk->W_dt[(size_t)j * (size_t)di + (size_t)d];
        }
        double dt_d = softplus_f64(s_dt);
        double xd = x_ssm[d];
        double *hd = st->h_state + (size_t)d * (size_t)ds;

        double y_ssm = blk->D_skip[d] * xd;
        for (int n = 0; n < ds; ++n) {
            double A_dn = -exp(blk->A_log[(size_t)d * (size_t)ds + (size_t)n]);
            double abar = exp(dt_d * A_dn);
            hd[n] = abar * hd[n] + dt_d * B_buf[n] * xd;
            y_ssm += C_buf[n] * hd[n];
        }
        g_buf[d] = y_ssm * silu_f64(z_buf[d]);
    }

    /* 4. Output projection */
    for (int m = 0; m < dm; ++m) {
        double s = blk->b_out[m];
        for (int d = 0; d < di; ++d) {
            s += g_buf[d] * blk->W_out[(size_t)d * (size_t)dm + (size_t)m];
        }
        y_t[m] = s;
    }
}

/* =========================================================================
 * 4. Mamba Language Model Wrapper (Embedding + Residual S6 + LM Head + AdamW)
 * ========================================================================= */

int mamba_lm_init(
    mamba_lm_t *lm,
    int vocab_size,
    int d_model,
    int d_inner,
    int d_state,
    int d_conv,
    uint64_t seed
) {
    if (!lm || vocab_size <= 0 || d_model <= 0) return -1;
    memset(lm, 0, sizeof(*lm));
    lm->vocab_size = vocab_size;
    lm->d_model = d_model;
    if (mamba_block_init(&lm->block, d_model, d_inner, d_state, d_conv, seed) != 0) {
        return -2;
    }
    size_t v = (size_t)vocab_size;
    size_t dm = (size_t)d_model;
    lm->E_tok = (double *)calloc(v * dm, sizeof(double));
    lm->W_head = (double *)calloc(dm * v, sizeof(double));
    lm->b_head = (double *)calloc(v, sizeof(double));
    lm->gE_tok = (double *)calloc(v * dm, sizeof(double));
    lm->gW_head = (double *)calloc(dm * v, sizeof(double));
    lm->gb_head = (double *)calloc(v, sizeof(double));

    lm->total_params = lm->block.num_params + v * dm + dm * v + v;
    lm->m1 = (double *)calloc(lm->total_params, sizeof(double));
    lm->m2 = (double *)calloc(lm->total_params, sizeof(double));
    if (!lm->E_tok || !lm->W_head || !lm->b_head ||
        !lm->gE_tok || !lm->gW_head || !lm->gb_head || !lm->m1 || !lm->m2) {
        mamba_lm_free(lm);
        return -2;
    }

    uint64_t rng = seed ^ 0xA5A5A5A5F0F0F0F0ULL;
    init_uniform(lm->E_tok, v * dm, 0.35, &rng);
    init_uniform(lm->W_head, dm * v, sqrt(1.0 / (double)dm), &rng);
    return 0;
}

void mamba_lm_free(mamba_lm_t *lm) {
    if (!lm) return;
    mamba_block_free(&lm->block);
    free(lm->E_tok); free(lm->W_head); free(lm->b_head);
    free(lm->gE_tok); free(lm->gW_head); free(lm->gb_head);
    free(lm->m1); free(lm->m2);
    memset(lm, 0, sizeof(*lm));
}

void mamba_lm_zero_grad(mamba_lm_t *lm) {
    if (!lm) return;
    mamba_block_zero_grad(&lm->block);
    size_t v = (size_t)lm->vocab_size;
    size_t dm = (size_t)lm->d_model;
    memset(lm->gE_tok, 0, v * dm * sizeof(double));
    memset(lm->gW_head, 0, dm * v * sizeof(double));
    memset(lm->gb_head, 0, v * sizeof(double));
}

double mamba_lm_forward_backward(
    mamba_lm_t *lm,
    const int *tokens,
    const int *targets,
    int T,
    int *correct_out,
    int *counted_out
) {
    const int dm = lm->d_model;
    const int V = lm->vocab_size;
    double *X = (double *)calloc((size_t)T * (size_t)dm, sizeof(double));
    double *Y = (double *)calloc((size_t)T * (size_t)dm, sizeof(double));
    double *H_res = (double *)calloc((size_t)T * (size_t)dm, sizeof(double));
    double *dH_res = (double *)calloc((size_t)T * (size_t)dm, sizeof(double));
    double *dX = (double *)calloc((size_t)T * (size_t)dm, sizeof(double));
    double *logits = (double *)calloc((size_t)V, sizeof(double));
    double *probs = (double *)calloc((size_t)V, sizeof(double));

    mamba_cache_t cache;
    mamba_cache_alloc(&cache, &lm->block, T);

    for (int t = 0; t < T; ++t) {
        memcpy(X + (size_t)t * (size_t)dm,
               lm->E_tok + (size_t)tokens[t] * (size_t)dm,
               (size_t)dm * sizeof(double));
    }

    mamba_block_forward(&lm->block, X, T, 0, &cache, Y);
    for (int i = 0; i < T * dm; ++i) {
        H_res[i] = X[i] + Y[i];
    }

    int counted = 0;
    int correct = 0;
    for (int t = 0; t < T; ++t) {
        if (targets[t] >= 0) counted++;
    }
    double inv_cnt = (counted > 0) ? (1.0 / (double)counted) : 0.0;
    double loss = 0.0;

    for (int t = 0; t < T; ++t) {
        int tgt = targets[t];
        if (tgt < 0) continue;

        const double *ht = H_res + (size_t)t * (size_t)dm;
        double max_l = -DBL_MAX;
        int best_v = 0;
        for (int v = 0; v < V; ++v) {
            double s = lm->b_head[v];
            for (int m = 0; m < dm; ++m) {
                s += ht[m] * lm->W_head[(size_t)m * (size_t)V + (size_t)v];
            }
            logits[v] = s;
            if (s > max_l) {
                max_l = s;
                best_v = v;
            }
        }
        if (best_v == tgt) correct++;

        double sum_e = 0.0;
        for (int v = 0; v < V; ++v) {
            probs[v] = exp(logits[v] - max_l);
            sum_e += probs[v];
        }
        for (int v = 0; v < V; ++v) {
            probs[v] /= sum_e;
        }
        loss += -log(probs[tgt] + 1e-15) * inv_cnt;

        double *dht = dH_res + (size_t)t * (size_t)dm;
        for (int v = 0; v < V; ++v) {
            double dl = (probs[v] - (v == tgt ? 1.0 : 0.0)) * inv_cnt;
            lm->gb_head[v] += dl;
            for (int m = 0; m < dm; ++m) {
                lm->gW_head[(size_t)m * (size_t)V + (size_t)v] += ht[m] * dl;
                dht[m] += dl * lm->W_head[(size_t)m * (size_t)V + (size_t)v];
            }
        }
    }

    mamba_block_backward(&lm->block, &cache, dH_res, dX);

    for (int t = 0; t < T; ++t) {
        double *ge = lm->gE_tok + (size_t)tokens[t] * (size_t)dm;
        const double *dxt = dX + (size_t)t * (size_t)dm;
        const double *dht = dH_res + (size_t)t * (size_t)dm;
        for (int m = 0; m < dm; ++m) {
            ge[m] += dxt[m] + dht[m]; /* residual + block path */
        }
    }

    if (correct_out) *correct_out += correct;
    if (counted_out) *counted_out += counted;

    mamba_cache_free(&cache);
    free(X); free(Y); free(H_res); free(dH_res); free(dX);
    free(logits); free(probs);
    return loss;
}

static void adamw_update_slice(
    double *p, const double *g, double *m1, double *m2, size_t n,
    double lr, double wd, double scale, double b1_corr, double b2_corr
) {
    const double beta1 = 0.9, beta2 = 0.999, eps = 1e-8;
    for (size_t i = 0; i < n; ++i) {
        double gi = g[i] * scale;
        m1[i] = beta1 * m1[i] + (1.0 - beta1) * gi;
        m2[i] = beta2 * m2[i] + (1.0 - beta2) * gi * gi;
        double mhat = m1[i] / b1_corr;
        double vhat = m2[i] / b2_corr;
        p[i] -= lr * (mhat / (sqrt(vhat) + eps) + wd * p[i]);
    }
}

void mamba_lm_adamw_step(mamba_lm_t *lm, double lr, double weight_decay, double grad_clip) {
    lm->adam_step++;
    size_t v = (size_t)lm->vocab_size;
    size_t dm = (size_t)lm->d_model;
    size_t n_blk = lm->block.num_params;
    size_t n_emb = v * dm;
    size_t n_hd = dm * v;
    size_t n_bh = v;

    double norm_sq = 0.0;
    for (size_t i = 0; i < n_blk; ++i) norm_sq += lm->block.grads[i] * lm->block.grads[i];
    for (size_t i = 0; i < n_emb; ++i) norm_sq += lm->gE_tok[i] * lm->gE_tok[i];
    for (size_t i = 0; i < n_hd; ++i) norm_sq += lm->gW_head[i] * lm->gW_head[i];
    for (size_t i = 0; i < n_bh; ++i) norm_sq += lm->gb_head[i] * lm->gb_head[i];

    double norm = sqrt(norm_sq);
    double scale = (grad_clip > 0.0 && norm > grad_clip) ? (grad_clip / norm) : 1.0;

    double b1_corr = 1.0 - pow(0.9, (double)lm->adam_step);
    double b2_corr = 1.0 - pow(0.999, (double)lm->adam_step);

    size_t off = 0;
    adamw_update_slice(lm->block.params, lm->block.grads, lm->m1 + off, lm->m2 + off, n_blk, lr, weight_decay, scale, b1_corr, b2_corr);
    off += n_blk;
    adamw_update_slice(lm->E_tok, lm->gE_tok, lm->m1 + off, lm->m2 + off, n_emb, lr, weight_decay, scale, b1_corr, b2_corr);
    off += n_emb;
    adamw_update_slice(lm->W_head, lm->gW_head, lm->m1 + off, lm->m2 + off, n_hd, lr, weight_decay, scale, b1_corr, b2_corr);
    off += n_hd;
    adamw_update_slice(lm->b_head, lm->gb_head, lm->m1 + off, lm->m2 + off, n_bh, lr, 0.0, scale, b1_corr, b2_corr);
}

/* =========================================================================
 * 5. O(N^2) Causal Self-Attention Baseline (for Scaling Comparison)
 * ========================================================================= */

int causal_attention_f64(
    const double *Q,
    const double *K,
    const double *V,
    double *O,
    int seq_len,
    int d_model,
    scaling_stats_t *stats_out
) {
    if (!Q || !K || !V || !O || seq_len <= 0 || d_model <= 0) return -1;
    size_t n = (size_t)seq_len;
    size_t d = (size_t)d_model;
    size_t scores_bytes = n * n * sizeof(double);
    double *scores = (double *)malloc(scores_bytes);
    if (!scores) return -2;

    double inv_sqrt_d = 1.0 / sqrt((double)d_model);
    double t0 = mamba_now_ms();

    for (int i = 0; i < seq_len; ++i) {
        const double *qi = Q + (size_t)i * d;
        double *si = scores + (size_t)i * n;
        double rmax = -DBL_MAX;
        for (int j = 0; j <= i; ++j) {
            const double *kj = K + (size_t)j * d;
            double dot = 0.0;
            for (int m = 0; m < d_model; ++m) dot += qi[m] * kj[m];
            double v = dot * inv_sqrt_d;
            si[j] = v;
            if (v > rmax) rmax = v;
        }
        double sum_e = 0.0;
        for (int j = 0; j <= i; ++j) {
            double e = exp(si[j] - rmax);
            si[j] = e;
            sum_e += e;
        }
        double inv_s = 1.0 / sum_e;
        double *oi = O + (size_t)i * d;
        memset(oi, 0, d * sizeof(double));
        for (int j = 0; j <= i; ++j) {
            double pij = si[j] * inv_s;
            const double *vj = V + (size_t)j * d;
            for (int m = 0; m < d_model; ++m) oi[m] += pij * vj[m];
        }
    }

    double elapsed = mamba_now_ms() - t0;
    free(scores);

    if (stats_out) {
        stats_out->elapsed_ms = elapsed;
        stats_out->state_or_kv_bytes = 2u * n * d * sizeof(double); /* K + V cache grows O(N) */
        stats_out->peak_scratch_bytes = scores_bytes;               /* N x N score matrix O(N^2) */
    }
    return 0;
}
