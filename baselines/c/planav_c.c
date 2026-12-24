/*
 * Matched Scalar-C Baseline for planav-silicon.
 * Compiled with: clang -O3 -fno-tree-vectorize -fno-slp-vectorize -mcpu=native -Wall -Wextra -Werror
 *
 * Implements the EXACT same protocol v2 binary format, exit codes (1..7), post-open fstat
 * aliasing guard before ftruncate(0), strict NaN/Inf + domain + survey-design validation,
 * sequential quantile weight reduction, 4th-order cumulant tiny-gamma CARA stabilization,
 * PSU-aggregated Rao-Wu stratified-cluster SplitMix64 bootstrap with the SAME fused
 * 4-replicate x 6-channel loop structure, and compute-only hardware timer boundaries as
 * dist/planav_arm64 and baselines/c/planav_c_simd.c.
 */

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define IN_MAGIC             0x3156414E414C5050ULL
#define OUT_MAGIC            0x3154554F56414C50ULL
#define PROTO_VERSION        2U
#define HDR_BYTES            64U
#define P_TILE_MAX           16U
#define WS_LIMIT_BYTES       (256ULL * 1024ULL * 1024ULL)
#define CARA_CUMULANT_THRESH 1.0e-3

typedef struct __attribute__((packed)) {
    uint64_t magic;
    uint32_t version;
    uint32_t N;
    uint32_t P;
    uint32_t S;
    uint32_t G;
    uint32_t B;
    uint64_t seed;
    uint32_t H;
    uint32_t C;
    uint64_t reserved[2];
} PlanAvInHdr;

typedef struct __attribute__((packed)) {
    uint64_t magic;
    uint32_t version;
    uint32_t N;
    uint32_t P;
    uint32_t S;
    uint32_t G;
    uint32_t B;
    uint64_t cntvct_ticks;
    uint64_t cntfrq_hz;
    uint64_t elapsed_ns;
    uint64_t reserved;
} PlanAvOutHdr;

static inline uint64_t read_timer_ticks(void) {
#if defined(__aarch64__)
    uint64_t v;
    __asm__ __volatile__("isb\n\tmrs %0, cntvct_el0" : "=r"(v) :: "memory");
    return v;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

static inline uint64_t read_timer_freq(void) {
#if defined(__aarch64__)
    uint64_t f;
    __asm__ __volatile__("mrs %0, cntfrq_el0" : "=r"(f));
    return f;
#else
    return 1000000000ULL;
#endif
}

static inline uint64_t ticks_to_ns_safe(uint64_t ticks, uint64_t freq) {
    uint64_t sec = ticks / freq;
    uint64_t rem = ticks % freq;
    return sec * 1000000000ULL + (rem * 1000000000ULL) / freq;
}

static inline int is_finite_f64(double v) {
    uint64_t bits;
    memcpy(&bits, &v, sizeof(bits));
    return ((bits >> 52) & 0x7FFULL) != 0x7FFULL;
}

static void sift_xwic(double *x, double *w, double *inc, uint32_t *cid, size_t root, size_t limit) {
    while (1) {
        size_t child = 2 * root + 1;
        if (child >= limit) break;
        size_t best = child;
        if (child + 1 < limit && x[child + 1] > x[child]) best = child + 1;
        if (x[best] > x[root]) {
            double tx = x[root]; x[root] = x[best]; x[best] = tx;
            double tw = w[root]; w[root] = w[best]; w[best] = tw;
            double ti = inc[root]; inc[root] = inc[best]; inc[best] = ti;
            uint32_t tc = cid[root]; cid[root] = cid[best]; cid[best] = tc;
            root = best;
        } else {
            break;
        }
    }
}

static void heapsort_xwic(double *x, double *w, double *inc, uint32_t *cid, size_t n) {
    if (n <= 1) return;
    for (size_t i = n / 2; i > 0; --i) sift_xwic(x, w, inc, cid, i - 1, n);
    for (size_t end = n - 1; end > 0; --end) {
        double tx = x[0]; x[0] = x[end]; x[end] = tx;
        double tw = w[0]; w[0] = w[end]; w[end] = tw;
        double ti = inc[0]; inc[0] = inc[end]; inc[end] = ti;
        uint32_t tc = cid[0]; cid[0] = cid[end]; cid[end] = tc;
        sift_xwic(x, w, inc, cid, 0, end);
    }
}

static void sift_f64(double *a, size_t root, size_t limit) {
    while (1) {
        size_t child = 2 * root + 1;
        if (child >= limit) break;
        size_t best = child;
        if (child + 1 < limit && a[child + 1] > a[child]) best = child + 1;
        if (a[best] > a[root]) {
            double t = a[root]; a[root] = a[best]; a[best] = t;
            root = best;
        } else {
            break;
        }
    }
}

static void heapsort_f64(double *a, size_t n) {
    if (n <= 1) return;
    for (size_t i = n / 2; i > 0; --i) sift_f64(a, i - 1, n);
    for (size_t end = n - 1; end > 0; --end) {
        double t = a[0]; a[0] = a[end]; a[end] = t;
        sift_f64(a, 0, end);
    }
}

static inline uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    const char *in_path = argv[1];
    const char *out_path = argv[2];

    int fd = open(in_path, O_RDONLY);
    if (fd < 0) return 2;
    struct stat ist;
    if (fstat(fd, &ist) != 0) { close(fd); return 2; }
    if (ist.st_size < (off_t)HDR_BYTES) { close(fd); return 2; }
    size_t in_size = (size_t)ist.st_size;

    void *in_map = mmap(NULL, in_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (in_map == MAP_FAILED) return 2;

    /* Fast-fail pre-compute alias check (TOCTOU-safe check also enforced on open out_fd before ftruncate) */
    if (strcmp(in_path, out_path) == 0) { munmap(in_map, in_size); return 4; }
    struct stat ost;
    if (stat(out_path, &ost) == 0 && ost.st_dev == ist.st_dev && ost.st_ino == ist.st_ino) {
        munmap(in_map, in_size);
        return 4;
    }

    PlanAvInHdr hdr;
    memcpy(&hdr, in_map, HDR_BYTES);
    if (hdr.magic != IN_MAGIC || hdr.version != PROTO_VERSION) { munmap(in_map, in_size); return 3; }
    if ((hdr.reserved[0] | hdr.reserved[1]) != 0ULL) { munmap(in_map, in_size); return 3; }
    if (hdr.N == 0U || hdr.N > 2000000U || hdr.P == 0U || hdr.P > 100000U ||
        hdr.S == 0U || hdr.S > 8U || hdr.G == 0U || hdr.G > 4U || hdr.B > 100000U ||
        hdr.H == 0U || hdr.H > hdr.N || hdr.C < hdr.H || hdr.C > hdr.N) {
        munmap(in_map, in_size);
        return 3;
    }

    uint64_t N = hdr.N, P = hdr.P, S = hdr.S, G = hdr.G, B = hdr.B, H = hdr.H, C = hdr.C;
    uint64_t f64_elems = 3ULL * N + 3ULL * P + 2ULL * S + G;
    uint64_t u32_elems = N + H;
    if (f64_elems > (UINT64_MAX - HDR_BYTES) / 8ULL) { munmap(in_map, in_size); return 3; }
    uint64_t f64_bytes = HDR_BYTES + 8ULL * f64_elems;
    if (u32_elems > (UINT64_MAX - f64_bytes) / 4ULL) { munmap(in_map, in_size); return 3; }
    uint64_t expected_bytes = f64_bytes + 4ULL * u32_elems;
    if (in_size != expected_bytes) { munmap(in_map, in_size); return 3; }

    const double *base = (const double *)((const uint8_t *)in_map + HDR_BYTES);
    const double *x_in = base;
    const double *w_in = x_in + N;
    const double *inc_in = w_in + N;
    const double *D_ptr = inc_in + N;
    const double *c_ptr = D_ptr + P;
    const double *M_ptr = c_ptr + P;
    const double *a_ptr = M_ptr + P;
    const double *u_ptr = a_ptr + S;
    const double *gamma_ptr = u_ptr + S;
    const uint32_t *cid_in = (const uint32_t *)(gamma_ptr + G);
    const uint32_t *ss_in = cid_in + N;

    /* Strict finiteness, domain, and survey-design validation (exit 7) */
    double chk_wx = 0.0, chk_w = 0.0;
    for (uint64_t i = 0; i < N; ++i) {
        if (!is_finite_f64(x_in[i]) || !(x_in[i] >= 0.0)) { munmap(in_map, in_size); return 7; }
        if (!is_finite_f64(w_in[i]) || !(w_in[i] > 0.0))  { munmap(in_map, in_size); return 7; }
        if (!is_finite_f64(inc_in[i]))                    { munmap(in_map, in_size); return 7; }
        if ((uint64_t)cid_in[i] >= C)                     { munmap(in_map, in_size); return 7; }
        chk_wx += x_in[i] * w_in[i];
        chk_w += w_in[i];
    }
    if (!is_finite_f64(chk_wx) || !(chk_wx > 0.0) || !is_finite_f64(chk_w) || !(chk_w > 0.0)) {
        munmap(in_map, in_size);
        return 7;
    }
    uint64_t ss_sum = 0;
    for (uint64_t h = 0; h < H; ++h) {
        if (ss_in[h] == 0U) { munmap(in_map, in_size); return 7; }
        ss_sum += (uint64_t)ss_in[h];
        if (ss_sum > C) { munmap(in_map, in_size); return 7; }
    }
    if (ss_sum != C) { munmap(in_map, in_size); return 7; }

    double max_M = 0.0;
    for (uint64_t p = 0; p < P; ++p) {
        if (!is_finite_f64(D_ptr[p]) || !(D_ptr[p] >= 0.0)) { munmap(in_map, in_size); return 7; }
        if (!is_finite_f64(c_ptr[p]) || !(c_ptr[p] >= 0.0) || !(c_ptr[p] <= 1.0)) { munmap(in_map, in_size); return 7; }
        if (!is_finite_f64(M_ptr[p]) || !(M_ptr[p] >= D_ptr[p])) { munmap(in_map, in_size); return 7; }
        if (M_ptr[p] > max_M) max_M = M_ptr[p];
    }
    for (uint64_t s = 0; s < S; ++s) {
        if (!is_finite_f64(a_ptr[s]) || !(a_ptr[s] >= 0.0)) { munmap(in_map, in_size); return 7; }
        if (!is_finite_f64(u_ptr[s]) || !(u_ptr[s] >= 0.0)) { munmap(in_map, in_size); return 7; }
    }
    for (uint64_t g = 0; g < G; ++g) {
        if (!is_finite_f64(gamma_ptr[g]) || !(gamma_ptr[g] > 0.0)) { munmap(in_map, in_size); return 7; }
        if (!(gamma_ptr[g] * max_M <= 600.0)) { munmap(in_map, in_size); return 7; }
    }

    /* Workspace sizing & 256 MiB memory ceiling OUTSIDE compute timer (exit 6) */
    uint64_t N_pad = (N + 1ULL) & ~1ULL;
    uint64_t C_pad = (C + 1ULL) & ~1ULL;
    uint64_t pt_stride = 7ULL + S + G;
    uint64_t bt_stride = 3ULL * (2ULL + G);
    uint64_t out_size = HDR_BYTES + 8ULL * P * pt_stride + (B > 0 ? 8ULL * P * bt_stride : 0ULL);
    uint64_t p_tile = (B > 0) ? (P < P_TILE_MAX ? P : P_TILE_MAX) : 0ULL;

    uint64_t ws_bytes = 2048ULL + 7ULL * N_pad * 8ULL + ((4ULL * N_pad + 15ULL) & ~15ULL) + ((out_size + 15ULL) & ~15ULL);
    if (B > 0) {
        if (C_pad > WS_LIMIT_BYTES / (p_tile * 72ULL) || B > WS_LIMIT_BYTES / (p_tile * (2ULL + G) * 8ULL)) {
            munmap(in_map, in_size);
            return 6;
        }
        ws_bytes += 2ULL * C_pad * 8ULL
                  + p_tile * 9ULL * C_pad * 8ULL
                  + 4ULL * C_pad * 8ULL
                  + ((4ULL * C_pad + 15ULL) & ~15ULL)
                  + p_tile * (2ULL + G) * B * 8ULL;
    }
    if (ws_bytes > WS_LIMIT_BYTES) {
        munmap(in_map, in_size);
        return 6;
    }

    double *x_s = (double *)calloc(N_pad, sizeof(double));
    double *w_s = (double *)calloc(N_pad, sizeof(double));
    double *inc_s = (double *)calloc(N_pad, sizeof(double));
    uint32_t *cid_s = (uint32_t *)calloc(N_pad, sizeof(uint32_t));
    double *thresh = (double *)calloc(N_pad, sizeof(double));
    double *w_inc = (double *)calloc(N_pad, sizeof(double));
    double *oop_buf = (double *)calloc(N_pad, sizeof(double));
    double *pay_buf = (double *)calloc(N_pad, sizeof(double));
    uint8_t *out_buf = (uint8_t *)calloc(1, out_size);
    double *w_c = (B > 0) ? (double *)calloc(C_pad, sizeof(double)) : NULL;
    double *wx_c = (B > 0) ? (double *)calloc(C_pad, sizeof(double)) : NULL;
    double *tile_buf = (B > 0) ? (double *)calloc(p_tile * 9ULL * C_pad, sizeof(double)) : NULL;
    double *fb_buf = (B > 0) ? (double *)calloc(4ULL * C_pad, sizeof(double)) : NULL;
    uint32_t *cnt_buf = (B > 0) ? (uint32_t *)calloc(C_pad, sizeof(uint32_t)) : NULL;
    double *boot_mat = (B > 0) ? (double *)calloc(p_tile * (2ULL + G) * B, sizeof(double)) : NULL;

    if (!x_s || !w_s || !inc_s || !cid_s || !thresh || !w_inc || !oop_buf || !pay_buf || !out_buf ||
        (B > 0 && (!w_c || !wx_c || !tile_buf || !fb_buf || !cnt_buf || !boot_mat))) {
        munmap(in_map, in_size);
        return 6;
    }

    /* ==================== START COMPUTE-ONLY TIMER ==================== */
    uint64_t t_start = read_timer_ticks();

    int is_sorted = 1;
    double prev_x = 0.0;
    for (uint64_t i = 0; i < N; ++i) {
        x_s[i] = x_in[i];
        w_s[i] = w_in[i];
        inc_s[i] = inc_in[i];
        cid_s[i] = cid_in[i];
        if (x_s[i] < prev_x) is_sorted = 0;
        prev_x = x_s[i];
    }
    if (!is_sorted) heapsort_xwic(x_s, w_s, inc_s, cid_s, N);

    /* Exact sequential W_tot matching cum_w[N-1] identically across all engines */
    double W_tot = 0.0, X_tot = 0.0, W_inc_pos = 0.0;
    for (uint64_t i = 0; i < N; ++i) {
        W_tot += w_s[i];
        X_tot += w_s[i] * x_s[i];
        if (inc_s[i] > 0.0) {
            thresh[i] = 0.10 * inc_s[i];
            w_inc[i] = w_s[i];
            W_inc_pos += w_s[i];
        } else {
            thresh[i] = 1e300;
            w_inc[i] = 0.0;
        }
    }
    if (N_pad > N) { thresh[N] = 1e300; w_inc[N] = 0.0; }

    double t90 = 0.90 * W_tot, t95 = 0.95 * W_tot, t99 = 0.99 * W_tot;
    uint64_t i90 = N - 1, i95 = N - 1, i99 = N - 1;
    double W_at_i95 = W_tot;
    int f90 = 0, f95 = 0, f99 = 0;
    double cum_w = 0.0;
    for (uint64_t i = 0; i < N; ++i) {
        cum_w += w_s[i];
        if (!f90 && cum_w >= t90) { i90 = i; f90 = 1; }
        if (!f95 && cum_w >= t95) { i95 = i; W_at_i95 = cum_w; f95 = 1; }
        if (!f99 && cum_w >= t99) { i99 = i; f99 = 1; }
    }

    if (B > 0) {
        memset(w_c, 0, C_pad * sizeof(double));
        memset(wx_c, 0, C_pad * sizeof(double));
        for (uint64_t i = 0; i < N; ++i) {
            uint32_t c = cid_s[i];
            w_c[c] += w_s[i];
            wx_c[c] += w_s[i] * x_s[i];
        }
    }

    double *pt_out = (double *)(out_buf + HDR_BYTES);
    double *bt_out = pt_out + P * pt_stride;
    double m_tile[P_TILE_MAX];
    double mu_tile[P_TILE_MAX];
    uint64_t smask_tile[P_TILE_MAX];

    for (uint64_t p0 = 0; p0 < P; ) {
        uint64_t tile_len = (B == 0) ? (P - p0) : ((P - p0 < p_tile) ? (P - p0) : p_tile);

        for (uint64_t t = 0; t < tile_len; ++t) {
            uint64_t p = p0 + t;
            double Dp = D_ptr[p], cp = c_ptr[p], Mp = M_ptr[p];

            double sum_pay = 0.0, sum_oop = 0.0, sum_cat = 0.0;
            double sl_acc[8] = {0};

            for (uint64_t i = 0; i < N; ++i) {
                double xi = x_s[i], wi = w_s[i];
                double d_part = xi < Dp ? xi : Dp;
                double exc = xi > Dp ? (xi - Dp) : 0.0;
                double raw_oop = d_part + cp * exc;
                double oopi = raw_oop < Mp ? raw_oop : Mp;
                double payi = xi - oopi;
                oop_buf[i] = oopi;
                pay_buf[i] = payi;
                sum_pay += wi * payi;
                sum_oop += wi * oopi;
                if (oopi > thresh[i]) sum_cat += w_inc[i];
                for (uint64_t s = 0; s < S; ++s) {
                    double l = payi - a_ptr[s];
                    if (l < 0.0) l = 0.0;
                    if (l > u_ptr[s]) l = u_ptr[s];
                    sl_acc[s] += wi * l;
                }
            }

            double *row = pt_out + p * pt_stride;
            double mean_oop = sum_oop / W_tot;
            row[0] = sum_pay / X_tot;
            row[1] = mean_oop;
            row[2] = oop_buf[i90];
            row[3] = oop_buf[i95];
            row[4] = oop_buf[i99];
            double tail_sum = (W_at_i95 - 0.95 * W_tot) * oop_buf[i95];
            for (uint64_t i = i95 + 1; i < N; ++i) tail_sum += w_s[i] * oop_buf[i];
            row[5] = tail_sum / (0.05 * W_tot);
            row[6] = (W_inc_pos > 0.0) ? (sum_cat / W_inc_pos) : 0.0;
            for (uint64_t s = 0; s < S; ++s) row[7 + s] = sl_acc[s] / W_tot;

            double *tbase = (B > 0) ? (tile_buf + t * 9ULL * C_pad) : NULL;
            if (B > 0) {
                memset(tbase, 0, 9ULL * C_pad * sizeof(double));
                double *y_oop = tbase + 0ULL * C_pad;
                double *y_pay = tbase + 1ULL * C_pad;
                for (uint64_t i = 0; i < N; ++i) {
                    uint32_t c = cid_s[i];
                    double wi = w_s[i];
                    y_oop[c] += wi * oop_buf[i];
                    y_pay[c] += wi * pay_buf[i];
                }
            }

            double mp = oop_buf[N - 1];
            double delta = mp - oop_buf[0];
            uint64_t smask = 0ULL;
            for (uint64_t g = 0; g < G; ++g) {
                if (gamma_ptr[g] * delta < CARA_CUMULANT_THRESH) smask |= (1ULL << g);
            }
            if (B > 0) {
                m_tile[t] = mp;
                mu_tile[t] = mean_oop;
                smask_tile[t] = smask;
            }

            double mu2 = 0.0, mu3 = 0.0, k4 = 0.0;
            if (smask != 0ULL) {
                double s2 = 0.0, s3 = 0.0, s4 = 0.0;
                double *y_m2 = (B > 0) ? (tbase + 6ULL * C_pad) : NULL;
                double *y_m3 = (B > 0) ? (tbase + 7ULL * C_pad) : NULL;
                double *y_m4 = (B > 0) ? (tbase + 8ULL * C_pad) : NULL;
                for (uint64_t i = 0; i < N; ++i) {
                    double d = oop_buf[i] - mean_oop;
                    double d2 = d * d;
                    double d3 = d2 * d;
                    double d4 = d2 * d2;
                    double wi = w_s[i];
                    s2 += wi * d2;
                    s3 += wi * d3;
                    s4 += wi * d4;
                    if (B > 0) {
                        uint32_t c = cid_s[i];
                        y_m2[c] += wi * d2;
                        y_m3[c] += wi * d3;
                        y_m4[c] += wi * d4;
                    }
                }
                mu2 = s2 / W_tot;
                mu3 = s3 / W_tot;
                double mu4 = s4 / W_tot;
                k4 = mu4 - 3.0 * mu2 * mu2;
            }

            for (uint64_t g = 0; g < G; ++g) {
                double gg = gamma_ptr[g];
                if ((smask >> g) & 1ULL) {
                    double gg2 = gg * gg;
                    row[7 + S + g] = 0.5 * gg * mu2 + (1.0 / 6.0) * gg2 * mu3 + (1.0 / 24.0) * gg2 * gg * k4;
                } else {
                    double *y_eg = (B > 0) ? (tbase + (2ULL + g) * C_pad) : NULL;
                    double s_acc = 0.0;
                    for (uint64_t i = 0; i < N; ++i) {
                        double wev = w_s[i] * exp(gg * (oop_buf[i] - mp));
                        s_acc += wev;
                        if (y_eg) y_eg[cid_s[i]] += wev;
                    }
                    row[7 + S + g] = mp + log(s_acc / W_tot) / gg - mean_oop;
                }
            }
        }

        if (B > 0) {
            uint64_t rng = hdr.seed;
            uint64_t n_metrics = 2ULL + G;
            for (uint64_t b = 0; b < B; b += 4) {
                uint64_t batch = (B - b < 4) ? (B - b) : 4;
                double W_b[4] = {0}, X_b[4] = {0};
                for (uint64_t r = 0; r < batch; ++r) {
                    memset(cnt_buf, 0, C_pad * sizeof(uint32_t));
                    double *fr = fb_buf + r * C_pad;
                    uint64_t off = 0;
                    for (uint64_t h = 0; h < H; ++h) {
                        uint64_t mh = (uint64_t)ss_in[h];
                        if (mh == 1ULL) {
                            fr[off] = 1.0;
                        } else {
                            uint64_t draws = mh - 1ULL;
                            for (uint64_t d = 0; d < draws; ++d) {
                                uint64_t j = splitmix64_next(&rng) % mh;
                                cnt_buf[off + j] += 1U;
                            }
                            double scale = (double)mh / (double)draws;
                            for (uint64_t j = 0; j < mh; ++j) {
                                fr[off + j] = (double)cnt_buf[off + j] * scale;
                            }
                        }
                        off += mh;
                    }
                    if (C_pad > C) fr[C] = 0.0;

                    double wb_acc = 0.0, xb_acc = 0.0;
                    for (uint64_t c = 0; c < C; ++c) {
                        wb_acc += fr[c] * w_c[c];
                        xb_acc += fr[c] * wx_c[c];
                    }
                    if (!(wb_acc > 0.0) || !(xb_acc > 0.0)) {
                        free(boot_mat); free(cnt_buf); free(fb_buf); free(tile_buf);
                        free(wx_c); free(w_c); free(out_buf); free(pay_buf); free(oop_buf);
                        free(w_inc); free(thresh); free(cid_s); free(inc_s); free(w_s); free(x_s);
                        munmap(in_map, in_size);
                        return 7;
                    }
                    W_b[r] = wb_acc;
                    X_b[r] = xb_acc;
                }

                const double *f0 = fb_buf;
                const double *f1 = (batch >= 2) ? (fb_buf + 1ULL * C_pad) : f0;
                const double *f2 = (batch >= 3) ? (fb_buf + 2ULL * C_pad) : f0;
                const double *f3 = (batch >= 4) ? (fb_buf + 3ULL * C_pad) : f0;

                /* Matched fused 4-replicate x 6-channel inner loop (same structure as ARM64 & NEON-C!) */
                for (uint64_t t = 0; t < tile_len; ++t) {
                    const double *tbase = tile_buf + t * 9ULL * C_pad;
                    const double *yo = tbase + 0ULL * C_pad;
                    const double *yp = tbase + 1ULL * C_pad;
                    const double *ye0 = tbase + 2ULL * C_pad;
                    const double *ye1 = (G >= 2) ? (tbase + 3ULL * C_pad) : ye0;
                    const double *ye2 = (G >= 3) ? (tbase + 4ULL * C_pad) : ye0;
                    const double *ye3 = (G >= 4) ? (tbase + 5ULL * C_pad) : ye0;

                    double ap0 = 0.0, ap1 = 0.0, ap2 = 0.0, ap3 = 0.0;
                    double ao0 = 0.0, ao1 = 0.0, ao2 = 0.0, ao3 = 0.0;
                    double a00 = 0.0, a01 = 0.0, a02 = 0.0, a03 = 0.0;
                    double a10 = 0.0, a11 = 0.0, a12 = 0.0, a13 = 0.0;
                    double a20 = 0.0, a21 = 0.0, a22 = 0.0, a23 = 0.0;
                    double a30 = 0.0, a31 = 0.0, a32 = 0.0, a33 = 0.0;

                    for (uint64_t c = 0; c < C; ++c) {
                        double w0 = f0[c], w1 = f1[c], w2 = f2[c], w3 = f3[c];
                        double v = yp[c];
                        ap0 += w0 * v; ap1 += w1 * v; ap2 += w2 * v; ap3 += w3 * v;
                        v = yo[c];
                        ao0 += w0 * v; ao1 += w1 * v; ao2 += w2 * v; ao3 += w3 * v;
                        v = ye0[c];
                        a00 += w0 * v; a01 += w1 * v; a02 += w2 * v; a03 += w3 * v;
                        v = ye1[c];
                        a10 += w0 * v; a11 += w1 * v; a12 += w2 * v; a13 += w3 * v;
                        v = ye2[c];
                        a20 += w0 * v; a21 += w1 * v; a22 += w2 * v; a23 += w3 * v;
                        v = ye3[c];
                        a30 += w0 * v; a31 += w1 * v; a32 += w2 * v; a33 += w3 * v;
                    }

                    double sp[4] = { ap0, ap1, ap2, ap3 };
                    double so[4] = { ao0, ao1, ao2, ao3 };
                    double se[4][4] = {
                        { a00, a01, a02, a03 },
                        { a10, a11, a12, a13 },
                        { a20, a21, a22, a23 },
                        { a30, a31, a32, a33 }
                    };

                    double sm2[4] = {0}, sm3[4] = {0}, sm4[4] = {0};
                    uint64_t smask = smask_tile[t];
                    if (smask != 0ULL) {
                        const double *ym2 = tbase + 6ULL * C_pad;
                        const double *ym3 = tbase + 7ULL * C_pad;
                        const double *ym4 = tbase + 8ULL * C_pad;
                        double m20 = 0.0, m21 = 0.0, m22 = 0.0, m23 = 0.0;
                        double m30 = 0.0, m31 = 0.0, m32 = 0.0, m33 = 0.0;
                        double m40 = 0.0, m41 = 0.0, m42 = 0.0, m43 = 0.0;
                        for (uint64_t c = 0; c < C; ++c) {
                            double w0 = f0[c], w1 = f1[c], w2 = f2[c], w3 = f3[c];
                            double v2 = ym2[c], v3 = ym3[c], v4 = ym4[c];
                            m20 += w0 * v2; m21 += w1 * v2; m22 += w2 * v2; m23 += w3 * v2;
                            m30 += w0 * v3; m31 += w1 * v3; m32 += w2 * v3; m33 += w3 * v3;
                            m40 += w0 * v4; m41 += w1 * v4; m42 += w2 * v4; m43 += w3 * v4;
                        }
                        sm2[0] = m20; sm2[1] = m21; sm2[2] = m22; sm2[3] = m23;
                        sm3[0] = m30; sm3[1] = m31; sm3[2] = m32; sm3[3] = m33;
                        sm4[0] = m40; sm4[1] = m41; sm4[2] = m42; sm4[3] = m43;
                    }

                    double *bm = boot_mat + t * n_metrics * B;
                    for (uint64_t r = 0; r < batch; ++r) {
                        double moop_b = so[r] / W_b[r];
                        bm[0 * B + b + r] = sp[r] / X_b[r];
                        bm[1 * B + b + r] = moop_b;
                        double mu2_b = 0.0, mu3_b = 0.0, k4_b = 0.0;
                        if (smask != 0ULL) {
                            double m2_b = sm2[r] / W_b[r];
                            double m3_b = sm3[r] / W_b[r];
                            double m4_b = sm4[r] / W_b[r];
                            double db = moop_b - mu_tile[t];
                            double db2 = db * db;
                            mu2_b = m2_b - db2;
                            if (mu2_b <= 0.0) {
                                mu2_b = 0.0;
                            } else {
                                mu3_b = m3_b - 3.0 * m2_b * db + 2.0 * db2 * db;
                                double mu4_b = m4_b - 4.0 * m3_b * db + 6.0 * m2_b * db2 - 3.0 * db2 * db2;
                                k4_b = mu4_b - 3.0 * mu2_b * mu2_b;
                            }
                        }
                        for (uint64_t g = 0; g < G; ++g) {
                            double gg = gamma_ptr[g];
                            if ((smask >> g) & 1ULL) {
                                if (mu2_b <= 0.0) {
                                    bm[(2ULL + g) * B + b + r] = 0.0;
                                } else {
                                    double gg2 = gg * gg;
                                    bm[(2ULL + g) * B + b + r] =
                                        0.5 * gg * mu2_b + (1.0 / 6.0) * gg2 * mu3_b + (1.0 / 24.0) * gg2 * gg * k4_b;
                                }
                            } else {
                                bm[(2ULL + g) * B + b + r] = m_tile[t] + log(se[g][r] / W_b[r]) / gg - moop_b;
                            }
                        }
                    }
                }
            }

            for (uint64_t t = 0; t < tile_len; ++t) {
                uint64_t p = p0 + t;
                double *dst = bt_out + p * bt_stride;
                for (uint64_t k = 0; k < n_metrics; ++k) {
                    double *arr = boot_mat + (t * n_metrics + k) * B;
                    double se_val = 0.0;
                    if (B >= 2) {
                        double sum = 0.0;
                        for (uint64_t b = 0; b < B; ++b) sum += arr[b];
                        double mean = sum / (double)B;
                        double sse = 0.0;
                        for (uint64_t b = 0; b < B; ++b) {
                            double d = arr[b] - mean;
                            sse += d * d;
                        }
                        se_val = sqrt(sse / (double)(B - 1));
                    }
                    heapsort_f64(arr, B);
                    double p_lo = 0.025 * (double)(B - 1);
                    size_t lo0 = (size_t)floor(p_lo), hi0 = (size_t)ceil(p_lo);
                    double ci_lo = arr[lo0] + (p_lo - (double)lo0) * (arr[hi0] - arr[lo0]);
                    double p_hi = 0.975 * (double)(B - 1);
                    size_t lo1 = (size_t)floor(p_hi), hi1 = (size_t)ceil(p_hi);
                    double ci_hi = arr[lo1] + (p_hi - (double)lo1) * (arr[hi1] - arr[lo1]);
                    dst[3 * k + 0] = se_val;
                    dst[3 * k + 1] = ci_lo;
                    dst[3 * k + 2] = ci_hi;
                }
            }
        }
        p0 += tile_len;
    }

    uint64_t t_end = read_timer_ticks();
    uint64_t freq = read_timer_freq();
    uint64_t ticks = t_end - t_start;
    uint64_t elapsed_ns = ticks_to_ns_safe(ticks, freq);
    /* ==================== STOP COMPUTE-ONLY TIMER ==================== */

    PlanAvOutHdr ohdr;
    ohdr.magic = OUT_MAGIC;
    ohdr.version = PROTO_VERSION;
    ohdr.N = hdr.N;
    ohdr.P = hdr.P;
    ohdr.S = hdr.S;
    ohdr.G = hdr.G;
    ohdr.B = hdr.B;
    ohdr.cntvct_ticks = ticks;
    ohdr.cntfrq_hz = freq;
    ohdr.elapsed_ns = elapsed_ns;
    ohdr.reserved = 0ULL;
    memcpy(out_buf, &ohdr, HDR_BYTES);

    /* TOCTOU-safe output open: O_WRONLY | O_CREAT (NO O_TRUNC), fstat(ofd), then ftruncate(ofd, 0) */
    int ofd = open(out_path, O_WRONLY | O_CREAT, 0644);
    if (ofd < 0) return 4;
    struct stat ofst;
    if (fstat(ofd, &ofst) != 0 || (ofst.st_dev == ist.st_dev && ofst.st_ino == ist.st_ino)) {
        close(ofd);
        return 4;
    }
    if (ftruncate(ofd, 0) != 0) {
        close(ofd);
        return 5;
    }
    size_t rem = out_size;
    const uint8_t *wp = out_buf;
    while (rem > 0) {
        ssize_t n = write(ofd, wp, rem);
        if (n <= 0) { close(ofd); return 5; }
        wp += (size_t)n;
        rem -= (size_t)n;
    }
    close(ofd);

    printf("planav_ok N=%u P=%u S=%u G=%u B=%u cntvct_ticks=%llu cntfrq_hz=%llu elapsed_ns=%llu\n",
           hdr.N, hdr.P, hdr.S, hdr.G, hdr.B,
           (unsigned long long)ticks, (unsigned long long)freq, (unsigned long long)elapsed_ns);

    free(boot_mat); free(cnt_buf); free(fb_buf); free(tile_buf);
    free(wx_c); free(w_c); free(out_buf); free(pay_buf); free(oop_buf);
    free(w_inc); free(thresh); free(cid_s); free(inc_s); free(w_s); free(x_s);
    munmap(in_map, in_size);
    return 0;
}
