/*
 * Matched Scalar-C Baseline for planav-silicon.
 * Compiled with: clang -O3 -fno-tree-vectorize -fno-slp-vectorize -mcpu=native -Wall -Wextra -Werror
 *
 * Implements the EXACT same binary format, exit codes (1..7), aliasing guard, strict
 * NaN/Inf + domain validation, algorithm, SplitMix64 bootstrap, and compute-only hardware
 * timer boundaries as dist/planav_arm64 and baselines/c/planav_c_simd.c.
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

#define IN_MAGIC  0x3156414E414C5050ULL
#define OUT_MAGIC 0x3154554F56414C50ULL
#define HDR_BYTES 64U
#define P_TILE_MAX 16U

typedef struct __attribute__((packed)) {
    uint64_t magic;
    uint32_t version;
    uint32_t N;
    uint32_t P;
    uint32_t S;
    uint32_t G;
    uint32_t B;
    uint64_t seed;
    uint64_t reserved[3];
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

static void sift_xwi(double *x, double *w, double *inc, size_t root, size_t limit) {
    while (1) {
        size_t child = 2 * root + 1;
        if (child >= limit) break;
        size_t best = child;
        if (child + 1 < limit && x[child + 1] > x[child]) best = child + 1;
        if (x[best] > x[root]) {
            double tx = x[root]; x[root] = x[best]; x[best] = tx;
            double tw = w[root]; w[root] = w[best]; w[best] = tw;
            double ti = inc[root]; inc[root] = inc[best]; inc[best] = ti;
            root = best;
        } else {
            break;
        }
    }
}

static void heapsort_xwi(double *x, double *w, double *inc, size_t n) {
    if (n <= 1) return;
    for (size_t i = n / 2; i > 0; --i) sift_xwi(x, w, inc, i - 1, n);
    for (size_t end = n - 1; end > 0; --end) {
        double tx = x[0]; x[0] = x[end]; x[end] = tx;
        double tw = w[0]; w[0] = w[end]; w[end] = tw;
        double ti = inc[0]; inc[0] = inc[end]; inc[end] = ti;
        sift_xwi(x, w, inc, 0, end);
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

    if (strcmp(in_path, out_path) == 0) { munmap(in_map, in_size); return 4; }
    struct stat ost;
    if (stat(out_path, &ost) == 0 && ost.st_dev == ist.st_dev && ost.st_ino == ist.st_ino) {
        munmap(in_map, in_size);
        return 4;
    }

    PlanAvInHdr hdr;
    memcpy(&hdr, in_map, HDR_BYTES);
    if (hdr.magic != IN_MAGIC || hdr.version != 1U) { munmap(in_map, in_size); return 3; }
    if ((hdr.reserved[0] | hdr.reserved[1] | hdr.reserved[2]) != 0ULL) { munmap(in_map, in_size); return 3; }
    if (hdr.N == 0U || hdr.N > 2000000U || hdr.P == 0U || hdr.P > 100000U ||
        hdr.S == 0U || hdr.S > 8U || hdr.G == 0U || hdr.G > 4U || hdr.B > 100000U) {
        munmap(in_map, in_size);
        return 3;
    }

    uint64_t N = hdr.N, P = hdr.P, S = hdr.S, G = hdr.G, B = hdr.B;
    uint64_t total_elems = 3ULL * N + 3ULL * P + 2ULL * S + G;
    if (total_elems > (UINT64_MAX - HDR_BYTES) / 8ULL) { munmap(in_map, in_size); return 3; }
    uint64_t expected_bytes = HDR_BYTES + 8ULL * total_elems;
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

    /* Strict finiteness & domain validation */
    double chk_wx = 0.0, chk_w = 0.0;
    for (uint64_t i = 0; i < N; ++i) {
        if (!is_finite_f64(x_in[i]) || !(x_in[i] >= 0.0)) { munmap(in_map, in_size); return 7; }
        if (!is_finite_f64(w_in[i]) || !(w_in[i] > 0.0))  { munmap(in_map, in_size); return 7; }
        if (!is_finite_f64(inc_in[i]))                    { munmap(in_map, in_size); return 7; }
        chk_wx += x_in[i] * w_in[i];
        chk_w += w_in[i];
    }
    if (!is_finite_f64(chk_wx) || !(chk_wx > 0.0) || !is_finite_f64(chk_w) || !(chk_w > 0.0)) {
        munmap(in_map, in_size);
        return 7;
    }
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

    /* Workspace allocation OUTSIDE compute timer */
    uint64_t pt_stride = 7ULL + S + G;
    uint64_t bt_stride = 3ULL * (2ULL + G);
    uint64_t out_size = HDR_BYTES + 8ULL * P * pt_stride + (B > 0 ? 8ULL * P * bt_stride : 0ULL);
    uint64_t p_tile = (B > 0) ? (P < P_TILE_MAX ? P : P_TILE_MAX) : 0ULL;

    double *x_s = (double *)malloc(N * sizeof(double));
    double *w_s = (double *)malloc(N * sizeof(double));
    double *inc_s = (double *)malloc(N * sizeof(double));
    double *thresh = (double *)malloc(N * sizeof(double));
    double *w_inc = (double *)malloc(N * sizeof(double));
    double *oop_buf = (double *)malloc(N * sizeof(double));
    double *pay_buf = (double *)malloc(N * sizeof(double));
    uint8_t *out_buf = (uint8_t *)calloc(1, out_size);
    double *tile_buf = (B > 0) ? (double *)malloc(p_tile * 6ULL * N * sizeof(double)) : NULL;
    double *wb_buf = (B > 0) ? (double *)malloc(N * sizeof(double)) : NULL;
    uint32_t *cnt_buf = (B > 0) ? (uint32_t *)malloc(N * sizeof(uint32_t)) : NULL;
    double *boot_mat = (B > 0) ? (double *)malloc(p_tile * (2ULL + G) * B * sizeof(double)) : NULL;

    if (!x_s || !w_s || !inc_s || !thresh || !w_inc || !oop_buf || !pay_buf || !out_buf ||
        (B > 0 && (!tile_buf || !wb_buf || !cnt_buf || !boot_mat))) {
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
        if (x_s[i] < prev_x) is_sorted = 0;
        prev_x = x_s[i];
    }
    if (!is_sorted) heapsort_xwi(x_s, w_s, inc_s, N);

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

    double *pt_out = (double *)(out_buf + HDR_BYTES);
    double *bt_out = pt_out + P * pt_stride;
    double m_tile[P_TILE_MAX];

    for (uint64_t p0 = 0; p0 < P; ) {
        uint64_t tile_len = (B == 0) ? (P - p0) : ((P - p0 < p_tile) ? (P - p0) : p_tile);

        for (uint64_t t = 0; t < tile_len; ++t) {
            uint64_t p = p0 + t;
            double Dp = D_ptr[p], cp = c_ptr[p], Mp = M_ptr[p];
            double *oop = (B > 0) ? (tile_buf + (t * 6ULL + 0ULL) * N) : oop_buf;
            double *pay = (B > 0) ? (tile_buf + (t * 6ULL + 1ULL) * N) : pay_buf;

            double sum_pay = 0.0, sum_oop = 0.0, sum_cat = 0.0;
            double sl_acc[8] = {0};

            for (uint64_t i = 0; i < N; ++i) {
                double xi = x_s[i], wi = w_s[i];
                double d_part = xi < Dp ? xi : Dp;
                double exc = xi > Dp ? (xi - Dp) : 0.0;
                double raw_oop = d_part + cp * exc;
                double oopi = raw_oop < Mp ? raw_oop : Mp;
                double payi = xi - oopi;
                oop[i] = oopi;
                pay[i] = payi;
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
            row[2] = oop[i90];
            row[3] = oop[i95];
            row[4] = oop[i99];
            double tail_sum = (W_at_i95 - 0.95 * W_tot) * oop[i95];
            for (uint64_t i = i95 + 1; i < N; ++i) tail_sum += w_s[i] * oop[i];
            row[5] = tail_sum / (0.05 * W_tot);
            row[6] = (W_inc_pos > 0.0) ? (sum_cat / W_inc_pos) : 0.0;
            for (uint64_t s = 0; s < S; ++s) row[7 + s] = sl_acc[s] / W_tot;

            double mp = oop[N - 1];
            if (B > 0) m_tile[t] = mp;
            for (uint64_t g = 0; g < G; ++g) {
                double gg = gamma_ptr[g];
                double *e_dst = (B > 0) ? (tile_buf + (t * 6ULL + 2ULL + g) * N) : NULL;
                double s_acc = 0.0;
                for (uint64_t i = 0; i < N; ++i) {
                    double ev = exp(gg * (oop[i] - mp));
                    s_acc += w_s[i] * ev;
                    if (e_dst) e_dst[i] = ev;
                }
                row[7 + S + g] = mp + log(s_acc / W_tot) / gg - mean_oop;
            }
        }

        if (B > 0) {
            uint64_t rng = hdr.seed;
            uint64_t n_metrics = 2ULL + G;
            for (uint64_t b = 0; b < B; ++b) {
                memset(cnt_buf, 0, N * sizeof(uint32_t));
                for (uint64_t i = 0; i < N; ++i) {
                    uint64_t idx = splitmix64_next(&rng) % N;
                    cnt_buf[idx] += 1U;
                }
                double W_b = 0.0, X_b = 0.0;
                for (uint64_t i = 0; i < N; ++i) {
                    double wbi = w_s[i] * (double)cnt_buf[i];
                    wb_buf[i] = wbi;
                    W_b += wbi;
                    X_b += wbi * x_s[i];
                }
                for (uint64_t t = 0; t < tile_len; ++t) {
                    const double *oop = tile_buf + (t * 6ULL + 0ULL) * N;
                    const double *pay = tile_buf + (t * 6ULL + 1ULL) * N;
                    double sp = 0.0, so = 0.0;
                    double se[4] = {0};
                    for (uint64_t i = 0; i < N; ++i) {
                        double wbi = wb_buf[i];
                        sp += wbi * pay[i];
                        so += wbi * oop[i];
                    }
                    for (uint64_t g = 0; g < G; ++g) {
                        const double *eg = tile_buf + (t * 6ULL + 2ULL + g) * N;
                        double acc = 0.0;
                        for (uint64_t i = 0; i < N; ++i) acc += wb_buf[i] * eg[i];
                        se[g] = acc;
                    }
                    double *bm = boot_mat + t * n_metrics * B;
                    double moop_b = so / W_b;
                    bm[0 * B + b] = sp / X_b;
                    bm[1 * B + b] = moop_b;
                    for (uint64_t g = 0; g < G; ++g) {
                        bm[(2ULL + g) * B + b] = m_tile[t] + log(se[g] / W_b) / gamma_ptr[g] - moop_b;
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
    ohdr.version = 1U;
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

    int ofd = open(out_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (ofd < 0) return 4;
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

    free(boot_mat); free(cnt_buf); free(wb_buf); free(tile_buf);
    free(out_buf); free(pay_buf); free(oop_buf); free(w_inc); free(thresh);
    free(inc_s); free(w_s); free(x_s);
    munmap(in_map, in_size);
    return 0;
}
