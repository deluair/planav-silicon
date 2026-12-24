/*
 * Matched NEON-Intrinsics C Baseline for planav-silicon.
 * Compiled with: clang -O3 -mcpu=native -Wall -Wextra -Werror
 *
 * Uses Apple Silicon <arm_neon.h> 128-bit FP64 intrinsics implementing the EXACT same
 * branchless adjudication, 4-layer stop-loss fusion, Cody-Waite degree-12 NEON exp_2d,
 * branch-free NEON ln_2d, and 4-replicate x 6-channel SplitMix64 bootstrap as dist/planav_arm64.
 */

#include <arm_neon.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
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
    uint64_t v;
    __asm__ __volatile__("isb\n\tmrs %0, cntvct_el0" : "=r"(v) :: "memory");
    return v;
}

static inline uint64_t read_timer_freq(void) {
    uint64_t f;
    __asm__ __volatile__("mrs %0, cntfrq_el0" : "=r"(f));
    return f;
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

static inline float64x2_t neon_exp_2d(float64x2_t x) {
    static const double LN2_HI = 0.693147180559890330187045037746429443359375;
    static const double LN2_LO = 5.497923018708371e-14;
    static const double INV_LN2 = 1.442695040888963407359924681001892137426646;

    x = vmaxq_f64(x, vdupq_n_f64(-700.0));
    x = vminq_f64(x, vdupq_n_f64(700.0));

    float64x2_t z = vmulq_f64(x, vdupq_n_f64(INV_LN2));
    float64x2_t kf = vrndnq_f64(z);
    int64x2_t ki = vcvtnq_s64_f64(z);
    float64x2_t r = vfmsq_f64(x, kf, vdupq_n_f64(LN2_HI));
    r = vfmsq_f64(r, kf, vdupq_n_f64(LN2_LO));

    float64x2_t p = vdupq_n_f64(1.0 / 479001600.0);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 39916800.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 3628800.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 362880.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 40320.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 5040.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 720.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 120.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 24.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 6.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(0.5), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0), p, r);

    int64x2_t exp_bits = vshlq_n_s64(vaddq_s64(ki, vdupq_n_s64(1023)), 52);
    return vmulq_f64(p, vreinterpretq_f64_s64(exp_bits));
}

static inline float64x2_t neon_ln_2d(float64x2_t x) {
    static const double LN2_HI = 0.693147180559890330187045037746429443359375;
    static const double LN2_LO = 5.497923018708371e-14;
    int64x2_t magic = vdupq_n_s64(0x3FE6A09E667F3BCDLL);
    int64x2_t mask = vdupq_n_s64(0x000FFFFFFFFFFFFFLL);

    int64x2_t u = vsubq_s64(vreinterpretq_s64_f64(x), magic);
    int64x2_t k = vshrq_n_s64(u, 52);
    float64x2_t m = vreinterpretq_f64_s64(vaddq_s64(vandq_s64(u, mask), magic));

    float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t z = vdivq_f64(vsubq_f64(m, one), vaddq_f64(m, one));
    float64x2_t w = vmulq_f64(z, z);

    float64x2_t p = vdupq_n_f64(1.0 / 19.0);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 17.0), p, w);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 15.0), p, w);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 13.0), p, w);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 11.0), p, w);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 9.0), p, w);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 7.0), p, w);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 5.0), p, w);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 3.0), p, w);
    p = vfmaq_f64(one, p, w);

    float64x2_t res = vmulq_f64(vaddq_f64(z, z), p);
    float64x2_t kf = vcvtq_f64_s64(k);
    res = vfmaq_f64(res, kf, vdupq_n_f64(LN2_LO));
    res = vfmaq_f64(res, kf, vdupq_n_f64(LN2_HI));
    return res;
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
    if (in_size != HDR_BYTES + 8ULL * total_elems) { munmap(in_map, in_size); return 3; }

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

    uint64_t N_pad = (N + 1ULL) & ~1ULL;
    uint64_t pt_stride = 7ULL + S + G;
    uint64_t bt_stride = 3ULL * (2ULL + G);
    uint64_t out_size = HDR_BYTES + 8ULL * P * pt_stride + (B > 0 ? 8ULL * P * bt_stride : 0ULL);
    uint64_t p_tile = (B > 0) ? (P < P_TILE_MAX ? P : P_TILE_MAX) : 0ULL;

    double *x_s = (double *)calloc(N_pad, sizeof(double));
    double *w_s = (double *)calloc(N_pad, sizeof(double));
    double *inc_s = (double *)calloc(N_pad, sizeof(double));
    double *thresh = (double *)calloc(N_pad, sizeof(double));
    double *w_inc = (double *)calloc(N_pad, sizeof(double));
    double *oop_buf = (double *)calloc(N_pad, sizeof(double));
    double *pay_buf = (double *)calloc(N_pad, sizeof(double));
    uint8_t *out_buf = (uint8_t *)calloc(1, out_size);
    double *tile_buf = (B > 0) ? (double *)calloc(p_tile * 6ULL * N_pad, sizeof(double)) : NULL;
    double *wb_buf = (B > 0) ? (double *)calloc(4ULL * N_pad, sizeof(double)) : NULL;
    uint32_t *cnt_buf = (B > 0) ? (uint32_t *)calloc(N_pad, sizeof(uint32_t)) : NULL;
    double *boot_mat = (B > 0) ? (double *)calloc(p_tile * (2ULL + G) * B, sizeof(double)) : NULL;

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

    double W_inc_pos = 0.0;
    for (uint64_t i = 0; i < N; ++i) {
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
    float64x2_t vW_tot = vdupq_n_f64(0.0), vX_tot = vdupq_n_f64(0.0);
    for (uint64_t i = 0; i < N_pad; i += 2) {
        float64x2_t vw = vld1q_f64(w_s + i);
        float64x2_t vx = vld1q_f64(x_s + i);
        vW_tot = vaddq_f64(vW_tot, vw);
        vX_tot = vfmaq_f64(vX_tot, vx, vw);
    }
    double W_tot = vaddvq_f64(vW_tot), X_tot = vaddvq_f64(vX_tot);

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
    float64x2_t vzero = vdupq_n_f64(0.0);

    float64x2_t va[4], vu[4];
    for (uint64_t s = 0; s < 4; ++s) {
        va[s] = (s < S) ? vdupq_n_f64(a_ptr[s]) : vzero;
        vu[s] = (s < S) ? vdupq_n_f64(u_ptr[s]) : vzero;
    }

    for (uint64_t p0 = 0; p0 < P; ) {
        uint64_t tile_len = (B == 0) ? (P - p0) : ((P - p0 < p_tile) ? (P - p0) : p_tile);

        for (uint64_t t = 0; t < tile_len; ++t) {
            uint64_t p = p0 + t;
            float64x2_t vD = vdupq_n_f64(D_ptr[p]);
            float64x2_t vc = vdupq_n_f64(c_ptr[p]);
            float64x2_t vM = vdupq_n_f64(M_ptr[p]);
            double *oop = (B > 0) ? (tile_buf + (t * 6ULL + 0ULL) * N_pad) : oop_buf;
            double *pay = (B > 0) ? (tile_buf + (t * 6ULL + 1ULL) * N_pad) : pay_buf;

            float64x2_t acc_pay = vzero, acc_oop = vzero, acc_cat = vzero;
            float64x2_t sl0 = vzero, sl1 = vzero, sl2 = vzero, sl3 = vzero;

            for (uint64_t i = 0; i < N_pad; i += 2) {
                float64x2_t vx = vld1q_f64(x_s + i);
                float64x2_t vw = vld1q_f64(w_s + i);
                float64x2_t vth = vld1q_f64(thresh + i);
                float64x2_t vwi = vld1q_f64(w_inc + i);

                float64x2_t dpart = vminq_f64(vx, vD);
                float64x2_t exc = vmaxq_f64(vsubq_f64(vx, vD), vzero);
                float64x2_t voop = vminq_f64(vfmaq_f64(dpart, exc, vc), vM);
                float64x2_t vpay = vsubq_f64(vx, voop);

                vst1q_f64(oop + i, voop);
                vst1q_f64(pay + i, vpay);

                acc_pay = vfmaq_f64(acc_pay, vw, vpay);
                acc_oop = vfmaq_f64(acc_oop, vw, voop);

                uint64x2_t mask = vcgtq_f64(voop, vth);
                float64x2_t cat_w = vreinterpretq_f64_u64(vandq_u64(mask, vreinterpretq_u64_f64(vwi)));
                acc_cat = vaddq_f64(acc_cat, cat_w);

                sl0 = vfmaq_f64(sl0, vw, vminq_f64(vmaxq_f64(vsubq_f64(vpay, va[0]), vzero), vu[0]));
                sl1 = vfmaq_f64(sl1, vw, vminq_f64(vmaxq_f64(vsubq_f64(vpay, va[1]), vzero), vu[1]));
                sl2 = vfmaq_f64(sl2, vw, vminq_f64(vmaxq_f64(vsubq_f64(vpay, va[2]), vzero), vu[2]));
                sl3 = vfmaq_f64(sl3, vw, vminq_f64(vmaxq_f64(vsubq_f64(vpay, va[3]), vzero), vu[3]));
            }

            double *row = pt_out + p * pt_stride;
            double mean_oop = vaddvq_f64(acc_oop) / W_tot;
            row[0] = vaddvq_f64(acc_pay) / X_tot;
            row[1] = mean_oop;
            row[2] = oop[i90];
            row[3] = oop[i95];
            row[4] = oop[i99];
            double tail_sum = (W_at_i95 - 0.95 * W_tot) * oop[i95];
            for (uint64_t i = i95 + 1; i < N; ++i) tail_sum += w_s[i] * oop[i];
            row[5] = tail_sum / (0.05 * W_tot);
            row[6] = (W_inc_pos > 0.0) ? (vaddvq_f64(acc_cat) / W_inc_pos) : 0.0;

            double sl_vals[4] = {
                vaddvq_f64(sl0) / W_tot, vaddvq_f64(sl1) / W_tot,
                vaddvq_f64(sl2) / W_tot, vaddvq_f64(sl3) / W_tot
            };
            for (uint64_t s = 0; s < S && s < 4; ++s) row[7 + s] = sl_vals[s];
            for (uint64_t s = 4; s < S; ++s) {
                float64x2_t vas = vdupq_n_f64(a_ptr[s]), vus = vdupq_n_f64(u_ptr[s]), acc = vzero;
                for (uint64_t i = 0; i < N_pad; i += 2) {
                    float64x2_t vpay = vld1q_f64(pay + i);
                    float64x2_t vw = vld1q_f64(w_s + i);
                    acc = vfmaq_f64(acc, vw, vminq_f64(vmaxq_f64(vsubq_f64(vpay, vas), vzero), vus));
                }
                row[7 + s] = vaddvq_f64(acc) / W_tot;
            }

            double mp = oop[N - 1];
            if (B > 0) m_tile[t] = mp;
            float64x2_t vmp = vdupq_n_f64(mp);
            double s_norm[4] = {1.0, 1.0, 1.0, 1.0};
            for (uint64_t g = 0; g < G; ++g) {
                float64x2_t vgg = vdupq_n_f64(gamma_ptr[g]);
                float64x2_t s_acc = vzero;
                if (B > 0) {
                    double *e_dst = tile_buf + (t * 6ULL + 2ULL + g) * N_pad;
                    for (uint64_t i = 0; i < N_pad; i += 2) {
                        float64x2_t voop = vld1q_f64(oop + i);
                        float64x2_t vw = vld1q_f64(w_s + i);
                        float64x2_t ve = neon_exp_2d(vmulq_f64(vsubq_f64(voop, vmp), vgg));
                        s_acc = vfmaq_f64(s_acc, vw, ve);
                        vst1q_f64(e_dst + i, ve);
                    }
                } else {
                    for (uint64_t i = 0; i < N_pad; i += 2) {
                        float64x2_t voop = vld1q_f64(oop + i);
                        float64x2_t vw = vld1q_f64(w_s + i);
                        float64x2_t ve = neon_exp_2d(vmulq_f64(vsubq_f64(voop, vmp), vgg));
                        s_acc = vfmaq_f64(s_acc, vw, ve);
                    }
                }
                s_norm[g] = vaddvq_f64(s_acc) / W_tot;
            }
            float64x2_t ln01 = neon_ln_2d(vld1q_f64(s_norm));
            float64x2_t ln23 = neon_ln_2d(vld1q_f64(s_norm + 2));
            double ln_vals[4];
            vst1q_f64(ln_vals, ln01);
            vst1q_f64(ln_vals + 2, ln23);
            for (uint64_t g = 0; g < G; ++g) {
                row[7 + S + g] = mp + ln_vals[g] / gamma_ptr[g] - mean_oop;
            }
        }

        if (B > 0) {
            uint64_t rng = hdr.seed;
            uint64_t n_metrics = 2ULL + G;
            for (uint64_t b = 0; b < B; b += 4) {
                uint64_t batch = (B - b < 4) ? (B - b) : 4;
                double W_b[4] = {0}, X_b[4] = {0};
                for (uint64_t r = 0; r < batch; ++r) {
                    memset(cnt_buf, 0, N * sizeof(uint32_t));
                    for (uint64_t i = 0; i < N; ++i) {
                        uint64_t idx = splitmix64_next(&rng) % N;
                        cnt_buf[idx] += 1U;
                    }
                    double *wb_r = wb_buf + r * N_pad;
                    for (uint64_t i = 0; i < N; ++i) {
                        wb_r[i] = w_s[i] * (double)cnt_buf[i];
                    }
                    if (N_pad > N) wb_r[N] = 0.0;
                    float64x2_t vwb = vzero, vxb = vzero;
                    for (uint64_t i = 0; i < N_pad; i += 2) {
                        float64x2_t wv = vld1q_f64(wb_r + i);
                        float64x2_t xv = vld1q_f64(x_s + i);
                        vwb = vaddq_f64(vwb, wv);
                        vxb = vfmaq_f64(vxb, wv, xv);
                    }
                    W_b[r] = vaddvq_f64(vwb);
                    X_b[r] = vaddvq_f64(vxb);
                }
                const double *wb0 = wb_buf;
                const double *wb1 = (batch >= 2) ? (wb_buf + 1 * N_pad) : wb0;
                const double *wb2 = (batch >= 3) ? (wb_buf + 2 * N_pad) : wb0;
                const double *wb3 = (batch >= 4) ? (wb_buf + 3 * N_pad) : wb0;

                for (uint64_t t = 0; t < tile_len; ++t) {
                    const double *oop = tile_buf + (t * 6ULL + 0ULL) * N_pad;
                    const double *pay = tile_buf + (t * 6ULL + 1ULL) * N_pad;
                    const double *e0 = tile_buf + (t * 6ULL + 2ULL) * N_pad;
                    const double *e1 = (G >= 2) ? (e0 + N_pad) : e0;
                    const double *e2 = (G >= 3) ? (e1 + N_pad) : e0;
                    const double *e3 = (G >= 4) ? (e2 + N_pad) : e0;

                    float64x2_t ap0 = vzero, ap1 = vzero, ap2 = vzero, ap3 = vzero;
                    float64x2_t ao0 = vzero, ao1 = vzero, ao2 = vzero, ao3 = vzero;
                    float64x2_t a00 = vzero, a01 = vzero, a02 = vzero, a03 = vzero;
                    float64x2_t a10 = vzero, a11 = vzero, a12 = vzero, a13 = vzero;
                    float64x2_t a20 = vzero, a21 = vzero, a22 = vzero, a23 = vzero;
                    float64x2_t a30 = vzero, a31 = vzero, a32 = vzero, a33 = vzero;

                    for (uint64_t i = 0; i < N_pad; i += 2) {
                        float64x2_t w0 = vld1q_f64(wb0 + i);
                        float64x2_t w1 = vld1q_f64(wb1 + i);
                        float64x2_t w2 = vld1q_f64(wb2 + i);
                        float64x2_t w3 = vld1q_f64(wb3 + i);

                        float64x2_t v = vld1q_f64(pay + i);
                        ap0 = vfmaq_f64(ap0, w0, v); ap1 = vfmaq_f64(ap1, w1, v);
                        ap2 = vfmaq_f64(ap2, w2, v); ap3 = vfmaq_f64(ap3, w3, v);

                        v = vld1q_f64(oop + i);
                        ao0 = vfmaq_f64(ao0, w0, v); ao1 = vfmaq_f64(ao1, w1, v);
                        ao2 = vfmaq_f64(ao2, w2, v); ao3 = vfmaq_f64(ao3, w3, v);

                        v = vld1q_f64(e0 + i);
                        a00 = vfmaq_f64(a00, w0, v); a01 = vfmaq_f64(a01, w1, v);
                        a02 = vfmaq_f64(a02, w2, v); a03 = vfmaq_f64(a03, w3, v);

                        v = vld1q_f64(e1 + i);
                        a10 = vfmaq_f64(a10, w0, v); a11 = vfmaq_f64(a11, w1, v);
                        a12 = vfmaq_f64(a12, w2, v); a13 = vfmaq_f64(a13, w3, v);

                        v = vld1q_f64(e2 + i);
                        a20 = vfmaq_f64(a20, w0, v); a21 = vfmaq_f64(a21, w1, v);
                        a22 = vfmaq_f64(a22, w2, v); a23 = vfmaq_f64(a23, w3, v);

                        v = vld1q_f64(e3 + i);
                        a30 = vfmaq_f64(a30, w0, v); a31 = vfmaq_f64(a31, w1, v);
                        a32 = vfmaq_f64(a32, w2, v); a33 = vfmaq_f64(a33, w3, v);
                    }

                    double sp[4] = { vaddvq_f64(ap0), vaddvq_f64(ap1), vaddvq_f64(ap2), vaddvq_f64(ap3) };
                    double so[4] = { vaddvq_f64(ao0), vaddvq_f64(ao1), vaddvq_f64(ao2), vaddvq_f64(ao3) };
                    double se[4][4] = {
                        { vaddvq_f64(a00), vaddvq_f64(a01), vaddvq_f64(a02), vaddvq_f64(a03) },
                        { vaddvq_f64(a10), vaddvq_f64(a11), vaddvq_f64(a12), vaddvq_f64(a13) },
                        { vaddvq_f64(a20), vaddvq_f64(a21), vaddvq_f64(a22), vaddvq_f64(a23) },
                        { vaddvq_f64(a30), vaddvq_f64(a31), vaddvq_f64(a32), vaddvq_f64(a33) }
                    };

                    double *bm = boot_mat + t * n_metrics * B;
                    for (uint64_t r = 0; r < batch; ++r) {
                        double moop_b = so[r] / W_b[r];
                        bm[0 * B + b + r] = sp[r] / X_b[r];
                        bm[1 * B + b + r] = moop_b;
                        double sn[4] = {1.0, 1.0, 1.0, 1.0};
                        for (uint64_t g = 0; g < G; ++g) sn[g] = se[g][r] / W_b[r];
                        double lnv[4];
                        vst1q_f64(lnv, neon_ln_2d(vld1q_f64(sn)));
                        vst1q_f64(lnv + 2, neon_ln_2d(vld1q_f64(sn + 2)));
                        for (uint64_t g = 0; g < G; ++g) {
                            bm[(2ULL + g) * B + b + r] = m_tile[t] + lnv[g] / gamma_ptr[g] - moop_b;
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
