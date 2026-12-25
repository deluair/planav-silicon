/*
 * Matched NEON-Intrinsics C Baseline for planav-silicon.
 * Compiled with: clang -O3 -mcpu=native -Wall -Wextra -Werror
 *
 * Uses Apple Silicon <arm_neon.h> 128-bit FP64 intrinsics implementing the EXACT same
 * protocol v2 format, post-open fstat aliasing guard before ftruncate(0), sequential
 * quantile weight reduction, branchless adjudication, 4-layer stop-loss fusion, Cody-Waite
 * degree-12 NEON exp_2d, branch-free NEON ln_2d, 4th-order cumulant tiny-gamma CARA
 * stabilization, and PSU-aggregated Rao-Wu stratified-cluster 4-replicate x 6-channel
 * SplitMix64 bootstrap as dist/planav_arm64.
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

static void sift_xwic(
    double *restrict x, double *restrict w, double *restrict inc, uint32_t *restrict cid,
    size_t root, size_t limit
) {
    size_t child = 2 * root + 1;
    if (child >= limit) return;
    double vx = x[root], vw = w[root], vi = inc[root];
    uint32_t vc = cid[root];
    do {
        double best_x = x[child];
        size_t best = child;
        size_t right = child + 1;
        if (right < limit) {
            double rx = x[right];
            if (rx > best_x) {
                best = right;
                best_x = rx;
            }
        }
        if (best_x <= vx) break;
        x[root] = best_x;
        w[root] = w[best];
        inc[root] = inc[best];
        cid[root] = cid[best];
        root = best;
        child = 2 * root + 1;
    } while (child < limit);
    x[root] = vx;
    w[root] = vw;
    inc[root] = vi;
    cid[root] = vc;
}

static void heapsort_xwic(
    double *restrict x, double *restrict w, double *restrict inc, uint32_t *restrict cid, size_t n
) {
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

static void sift_f64(double *restrict a, size_t root, size_t limit) {
    size_t child = 2 * root + 1;
    if (child >= limit) return;
    double val = a[root];
    do {
        double best_val = a[child];
        size_t best = child;
        size_t right = child + 1;
        if (right < limit) {
            double rv = a[right];
            if (rv > best_val) {
                best = right;
                best_val = rv;
            }
        }
        if (best_val <= val) break;
        a[root] = best_val;
        root = best;
        child = 2 * root + 1;
    } while (child < limit);
    a[root] = val;
}

static void heapsort_f64(double *restrict a, size_t n) {
    if (n <= 1) return;
    for (size_t i = n / 2; i > 0; --i) sift_f64(a, i - 1, n);
    for (size_t end = n - 1; end > 0; --end) {
        double t = a[0]; a[0] = a[end]; a[end] = t;
        sift_f64(a, 0, end);
    }
}

static __attribute__((noinline)) void pass1_plan_neon(
    const double *restrict x_s,
    const double *restrict w_s,
    const double *restrict thresh,
    const double *restrict w_inc,
    double *restrict oop_buf,
    double *restrict pay_buf,
    uint64_t N_pad,
    double Dp,
    double cp,
    double Mp,
    const double *restrict a4,
    const double *restrict u4,
    double *restrict out_pay,
    double *restrict out_oop,
    double *restrict out_cat,
    double *restrict out_sl4
) {
    float64x2_t vzero = vdupq_n_f64(0.0);
    float64x2_t vD = vdupq_n_f64(Dp);
    float64x2_t vc = vdupq_n_f64(cp);
    float64x2_t vM = vdupq_n_f64(Mp);
    float64x2_t va0 = vdupq_n_f64(a4[0]), vu0 = vdupq_n_f64(u4[0]);
    float64x2_t va1 = vdupq_n_f64(a4[1]), vu1 = vdupq_n_f64(u4[1]);
    float64x2_t va2 = vdupq_n_f64(a4[2]), vu2 = vdupq_n_f64(u4[2]);
    float64x2_t va3 = vdupq_n_f64(a4[3]), vu3 = vdupq_n_f64(u4[3]);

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

        vst1q_f64(oop_buf + i, voop);
        vst1q_f64(pay_buf + i, vpay);

        acc_pay = vfmaq_f64(acc_pay, vw, vpay);
        acc_oop = vfmaq_f64(acc_oop, vw, voop);

        uint64x2_t mask = vcgtq_f64(voop, vth);
        float64x2_t cat_w = vreinterpretq_f64_u64(vandq_u64(mask, vreinterpretq_u64_f64(vwi)));
        acc_cat = vaddq_f64(acc_cat, cat_w);

        sl0 = vfmaq_f64(sl0, vw, vminq_f64(vmaxq_f64(vsubq_f64(vpay, va0), vzero), vu0));
        sl1 = vfmaq_f64(sl1, vw, vminq_f64(vmaxq_f64(vsubq_f64(vpay, va1), vzero), vu1));
        sl2 = vfmaq_f64(sl2, vw, vminq_f64(vmaxq_f64(vsubq_f64(vpay, va2), vzero), vu2));
        sl3 = vfmaq_f64(sl3, vw, vminq_f64(vmaxq_f64(vsubq_f64(vpay, va3), vzero), vu3));
    }

    *out_pay = vaddvq_f64(acc_pay);
    *out_oop = vaddvq_f64(acc_oop);
    *out_cat = vaddvq_f64(acc_cat);
    out_sl4[0] = vaddvq_f64(sl0);
    out_sl4[1] = vaddvq_f64(sl1);
    out_sl4[2] = vaddvq_f64(sl2);
    out_sl4[3] = vaddvq_f64(sl3);
}

static __attribute__((noinline)) double cara_exp_nostore_neon(
    const double *restrict oop_buf,
    const double *restrict w_s,
    uint64_t N_pad,
    double mp,
    double gg
) {
    float64x2_t vmp = vdupq_n_f64(mp);
    float64x2_t vgg = vdupq_n_f64(gg);
    float64x2_t s_acc = vdupq_n_f64(0.0);
    for (uint64_t i = 0; i < N_pad; i += 2) {
        float64x2_t voop = vld1q_f64(oop_buf + i);
        float64x2_t vw = vld1q_f64(w_s + i);
        float64x2_t ve = neon_exp_2d(vmulq_f64(vsubq_f64(voop, vmp), vgg));
        s_acc = vfmaq_f64(s_acc, vw, ve);
    }
    return vaddvq_f64(s_acc);
}

static __attribute__((noinline)) double cara_exp_psu_neon(
    const double *restrict oop_buf,
    const double *restrict w_s,
    const uint32_t *restrict cid_s,
    double *restrict y_eg,
    uint64_t N_pad,
    double mp,
    double gg
) {
    float64x2_t vmp = vdupq_n_f64(mp);
    float64x2_t vgg = vdupq_n_f64(gg);
    float64x2_t s_acc = vdupq_n_f64(0.0);
    for (uint64_t i = 0; i < N_pad; i += 2) {
        float64x2_t voop = vld1q_f64(oop_buf + i);
        float64x2_t vw = vld1q_f64(w_s + i);
        float64x2_t ve = neon_exp_2d(vmulq_f64(vsubq_f64(voop, vmp), vgg));
        s_acc = vfmaq_f64(s_acc, vw, ve);
        float64x2_t vwe = vmulq_f64(vw, ve);
        y_eg[cid_s[i]] += vgetq_lane_f64(vwe, 0);
        y_eg[cid_s[i + 1]] += vgetq_lane_f64(vwe, 1);
    }
    return vaddvq_f64(s_acc);
}

static __attribute__((noinline)) void boot_dot24_neon(
    const double *restrict f0,
    const double *restrict f1,
    const double *restrict f2,
    const double *restrict f3,
    const double *restrict yp,
    const double *restrict yo,
    const double *restrict ye0,
    const double *restrict ye1,
    const double *restrict ye2,
    const double *restrict ye3,
    uint64_t C_pad,
    double *restrict sp,
    double *restrict so,
    double (*restrict se)[4]
) {
    float64x2_t vzero = vdupq_n_f64(0.0);
    float64x2_t ap0 = vzero, ap1 = vzero, ap2 = vzero, ap3 = vzero;
    float64x2_t ao0 = vzero, ao1 = vzero, ao2 = vzero, ao3 = vzero;
    float64x2_t a00 = vzero, a01 = vzero, a02 = vzero, a03 = vzero;
    float64x2_t a10 = vzero, a11 = vzero, a12 = vzero, a13 = vzero;
    float64x2_t a20 = vzero, a21 = vzero, a22 = vzero, a23 = vzero;
    float64x2_t a30 = vzero, a31 = vzero, a32 = vzero, a33 = vzero;

    for (uint64_t c = 0; c < C_pad; c += 2) {
        float64x2_t w0 = vld1q_f64(f0 + c);
        float64x2_t w1 = vld1q_f64(f1 + c);
        float64x2_t w2 = vld1q_f64(f2 + c);
        float64x2_t w3 = vld1q_f64(f3 + c);

        float64x2_t v = vld1q_f64(yp + c);
        ap0 = vfmaq_f64(ap0, w0, v); ap1 = vfmaq_f64(ap1, w1, v);
        ap2 = vfmaq_f64(ap2, w2, v); ap3 = vfmaq_f64(ap3, w3, v);

        v = vld1q_f64(yo + c);
        ao0 = vfmaq_f64(ao0, w0, v); ao1 = vfmaq_f64(ao1, w1, v);
        ao2 = vfmaq_f64(ao2, w2, v); ao3 = vfmaq_f64(ao3, w3, v);

        v = vld1q_f64(ye0 + c);
        a00 = vfmaq_f64(a00, w0, v); a01 = vfmaq_f64(a01, w1, v);
        a02 = vfmaq_f64(a02, w2, v); a03 = vfmaq_f64(a03, w3, v);

        v = vld1q_f64(ye1 + c);
        a10 = vfmaq_f64(a10, w0, v); a11 = vfmaq_f64(a11, w1, v);
        a12 = vfmaq_f64(a12, w2, v); a13 = vfmaq_f64(a13, w3, v);

        v = vld1q_f64(ye2 + c);
        a20 = vfmaq_f64(a20, w0, v); a21 = vfmaq_f64(a21, w1, v);
        a22 = vfmaq_f64(a22, w2, v); a23 = vfmaq_f64(a23, w3, v);

        v = vld1q_f64(ye3 + c);
        a30 = vfmaq_f64(a30, w0, v); a31 = vfmaq_f64(a31, w1, v);
        a32 = vfmaq_f64(a32, w2, v); a33 = vfmaq_f64(a33, w3, v);
    }

    sp[0] = vaddvq_f64(ap0); sp[1] = vaddvq_f64(ap1); sp[2] = vaddvq_f64(ap2); sp[3] = vaddvq_f64(ap3);
    so[0] = vaddvq_f64(ao0); so[1] = vaddvq_f64(ao1); so[2] = vaddvq_f64(ao2); so[3] = vaddvq_f64(ao3);
    se[0][0] = vaddvq_f64(a00); se[0][1] = vaddvq_f64(a01); se[0][2] = vaddvq_f64(a02); se[0][3] = vaddvq_f64(a03);
    se[1][0] = vaddvq_f64(a10); se[1][1] = vaddvq_f64(a11); se[1][2] = vaddvq_f64(a12); se[1][3] = vaddvq_f64(a13);
    se[2][0] = vaddvq_f64(a20); se[2][1] = vaddvq_f64(a21); se[2][2] = vaddvq_f64(a22); se[2][3] = vaddvq_f64(a23);
    se[3][0] = vaddvq_f64(a30); se[3][1] = vaddvq_f64(a31); se[3][2] = vaddvq_f64(a32); se[3][3] = vaddvq_f64(a33);
}

static __attribute__((noinline)) void boot_dot12_neon(
    const double *restrict f0,
    const double *restrict f1,
    const double *restrict f2,
    const double *restrict f3,
    const double *restrict ym2,
    const double *restrict ym3,
    const double *restrict ym4,
    uint64_t C_pad,
    double *restrict sm2,
    double *restrict sm3,
    double *restrict sm4
) {
    float64x2_t vzero = vdupq_n_f64(0.0);
    float64x2_t m20 = vzero, m21 = vzero, m22 = vzero, m23 = vzero;
    float64x2_t m30 = vzero, m31 = vzero, m32 = vzero, m33 = vzero;
    float64x2_t m40 = vzero, m41 = vzero, m42 = vzero, m43 = vzero;
    for (uint64_t c = 0; c < C_pad; c += 2) {
        float64x2_t w0 = vld1q_f64(f0 + c);
        float64x2_t w1 = vld1q_f64(f1 + c);
        float64x2_t w2 = vld1q_f64(f2 + c);
        float64x2_t w3 = vld1q_f64(f3 + c);
        float64x2_t v = vld1q_f64(ym2 + c);
        m20 = vfmaq_f64(m20, w0, v); m21 = vfmaq_f64(m21, w1, v);
        m22 = vfmaq_f64(m22, w2, v); m23 = vfmaq_f64(m23, w3, v);
        v = vld1q_f64(ym3 + c);
        m30 = vfmaq_f64(m30, w0, v); m31 = vfmaq_f64(m31, w1, v);
        m32 = vfmaq_f64(m32, w2, v); m33 = vfmaq_f64(m33, w3, v);
        v = vld1q_f64(ym4 + c);
        m40 = vfmaq_f64(m40, w0, v); m41 = vfmaq_f64(m41, w1, v);
        m42 = vfmaq_f64(m42, w2, v); m43 = vfmaq_f64(m43, w3, v);
    }
    sm2[0] = vaddvq_f64(m20); sm2[1] = vaddvq_f64(m21); sm2[2] = vaddvq_f64(m22); sm2[3] = vaddvq_f64(m23);
    sm3[0] = vaddvq_f64(m30); sm3[1] = vaddvq_f64(m31); sm3[2] = vaddvq_f64(m32); sm3[3] = vaddvq_f64(m33);
    sm4[0] = vaddvq_f64(m40); sm4[1] = vaddvq_f64(m41); sm4[2] = vaddvq_f64(m42); sm4[3] = vaddvq_f64(m43);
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
    if (in_size != f64_bytes + 4ULL * u32_elems) { munmap(in_map, in_size); return 3; }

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
    double W_tot = 0.0, W_inc_pos = 0.0;
    for (uint64_t i = 0; i < N; ++i) {
        W_tot += w_s[i];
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

    float64x2_t vX_tot = vdupq_n_f64(0.0);
    for (uint64_t i = 0; i < N_pad; i += 2) {
        float64x2_t vw = vld1q_f64(w_s + i);
        float64x2_t vx = vld1q_f64(x_s + i);
        vX_tot = vfmaq_f64(vX_tot, vx, vw);
    }
    double X_tot = vaddvq_f64(vX_tot);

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
    float64x2_t vzero = vdupq_n_f64(0.0);

    double a4[4], u4[4];
    for (uint64_t s = 0; s < 4; ++s) {
        a4[s] = (s < S) ? a_ptr[s] : 0.0;
        u4[s] = (s < S) ? u_ptr[s] : 0.0;
    }

    for (uint64_t p0 = 0; p0 < P; ) {
        uint64_t tile_len = (B == 0) ? (P - p0) : ((P - p0 < p_tile) ? (P - p0) : p_tile);

        for (uint64_t t = 0; t < tile_len; ++t) {
            uint64_t p = p0 + t;
            double sum_pay = 0.0, sum_oop = 0.0, sum_cat = 0.0;
            double sl_raw[4] = {0.0, 0.0, 0.0, 0.0};
            pass1_plan_neon(
                x_s, w_s, thresh, w_inc, oop_buf, pay_buf, N_pad,
                D_ptr[p], c_ptr[p], M_ptr[p], a4, u4,
                &sum_pay, &sum_oop, &sum_cat, sl_raw
            );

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

            for (uint64_t s = 0; s < S && s < 4; ++s) row[7 + s] = sl_raw[s] / W_tot;
            for (uint64_t s = 4; s < S; ++s) {
                float64x2_t vas = vdupq_n_f64(a_ptr[s]), vus = vdupq_n_f64(u_ptr[s]), acc = vzero;
                for (uint64_t i = 0; i < N_pad; i += 2) {
                    float64x2_t vpay = vld1q_f64(pay_buf + i);
                    float64x2_t vw = vld1q_f64(w_s + i);
                    acc = vfmaq_f64(acc, vw, vminq_f64(vmaxq_f64(vsubq_f64(vpay, vas), vzero), vus));
                }
                row[7 + s] = vaddvq_f64(acc) / W_tot;
            }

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

            double s_norm[4] = {1.0, 1.0, 1.0, 1.0};
            for (uint64_t g = 0; g < G; ++g) {
                if ((smask >> g) & 1ULL) continue;
                double s_sum;
                if (B > 0) {
                    s_sum = cara_exp_psu_neon(
                        oop_buf, w_s, cid_s, tbase + (2ULL + g) * C_pad, N_pad, mp, gamma_ptr[g]
                    );
                } else {
                    s_sum = cara_exp_nostore_neon(oop_buf, w_s, N_pad, mp, gamma_ptr[g]);
                }
                s_norm[g] = s_sum / W_tot;
            }
            float64x2_t ln01 = neon_ln_2d(vld1q_f64(s_norm));
            float64x2_t ln23 = neon_ln_2d(vld1q_f64(s_norm + 2));
            double ln_vals[4];
            vst1q_f64(ln_vals, ln01);
            vst1q_f64(ln_vals + 2, ln23);
            for (uint64_t g = 0; g < G; ++g) {
                double gg = gamma_ptr[g];
                if ((smask >> g) & 1ULL) {
                    double gg2 = gg * gg;
                    row[7 + S + g] = 0.5 * gg * mu2 + (1.0 / 6.0) * gg2 * mu3 + (1.0 / 24.0) * gg2 * gg * k4;
                } else {
                    row[7 + S + g] = mp + ln_vals[g] / gg - mean_oop;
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

                    float64x2_t vwb = vzero, vxb = vzero;
                    for (uint64_t c = 0; c < C_pad; c += 2) {
                        float64x2_t fv = vld1q_f64(fr + c);
                        vwb = vfmaq_f64(vwb, fv, vld1q_f64(w_c + c));
                        vxb = vfmaq_f64(vxb, fv, vld1q_f64(wx_c + c));
                    }
                    double wb_acc = vaddvq_f64(vwb);
                    double xb_acc = vaddvq_f64(vxb);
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

                for (uint64_t t = 0; t < tile_len; ++t) {
                    const double *tbase = tile_buf + t * 9ULL * C_pad;
                    const double *yo = tbase + 0ULL * C_pad;
                    const double *yp = tbase + 1ULL * C_pad;
                    const double *ye0 = tbase + 2ULL * C_pad;
                    const double *ye1 = (G >= 2) ? (tbase + 3ULL * C_pad) : ye0;
                    const double *ye2 = (G >= 3) ? (tbase + 4ULL * C_pad) : ye0;
                    const double *ye3 = (G >= 4) ? (tbase + 5ULL * C_pad) : ye0;

                    double sp[4], so[4], se[4][4];
                    boot_dot24_neon(f0, f1, f2, f3, yp, yo, ye0, ye1, ye2, ye3, C_pad, sp, so, se);

                    double sm2[4] = {0}, sm3[4] = {0}, sm4[4] = {0};
                    uint64_t smask = smask_tile[t];
                    if (smask != 0ULL) {
                        boot_dot12_neon(
                            f0, f1, f2, f3,
                            tbase + 6ULL * C_pad, tbase + 7ULL * C_pad, tbase + 8ULL * C_pad,
                            C_pad, sm2, sm3, sm4
                        );
                    }

                    double *bm = boot_mat + t * n_metrics * B;
                    for (uint64_t r = 0; r < batch; ++r) {
                        double moop_b = so[r] / W_b[r];
                        bm[0 * B + b + r] = sp[r] / X_b[r];
                        bm[1 * B + b + r] = moop_b;
                        double sn[4] = {1.0, 1.0, 1.0, 1.0};
                        for (uint64_t g = 0; g < G; ++g) {
                            if (!((smask >> g) & 1ULL)) sn[g] = se[g][r] / W_b[r];
                        }
                        double lnv[4];
                        vst1q_f64(lnv, neon_ln_2d(vld1q_f64(sn)));
                        vst1q_f64(lnv + 2, neon_ln_2d(vld1q_f64(sn + 2)));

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
                                bm[(2ULL + g) * B + b + r] = m_tile[t] + lnv[g] / gg - moop_b;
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
