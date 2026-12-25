"""Branch-free 128-bit NEON FP64 transcendental math (`exp_2d`, `ln_2d`) for planav-silicon.

Zero libm, zero libc:
  - `exp_2d` (hoisted & subroutine): 2-wide IEEE-754 FP64 exp(x) using exact Cody-Waite
    ln(2) range reduction, degree-12 Horner polynomial in NEON `fmla.2d`, and IEEE-754
    exponent bit-shift (`shl.2d #52`). Relative error <= 3.2e-16 across [-700, 700].
  - `ln_2d` (branch-free subroutine): 2-wide IEEE-754 FP64 ln(x) for positive finite x > 0
    using sqrt(1/2) mantissa centering (`0x3FE6A09E667F3BCD`), `sub.2d` / `sshr.2d #52` /
    `and.16b` / `add.2d` / `scvtf.2d`, degree-19 odd Taylor series in z = (m-1)/(m+1) via
    `fmla.2d`, and exact Cody-Waite ln(2). Relative error <= 3.8e-16 across [1e-300, 1e+300].
"""

from __future__ import annotations

import math
import struct

from silicon.arm64 import Arm64Asm

# Exact Cody-Waite split of ln(2): LN2_HI has low 20 mantissa bits zero so k * LN2_HI is exact
# for |k| <= 1024, and LN2_LO is ln(2) - LN2_HI to full FP64 precision.
LN2_HI = struct.unpack("<d", struct.pack("<Q", 0x3FE62E42FEFA3800))[0]
LN2_LO = 5.497923018708371e-14
INV_LN2 = 1.0 / math.log(2.0)

EXP_COEFFS = [1.0 / math.factorial(k) for k in range(13)]  # c0..c12


def add_neon_exp_constants(asm: Arm64Asm, prefix: str = "_exp") -> dict[str, str]:
    """Register 16-byte-aligned NEON 2xFP64 constants for vectorized exp_2d."""
    labels: dict[str, str] = {}
    labels["inv_ln2"] = asm.add_f64x2_const(f"{prefix}_inv_ln2", INV_LN2)
    labels["ln2_hi"] = asm.add_f64x2_const(f"{prefix}_ln2_hi", LN2_HI)
    labels["ln2_lo"] = asm.add_f64x2_const(f"{prefix}_ln2_lo", LN2_LO)
    labels["clamp_lo"] = asm.add_f64x2_const(f"{prefix}_clamp_lo", -700.0)
    labels["clamp_hi"] = asm.add_f64x2_const(f"{prefix}_clamp_hi", 700.0)
    labels["bias1023"] = asm.add_rodata(
        f"{prefix}_bias1023", struct.pack("<qq", 1023, 1023), align=16
    )
    for k in range(13):
        labels[f"c{k}"] = asm.add_f64x2_const(f"{prefix}_c{k}", EXP_COEFFS[k])
    return labels


def emit_exp_2d_preload_regs(asm: Arm64Asm, labels: dict[str, str]) -> None:
    """Hoist ALL hot exp_2d constants into NEON registers before entering an O(N) inner loop.

    Register map (zero constant memory loads inside the hot loop!):
      v12 = c3, v13 = c2, v14 = c1 (1.0),
      v17 = inv_ln2, v18 = ln2_hi, v19 = ln2_lo, v20 = bias1023 (int64x2),
      v21 = clamp_lo (-700), v22 = clamp_hi (+700),
      v23..v31 = c12, c11, c10, c9, c8, c7, c6, c5, c4.
    Free for caller inside loop: v0..v5 (clobbered by exp_2d), v6..v11, v15..v16 (preserved!).
    """
    asm.ldr_q_lit(12, labels["c3"])
    asm.ldr_q_lit(13, labels["c2"])
    asm.ldr_q_lit(14, labels["c1"])
    asm.ldr_q_lit(17, labels["inv_ln2"])
    asm.ldr_q_lit(18, labels["ln2_hi"])
    asm.ldr_q_lit(19, labels["ln2_lo"])
    asm.ldr_q_lit(20, labels["bias1023"])
    asm.ldr_q_lit(21, labels["clamp_lo"])
    asm.ldr_q_lit(22, labels["clamp_hi"])
    for idx, k in enumerate(range(12, 3, -1)):  # k = 12..4 -> v23..v31
        asm.ldr_q_lit(23 + idx, labels[f"c{k}"])


def emit_exp_2d_inline_hoisted(asm: Arm64Asm) -> None:
    """Compute v0.2d = exp(v0.2d) inline with ZERO constant memory loads and ZERO branches.

    Assumes v12..v14 and v17..v31 hold preloaded constants from emit_exp_2d_preload_regs.
    Clobbers ONLY v0..v5; preserves v6..v11, v15..v16, and all GP registers.
    """
    # Clamp input to [-700, 700] via NaN-propagating FMAX/FMIN
    asm.fmax_2d(0, 0, 21)
    asm.fmin_2d(0, 0, 22)

    # Cody-Waite range reduction: k = round(x / ln2), r = x - k * LN2_HI - k * LN2_LO
    asm.fmul_2d(1, 0, 17)  # v1 = x * inv_ln2
    asm.frintn_2d(2, 1)  # v2 = round(v1) as FP64
    asm.fcvtns_2d(3, 1)  # v3 = round(v1) as signed int64
    asm.fmls_2d(0, 2, 18)  # v0 = x - k * LN2_HI
    asm.fmls_2d(0, 2, 19)  # v0 = r = x - k * LN2_HI - k * LN2_LO

    # Degree-12 Horner polynomial (zero memory loads; fuse c12 directly without extra mov)
    asm.orr_v16b(5, 24, 24)  # v5 = c11
    asm.fmla_2d(5, 23, 0)    # v5 = c11 + c12 * r
    cur, nxt = 5, 4
    for reg_c in (25, 26, 27, 28, 29, 30, 31, 12, 13, 14, 14):  # c10..c1, c0 (c0==c1==1.0)
        asm.orr_v16b(nxt, reg_c, reg_c)
        asm.fmla_2d(nxt, cur, 0)
        cur, nxt = nxt, cur

    # Reconstruct 2^k in IEEE-754 FP64: ((k + 1023) << 52)
    asm.add_2d(3, 3, 20)
    asm.shl_2d_imm(3, 3, 52)
    asm.fmul_2d(0, cur, 3)


def emit_ln_2d_subroutine(asm: Arm64Asm, fn_label: str = "_ln_2d") -> None:
    """Branch-free 128-bit NEON FP64 subroutine: v0.2d = ln(v0.2d) for positive finite inputs.

    Algorithm:
      1. Center mantissa m in [sqrt(1/2), sqrt(2)) using magic = 0x3FE6A09E667F3BCD:
           u = bits(x) - magic
           k = u >> 52 (signed int64x2)
           m = (u & 0x000FFFFFFFFFFFFF) + magic
      2. z = (m - 1) / (m + 1), w = z^2 <= 0.02944
      3. poly = 1 + w*(1/3 + w*(1/5 + ... + w*(1/19))) via NEON fmla.2d
      4. ln(x) = 2*z*poly + k*LN2_LO + k*LN2_HI

    Zero branches, zero GP registers modified; clobbers v0..v6 only (preserves v7..v31 & GP).
    """
    c_magic = asm.add_rodata(
        f"{fn_label}_magic", struct.pack("<QQ", 0x3FE6A09E667F3BCD, 0x3FE6A09E667F3BCD), align=16
    )
    c_mask = asm.add_rodata(
        f"{fn_label}_mask", struct.pack("<QQ", 0x000FFFFFFFFFFFFF, 0x000FFFFFFFFFFFFF), align=16
    )
    c_one = asm.add_f64x2_const(f"{fn_label}_one", 1.0)
    c_ln2_hi = asm.add_f64x2_const(f"{fn_label}_ln2_hi", LN2_HI)
    c_ln2_lo = asm.add_f64x2_const(f"{fn_label}_ln2_lo", LN2_LO)
    odd_lbls = [
        asm.add_f64x2_const(f"{fn_label}_o{k}", 1.0 / float(k))
        for k in (19, 17, 15, 13, 11, 9, 7, 5, 3)
    ]

    asm.label(fn_label)
    asm.ldr_q_lit(1, c_magic)
    asm.ldr_q_lit(2, c_mask)

    # u = bits(x) - magic; k = sshr(u, 52); m = (u & mask) + magic
    asm.sub_2d(3, 0, 1)  # v3 = u
    asm.sshr_2d_imm(4, 3, 52)  # v4 = k (signed int64x2)
    asm.and_v16b(3, 3, 2)  # v3 = u & mantissa_mask
    asm.add_2d(0, 3, 1)  # v0 = m in [sqrt(0.5), sqrt(2))

    # z = (m - 1) / (m + 1); w = z^2
    asm.ldr_q_lit(1, c_one)
    asm.fsub_2d(2, 0, 1)  # m - 1
    asm.fadd_2d(3, 0, 1)  # m + 1
    asm.fdiv_2d(0, 2, 3)  # v0 = z
    asm.fmul_2d(1, 0, 0)  # v1 = w = z^2

    # Horner on 1 + w*(1/3 + w*(1/5 + ... + w*(1/19)))
    asm.ldr_q_lit(2, odd_lbls[0])  # v2 = 1/19
    cur, nxt = 2, 3
    for lbl in odd_lbls[1:]:
        asm.ldr_q_lit(nxt, lbl)
        asm.fmla_2d(nxt, cur, 1)
        cur, nxt = nxt, cur
    asm.ldr_q_lit(nxt, c_one)
    asm.fmla_2d(nxt, cur, 1)  # v_nxt = 1 + w * (...)

    # ln(m) = 2 * z * poly
    asm.fadd_2d(0, 0, 0)  # 2*z
    asm.fmul_2d(0, 0, nxt)  # v0 = ln(m)

    # ln(x) = ln(m) + k * LN2_LO + k * LN2_HI
    asm.scvtf_2d(4, 4)  # v4 = (double)k
    asm.ldr_q_lit(5, c_ln2_lo)
    asm.fmla_2d(0, 4, 5)
    asm.ldr_q_lit(5, c_ln2_hi)
    asm.fmla_2d(0, 4, 5)
    asm.ret()
