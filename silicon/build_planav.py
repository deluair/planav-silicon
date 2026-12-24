#!/usr/bin/env python3
"""Emit standalone raw Apple Silicon ARM64+NEON Mach-O executable `dist/planav_arm64`.

Zero C compiler, zero assembler, zero linker, zero libc/libm imports:
  - Direct XNU syscalls (`svc #0x80`): open, fstat64, stat64, lseek, mmap, write, close, exit
  - Branchless 128-bit NEON `.2d` ACA plan re-adjudication (`fmin.2d`/`fmax.2d`/`fsub.2d`/`fmla.2d`)
  - Branchless NEON `.2d` stop-loss reinsurance layer valuation & catastrophic exposure (`fcmgt.2d`)
  - Exact survey-weighted P90/P95/P99 & Rockafellar-Uryasev Expected Shortfall ES_95
  - Log-sum-exp stabilized CARA risk premium via hoisted NEON `.2d` `exp_2d` & branch-free `ln_2d`
  - 24-accumulator 4-replicate fused NEON `.2d` SplitMix64 survey-weighted bootstrap (`B` replicates)
  - Overflow-safe header/mmap validation, IEEE-754 NaN/Inf exponent guard, `(st_dev, st_ino)` aliasing
    guard before `O_TRUNC`, and live `CNTVCT_EL0`/`CNTFRQ_EL0` overflow-safe nanosecond timer.
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from silicon.arm64 import FP, LR, SP, Arm64Asm  # noqa: E402
from silicon.macho import emit_macho_arm64  # noqa: E402
from silicon.math_neon import (  # noqa: E402
    add_neon_exp_constants,
    emit_exp_2d_inline_hoisted,
    emit_exp_2d_preload_regs,
    emit_ln_2d_subroutine,
)
from silicon.runtime_helpers import (  # noqa: E402
    emit_check_not_same_file_subroutine,
    emit_exit,
    emit_mmap_anon,
    emit_open_lseek_mmap_ro_subroutine,
    emit_print_u64_subroutine,
    emit_write_file_subroutine,
    emit_write_literal,
)

# Binary protocol constants
IN_MAGIC = 0x3156414E414C5050   # b"PPLANAV1"
OUT_MAGIC = 0x3154554F56414C50  # b"PLAVOUT1"
HDR_BYTES = 64
P_TILE_MAX = 16

# Context struct offsets (base in x28, 1024 B reserved)
CTX_IN_PTR = 0
CTX_IN_SIZE = 8
CTX_IN_DEV = 16
CTX_IN_INO = 24
CTX_IN_PATH = 32
CTX_OUT_PATH = 40
CTX_N = 48
CTX_N_PAD = 56
CTX_P = 64
CTX_S = 72
CTX_G = 80
CTX_B = 88
CTX_SEED = 96
CTX_X_IN = 104
CTX_W_IN = 112
CTX_INC_IN = 120
CTX_D_PTR = 128
CTX_C_PTR = 136
CTX_M_PTR = 144
CTX_A_PTR = 152
CTX_U_PTR = 160
CTX_GAMMA_PTR = 168
CTX_X_S = 176
CTX_W_S = 184
CTX_INC_S = 192
CTX_THRESH = 200
CTX_W_INC = 208
CTX_OOP_BUF = 216
CTX_PAY_BUF = 224
CTX_OUT_PTR = 232
CTX_OUT_SIZE = 240
CTX_PT_STRIDE = 248
CTX_BT_STRIDE = 256
CTX_W_TOT = 264
CTX_X_TOT = 272
CTX_W_INC_POS = 280
CTX_I90 = 288
CTX_I95 = 296
CTX_I99 = 304
CTX_W_AT_I95 = 312
CTX_T_START = 320
CTX_T_END = 328
CTX_CNTFRQ = 336
CTX_ELAPSED_NS = 344
CTX_WS_SIZE = 352
CTX_P_TILE = 360
CTX_TILE_BUF = 368
CTX_WB_BUF = 376
CTX_CNT_BUF = 384
CTX_BOOT_MAT = 392
CTX_M_TILE = 400      # 16 * 8 = 128 B (400..527)
CTX_SL_ACC = 528      # 8 * 8 = 64 B (528..591)
CTX_CARA_S = 592      # 4 * 8 = 32 B (592..623)
CTX_WB_WTOT = 624     # 4 * 8 = 32 B (624..655)
CTX_WB_XTOT = 656     # 4 * 8 = 32 B (656..687)
CTX_TILE_LEN = 688
CTX_P0 = 696
CTX_CUR_OOP = 704
CTX_CUR_PAY = 712
CTX_CUR_EBASE = 720
CTX_CUR_T = 728
CTX_CUR_P = 736
CTX_RNG_STATE = 744
CTX_SIZE = 1024


def emit_heapsort_xwi_subroutine(asm: Arm64Asm, fn_label: str = "_heapsort_xwi") -> None:
    """In-place ascending heapsort of parallel arrays (x[N], w[N], inc[N]) keyed by x[i].

    Input: x0 = x_ptr, x1 = w_ptr, x2 = inc_ptr, x3 = N
    Preserves x19-x28, FP, LR. Clobbers x4-x15, d0-d5.
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.cmp_imm(3, 1)
    done_lbl = f"{fn_label}_done"
    asm.b_cond("ls", done_lbl)

    # Phase 1: build max-heap (start = N // 2 down to 1 -> root = start - 1)
    asm.lsr_imm(4, 3, 1)  # x4 = start = N // 2
    build_loop = f"{fn_label}_build"
    extract_init = f"{fn_label}_extract_init"
    asm.label(build_loop)
    asm.cbz(4, extract_init)
    asm.sub_imm(4, 4, 1)
    asm.mov(5, 4)  # root = x4
    asm.mov(6, 3)  # limit = N
    asm.bl(f"{fn_label}_sift")
    asm.b(build_loop)

    # Phase 2: extract max to end (end = N - 1 down to 1)
    asm.label(extract_init)
    asm.sub_imm(4, 3, 1)  # x4 = end = N - 1
    ext_loop = f"{fn_label}_ext"
    asm.label(ext_loop)
    asm.cbz(4, done_lbl)
    # Swap index 0 and index x4 in all 3 arrays
    for arr_reg in (0, 1, 2):
        asm.ldr_d(0, arr_reg, 0)
        asm.ldr_d_reg_lsl3(1, arr_reg, 4)
        asm.str_d(1, arr_reg, 0)
        asm.str_d_reg_lsl3(0, arr_reg, 4)
    asm.movz(5, 0)  # root = 0
    asm.mov(6, 4)   # limit = end
    asm.bl(f"{fn_label}_sift")
    asm.sub_imm(4, 4, 1)
    asm.b(ext_loop)

    asm.label(done_lbl)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    # Helper: sift down (x0=x, x1=w, x2=inc, x5=root, x6=limit)
    sift_lbl = f"{fn_label}_sift"
    sift_loop = f"{fn_label}_sift_loop"
    sift_ret = f"{fn_label}_sift_ret"
    chk_right = f"{fn_label}_sift_right"
    do_swap = f"{fn_label}_sift_swap"
    asm.label(sift_lbl)
    asm.label(sift_loop)
    # child = 2 * root + 1
    asm.lsl_imm(7, 5, 1)
    asm.add_imm(7, 7, 1)
    asm.cmp(7, 6)
    asm.b_cond("hs", sift_ret)
    # best = child; if child + 1 < limit and x[child+1] > x[child], best = child + 1
    asm.ldr_d_reg_lsl3(0, 0, 7)  # d0 = x[child]
    asm.add_imm(8, 7, 1)
    asm.cmp(8, 6)
    asm.b_cond("hs", chk_right)
    asm.ldr_d_reg_lsl3(1, 0, 8)  # d1 = x[child+1]
    asm.fcmp_d(1, 0)
    asm.b_cond("ls", chk_right)  # ordered: if d1 <= d0, keep child
    asm.mov(7, 8)
    asm.fmov_d(0, 1)
    asm.label(chk_right)
    # Compare x[best] (d0) vs x[root] (d2)
    asm.ldr_d_reg_lsl3(2, 0, 5)
    asm.fcmp_d(0, 2)
    asm.b_cond("gt", do_swap)
    asm.b(sift_ret)
    asm.label(do_swap)
    for arr_reg in (0, 1, 2):
        asm.ldr_d_reg_lsl3(3, arr_reg, 5)
        asm.ldr_d_reg_lsl3(4, arr_reg, 7)
        asm.str_d_reg_lsl3(4, arr_reg, 5)
        asm.str_d_reg_lsl3(3, arr_reg, 7)
    asm.mov(5, 7)
    asm.b(sift_loop)
    asm.label(sift_ret)
    asm.ret()


def emit_heapsort_f64_subroutine(asm: Arm64Asm, fn_label: str = "_heapsort_f64") -> None:
    """In-place ascending heapsort of a single FP64 array arr[0..n-1].

    Input: x0 = arr_ptr, x1 = n
    Preserves x19-x28, FP, LR. Clobbers x2-x10, d0-d3.
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.cmp_imm(1, 1)
    done_lbl = f"{fn_label}_done"
    asm.b_cond("ls", done_lbl)

    asm.lsr_imm(4, 1, 1)  # start = n // 2
    build_loop = f"{fn_label}_build"
    ext_init = f"{fn_label}_ext_init"
    asm.label(build_loop)
    asm.cbz(4, ext_init)
    asm.sub_imm(4, 4, 1)
    asm.mov(5, 4)
    asm.mov(6, 1)
    asm.bl(f"{fn_label}_sift")
    asm.b(build_loop)

    asm.label(ext_init)
    asm.sub_imm(4, 1, 1)
    ext_loop = f"{fn_label}_ext"
    asm.label(ext_loop)
    asm.cbz(4, done_lbl)
    asm.ldr_d(0, 0, 0)
    asm.ldr_d_reg_lsl3(1, 0, 4)
    asm.str_d(1, 0, 0)
    asm.str_d_reg_lsl3(0, 0, 4)
    asm.movz(5, 0)
    asm.mov(6, 4)
    asm.bl(f"{fn_label}_sift")
    asm.sub_imm(4, 4, 1)
    asm.b(ext_loop)

    asm.label(done_lbl)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    sift_lbl = f"{fn_label}_sift"
    sift_loop = f"{fn_label}_sift_loop"
    sift_ret = f"{fn_label}_sift_ret"
    chk_right = f"{fn_label}_sift_right"
    do_swap = f"{fn_label}_sift_swap"
    asm.label(sift_lbl)
    asm.label(sift_loop)
    asm.lsl_imm(7, 5, 1)
    asm.add_imm(7, 7, 1)
    asm.cmp(7, 6)
    asm.b_cond("hs", sift_ret)
    asm.ldr_d_reg_lsl3(0, 0, 7)
    asm.add_imm(8, 7, 1)
    asm.cmp(8, 6)
    asm.b_cond("hs", chk_right)
    asm.ldr_d_reg_lsl3(1, 0, 8)
    asm.fcmp_d(1, 0)
    asm.b_cond("ls", chk_right)
    asm.mov(7, 8)
    asm.fmov_d(0, 1)
    asm.label(chk_right)
    asm.ldr_d_reg_lsl3(2, 0, 5)
    asm.fcmp_d(0, 2)
    asm.b_cond("gt", do_swap)
    asm.b(sift_ret)
    asm.label(do_swap)
    asm.str_d_reg_lsl3(0, 0, 5)
    asm.str_d_reg_lsl3(2, 0, 7)
    asm.mov(5, 7)
    asm.b(sift_loop)
    asm.label(sift_ret)
    asm.ret()


def emit_validate_finite_subroutine(asm: Arm64Asm, fn_label: str = "_val_finite") -> None:
    """Validate that `x1` FP64 values at `x0` are all finite (exp != 0x7FF) and optionally satisfy domain.

    Input:
      x0 = ptr, x1 = count,
      x2 = mode:
        0 -> finite only
        1 -> finite and >= 0.0
        2 -> finite and > 0.0
        3 -> finite and in [0.0, 1.0]
    Exits with code 7 on any NaN, +/-Inf, or domain violation. Preserves x19-x28, FP, LR.
    """
    c_one = asm.add_f64_const(f"{fn_label}_one", 1.0)
    asm.label(fn_label)
    asm.ldr_d_lit(1, c_one)
    asm.movz(12, 0x7FF)
    loop = f"{fn_label}_loop"
    done = f"{fn_label}_done"
    chk_ge0 = f"{fn_label}_ge0"
    chk_gt0 = f"{fn_label}_gt0"
    chk_01 = f"{fn_label}_01"
    next_it = f"{fn_label}_next"

    asm.label(loop)
    asm.cbz(1, done)
    asm.ldr_post(9, 0, 8)
    asm.ubfx(10, 9, 52, 11)
    asm.cmp(10, 12)
    asm.b_cond("ne", f"{fn_label}_fin_ok")
    emit_exit(asm, 7)
    asm.label(f"{fn_label}_fin_ok")

    asm.cbz(2, next_it)
    asm.fmov_d_x(0, 9)
    asm.cmp_imm(2, 1)
    asm.b_cond("eq", chk_ge0)
    asm.cmp_imm(2, 2)
    asm.b_cond("eq", chk_gt0)
    asm.b(chk_01)

    asm.label(chk_ge0)
    asm.fcmp_d_zero(0)
    asm.b_cond("ge", next_it)
    emit_exit(asm, 7)

    asm.label(chk_gt0)
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", next_it)
    emit_exit(asm, 7)

    asm.label(chk_01)
    asm.fcmp_d_zero(0)
    asm.b_cond("ge", f"{fn_label}_01_hi")
    emit_exit(asm, 7)
    asm.label(f"{fn_label}_01_hi")
    asm.fcmp_d(0, 1)
    asm.b_cond("ls", next_it)
    emit_exit(asm, 7)

    asm.label(next_it)
    asm.sub_imm(1, 1, 1)
    asm.b(loop)

    asm.label(done)
    asm.ret()


def build_planav_binary(out_path: pathlib.Path) -> dict:
    asm = Arm64Asm()

    # Register NEON constants in rodata
    exp_labels = add_neon_exp_constants(asm, prefix="_exp")
    c_zero = asm.add_f64_const("c_zero", 0.0)
    c_one = asm.add_f64_const("c_one", 1.0)
    c_tenth = asm.add_f64_const("c_tenth", 0.10)
    c_huge = asm.add_f64_const("c_huge", 1e300)
    c_q90 = asm.add_f64_const("c_q90", 0.90)
    c_q95 = asm.add_f64_const("c_q95", 0.95)
    c_q99 = asm.add_f64_const("c_q99", 0.99)
    c_005 = asm.add_f64_const("c_005", 0.05)
    c_025 = asm.add_f64_const("c_025", 0.025)
    c_975 = asm.add_f64_const("c_975", 0.975)
    c_600 = asm.add_f64_const("c_600", 600.0)

    # =========================================================================
    # ENTRYPOINT: _start(x0=argc, x1=argv)
    # =========================================================================
    asm.label("_start")
    asm.cmp_imm(0, 3)
    asm.b_cond("eq", "_argc_ok")
    emit_exit(asm, 1)
    asm.label("_argc_ok")

    asm.ldr(19, 1, 8)   # x19 = argv[1] (input.bin)
    asm.ldr(20, 1, 16)  # x20 = argv[2] (output.bin)

    # Open + fstat64 + lseek + mmap RO input (min_size = 64 B)
    asm.mov(0, 19)
    asm.movz(1, HDR_BYTES)
    asm.bl("_open_mmap_ro")
    asm.mov(21, 0)  # x21 = in_ptr
    asm.mov(22, 1)  # x22 = in_size
    asm.mov(23, 2)  # x23 = in_dev
    asm.mov(24, 3)  # x24 = in_ino

    # Fail closed (exit 4) if output aliases input path or (st_dev, st_ino) BEFORE O_TRUNC
    asm.mov(0, 19)
    asm.mov(1, 20)
    asm.mov(2, 23)
    asm.mov(3, 24)
    asm.bl("_check_not_same_file")

    # ---------------- Header Validation (exit 3 on failure) ----------------
    asm.ldr(9, 21, 0)
    asm.mov_imm64(10, IN_MAGIC)
    asm.cmp(9, 10)
    asm.b_cond("eq", "_hdr_magic_ok")
    emit_exit(asm, 3)
    asm.label("_hdr_magic_ok")

    asm.ldr_w(9, 21, 8)  # version
    asm.cmp_imm(9, 1)
    asm.b_cond("eq", "_hdr_ver_ok")
    emit_exit(asm, 3)
    asm.label("_hdr_ver_ok")

    # Check reserved[0..2] == 0
    asm.ldr(9, 21, 40)
    asm.ldr(10, 21, 48)
    asm.ldr(11, 21, 56)
    asm.orr_reg(9, 9, 10)
    asm.orr_reg(9, 9, 11)
    asm.cbz(9, "_hdr_res_ok")
    emit_exit(asm, 3)
    asm.label("_hdr_res_ok")

    # Load N, P, S, G, B into x25, x26, x27, x14, x15
    asm.ldr_w(25, 21, 12)  # N
    asm.ldr_w(26, 21, 16)  # P
    asm.ldr_w(27, 21, 20)  # S
    asm.ldr_w(14, 21, 24)  # G
    asm.ldr_w(15, 21, 28)  # B

    # Bounds: 1 <= N <= 2_000_000, 1 <= P <= 100_000, 1 <= S <= 8, 1 <= G <= 4, B <= 100_000
    asm.cbnz(25, "_n_nz")
    emit_exit(asm, 3)
    asm.label("_n_nz")
    asm.mov_imm64(9, 2_000_000)
    asm.cmp(25, 9)
    asm.b_cond("ls", "_n_ok")
    emit_exit(asm, 3)
    asm.label("_n_ok")

    asm.cbnz(26, "_p_nz")
    emit_exit(asm, 3)
    asm.label("_p_nz")
    asm.mov_imm64(9, 100_000)
    asm.cmp(26, 9)
    asm.b_cond("ls", "_p_ok")
    emit_exit(asm, 3)
    asm.label("_p_ok")

    asm.cbnz(27, "_s_nz")
    emit_exit(asm, 3)
    asm.label("_s_nz")
    asm.cmp_imm(27, 8)
    asm.b_cond("ls", "_s_ok")
    emit_exit(asm, 3)
    asm.label("_s_ok")

    asm.cbnz(14, "_g_nz")
    emit_exit(asm, 3)
    asm.label("_g_nz")
    asm.cmp_imm(14, 4)
    asm.b_cond("ls", "_g_ok")
    emit_exit(asm, 3)
    asm.label("_g_ok")

    asm.mov_imm64(9, 100_000)
    asm.cmp(15, 9)
    asm.b_cond("ls", "_b_ok")
    emit_exit(asm, 3)
    asm.label("_b_ok")

    # Overflow-checked expected input file size: 64 + 8 * (3*N + 3*P + 2*S + G)
    asm.add(9, 25, 25)
    asm.add(9, 9, 25)     # 3*N
    asm.add(10, 26, 26)
    asm.add(10, 10, 26)   # 3*P
    asm.adds(9, 9, 10)
    asm.b_cond("cc", "_sz_ok1")
    emit_exit(asm, 3)
    asm.label("_sz_ok1")
    asm.add(10, 27, 27)   # 2*S
    asm.adds(9, 9, 10)
    asm.b_cond("cc", "_sz_ok2")
    emit_exit(asm, 3)
    asm.label("_sz_ok2")
    asm.adds(9, 9, 14)    # + G
    asm.b_cond("cc", "_sz_ok3")
    emit_exit(asm, 3)
    asm.label("_sz_ok3")
    asm.movz(10, 8)
    asm.umulh(11, 9, 10)
    asm.cbz(11, "_sz_ok4")
    emit_exit(asm, 3)
    asm.label("_sz_ok4")
    asm.mul(9, 9, 10)
    asm.adds_imm(9, 9, HDR_BYTES)
    asm.b_cond("cc", "_sz_ok5")
    emit_exit(asm, 3)
    asm.label("_sz_ok5")
    asm.cmp(22, 9)
    asm.b_cond("eq", "_sz_match")
    emit_exit(asm, 3)
    asm.label("_sz_match")

    # ---------------- Workspace Size Calculation & mmap_anon ----------------
    # Save G, B on stack temporarily while allocating workspace
    asm.stp_pre(14, 15, SP, -16)  # [SP]=G, [SP+8]=B

    # N_pad = (N + 1) & ~1
    asm.add_imm(9, 25, 1)
    asm.movn(10, 1)  # ~1
    asm.and_reg(9, 9, 10)  # x9 = N_pad

    # pt_stride = 7 + S + G; bt_stride = 3 * (2 + G)
    asm.add_imm(10, 27, 7)
    asm.add(10, 10, 14)  # x10 = pt_stride
    asm.add_imm(11, 14, 2)
    asm.add(12, 11, 11)
    asm.add(11, 11, 12)  # x11 = bt_stride = 3 * (2 + G)

    # out_size = 64 + P * pt_stride * 8 + (B > 0 ? P * bt_stride * 8 : 0)
    asm.mul(12, 26, 10)
    asm.lsl_imm(12, 12, 3)
    asm.add_imm(12, 12, HDR_BYTES)  # x12 = base out_size
    asm.cbz(15, "_outsz_nob")
    asm.mul(13, 26, 11)
    asm.lsl_imm(13, 13, 3)
    asm.adds(12, 12, 13)
    asm.b_cond("cc", "_outsz_nob")
    emit_exit(asm, 3)
    asm.label("_outsz_nob")
    # out_size_aligned = (out_size + 15) & ~15
    asm.add_imm(13, 12, 15)
    asm.movn(8, 15)
    asm.and_reg(13, 13, 8)  # x13 = aligned out_size

    # ws_size = CTX_SIZE + 7 * N_pad * 8 + out_size_aligned
    asm.movz(8, 56)  # 7 * 8
    asm.mul(7, 9, 8)
    asm.add_imm(7, 7, CTX_SIZE)
    asm.adds(7, 7, 13)
    asm.b_cond("cc", "_ws_ok1")
    emit_exit(asm, 3)
    asm.label("_ws_ok1")

    # If B > 0, add tile buffers: p_tile = min(P, P_TILE_MAX)
    #   TILE_BUF = p_tile * 6 * N_pad * 8
    #   WB_BUF   = 4 * N_pad * 8
    #   CNT_BUF  = ((N_pad * 4) + 15) & ~15
    #   BOOT_MAT = p_tile * (2 + G) * B * 8
    asm.movz(6, 0)  # p_tile = 0 when B == 0
    asm.cbz(15, "_ws_done_calc")
    asm.movz(6, P_TILE_MAX)
    asm.cmp(26, 6)
    asm.csel(6, 26, 6, "lo")  # x6 = p_tile = min(P, 16)

    # TILE_BUF: p_tile * 48 * N_pad
    asm.movz(8, 48)
    asm.mul(5, 6, 8)
    asm.umulh(4, 5, 9)
    asm.cbz(4, "_ws_t1")
    emit_exit(asm, 3)
    asm.label("_ws_t1")
    asm.mul(5, 5, 9)
    asm.adds(7, 7, 5)
    asm.b_cond("cc", "_ws_t2")
    emit_exit(asm, 3)
    asm.label("_ws_t2")

    # WB_BUF: 32 * N_pad
    asm.lsl_imm(5, 9, 5)
    asm.adds(7, 7, 5)
    asm.b_cond("cc", "_ws_t3")
    emit_exit(asm, 3)
    asm.label("_ws_t3")

    # CNT_BUF: ((4 * N_pad) + 15) & ~15
    asm.lsl_imm(5, 9, 2)
    asm.add_imm(5, 5, 15)
    asm.movn(8, 15)
    asm.and_reg(5, 5, 8)
    asm.adds(7, 7, 5)
    asm.b_cond("cc", "_ws_t4")
    emit_exit(asm, 3)
    asm.label("_ws_t4")

    # BOOT_MAT: p_tile * (2 + G) * B * 8
    asm.add_imm(5, 14, 2)
    asm.mul(5, 5, 6)
    asm.umulh(4, 5, 15)
    asm.cbz(4, "_ws_t5")
    emit_exit(asm, 3)
    asm.label("_ws_t5")
    asm.mul(5, 5, 15)
    asm.movz(8, 8)
    asm.umulh(4, 5, 8)
    asm.cbz(4, "_ws_t6")
    emit_exit(asm, 3)
    asm.label("_ws_t6")
    asm.mul(5, 5, 8)
    asm.adds(7, 7, 5)
    asm.b_cond("cc", "_ws_done_calc")
    emit_exit(asm, 3)

    asm.label("_ws_done_calc")
    # Save N_pad (x9), out_size (x12), ws_size (x7), p_tile (x6) across mmap
    asm.stp_pre(9, 12, SP, -16)
    asm.stp_pre(7, 6, SP, -16)
    emit_mmap_anon(asm, 7, 28, err_code=6)  # x28 = CTX base
    asm.ldp_post(7, 6, SP, 16)
    asm.ldp_post(9, 12, SP, 16)
    asm.ldp_post(14, 15, SP, 16)

    # Populate CTX struct
    asm.str(21, 28, CTX_IN_PTR)
    asm.str(22, 28, CTX_IN_SIZE)
    asm.str(23, 28, CTX_IN_DEV)
    asm.str(24, 28, CTX_IN_INO)
    asm.str(19, 28, CTX_IN_PATH)
    asm.str(20, 28, CTX_OUT_PATH)
    asm.str(25, 28, CTX_N)
    asm.str(9, 28, CTX_N_PAD)
    asm.str(26, 28, CTX_P)
    asm.str(27, 28, CTX_S)
    asm.str(14, 28, CTX_G)
    asm.str(15, 28, CTX_B)
    asm.ldr(10, 21, 32)  # seed
    asm.str(10, 28, CTX_SEED)
    asm.str(12, 28, CTX_OUT_SIZE)
    asm.str(7, 28, CTX_WS_SIZE)
    asm.str(6, 28, CTX_P_TILE)

    # pt_stride & bt_stride
    asm.add_imm(10, 27, 7)
    asm.add(10, 10, 14)
    asm.str(10, 28, CTX_PT_STRIDE)
    asm.add_imm(11, 14, 2)
    asm.add(10, 11, 11)
    asm.add(11, 11, 10)
    asm.str(11, 28, CTX_BT_STRIDE)

    # Compute input array pointers
    asm.add_imm(10, 21, HDR_BYTES)
    asm.str(10, 28, CTX_X_IN)
    asm.add(10, 10, 25, shift_lsl=3)
    asm.str(10, 28, CTX_W_IN)
    asm.add(10, 10, 25, shift_lsl=3)
    asm.str(10, 28, CTX_INC_IN)
    asm.add(10, 10, 25, shift_lsl=3)
    asm.str(10, 28, CTX_D_PTR)
    asm.add(10, 10, 26, shift_lsl=3)
    asm.str(10, 28, CTX_C_PTR)
    asm.add(10, 10, 26, shift_lsl=3)
    asm.str(10, 28, CTX_M_PTR)
    asm.add(10, 10, 26, shift_lsl=3)
    asm.str(10, 28, CTX_A_PTR)
    asm.add(10, 10, 27, shift_lsl=3)
    asm.str(10, 28, CTX_U_PTR)
    asm.add(10, 10, 27, shift_lsl=3)
    asm.str(10, 28, CTX_GAMMA_PTR)

    # Carve workspace pointers (all 16-byte aligned since N_pad is even!)
    asm.add_imm(10, 28, CTX_SIZE)
    for ctx_off in (
        CTX_X_S,
        CTX_W_S,
        CTX_INC_S,
        CTX_THRESH,
        CTX_W_INC,
        CTX_OOP_BUF,
        CTX_PAY_BUF,
    ):
        asm.str(10, 28, ctx_off)
        asm.add(10, 10, 9, shift_lsl=3)

    asm.str(10, 28, CTX_OUT_PTR)
    asm.add_imm(13, 12, 15)
    asm.movn(8, 15)
    asm.and_reg(13, 13, 8)
    asm.add(10, 10, 13)

    asm.cbz(15, "_skip_boot_ptrs")
    asm.str(10, 28, CTX_TILE_BUF)
    asm.movz(8, 48)
    asm.mul(11, 6, 8)
    asm.mul(11, 11, 9)
    asm.add(10, 10, 11)
    asm.str(10, 28, CTX_WB_BUF)
    asm.add(10, 10, 9, shift_lsl=5)  # 4 * N_pad * 8 = N_pad << 5
    asm.str(10, 28, CTX_CNT_BUF)
    asm.lsl_imm(11, 9, 2)
    asm.add_imm(11, 11, 15)
    asm.movn(8, 15)
    asm.and_reg(11, 11, 8)
    asm.add(10, 10, 11)
    asm.str(10, 28, CTX_BOOT_MAT)
    asm.label("_skip_boot_ptrs")

    # ---------------- Strict Finiteness & Domain Validation (exit 7) ----------------
    # x >= 0 (mode 1)
    asm.ldr(0, 28, CTX_X_IN)
    asm.ldr(1, 28, CTX_N)
    asm.movz(2, 1)
    asm.bl("_val_finite")
    # w > 0 (mode 2)
    asm.ldr(0, 28, CTX_W_IN)
    asm.ldr(1, 28, CTX_N)
    asm.movz(2, 2)
    asm.bl("_val_finite")
    # inc finite (mode 0)
    asm.ldr(0, 28, CTX_INC_IN)
    asm.ldr(1, 28, CTX_N)
    asm.movz(2, 0)
    asm.bl("_val_finite")
    # D >= 0 (mode 1)
    asm.ldr(0, 28, CTX_D_PTR)
    asm.ldr(1, 28, CTX_P)
    asm.movz(2, 1)
    asm.bl("_val_finite")
    # 0 <= c <= 1 (mode 3)
    asm.ldr(0, 28, CTX_C_PTR)
    asm.ldr(1, 28, CTX_P)
    asm.movz(2, 3)
    asm.bl("_val_finite")
    # M >= 0 (mode 1)
    asm.ldr(0, 28, CTX_M_PTR)
    asm.ldr(1, 28, CTX_P)
    asm.movz(2, 1)
    asm.bl("_val_finite")
    # a >= 0 (mode 1), u >= 0 (mode 1)
    asm.ldr(0, 28, CTX_A_PTR)
    asm.ldr(1, 28, CTX_S)
    asm.movz(2, 1)
    asm.bl("_val_finite")
    asm.ldr(0, 28, CTX_U_PTR)
    asm.ldr(1, 28, CTX_S)
    asm.movz(2, 1)
    asm.bl("_val_finite")
    # gamma > 0 (mode 2)
    asm.ldr(0, 28, CTX_GAMMA_PTR)
    asm.ldr(1, 28, CTX_G)
    asm.movz(2, 2)
    asm.bl("_val_finite")

    # Verify M[p] >= D[p] for all p, and find max_M (d4)
    asm.ldr(9, 28, CTX_D_PTR)
    asm.ldr(10, 28, CTX_M_PTR)
    asm.ldr(11, 28, CTX_P)
    asm.ldr_d_lit(4, c_zero)  # d4 = max_M
    asm.label("_chk_md_loop")
    asm.cbz(11, "_chk_md_done")
    asm.ldr_d_post(0, 9, 8)   # D_p
    asm.ldr_d_post(1, 10, 8)  # M_p
    asm.fcmp_d(1, 0)
    asm.b_cond("ge", "_chk_md_ok")
    emit_exit(asm, 7)
    asm.label("_chk_md_ok")
    asm.fmax_d(4, 4, 1)
    asm.sub_imm(11, 11, 1)
    asm.b("_chk_md_loop")
    asm.label("_chk_md_done")

    # Verify gamma_g * max_M <= 600.0 for all g (prevents log-sum-exp underflow in bootstrap)
    asm.ldr(9, 28, CTX_GAMMA_PTR)
    asm.ldr(11, 28, CTX_G)
    asm.ldr_d_lit(5, c_600)
    asm.label("_chk_gm_loop")
    asm.cbz(11, "_chk_gm_done")
    asm.ldr_d_post(0, 9, 8)
    asm.fmul_d(0, 0, 4)
    asm.fcmp_d(0, 5)
    asm.b_cond("ls", "_chk_gm_ok")
    emit_exit(asm, 7)
    asm.label("_chk_gm_ok")
    asm.sub_imm(11, 11, 1)
    asm.b("_chk_gm_loop")
    asm.label("_chk_gm_done")

    # Verify sum(w_i * x_i) > 0 and finite (prevents 0/0 in AV)
    asm.ldr(9, 28, CTX_X_IN)
    asm.ldr(10, 28, CTX_W_IN)
    asm.ldr(11, 28, CTX_N)
    asm.ldr_d_lit(0, c_zero)  # sum_wx
    asm.ldr_d_lit(1, c_zero)  # sum_w
    asm.label("_chk_wx_loop")
    asm.cbz(11, "_chk_wx_done")
    asm.ldr_d_post(2, 9, 8)
    asm.ldr_d_post(3, 10, 8)
    asm.fmadd_d(0, 2, 3, 0)
    asm.fadd_d(1, 1, 3)
    asm.sub_imm(11, 11, 1)
    asm.b("_chk_wx_loop")
    asm.label("_chk_wx_done")
    # Both sum_wx and sum_w must be finite (>0 and exp != 0x7FF)
    asm.movz(12, 0x7FF)
    for dreg, lbl_sfx in ((0, "wx"), (1, "w")):
        asm.fmov_x_d(9, dreg)
        asm.ubfx(10, 9, 52, 11)
        asm.cmp(10, 12)
        asm.b_cond("ne", f"_chk_{lbl_sfx}_fin")
        emit_exit(asm, 7)
        asm.label(f"_chk_{lbl_sfx}_fin")
        asm.fcmp_d_zero(dreg)
        asm.b_cond("gt", f"_chk_{lbl_sfx}_pos")
        emit_exit(asm, 7)
        asm.label(f"_chk_{lbl_sfx}_pos")

    # =========================================================================
    # START COMPUTE-ONLY HARDWARE TIMER (allocations & validation OUTSIDE timer)
    # =========================================================================
    asm.isb()
    asm.mrs_cntvct(9)
    asm.str(9, 28, CTX_T_START)

    # =========================================================================
    # STAGE 1: Copy (x, w, inc) -> padded workspace, verify/sort ascending x,
    #          build (thresh, w_inc) and invariant quantile indices i90/i95/i99
    # =========================================================================
    asm.ldr(9, 28, CTX_X_IN)
    asm.ldr(10, 28, CTX_W_IN)
    asm.ldr(11, 28, CTX_INC_IN)
    asm.ldr(12, 28, CTX_X_S)
    asm.ldr(13, 28, CTX_W_S)
    asm.ldr(14, 28, CTX_INC_S)
    asm.ldr(15, 28, CTX_N)
    asm.movz(16, 1)  # is_sorted = 1
    asm.ldr_d_lit(3, c_zero)  # prev_x = 0.0 (valid since x >= 0)

    asm.label("_copy_loop")
    asm.cbz(15, "_copy_done")
    asm.ldr_d_post(0, 9, 8)
    asm.ldr_d_post(1, 10, 8)
    asm.ldr_d_post(2, 11, 8)
    asm.str_d_post(0, 12, 8)
    asm.str_d_post(1, 13, 8)
    asm.str_d_post(2, 14, 8)
    asm.fcmp_d(0, 3)
    asm.b_cond("ge", "_copy_ord")
    asm.movz(16, 0)
    asm.label("_copy_ord")
    asm.fmov_d(3, 0)
    asm.sub_imm(15, 15, 1)
    asm.b("_copy_loop")
    asm.label("_copy_done")

    # Zero tail slot [N] if N is odd (N_pad > N)
    asm.ldr(9, 28, CTX_N)
    asm.ldr(10, 28, CTX_N_PAD)
    asm.cmp(9, 10)
    asm.b_cond("eq", "_no_odd_pad")
    asm.ldr_d_lit(0, c_zero)
    asm.str_d(0, 12, 0)
    asm.str_d(0, 13, 0)
    asm.str_d(0, 14, 0)
    asm.label("_no_odd_pad")

    # Conditional heapsort only if input x was unsorted
    asm.cbnz(16, "_already_sorted")
    asm.ldr(0, 28, CTX_X_S)
    asm.ldr(1, 28, CTX_W_S)
    asm.ldr(2, 28, CTX_INC_S)
    asm.ldr(3, 28, CTX_N)
    asm.bl("_heapsort_xwi")
    asm.label("_already_sorted")

    # Linear pass: build thresh[i], w_inc[i], W_inc_pos; then NEON .2d W_tot & X_tot (exact lane pairing!)
    asm.ldr(9, 28, CTX_X_S)
    asm.ldr(10, 28, CTX_W_S)
    asm.ldr(11, 28, CTX_INC_S)
    asm.ldr(12, 28, CTX_THRESH)
    asm.ldr(13, 28, CTX_W_INC)
    asm.ldr(14, 28, CTX_N)

    asm.ldr_d_lit(2, c_zero)   # W_inc_pos
    asm.ldr_d_lit(3, c_tenth)  # 0.10
    asm.ldr_d_lit(4, c_huge)   # 1e300
    asm.ldr_d_lit(5, c_zero)   # 0.0

    asm.label("_prep_loop")
    asm.cbz(14, "_prep_done")
    asm.ldr_d_post(7, 10, 8)   # w_i
    asm.ldr_d_post(8, 11, 8)   # inc_i
    asm.fcmp_d_zero(8)
    asm.b_cond("gt", "_prep_inc_pos")
    # inc <= 0: thresh = 1e300, w_inc = 0.0
    asm.str_d_post(4, 12, 8)
    asm.str_d_post(5, 13, 8)
    asm.b("_prep_next")
    asm.label("_prep_inc_pos")
    asm.fmul_d(8, 8, 3)        # 0.10 * inc_i
    asm.str_d_post(8, 12, 8)
    asm.str_d_post(7, 13, 8)
    asm.fadd_d(2, 2, 7)        # W_inc_pos += w_i
    asm.label("_prep_next")
    asm.sub_imm(14, 14, 1)
    asm.b("_prep_loop")
    asm.label("_prep_done")

    # Pad thresh[N] = 1e300, w_inc[N] = 0.0 if N is odd
    asm.ldr(9, 28, CTX_N)
    asm.ldr(10, 28, CTX_N_PAD)
    asm.cmp(9, 10)
    asm.b_cond("eq", "_prep_nopad")
    asm.str_d(4, 12, 0)
    asm.str_d(5, 13, 0)
    asm.label("_prep_nopad")

    # Compute W_tot and X_tot in 2-lane NEON .2d (matches Pass 1 & Pass 2 lane reduction bit-for-bit!)
    asm.ldr(9, 28, CTX_X_S)
    asm.ldr(10, 28, CTX_W_S)
    asm.ldr(14, 28, CTX_N_PAD)
    asm.lsr_imm(14, 14, 1)
    asm.eor_v16b(0, 0, 0)      # v0 = W_tot.2d
    asm.eor_v16b(1, 1, 1)      # v1 = X_tot.2d
    asm.label("_prep_wtot_loop")
    asm.ldr_q_post(6, 9, 16)   # x[i:i+2]
    asm.ldr_q_post(7, 10, 16)  # w[i:i+2]
    asm.fadd_2d(0, 0, 7)
    asm.fmla_2d(1, 6, 7)
    asm.subs_imm(14, 14, 1)
    asm.b_cond("ne", "_prep_wtot_loop")
    asm.faddp_d(0, 0)          # d0 = W_tot
    asm.faddp_d(1, 1)          # d1 = X_tot

    asm.str_d(0, 28, CTX_W_TOT)
    asm.str_d(1, 28, CTX_X_TOT)
    asm.str_d(2, 28, CTX_W_INC_POS)

    # Find exact survey-weighted quantile indices i90, i95, i99 and W_at_i95
    asm.ldr_d_lit(3, c_q90)
    asm.fmul_d(3, 3, 0)  # t90 = 0.90 * W_tot
    asm.ldr_d_lit(4, c_q95)
    asm.fmul_d(4, 4, 0)  # t95 = 0.95 * W_tot
    asm.ldr_d_lit(5, c_q99)
    asm.fmul_d(5, 5, 0)  # t99 = 0.99 * W_tot

    asm.ldr(9, 28, CTX_W_S)
    asm.ldr(10, 28, CTX_N)
    asm.sub_imm(11, 10, 1)  # default = N - 1
    asm.mov(12, 11)         # i90
    asm.mov(13, 11)         # i95
    asm.mov(14, 11)         # i99
    asm.movz(15, 0)         # flags: bit0=found90, bit1=found95, bit2=found99
    asm.movz(16, 0)         # idx = 0
    asm.ldr_d_lit(6, c_zero)  # cum_w = 0.0
    asm.fmov_d(7, 0)          # default W_at_i95 = W_tot

    asm.label("_qidx_loop")
    asm.cmp(16, 10)
    asm.b_cond("hs", "_qidx_done")
    asm.ldr_d_post(1, 9, 8)
    asm.fadd_d(6, 6, 1)  # cum_w += w[idx]

    asm.tbnz(15, 0, "_q_chk95")
    asm.fcmp_d(6, 3)
    asm.b_cond("mi", "_q_chk95")
    asm.mov(12, 16)
    asm.add_imm(15, 15, 1)

    asm.label("_q_chk95")
    asm.tbnz(15, 1, "_q_chk99")
    asm.fcmp_d(6, 4)
    asm.b_cond("mi", "_q_chk99")
    asm.mov(13, 16)
    asm.fmov_d(7, 6)
    asm.add_imm(15, 15, 2)

    asm.label("_q_chk99")
    asm.tbnz(15, 2, "_q_next")
    asm.fcmp_d(6, 5)
    asm.b_cond("mi", "_q_next")
    asm.mov(14, 16)
    asm.add_imm(15, 15, 4)

    asm.label("_q_next")
    asm.add_imm(16, 16, 1)
    asm.b("_qidx_loop")
    asm.label("_qidx_done")

    asm.str(12, 28, CTX_I90)
    asm.str(13, 28, CTX_I95)
    asm.str(14, 28, CTX_I99)
    asm.str_d(7, 28, CTX_W_AT_I95)

    # =========================================================================
    # STAGE 2 & STAGE 3: Tile over plans (p0 = 0, p_tile, ...; or 1 plan/iter if B == 0)
    # =========================================================================
    asm.movz(9, 0)
    asm.str(9, 28, CTX_P0)

    asm.label("_tile_outer_loop")
    asm.ldr(9, 28, CTX_P0)
    asm.ldr(10, 28, CTX_P)
    asm.cmp(9, 10)
    asm.b_cond("hs", "_all_plans_done")

    # tile_len = (B == 0) ? (P - p0) : min(P - p0, P_TILE)
    asm.sub(11, 10, 9)  # rem = P - p0
    asm.ldr(12, 28, CTX_B)
    asm.cbz(12, "_tile_len_set")
    asm.ldr(13, 28, CTX_P_TILE)
    asm.cmp(11, 13)
    asm.csel(11, 11, 13, "lo")
    asm.label("_tile_len_set")
    asm.str(11, 28, CTX_TILE_LEN)

    # ---------------- Loop t = 0 .. tile_len - 1 (Point Estimates) ----------------
    asm.movz(9, 0)
    asm.str(9, 28, CTX_CUR_T)

    asm.label("_plan_loop")
    asm.ldr(19, 28, CTX_CUR_T)
    asm.ldr(10, 28, CTX_TILE_LEN)
    asm.cmp(19, 10)
    asm.b_cond("hs", "_tile_pts_done")

    # p = p0 + t
    asm.ldr(20, 28, CTX_P0)
    asm.add(20, 20, 19)
    asm.str(20, 28, CTX_CUR_P)

    # Choose oop_buf / pay_buf destination:
    # If B == 0: reuse CTX_OOP_BUF / CTX_PAY_BUF
    # If B > 0:  write directly into TILE_BUF + (t * 6 + 0/1) * N_pad * 8
    asm.ldr(9, 28, CTX_B)
    asm.cbnz(9, "_use_tile_buf")
    asm.ldr(21, 28, CTX_OOP_BUF)
    asm.ldr(22, 28, CTX_PAY_BUF)
    asm.movz(23, 0)
    asm.b("_plan_bufs_ready")

    asm.label("_use_tile_buf")
    asm.ldr(9, 28, CTX_TILE_BUF)
    asm.ldr(10, 28, CTX_N_PAD)
    asm.movz(11, 48)  # 6 * 8
    asm.mul(11, 19, 11)
    asm.mul(11, 11, 10)
    asm.add(21, 9, 11)             # oop_dst = slot 0
    asm.add(22, 21, 10, shift_lsl=3)  # pay_dst = slot 1
    asm.add(23, 22, 10, shift_lsl=3)  # e_base  = slot 2 (E0..E3)

    asm.label("_plan_bufs_ready")
    asm.str(21, 28, CTX_CUR_OOP)
    asm.str(22, 28, CTX_CUR_PAY)
    asm.str(23, 28, CTX_CUR_EBASE)

    # -------------------------------------------------------------------------
    # FUSED PASS 1: Branchless NEON .2d Adjudication + AV + OOP + Catastrophic
    #               + First min(S, 4) Stop-Loss Layers in ONE single pass!
    # -------------------------------------------------------------------------
    asm.ldr(9, 28, CTX_D_PTR)
    asm.ldr_d_reg_lsl3(28, 9, 20)
    asm.dup_2d_elem0(28, 28)  # v28 = [D_p, D_p]

    asm.ldr(9, 28, CTX_C_PTR)
    asm.ldr_d_reg_lsl3(29, 9, 20)
    asm.dup_2d_elem0(29, 29)  # v29 = [c_p, c_p]

    asm.ldr(9, 28, CTX_M_PTR)
    asm.ldr_d_reg_lsl3(30, 9, 20)
    asm.dup_2d_elem0(30, 30)  # v30 = [M_p, M_p]

    asm.eor_v16b(31, 31, 31)  # v31 = [0.0, 0.0]

    # Zero accumulators: v24=pay, v25=oop, v26=cat, v16..v19=sl[0..3]
    asm.eor_v16b(24, 24, 24)
    asm.eor_v16b(25, 25, 25)
    asm.eor_v16b(26, 26, 26)
    for reg in (16, 17, 18, 19):
        asm.eor_v16b(reg, reg, reg)

    # Preload up to 4 stop-loss layers into v8..v11 (a) and v12..v15 (u)
    # Unused layers get a=0, u=0 (cost 0 extra branches!)
    asm.ldr(9, 28, CTX_A_PTR)
    asm.ldr(10, 28, CTX_U_PTR)
    asm.ldr(11, 28, CTX_S)
    for s_idx in range(4):
        asm.eor_v16b(8 + s_idx, 8 + s_idx, 8 + s_idx)
        asm.eor_v16b(12 + s_idx, 12 + s_idx, 12 + s_idx)
        skip_s = f"_p1_sl_skip_{s_idx}"
        asm.cmp_imm(11, s_idx)
        asm.b_cond("ls", skip_s)
        asm.ldr_d(8 + s_idx, 9, s_idx * 8)
        asm.dup_2d_elem0(8 + s_idx, 8 + s_idx)
        asm.ldr_d(12 + s_idx, 10, s_idx * 8)
        asm.dup_2d_elem0(12 + s_idx, 12 + s_idx)
        asm.label(skip_s)

    # Hot Pass 1 loop over N_pad / 2 vector pairs
    asm.ldr(9, 28, CTX_X_S)
    asm.ldr(10, 28, CTX_W_S)
    asm.ldr(11, 28, CTX_THRESH)
    asm.ldr(12, 28, CTX_W_INC)
    asm.mov(13, 21)  # oop_dst
    asm.mov(14, 22)  # pay_dst
    asm.ldr(15, 28, CTX_N_PAD)
    asm.lsr_imm(15, 15, 1)  # vec_iters = N_pad / 2

    asm.label("_p1_loop")
    asm.ldr_q_post(0, 9, 16)   # v0 = x[i:i+2]
    asm.ldr_q_post(3, 10, 16)  # v3 = w[i:i+2]
    asm.ldr_q_post(4, 11, 16)  # v4 = thresh[i:i+2]
    asm.ldr_q_post(5, 12, 16)  # v5 = w_inc[i:i+2]

    # Branchless NEON plan re-adjudication:
    # OOP = min(M, min(x, D) + c * max(x - D, 0)); PAY = x - OOP
    asm.fmin_2d(1, 0, 28)      # min(x, D)
    asm.fsub_2d(2, 0, 28)      # x - D
    asm.fmax_2d(2, 2, 31)      # max(x - D, 0)
    asm.fmla_2d(1, 2, 29)      # min(x, D) + c * max(x - D, 0)
    asm.fmin_2d(1, 1, 30)      # v1 = OOP
    asm.fsub_2d(2, 0, 1)       # v2 = PAY = x - OOP

    asm.str_q_post(1, 13, 16)  # store OOP
    asm.str_q_post(2, 14, 16)  # store PAY

    # Weighted AV & Mean OOP accumulation
    asm.fmla_2d(24, 3, 2)      # acc_pay += w * PAY
    asm.fmla_2d(25, 3, 1)      # acc_oop += w * OOP

    # Branchless catastrophic exposure (OOP > 0.10 * inc)
    asm.fcmgt_2d(6, 1, 4)      # mask = OOP > thresh
    asm.and_v16b(6, 6, 5)      # mask ? w_inc : 0.0
    asm.fadd_2d(26, 26, 6)     # acc_cat += masked w_inc

    # 4 fused branchless stop-loss layers in registers (zero memory traffic!)
    for s_idx in range(4):
        asm.fsub_2d(6, 2, 8 + s_idx)       # PAY - a_s
        asm.fmax_2d(6, 6, 31)              # max(PAY - a_s, 0)
        asm.fmin_2d(6, 6, 12 + s_idx)      # min(..., u_s)
        asm.fmla_2d(16 + s_idx, 3, 6)      # acc_sl[s] += w * L_s

    asm.subs_imm(15, 15, 1)
    asm.b_cond("ne", "_p1_loop")

    # Reduce first 4 stop-loss layers -> CTX_SL_ACC[0..3]
    asm.ldr_d(5, 28, CTX_W_TOT)
    for s_idx in range(4):
        asm.faddp_d(0, 16 + s_idx)
        asm.fdiv_d(0, 0, 5)
        asm.str_d(0, 28, CTX_SL_ACC + s_idx * 8)

    # Extra stop-loss layers if S > 4 (s = 4 .. S - 1)
    asm.ldr(11, 28, CTX_S)
    asm.cmp_imm(11, 4)
    asm.b_cond("ls", "_p1_sl_extra_done")
    asm.movz(12, 4)
    asm.label("_p1_sl_extra_loop")
    asm.cmp(12, 11)
    asm.b_cond("hs", "_p1_sl_extra_done")
    asm.ldr(9, 28, CTX_A_PTR)
    asm.ldr_d_reg_lsl3(8, 9, 12)
    asm.dup_2d_elem0(8, 8)
    asm.ldr(9, 28, CTX_U_PTR)
    asm.ldr_d_reg_lsl3(9, 9, 12)
    asm.dup_2d_elem0(9, 9)
    asm.eor_v16b(16, 16, 16)
    asm.mov(13, 22)            # pay_buf
    asm.ldr(14, 28, CTX_W_S)
    asm.ldr(15, 28, CTX_N_PAD)
    asm.lsr_imm(15, 15, 1)
    asm.label("_p1_sl_ex_inner")
    asm.ldr_q_post(2, 13, 16)
    asm.ldr_q_post(3, 14, 16)
    asm.fsub_2d(6, 2, 8)
    asm.fmax_2d(6, 6, 31)
    asm.fmin_2d(6, 6, 9)
    asm.fmla_2d(16, 3, 6)
    asm.subs_imm(15, 15, 1)
    asm.b_cond("ne", "_p1_sl_ex_inner")
    asm.faddp_d(0, 16)
    asm.ldr_d(5, 28, CTX_W_TOT)
    asm.fdiv_d(0, 0, 5)
    asm.add_imm(9, 28, CTX_SL_ACC)
    asm.str_d_reg_lsl3(0, 9, 12)
    asm.add_imm(12, 12, 1)
    asm.b("_p1_sl_extra_loop")
    asm.label("_p1_sl_extra_done")

    # Compute output row pointer for plan p: out_row = OUT_PTR + 64 + p * pt_stride * 8
    asm.ldr(9, 28, CTX_OUT_PTR)
    asm.add_imm(9, 9, HDR_BYTES)
    asm.ldr(10, 28, CTX_PT_STRIDE)
    asm.mul(10, 20, 10)
    asm.add(24, 9, 10, shift_lsl=3)  # x24 = out_row for plan p

    # [0] AV_p = sum_pay / X_tot
    asm.faddp_d(0, 24)
    asm.ldr_d(1, 28, CTX_X_TOT)
    asm.fdiv_d(0, 0, 1)
    asm.str_d(0, 24, 0)

    # [1] MeanOOP_p = sum_oop / W_tot (keep MeanOOP in d15 for CARA subtraction? save in [x24, #8]!)
    asm.faddp_d(0, 25)
    asm.ldr_d(1, 28, CTX_W_TOT)
    asm.fdiv_d(0, 0, 1)
    asm.str_d(0, 24, 8)

    # [2..4] Exact Tail Quantiles P90, P95, P99 (since OOP(x) is monotonically non-decreasing in x)
    asm.ldr(9, 28, CTX_I90)
    asm.ldr_d_reg_lsl3(0, 21, 9)
    asm.str_d(0, 24, 16)

    asm.ldr(9, 28, CTX_I95)
    asm.ldr_d_reg_lsl3(2, 21, 9)  # d2 = OOP[i95]
    asm.str_d(2, 24, 24)

    asm.ldr(10, 28, CTX_I99)
    asm.ldr_d_reg_lsl3(0, 21, 10)
    asm.str_d(0, 24, 32)

    # [5] Exact Rockafellar-Uryasev Expected Shortfall ES_95:
    #     ((W_at_i95 - 0.95 * W_tot) * OOP[i95] + sum_{i > i95} w[i] * OOP[i]) / (0.05 * W_tot)
    asm.ldr_d(1, 28, CTX_W_TOT)
    asm.ldr_d_lit(3, c_q95)
    asm.fmul_d(3, 3, 1)            # 0.95 * W_tot
    asm.ldr_d(4, 28, CTX_W_AT_I95)
    asm.fsub_d(4, 4, 3)            # W_at_i95 - 0.95 * W_tot
    asm.fmul_d(0, 4, 2)            # d0 = boundary term

    asm.add_imm(9, 9, 1)           # idx = i95 + 1
    asm.ldr(10, 28, CTX_N)
    asm.ldr(11, 28, CTX_W_S)
    asm.label("_es95_loop")
    asm.cmp(9, 10)
    asm.b_cond("hs", "_es95_done")
    asm.ldr_d_reg_lsl3(2, 21, 9)   # OOP[idx]
    asm.ldr_d_reg_lsl3(3, 11, 9)   # w[idx]
    asm.fmadd_d(0, 2, 3, 0)
    asm.add_imm(9, 9, 1)
    asm.b("_es95_loop")
    asm.label("_es95_done")
    asm.ldr_d_lit(3, c_005)
    asm.fmul_d(3, 3, 1)            # 0.05 * W_tot
    asm.fdiv_d(0, 0, 3)
    asm.str_d(0, 24, 40)

    # [6] Catastrophic Exposure (OOP > 10% income among inc > 0)
    asm.ldr_d(1, 28, CTX_W_INC_POS)
    asm.fcmp_d_zero(1)
    asm.b_cond("gt", "_cat_has_pos")
    asm.ldr_d_lit(0, c_zero)
    asm.b("_cat_store")
    asm.label("_cat_has_pos")
    asm.faddp_d(0, 26)
    asm.fdiv_d(0, 0, 1)
    asm.label("_cat_store")
    asm.str_d(0, 24, 48)

    # [7 .. 7+S-1] Copy S stop-loss expected liabilities into out_row
    asm.ldr(10, 28, CTX_S)
    asm.movz(9, 0)
    asm.add_imm(11, 28, CTX_SL_ACC)
    asm.add_imm(12, 24, 56)  # out_row + 7 * 8
    asm.label("_sl_copy_out")
    asm.cmp(9, 10)
    asm.b_cond("hs", "_sl_copy_done")
    asm.ldr_d_post(0, 11, 8)
    asm.str_d_post(0, 12, 8)
    asm.add_imm(9, 9, 1)
    asm.b("_sl_copy_out")
    asm.label("_sl_copy_done")

    # -------------------------------------------------------------------------
    # PASS 2: CARA Certainty-Equivalent Risk Premium (G risk-aversion values)
    #         Hoisted branch-free NEON .2d exp_2d + branch-free NEON .2d ln_2d!
    # -------------------------------------------------------------------------
    # m_p = OOP[N - 1] (exact max OOP since x is sorted ascending & OOP is non-decreasing)
    asm.ldr(9, 28, CTX_N)
    asm.sub_imm(9, 9, 1)
    asm.ldr_d_reg_lsl3(7, 21, 9)  # d7 = m_p
    asm.dup_2d_elem0(7, 7)        # v7 = [m_p, m_p]

    # If B > 0, save m_p in CTX_M_TILE[t]
    asm.ldr(9, 28, CTX_B)
    asm.cbz(9, "_skip_save_mt")
    asm.add_imm(10, 28, CTX_M_TILE)
    asm.str_d_reg_lsl3(7, 10, 19)
    asm.label("_skip_save_mt")

    # Hoist all 18 exp_2d constants into v12..v14, v17..v31 ONCE per plan
    emit_exp_2d_preload_regs(asm, exp_labels)

    asm.movz(12, 0)  # g = 0
    asm.ldr(13, 28, CTX_G)
    asm.label("_cara_g_loop")
    asm.cmp(12, 13)
    asm.b_cond("hs", "_cara_g_done")

    # Broadcast gamma_g into v6.2d
    asm.ldr(9, 28, CTX_GAMMA_PTR)
    asm.ldr_d_reg_lsl3(6, 9, 12)
    asm.dup_2d_elem0(6, 6)

    asm.eor_v16b(8, 8, 8)         # v8 = S_acc = 0.0
    asm.mov(9, 21)                # oop_ptr
    asm.ldr(10, 28, CTX_W_S)      # w_ptr
    asm.ldr(15, 28, CTX_N_PAD)
    asm.lsr_imm(15, 15, 1)        # vec_iters = N_pad / 2

    # Decide whether to also store E_{i,p,g} into TILE_BUF (B > 0)
    asm.ldr(11, 28, CTX_B)
    asm.cbnz(11, "_cara_inner_store_init")

    # Fast point-only inner loop (no E-buffer stores)
    asm.label("_cara_inner_nostore")
    asm.ldr_q_post(11, 9, 16)     # v11 = OOP[i:i+2]
    asm.ldr_q_post(10, 10, 16)    # v10 = w[i:i+2]
    asm.fsub_2d(0, 11, 7)         # OOP - m_p <= 0
    asm.fmul_2d(0, 0, 6)          # gamma_g * (OOP - m_p)
    emit_exp_2d_inline_hoisted(asm)
    asm.fmla_2d(8, 10, 0)         # S_acc += w * exp(...)
    asm.subs_imm(15, 15, 1)
    asm.b_cond("ne", "_cara_inner_nostore")
    asm.b("_cara_inner_done")

    # Bootstrap-storing inner loop (writes E_{i,p,g} to e_base + g * N_pad * 8)
    asm.label("_cara_inner_store_init")
    asm.ldr(14, 28, CTX_N_PAD)
    asm.mul(14, 14, 12)
    asm.add(14, 23, 14, shift_lsl=3)  # x14 = e_dst
    asm.label("_cara_inner_store")
    asm.ldr_q_post(11, 9, 16)
    asm.ldr_q_post(10, 10, 16)
    asm.fsub_2d(0, 11, 7)
    asm.fmul_2d(0, 0, 6)
    emit_exp_2d_inline_hoisted(asm)
    asm.fmla_2d(8, 10, 0)
    asm.str_q_post(0, 14, 16)
    asm.subs_imm(15, 15, 1)
    asm.b_cond("ne", "_cara_inner_store")

    asm.label("_cara_inner_done")
    asm.faddp_d(0, 8)
    asm.ldr_d(1, 28, CTX_W_TOT)
    asm.fdiv_d(0, 0, 1)           # S_{p,g} / W_tot in (0, 1]
    asm.add_imm(9, 28, CTX_CARA_S)
    asm.str_d_reg_lsl3(0, 9, 12)

    asm.add_imm(12, 12, 1)
    asm.b("_cara_g_loop")
    asm.label("_cara_g_done")

    # Pad any unused slots g in G..3 with 1.0 so branch-free NEON _ln_2d runs safely on 2 pairs
    asm.ldr_d_lit(0, c_one)
    asm.add_imm(9, 28, CTX_CARA_S)
    asm.label("_cara_pad_loop")
    asm.cmp_imm(12, 4)
    asm.b_cond("hs", "_cara_pad_done")
    asm.str_d_reg_lsl3(0, 9, 12)
    asm.add_imm(12, 12, 1)
    asm.b("_cara_pad_loop")
    asm.label("_cara_pad_done")

    # Apply branch-free NEON .2d _ln_2d on pair (0,1) and pair (2,3)
    asm.add_imm(9, 28, CTX_CARA_S)
    asm.ldr_q(0, 9, 0)
    asm.bl("_ln_2d")
    asm.str_q(0, 9, 0)
    asm.ldr_q(0, 9, 16)
    asm.bl("_ln_2d")
    asm.str_q(0, 9, 16)

    # Finalize CARA_p[g] = m_p + ln(S_{p,g}/W_tot) / gamma_g - MeanOOP_p -> out_row[7 + S + g]
    # Reload m_p into d7 (preserved across _ln_2d!) and MeanOOP_p into d8
    asm.ldr_d(8, 24, 8)            # MeanOOP_p
    asm.ldr(10, 28, CTX_S)
    asm.add_imm(10, 10, 7)
    asm.add(11, 24, 10, shift_lsl=3)  # dst = out_row + (7 + S) * 8
    asm.add_imm(9, 28, CTX_CARA_S)
    asm.ldr(12, 28, CTX_GAMMA_PTR)
    asm.ldr(13, 28, CTX_G)
    asm.movz(14, 0)
    asm.label("_cara_out_loop")
    asm.cmp(14, 13)
    asm.b_cond("hs", "_cara_out_done")
    asm.ldr_d_post(0, 9, 8)        # ln(S/W_tot)
    asm.ldr_d_post(1, 12, 8)       # gamma_g
    asm.fdiv_d(0, 0, 1)            # ln / gamma_g
    asm.fadd_d(0, 0, 7)            # + m_p
    asm.fsub_d(0, 0, 8)            # - MeanOOP_p
    asm.str_d_post(0, 11, 8)
    asm.add_imm(14, 14, 1)
    asm.b("_cara_out_loop")
    asm.label("_cara_out_done")

    # Next plan t in tile
    asm.add_imm(19, 19, 1)
    asm.str(19, 28, CTX_CUR_T)
    asm.b("_plan_loop")

    asm.label("_tile_pts_done")

    # =========================================================================
    # STAGE 3: Survey-Weighted Bootstrap (B > 0) for Current Tile (SplitMix64 +
    #          24-Accumulator 4-Replicate × 6-Channel NEON .2d FMLA Kernel!)
    # =========================================================================
    asm.ldr(9, 28, CTX_B)
    asm.cbz(9, "_tile_boot_done")

    # Re-initialize SplitMix64 state = seed for every tile so all plans share identical resamples
    asm.ldr(9, 28, CTX_SEED)
    asm.str(9, 28, CTX_RNG_STATE)

    asm.movz(19, 0)  # b = 0
    asm.label("_boot_batch_loop")
    asm.ldr(10, 28, CTX_B)
    asm.cmp(19, 10)
    asm.b_cond("hs", "_boot_summarize")

    # batch = min(4, B - b) in x20
    asm.sub(20, 10, 19)
    asm.movz(11, 4)
    asm.cmp(20, 11)
    asm.csel(20, 20, 11, "lo")

    # Generate `batch` bootstrap weight vectors wb0..wb_{batch-1} via SplitMix64
    asm.movz(21, 0)  # r = 0
    asm.label("_boot_gen_r")
    asm.cmp(21, 20)
    asm.b_cond("hs", "_boot_gen_done")

    # Zero cnt_buf[0..N_pad-1] (uint32)
    asm.ldr(9, 28, CTX_CNT_BUF)
    asm.ldr(10, 28, CTX_N_PAD)
    asm.lsr_imm(10, 10, 1)  # zero 8 bytes (2 uint32) per iter
    asm.movz(11, 0)
    asm.label("_cnt_zero_loop")
    asm.str_post(11, 9, 8)
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", "_cnt_zero_loop")

    # Sample N indices with SplitMix64
    asm.ldr(9, 28, CTX_RNG_STATE)
    asm.ldr(10, 28, CTX_N)
    asm.ldr(11, 28, CTX_CNT_BUF)
    asm.mov(12, 10)  # loop counter = N
    asm.mov_imm64(13, 0x9E3779B97F4A7C15)
    asm.mov_imm64(14, 0xBF58476D1CE4E5B9)
    asm.mov_imm64(15, 0x94D049BB133111EB)

    asm.label("_sm64_loop")
    asm.add(9, 9, 13)              # state += 0x9E3779B97F4A7C15
    asm.mov(6, 9)                  # z = state
    asm.eor_reg_lsr(6, 6, 6, 30)   # z ^= z >> 30
    asm.mul(6, 6, 14)              # z *= 0xBF58476D1CE4E5B9
    asm.eor_reg_lsr(6, 6, 6, 27)   # z ^= z >> 27
    asm.mul(6, 6, 15)              # z *= 0x94D049BB133111EB
    asm.eor_reg_lsr(6, 6, 6, 31)   # z ^= z >> 31
    # idx = z % N
    asm.udiv(7, 6, 10)
    asm.msub(6, 7, 10, 6)          # x6 = idx in [0, N-1]
    asm.ldr_w_reg_lsl2(7, 11, 6)
    asm.add_imm(7, 7, 1)
    asm.str_w_reg_lsl2(7, 11, 6)
    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", "_sm64_loop")
    asm.str(9, 28, CTX_RNG_STATE)

    # Form wb_r[i] = w_s[i] * (double)cnt[i], then NEON .2d W_tot_b[r] & X_tot_b[r]
    asm.ldr(9, 28, CTX_WB_BUF)
    asm.ldr(10, 28, CTX_N_PAD)
    asm.mul(11, 21, 10)
    asm.add(9, 9, 11, shift_lsl=3)  # x9 = wb_r ptr
    asm.mov(15, 9)                  # save wb_r base in x15
    asm.ldr(11, 28, CTX_CNT_BUF)    # x11 = cnt ptr
    asm.ldr(12, 28, CTX_W_S)        # x12 = w_s ptr
    asm.ldr(14, 28, CTX_N)

    asm.label("_wb_form_loop")
    asm.ldr_w_post(6, 11, 4)        # cnt[i] (zero-extended)
    asm.ldr_d_post(2, 12, 8)        # w_s[i]
    asm.ucvtf_d_x(4, 6)             # (double)cnt[i]
    asm.fmul_d(4, 4, 2)             # wb = w_s[i] * cnt[i]
    asm.str_d_post(4, 9, 8)
    asm.subs_imm(14, 14, 1)
    asm.b_cond("ne", "_wb_form_loop")

    # Zero odd pad slot wb_r[N] if N is odd
    asm.ldr(14, 28, CTX_N)
    asm.cmp(14, 10)
    asm.b_cond("eq", "_wb_nopad")
    asm.ldr_d_lit(4, c_zero)
    asm.str_d(4, 9, 0)
    asm.label("_wb_nopad")

    # Accumulate W_tot_b[r] & X_tot_b[r] in 2-lane NEON .2d (exact lane pairing with dot24!)
    asm.mov(9, 15)                  # wb_r base
    asm.ldr(13, 28, CTX_X_S)        # x_s base
    asm.lsr_imm(14, 10, 1)          # N_pad / 2
    asm.eor_v16b(0, 0, 0)
    asm.eor_v16b(1, 1, 1)
    asm.label("_wb_sum_loop")
    asm.ldr_q_post(2, 9, 16)        # wb_r[i:i+2]
    asm.ldr_q_post(3, 13, 16)       # x_s[i:i+2]
    asm.fadd_2d(0, 0, 2)
    asm.fmla_2d(1, 2, 3)
    asm.subs_imm(14, 14, 1)
    asm.b_cond("ne", "_wb_sum_loop")
    asm.faddp_d(0, 0)
    asm.faddp_d(1, 1)

    asm.add_imm(9, 28, CTX_WB_WTOT)
    asm.str_d_reg_lsl3(0, 9, 21)
    asm.add_imm(9, 28, CTX_WB_XTOT)
    asm.str_d_reg_lsl3(1, 9, 21)

    asm.add_imm(21, 21, 1)
    asm.b("_boot_gen_r")
    asm.label("_boot_gen_done")

    # For each plan t = 0 .. tile_len - 1: 24-accumulator 4-rep × 6-channel NEON .2d FMLA!
    asm.movz(21, 0)  # t = 0
    asm.label("_boot_plan_loop")
    asm.ldr(10, 28, CTX_TILE_LEN)
    asm.cmp(21, 10)
    asm.b_cond("hs", "_boot_batch_next")

    # Base pointers for wb0..wb3 (reuse wb0 for unused r >= batch)
    asm.ldr(9, 28, CTX_WB_BUF)      # wb0
    asm.ldr(10, 28, CTX_N_PAD)
    asm.lsl_imm(11, 10, 3)          # stride_bytes = N_pad * 8
    asm.add(12, 9, 11)              # wb1
    asm.add(13, 12, 11)             # wb2
    asm.add(14, 13, 11)             # wb3
    asm.cmp_imm(20, 2)
    asm.csel(12, 12, 9, "hs")
    asm.cmp_imm(20, 3)
    asm.csel(13, 13, 9, "hs")
    asm.cmp_imm(20, 4)
    asm.csel(14, 14, 9, "hs")

    # Base pointers for plan t's 6 vectors: OOP (slot 0), PAY (slot 1), E0..E3 (slots 2..5)
    asm.ldr(15, 28, CTX_TILE_BUF)
    asm.movz(6, 6)
    asm.mul(6, 21, 6)
    asm.mul(6, 6, 11)
    asm.add(0, 15, 6)               # x0 = OOP_t
    asm.add(1, 0, 11)               # x1 = PAY_t
    asm.add(2, 1, 11)               # x2 = E0_t
    asm.ldr(7, 28, CTX_G)
    asm.add(3, 2, 11)               # x3 = E1_t (or E0_t if G < 2)
    asm.add(4, 3, 11)               # x4 = E2_t (or E0_t if G < 3)
    asm.add(5, 4, 11)               # x5 = E3_t (or E0_t if G < 4)
    asm.cmp_imm(7, 2)
    asm.csel(3, 3, 2, "hs")
    asm.cmp_imm(7, 3)
    asm.csel(4, 4, 2, "hs")
    asm.cmp_imm(7, 4)
    asm.csel(5, 5, 2, "hs")

    # Zero all 24 NEON .2d accumulators (v8..v31)
    for vreg in range(8, 32):
        asm.eor_v16b(vreg, vreg, vreg)

    asm.lsr_imm(15, 10, 1)  # vec_iters = N_pad / 2

    # HOT 24-ACCUMULATOR NEON .2d KERNEL (4 reps × 6 channels = 48 FP64 FMAs / iter!)
    asm.label("_boot_dot24_loop")
    asm.ldr_q_post(0, 9, 16)        # v0 = wb0
    asm.ldr_q_post(1, 12, 16)       # v1 = wb1
    asm.ldr_q_post(2, 13, 16)       # v2 = wb2
    asm.ldr_q_post(3, 14, 16)       # v3 = wb3

    # PAY -> v8..v11
    asm.ldr_q_post(4, 1, 16)
    for r_idx in range(4):
        asm.fmla_2d(8 + r_idx, r_idx, 4)
    # OOP -> v12..v15
    asm.ldr_q_post(4, 0, 16)
    for r_idx in range(4):
        asm.fmla_2d(12 + r_idx, r_idx, 4)
    # E0 -> v16..v19
    asm.ldr_q_post(4, 2, 16)
    for r_idx in range(4):
        asm.fmla_2d(16 + r_idx, r_idx, 4)
    # E1 -> v20..v23
    asm.ldr_q_post(4, 3, 16)
    for r_idx in range(4):
        asm.fmla_2d(20 + r_idx, r_idx, 4)
    # E2 -> v24..v27
    asm.ldr_q_post(4, 4, 16)
    for r_idx in range(4):
        asm.fmla_2d(24 + r_idx, r_idx, 4)
    # E3 -> v28..v31
    asm.ldr_q_post(4, 5, 16)
    for r_idx in range(4):
        asm.fmla_2d(28 + r_idx, r_idx, 4)

    asm.subs_imm(15, 15, 1)
    asm.b_cond("ne", "_boot_dot24_loop")

    # Spill horizontal sums of all 24 accumulators to stack (24 * 8 = 192 B)
    asm.sub_imm(SP, SP, 192)
    for idx, vreg in enumerate(range(8, 32)):
        asm.faddp_d(0, vreg)
        asm.str_d(0, SP, idx * 8)

    # Store bootstrap replicate metrics for r = 0 .. batch - 1 into BOOT_MAT
    # BOOT_MAT layout: [t][metric (0=AV, 1=MeanOOP, 2..2+G-1=CARA[g])][b]
    asm.ldr(22, 28, CTX_G)
    asm.add_imm(23, 22, 2)          # x23 = n_metrics = 2 + G
    asm.ldr(24, 28, CTX_B)          # x24 = B
    asm.ldr(9, 28, CTX_BOOT_MAT)
    asm.mul(10, 21, 23)
    asm.mul(10, 10, 24)
    asm.add(25, 9, 10, shift_lsl=3)  # x25 = BOOT_MAT[t][0][0]
    asm.add_imm(9, 28, CTX_M_TILE)
    asm.ldr_d_reg_lsl3(7, 9, 21)    # d7 = m_t

    asm.movz(12, 0)  # r = 0
    asm.label("_boot_store_r")
    asm.cmp(12, 20)
    asm.b_cond("hs", "_boot_store_done")

    asm.add(13, 19, 12)             # b_idx = b + r
    asm.add_imm(9, 28, CTX_WB_WTOT)
    asm.ldr_d_reg_lsl3(8, 9, 12)    # d8 = W_tot_b[r]
    asm.add_imm(9, 28, CTX_WB_XTOT)
    asm.ldr_d_reg_lsl3(9, 9, 12)    # d9 = X_tot_b[r]

    # AV_b = sum_pay[r] / X_tot_b[r] -> BOOT_MAT[t][0][b_idx]
    asm.ldr_d_reg_lsl3(0, SP, 12)
    asm.fdiv_d(0, 0, 9)
    asm.str_d_reg_lsl3(0, 25, 13)

    # MeanOOP_b = sum_oop[r] / W_tot_b[r] -> BOOT_MAT[t][1][b_idx] (keep in d10)
    asm.add_imm(9, SP, 32)
    asm.ldr_d_reg_lsl3(10, 9, 12)
    asm.fdiv_d(10, 10, 8)
    asm.add(14, 25, 24, shift_lsl=3)  # BOOT_MAT[t][1][0]
    asm.str_d_reg_lsl3(10, 14, 13)

    # Prepare S_b[0..3] / W_tot_b[r] in CTX_CARA_S (pad unused g >= G with 1.0)
    asm.add_imm(15, 28, CTX_CARA_S)
    asm.ldr_d_lit(11, c_one)
    for g_idx in range(4):
        asm.add_imm(9, SP, 64 + g_idx * 32)
        asm.ldr_d_reg_lsl3(0, 9, 12)
        asm.fdiv_d(0, 0, 8)
        skip_g = f"_bs_g_ok_{g_idx}"
        asm.cmp_imm(22, g_idx)
        asm.b_cond("hi", skip_g)
        asm.fmov_d(0, 11)
        asm.label(skip_g)
        asm.str_d(0, 15, g_idx * 8)

    # Branch-free NEON .2d _ln_2d on pairs (0,1) and (2,3)
    asm.ldr_q(0, 15, 0)
    asm.bl("_ln_2d")
    asm.str_q(0, 15, 0)
    asm.ldr_q(0, 15, 16)
    asm.bl("_ln_2d")
    asm.str_q(0, 15, 16)

    # Write CARA_b[g] = m_t + ln / gamma_g - MeanOOP_b -> BOOT_MAT[t][2+g][b_idx]
    asm.ldr(11, 28, CTX_GAMMA_PTR)
    asm.movz(16, 0)  # g = 0
    asm.label("_boot_cara_wr")
    asm.cmp(16, 22)
    asm.b_cond("hs", "_boot_cara_wr_done")
    asm.ldr_d_reg_lsl3(0, 15, 16)
    asm.ldr_d_reg_lsl3(1, 11, 16)
    asm.fdiv_d(0, 0, 1)
    asm.fadd_d(0, 0, 7)
    asm.fsub_d(0, 0, 10)
    asm.add(14, 14, 24, shift_lsl=3)  # advance to metric 2 + g
    asm.str_d_reg_lsl3(0, 14, 13)
    asm.add_imm(16, 16, 1)
    asm.b("_boot_cara_wr")
    asm.label("_boot_cara_wr_done")

    asm.add_imm(12, 12, 1)
    asm.b("_boot_store_r")
    asm.label("_boot_store_done")

    asm.add_imm(SP, SP, 192)
    asm.add_imm(21, 21, 1)
    asm.b("_boot_plan_loop")

    asm.label("_boot_batch_next")
    asm.add(19, 19, 20)
    asm.b("_boot_batch_loop")

    # ---------------- Summarize Bootstrap SE & 95% CI (2.5%, 97.5%) ----------------
    asm.label("_boot_summarize")
    asm.ldr(22, 28, CTX_G)
    asm.add_imm(23, 22, 2)          # x23 = n_metrics = 2 + G
    asm.ldr(24, 28, CTX_B)          # x24 = B
    asm.ldr(25, 28, CTX_TILE_LEN)

    # Output bootstrap block base: OUT_PTR + 64 + P * pt_stride * 8
    asm.ldr(9, 28, CTX_OUT_PTR)
    asm.add_imm(9, 9, HDR_BYTES)
    asm.ldr(10, 28, CTX_P)
    asm.ldr(11, 28, CTX_PT_STRIDE)
    asm.mul(10, 10, 11)
    asm.add(26, 9, 10, shift_lsl=3)  # x26 = boot_out_base

    asm.movz(19, 0)  # t = 0
    asm.label("_bsum_t_loop")
    asm.cmp(19, 25)
    asm.b_cond("hs", "_tile_boot_done")

    # dst for plan p = p0 + t: boot_out_base + p * bt_stride * 8
    asm.ldr(9, 28, CTX_P0)
    asm.add(9, 9, 19)
    asm.ldr(10, 28, CTX_BT_STRIDE)
    asm.mul(9, 9, 10)
    asm.add(27, 26, 9, shift_lsl=3)  # x27 = out_boot_row

    asm.movz(20, 0)  # k = 0 .. n_metrics - 1
    asm.label("_bsum_k_loop")
    asm.cmp(20, 23)
    asm.b_cond("hs", "_bsum_t_next")

    # arr_ptr = BOOT_MAT + ((t * n_metrics + k) * B) * 8
    asm.mul(9, 19, 23)
    asm.add(9, 9, 20)
    asm.mul(9, 9, 24)
    asm.ldr(10, 28, CTX_BOOT_MAT)
    asm.add(21, 10, 9, shift_lsl=3)  # x21 = arr_ptr

    # 1. Sample SD (ddof=1 if B >= 2 else 0.0)
    asm.cmp_imm(24, 2)
    asm.b_cond("hs", "_bsum_sd_ge2")
    asm.ldr_d_lit(8, c_zero)  # se = 0.0
    asm.b("_bsum_sd_done")
    asm.label("_bsum_sd_ge2")
    asm.mov(9, 21)
    asm.mov(10, 24)
    asm.ldr_d_lit(0, c_zero)  # sum
    asm.label("_bsum_mean_loop")
    asm.ldr_d_post(1, 9, 8)
    asm.fadd_d(0, 0, 1)
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", "_bsum_mean_loop")
    asm.ucvtf_d_x(2, 24)      # (double)B
    asm.fdiv_d(2, 0, 2)       # d2 = mean
    asm.mov(9, 21)
    asm.mov(10, 24)
    asm.ldr_d_lit(0, c_zero)  # sse
    asm.label("_bsum_var_loop")
    asm.ldr_d_post(1, 9, 8)
    asm.fsub_d(1, 1, 2)
    asm.fmadd_d(0, 1, 1, 0)
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", "_bsum_var_loop")
    asm.sub_imm(11, 24, 1)
    asm.ucvtf_d_x(3, 11)      # (double)(B - 1)
    asm.fdiv_d(0, 0, 3)
    asm.fsqrt_d(8, 0)         # d8 = SE
    asm.label("_bsum_sd_done")

    # 2. Sort arr_ptr[0..B-1] ascending in-place
    asm.mov(0, 21)
    asm.mov(1, 24)
    asm.bl("_heapsort_f64")

    # 3. Linear-interpolated 2.5% and 97.5% quantiles: pos = q * (B - 1)
    asm.sub_imm(9, 24, 1)
    asm.ucvtf_d_x(5, 9)       # d5 = (double)(B - 1)

    for q_lbl, dst_d in ((c_025, 9), (c_975, 10)):
        asm.ldr_d_lit(0, q_lbl)
        asm.fmul_d(0, 0, 5)           # pos = q * (B - 1)
        asm.fcvtms_x_d(10, 0)         # lo = floor(pos)
        asm.fcvtps_x_d(11, 0)         # hi = ceil(pos)
        asm.scvtf_d_x(1, 10)          # (double)lo
        asm.fsub_d(1, 0, 1)           # frac = pos - lo
        asm.ldr_d_reg_lsl3(2, 21, 10)  # arr[lo]
        asm.ldr_d_reg_lsl3(3, 21, 11)  # arr[hi]
        asm.fsub_d(3, 3, 2)
        asm.fmadd_d(dst_d, 1, 3, 2)   # arr[lo] + frac * (arr[hi] - arr[lo])

    # Write (SE, ci_lo, ci_hi) to out_boot_row
    asm.str_d_post(8, 27, 8)
    asm.str_d_post(9, 27, 8)
    asm.str_d_post(10, 27, 8)

    asm.add_imm(20, 20, 1)
    asm.b("_bsum_k_loop")

    asm.label("_bsum_t_next")
    asm.add_imm(19, 19, 1)
    asm.b("_bsum_t_loop")

    asm.label("_tile_boot_done")
    # Advance p0 += tile_len
    asm.ldr(9, 28, CTX_P0)
    asm.ldr(10, 28, CTX_TILE_LEN)
    asm.add(9, 9, 10)
    asm.str(9, 28, CTX_P0)
    asm.b("_tile_outer_loop")

    # =========================================================================
    # STOP COMPUTE-ONLY HARDWARE TIMER + OVERFLOW-SAFE NANOSECONDS
    # =========================================================================
    asm.label("_all_plans_done")
    asm.isb()
    asm.mrs_cntvct(9)
    asm.mrs_cntfrq(10)
    asm.str(9, 28, CTX_T_END)
    asm.str(10, 28, CTX_CNTFRQ)

    asm.ldr(11, 28, CTX_T_START)
    asm.sub(11, 9, 11)        # x11 = ticks = t_end - t_start

    # Overflow-safe ns = (ticks / freq) * 1e9 + ((ticks % freq) * 1e9) / freq
    asm.mov_imm64(12, 1_000_000_000)
    asm.udiv(13, 11, 10)      # sec = ticks / freq
    asm.msub(14, 13, 10, 11)  # rem = ticks - sec * freq (< freq <= 1e9)
    asm.mul(13, 13, 12)       # sec * 1e9
    asm.mul(14, 14, 12)       # rem * 1e9 (fits in u64 without overflow!)
    asm.udiv(14, 14, 10)      # (rem * 1e9) / freq
    asm.add(13, 13, 14)       # x13 = elapsed_ns
    asm.str(13, 28, CTX_ELAPSED_NS)

    # Write 64-byte output header (PLAVOUT1)
    asm.ldr(9, 28, CTX_OUT_PTR)
    asm.mov_imm64(14, OUT_MAGIC)
    asm.str(14, 9, 0)
    asm.movz(14, 1)
    asm.str_w(14, 9, 8)       # version = 1
    asm.ldr(14, 28, CTX_N)
    asm.str_w(14, 9, 12)
    asm.ldr(14, 28, CTX_P)
    asm.str_w(14, 9, 16)
    asm.ldr(14, 28, CTX_S)
    asm.str_w(14, 9, 20)
    asm.ldr(14, 28, CTX_G)
    asm.str_w(14, 9, 24)
    asm.ldr(14, 28, CTX_B)
    asm.str_w(14, 9, 28)
    asm.str(11, 9, 32)        # cntvct_ticks
    asm.str(10, 9, 40)        # cntfrq_hz
    asm.str(13, 9, 48)        # elapsed_ns
    asm.movz(14, 0)
    asm.str(14, 9, 56)        # reserved = 0

    # Write <output.bin>
    asm.ldr(0, 28, CTX_OUT_PATH)
    asm.ldr(1, 28, CTX_OUT_PTR)
    asm.ldr(2, 28, CTX_OUT_SIZE)
    asm.bl("_write_file")

    # Print concise machine-readable stdout summary (zero libc!)
    emit_write_literal(asm, "s_ok", b"planav_ok N=")
    asm.ldr(0, 28, CTX_N)
    asm.bl("_print_u64")
    emit_write_literal(asm, "s_p", b" P=")
    asm.ldr(0, 28, CTX_P)
    asm.bl("_print_u64")
    emit_write_literal(asm, "s_s", b" S=")
    asm.ldr(0, 28, CTX_S)
    asm.bl("_print_u64")
    emit_write_literal(asm, "s_g", b" G=")
    asm.ldr(0, 28, CTX_G)
    asm.bl("_print_u64")
    emit_write_literal(asm, "s_b", b" B=")
    asm.ldr(0, 28, CTX_B)
    asm.bl("_print_u64")
    emit_write_literal(asm, "s_tk", b" cntvct_ticks=")
    asm.ldr(9, 28, CTX_T_END)
    asm.ldr(10, 28, CTX_T_START)
    asm.sub(0, 9, 10)
    asm.bl("_print_u64")
    emit_write_literal(asm, "s_fq", b" cntfrq_hz=")
    asm.ldr(0, 28, CTX_CNTFRQ)
    asm.bl("_print_u64")
    emit_write_literal(asm, "s_ns", b" elapsed_ns=")
    asm.ldr(0, 28, CTX_ELAPSED_NS)
    asm.bl("_print_u64")
    emit_write_literal(asm, "s_nl", b"\n")

    emit_exit(asm, 0)

    # =========================================================================
    # SUBROUTINES
    # =========================================================================
    emit_open_lseek_mmap_ro_subroutine(asm, "_open_mmap_ro")
    emit_check_not_same_file_subroutine(asm, "_check_not_same_file")
    emit_write_file_subroutine(asm, "_write_file")
    emit_print_u64_subroutine(asm, "_print_u64")
    emit_validate_finite_subroutine(asm, "_val_finite")
    emit_ln_2d_subroutine(asm, "_ln_2d")
    emit_heapsort_xwi_subroutine(asm, "_heapsort_xwi")
    emit_heapsort_f64_subroutine(asm, "_heapsort_f64")

    machine_bytes, code_len = asm.assemble()
    return emit_macho_arm64(machine_bytes, code_len, out_path, identifier="planav_arm64")


def main() -> int:
    out_path = ROOT / "dist" / "planav_arm64"
    info = build_planav_binary(out_path)
    print(
        f"Built {out_path.relative_to(ROOT)}: {info['total_bytes']:,} B "
        f"({info['instruction_count']:,} insts, {info['code_bytes']:,} B __text, "
        f"{info['rodata_bytes']:,} B __const, sha256={info['sha256'][:16]}...)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
