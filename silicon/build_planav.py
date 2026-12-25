#!/usr/bin/env python3
"""Emit standalone raw Apple Silicon ARM64+NEON Mach-O executable `dist/planav_arm64`.

Zero C compiler, zero assembler, zero linker, zero libc/libm imports:
  - Direct XNU syscalls (`svc #0x80`): open, fstat64, stat64, lseek, ftruncate, mmap, write, close, exit
  - TOCTOU-safe output writer: open WITHOUT O_TRUNC, verify non-alias via fstat64(out_fd) against
    input (st_dev, st_ino), then ftruncate(out_fd, 0) before writing
  - Branchless 128-bit NEON `.2d` ACA plan re-adjudication (`fmin.2d`/`fmax.2d`/`fsub.2d`/`fmla.2d`)
  - Branchless NEON `.2d` stop-loss reinsurance layer valuation & catastrophic exposure (`fcmgt.2d`)
  - Exact survey-weighted P90/P95/P99 (sequential W_tot matching cum_w identically) & ES_95
  - CARA risk premium via hoisted NEON `.2d` `exp_2d` & branch-free `ln_2d`, with automatic 4th-order
    centered cumulant expansion when `gamma * (max_oop - min_oop) < 1e-3` (zero small-gamma cancellation)
  - PSU-aggregated Rao-Wu (1988) stratified-cluster (`VARSTR`/`VARPSU`) SplitMix64 bootstrap using a
    24-accumulator 4-replicate x 6-channel NEON `.2d` FMLA kernel + zero-spend replicate guard (exit 7)
  - Overflow-safe protocol v2 header/mmap validation, 256 MiB workspace cap (exit 6), IEEE-754 NaN/Inf
    exponent guard (exit 7), and live `CNTVCT_EL0`/`CNTFRQ_EL0` overflow-safe nanosecond timer.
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

# Binary protocol v2 constants
IN_MAGIC = 0x3156414E414C5050   # b"PPLANAV1"
OUT_MAGIC = 0x3154554F56414C50  # b"PLAVOUT1"
PROTO_VERSION = 2
HDR_BYTES = 64
P_TILE_MAX = 16
WS_LIMIT_BYTES = 256 * 1024 * 1024  # 256 MiB deterministic workspace ceiling (exit 6)

# Context struct offsets (base in x28, 2048 B reserved)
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
CTX_H = 104
CTX_C = 112
CTX_C_PAD = 120
CTX_X_IN = 128
CTX_W_IN = 136
CTX_INC_IN = 144
CTX_D_PTR = 152
CTX_C_PTR = 160
CTX_M_PTR = 168
CTX_A_PTR = 176
CTX_U_PTR = 184
CTX_GAMMA_PTR = 192
CTX_CID_IN = 200
CTX_SS_IN = 208
CTX_X_S = 216
CTX_W_S = 224
CTX_INC_S = 232
CTX_CID_S = 240
CTX_THRESH = 248
CTX_W_INC = 256
CTX_OOP_BUF = 264
CTX_PAY_BUF = 272
CTX_OUT_PTR = 280
CTX_OUT_SIZE = 288
CTX_PT_STRIDE = 296
CTX_BT_STRIDE = 304
CTX_W_TOT = 312
CTX_X_TOT = 320
CTX_W_INC_POS = 328
CTX_I90 = 336
CTX_I95 = 344
CTX_I99 = 352
CTX_W_AT_I95 = 360
CTX_T_START = 368
CTX_T_END = 376
CTX_CNTFRQ = 384
CTX_ELAPSED_NS = 392
CTX_WS_SIZE = 400
CTX_P_TILE = 408
CTX_W_C = 416
CTX_WX_C = 424
CTX_TILE_BUF = 432
CTX_FB_BUF = 440
CTX_CNT_BUF = 448
CTX_BOOT_MAT = 456
CTX_TILE_LEN = 464
CTX_P0 = 472
CTX_CUR_T = 480
CTX_CUR_P = 488
CTX_CUR_TBASE = 496
CTX_CUR_SMASK = 504
CTX_CUR_MU2 = 512
CTX_CUR_MU3 = 520
CTX_CUR_K4 = 528
CTX_RNG_STATE = 536
CTX_SL_ACC = 544       # 8 * 8 = 64 B (544..607)
CTX_CARA_S = 608       # 4 * 8 = 32 B (608..639)
CTX_WB_WTOT = 640      # 4 * 8 = 32 B (640..671)
CTX_WB_XTOT = 672      # 4 * 8 = 32 B (672..703)
CTX_M_TILE = 704       # 16 * 8 = 128 B (704..831)
CTX_MU_TILE = 832      # 16 * 8 = 128 B (832..959)
CTX_SMASK_TILE = 960   # 16 * 8 = 128 B (960..1087)
CTX_SIZE = 2048


def emit_heapsort_xwic_subroutine(asm: Arm64Asm, fn_label: str = "_heapsort_xwic") -> None:
    """In-place ascending heapsort of parallel arrays (x[N], w[N], inc[N], cid[N]) keyed by x[i].

    Input: x0 = x_ptr, x1 = w_ptr, x2 = inc_ptr, x3 = cid_ptr (u32), x4 = N
    Preserves x19-x28, FP, LR. Clobbers x5-x15, d0-d5.
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.cmp_imm(4, 1)
    done_lbl = f"{fn_label}_done"
    asm.b_cond("ls", done_lbl)

    # Phase 1: build max-heap (start = N // 2 down to 1 -> root = start - 1)
    asm.lsr_imm(5, 4, 1)  # x5 = start = N // 2
    build_loop = f"{fn_label}_build"
    extract_init = f"{fn_label}_extract_init"
    asm.label(build_loop)
    asm.cbz(5, extract_init)
    asm.sub_imm(5, 5, 1)
    asm.mov(6, 5)  # root = x5
    asm.mov(7, 4)  # limit = N
    asm.bl(f"{fn_label}_sift")
    asm.b(build_loop)

    # Phase 2: extract max to end (end = N - 1 down to 1)
    asm.label(extract_init)
    asm.sub_imm(5, 4, 1)  # x5 = end = N - 1
    ext_loop = f"{fn_label}_ext"
    asm.label(ext_loop)
    asm.cbz(5, done_lbl)
    # Swap index 0 and index x5 in x, w, inc (f64) and cid (u32)
    for arr_reg in (0, 1, 2):
        asm.ldr_d(0, arr_reg, 0)
        asm.ldr_d_reg_lsl3(1, arr_reg, 5)
        asm.str_d(1, arr_reg, 0)
        asm.str_d_reg_lsl3(0, arr_reg, 5)
    asm.ldr_w(9, 3, 0)
    asm.ldr_w_reg_lsl2(10, 3, 5)
    asm.str_w(10, 3, 0)
    asm.str_w_reg_lsl2(9, 3, 5)

    asm.movz(6, 0)  # root = 0
    asm.mov(7, 5)   # limit = end
    asm.bl(f"{fn_label}_sift")
    asm.sub_imm(5, 5, 1)
    asm.b(ext_loop)

    asm.label(done_lbl)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    # Helper: sift down (x0=x, x1=w, x2=inc, x3=cid, x6=root, x7=limit)
    sift_lbl = f"{fn_label}_sift"
    sift_loop = f"{fn_label}_sift_loop"
    sift_ret = f"{fn_label}_sift_ret"
    chk_right = f"{fn_label}_sift_right"
    asm.label(sift_lbl)
    asm.lsl_imm(8, 6, 1)
    asm.add_imm(8, 8, 1)  # child = 2 * root + 1
    asm.cmp(8, 7)
    asm.b_cond("hs", sift_ret)
    asm.label(sift_loop)
    asm.ldr_d_reg_lsl3(0, 0, 8)  # d0 = x[child]
    asm.add_imm(9, 8, 1)
    asm.cmp(9, 7)
    asm.b_cond("hs", chk_right)
    asm.ldr_d_reg_lsl3(1, 0, 9)  # d1 = x[child+1]
    asm.fcmp_d(1, 0)
    asm.csel(8, 9, 8, "gt")      # branchless best = (x[child+1] > x[child]) ? child+1 : child
    asm.fmax_d(0, 0, 1)          # branchless max(x[child], x[child+1])
    asm.label(chk_right)
    asm.ldr_d_reg_lsl3(2, 0, 6)  # d2 = x[root]
    asm.fcmp_d(0, 2)
    asm.b_cond("ls", sift_ret)
    for arr_reg in (0, 1, 2):
        asm.ldr_d_reg_lsl3(3, arr_reg, 6)
        asm.ldr_d_reg_lsl3(4, arr_reg, 8)
        asm.str_d_reg_lsl3(4, arr_reg, 6)
        asm.str_d_reg_lsl3(3, arr_reg, 8)
    asm.ldr_w_reg_lsl2(10, 3, 6)
    asm.ldr_w_reg_lsl2(11, 3, 8)
    asm.str_w_reg_lsl2(11, 3, 6)
    asm.str_w_reg_lsl2(10, 3, 8)
    asm.mov(6, 8)
    asm.lsl_imm(8, 6, 1)
    asm.add_imm(8, 8, 1)
    asm.cmp(8, 7)
    asm.b_cond("lo", sift_loop)
    asm.label(sift_ret)
    asm.ret()


def emit_heapsort_f64_subroutine(asm: Arm64Asm, fn_label: str = "_heapsort_f64") -> None:
    """In-place ascending heapsort of a single FP64 array arr[0..n-1] (inlined branchless sift).

    Input: x0 = arr_ptr, x1 = n
    Preserves x19-x28, FP, LR. Clobbers x2-x10, d0-d3.
    """
    def _emit_inline_sift(tag: str) -> None:
        # Inlined register-cached Floyd/Knuth hole-shifting sift-down: x5=root, x6=limit
        s_loop = f"{fn_label}_{tag}_loop"
        s_store = f"{fn_label}_{tag}_store"
        s_done = f"{fn_label}_{tag}_done"
        s_right = f"{fn_label}_{tag}_right"
        asm.lsl_imm(7, 5, 1)
        asm.add_imm(7, 7, 1)
        asm.cmp(7, 6)
        asm.b_cond("hs", s_done)
        asm.ldr_d_reg_lsl3(2, 0, 5)  # d2 = val = a[root]
        asm.label(s_loop)
        asm.ldr_d_reg_lsl3(0, 0, 7)
        asm.add_imm(8, 7, 1)
        asm.cmp(8, 6)
        asm.b_cond("hs", s_right)
        asm.ldr_d_reg_lsl3(1, 0, 8)
        asm.fcmp_d(1, 0)
        asm.csel(7, 8, 7, "gt")  # branchless best = (a[child+1] > a[child]) ? child+1 : child
        asm.fmax_d(0, 0, 1)      # branchless max(a[child], a[child+1])
        asm.label(s_right)
        asm.fcmp_d(0, 2)
        asm.b_cond("ls", s_store)
        asm.str_d_reg_lsl3(0, 0, 5)
        asm.mov(5, 7)
        asm.lsl_imm(7, 5, 1)
        asm.add_imm(7, 7, 1)
        asm.cmp(7, 6)
        asm.b_cond("lo", s_loop)
        asm.label(s_store)
        asm.str_d_reg_lsl3(2, 0, 5)
        asm.label(s_done)

    asm.label(fn_label)
    asm.cmp_imm(1, 1)
    done_lbl = f"{fn_label}_done"
    asm.b_cond("ls", done_lbl)

    asm.lsr_imm(4, 1, 1)  # start = n // 2 (always >= 1 since n >= 2)
    asm.mov(6, 1)         # limit = n
    build_loop = f"{fn_label}_build"
    asm.label(build_loop)
    asm.sub_imm(4, 4, 1)
    asm.mov(5, 4)
    _emit_inline_sift("b")
    asm.cbnz(4, build_loop)

    asm.sub_imm(4, 1, 1)  # end = n - 1 (always >= 1)
    ext_loop = f"{fn_label}_ext"
    asm.label(ext_loop)
    asm.ldr_d(0, 0, 0)
    asm.ldr_d_reg_lsl3(1, 0, 4)
    asm.str_d(1, 0, 0)
    asm.str_d_reg_lsl3(0, 0, 4)
    asm.movz(5, 0)
    asm.mov(6, 4)
    _emit_inline_sift("e")
    asm.subs_imm(4, 4, 1)
    asm.b_cond("ne", ext_loop)

    asm.label(done_lbl)
    asm.ret()


def emit_validate_finite_subroutine(asm: Arm64Asm, fn_label: str = "_val_finite") -> None:
    """Validate that `x1` FP64 values at `x0` are all finite (exp != 0x7FF) and satisfy domain.

    Input:
      x0 = ptr, x1 = count,
      x2 = mode: 0 -> finite only, 1 -> >= 0.0, 2 -> > 0.0, 3 -> in [0.0, 1.0]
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

    # Register NEON & scalar constants in rodata
    exp_labels = add_neon_exp_constants(asm, prefix="_exp")
    c_zero = asm.add_f64_const("c_zero", 0.0)
    c_one = asm.add_f64_const("c_one", 1.0)
    c_half = asm.add_f64_const("c_half", 0.5)
    c_sixth = asm.add_f64_const("c_sixth", 1.0 / 6.0)
    c_24th = asm.add_f64_const("c_24th", 1.0 / 24.0)
    c_two = asm.add_f64_const("c_two", 2.0)
    c_three = asm.add_f64_const("c_three", 3.0)
    c_four = asm.add_f64_const("c_four", 4.0)
    c_six = asm.add_f64_const("c_six", 6.0)
    c_cum_thresh = asm.add_f64_const("c_cum_thresh", 1.0e-3)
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

    # Fast-fail pre-compute alias check (TOCTOU-safe check also enforced on open out_fd in _write_file)
    asm.mov(0, 19)
    asm.mov(1, 20)
    asm.mov(2, 23)
    asm.mov(3, 24)
    asm.bl("_check_not_same_file")

    # ---------------- Header Validation v2 (exit 3 on failure) ----------------
    asm.ldr(9, 21, 0)
    asm.mov_imm64(10, IN_MAGIC)
    asm.cmp(9, 10)
    asm.b_cond("eq", "_hdr_magic_ok")
    emit_exit(asm, 3)
    asm.label("_hdr_magic_ok")

    asm.ldr_w(9, 21, 8)  # version == 2
    asm.cmp_imm(9, PROTO_VERSION)
    asm.b_cond("eq", "_hdr_ver_ok")
    emit_exit(asm, 3)
    asm.label("_hdr_ver_ok")

    # Check reserved[0..1] == 0 (offsets 48, 56)
    asm.ldr(9, 21, 48)
    asm.ldr(10, 21, 56)
    asm.orr_reg(9, 9, 10)
    asm.cbz(9, "_hdr_res_ok")
    emit_exit(asm, 3)
    asm.label("_hdr_res_ok")

    # Load N, P, S, G, B, H, C
    asm.ldr_w(25, 21, 12)  # N
    asm.ldr_w(26, 21, 16)  # P
    asm.ldr_w(27, 21, 20)  # S
    asm.ldr_w(14, 21, 24)  # G
    asm.ldr_w(15, 21, 28)  # B
    asm.ldr_w(16, 21, 40)  # H
    asm.ldr_w(17, 21, 44)  # C

    # Bounds: 1 <= N <= 2_000_000, 1 <= P <= 100_000, 1 <= S <= 8, 1 <= G <= 4, B <= 100_000
    #         1 <= H <= N, H <= C <= N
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

    asm.cbnz(16, "_h_nz")
    emit_exit(asm, 3)
    asm.label("_h_nz")
    asm.cmp(16, 25)
    asm.b_cond("ls", "_h_ok")
    emit_exit(asm, 3)
    asm.label("_h_ok")

    asm.cmp(17, 16)
    asm.b_cond("hs", "_c_lo_ok")
    emit_exit(asm, 3)
    asm.label("_c_lo_ok")
    asm.cmp(17, 25)
    asm.b_cond("ls", "_c_ok")
    emit_exit(asm, 3)
    asm.label("_c_ok")

    # Overflow-checked expected input file size:
    #   64 + 8 * (3*N + 3*P + 2*S + G) + 4 * (N + H)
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
    asm.adds(10, 25, 16)  # N + H
    asm.b_cond("cc", "_sz_ok6")
    emit_exit(asm, 3)
    asm.label("_sz_ok6")
    asm.movz(11, 4)
    asm.umulh(12, 10, 11)
    asm.cbz(12, "_sz_ok7")
    emit_exit(asm, 3)
    asm.label("_sz_ok7")
    asm.mul(10, 10, 11)
    asm.adds(9, 9, 10)
    asm.b_cond("cc", "_sz_ok8")
    emit_exit(asm, 3)
    asm.label("_sz_ok8")
    asm.cmp(22, 9)
    asm.b_cond("eq", "_sz_match")
    emit_exit(asm, 3)
    asm.label("_sz_match")

    # ---------------- Workspace Size Calculation, 256 MiB Cap & mmap_anon (exit 6) ----------------
    # Save G, B, H, C on stack temporarily
    asm.stp_pre(14, 15, SP, -16)  # [SP+16]=G, [SP+24]=B after next push
    asm.stp_pre(16, 17, SP, -16)  # [SP+0]=H,  [SP+8]=C

    # N_pad = (N + 1) & ~1, C_pad = (C + 1) & ~1
    asm.add_imm(9, 25, 1)
    asm.movn(10, 1)
    asm.and_reg(9, 9, 10)    # x9 = N_pad
    asm.add_imm(3, 17, 1)
    asm.and_reg(3, 3, 10)    # x3 = C_pad

    # pt_stride = 7 + S + G; bt_stride = 3 * (2 + G)
    asm.add_imm(10, 27, 7)
    asm.add(10, 10, 14)      # x10 = pt_stride
    asm.add_imm(11, 14, 2)
    asm.add(12, 11, 11)
    asm.add(11, 11, 12)      # x11 = bt_stride = 3 * (2 + G)

    # out_size = 64 + P * pt_stride * 8 + (B > 0 ? P * bt_stride * 8 : 0)
    asm.mul(12, 26, 10)
    asm.lsl_imm(12, 12, 3)
    asm.add_imm(12, 12, HDR_BYTES)  # x12 = base out_size
    asm.cbz(15, "_outsz_nob")
    asm.mul(13, 26, 11)
    asm.lsl_imm(13, 13, 3)
    asm.adds(12, 12, 13)
    asm.b_cond("cc", "_outsz_nob")
    emit_exit(asm, 6)
    asm.label("_outsz_nob")
    asm.add_imm(13, 12, 15)
    asm.movn(8, 15)
    asm.and_reg(13, 13, 8)   # x13 = aligned out_size

    # ws_size = CTX_SIZE + 7 * N_pad * 8 + align16(4 * N_pad) + out_size_aligned
    asm.movz(8, 56)          # 7 * 8
    asm.mul(7, 9, 8)
    asm.add_imm(7, 7, CTX_SIZE)
    asm.lsl_imm(5, 9, 2)
    asm.add_imm(5, 5, 15)
    asm.movn(8, 15)
    asm.and_reg(5, 5, 8)     # align16(4 * N_pad) for cid_s
    asm.adds(7, 7, 5)
    asm.b_cond("cc", "_ws_ok0")
    emit_exit(asm, 6)
    asm.label("_ws_ok0")
    asm.adds(7, 7, 13)
    asm.b_cond("cc", "_ws_ok1")
    emit_exit(asm, 6)
    asm.label("_ws_ok1")

    # If B > 0, add PSU-aggregated bootstrap buffers: p_tile = min(P, P_TILE_MAX)
    #   W_C + WX_C = 2 * C_pad * 8 = 16 * C_pad
    #   TILE_BUF   = p_tile * 9 * C_pad * 8 = p_tile * 72 * C_pad
    #   FB_BUF     = 4 * C_pad * 8 = 32 * C_pad
    #   CNT_BUF    = align16(4 * C_pad)
    #   BOOT_MAT   = p_tile * (2 + G) * B * 8
    asm.movz(6, 0)           # p_tile = 0 when B == 0
    asm.cbz(15, "_ws_done_calc")
    asm.movz(6, P_TILE_MAX)
    asm.cmp(26, 6)
    asm.csel(6, 26, 6, "lo")  # x6 = p_tile

    # W_C + WX_C + FB_BUF = 6 * C_pad * 8 = 48 * C_pad
    asm.movz(8, 48)
    asm.mul(5, 3, 8)
    asm.adds(7, 7, 5)
    asm.b_cond("cc", "_ws_t0")
    emit_exit(asm, 6)
    asm.label("_ws_t0")

    # TILE_BUF: p_tile * 72 * C_pad
    asm.movz(8, 72)
    asm.mul(5, 6, 8)
    asm.umulh(4, 5, 3)
    asm.cbz(4, "_ws_t1")
    emit_exit(asm, 6)
    asm.label("_ws_t1")
    asm.mul(5, 5, 3)
    asm.adds(7, 7, 5)
    asm.b_cond("cc", "_ws_t2")
    emit_exit(asm, 6)
    asm.label("_ws_t2")

    # CNT_BUF: align16(4 * C_pad)
    asm.lsl_imm(5, 3, 2)
    asm.add_imm(5, 5, 15)
    asm.movn(8, 15)
    asm.and_reg(5, 5, 8)
    asm.adds(7, 7, 5)
    asm.b_cond("cc", "_ws_t4")
    emit_exit(asm, 6)
    asm.label("_ws_t4")

    # BOOT_MAT: p_tile * (2 + G) * B * 8
    asm.add_imm(5, 14, 2)
    asm.mul(5, 5, 6)
    asm.umulh(4, 5, 15)
    asm.cbz(4, "_ws_t5")
    emit_exit(asm, 6)
    asm.label("_ws_t5")
    asm.mul(5, 5, 15)
    asm.movz(8, 8)
    asm.umulh(4, 5, 8)
    asm.cbz(4, "_ws_t6")
    emit_exit(asm, 6)
    asm.label("_ws_t6")
    asm.mul(5, 5, 8)
    asm.adds(7, 7, 5)
    asm.b_cond("cc", "_ws_done_calc")
    emit_exit(asm, 6)

    asm.label("_ws_done_calc")
    # Enforce deterministic 256 MiB workspace memory ceiling (exit 6)
    asm.mov_imm64(8, WS_LIMIT_BYTES)
    asm.cmp(7, 8)
    asm.b_cond("ls", "_ws_cap_ok")
    emit_exit(asm, 6)
    asm.label("_ws_cap_ok")

    # Save N_pad (x9), out_size (x12), ws_size (x7), p_tile (x6), C_pad (x3) across mmap
    asm.stp_pre(9, 12, SP, -16)
    asm.stp_pre(7, 6, SP, -16)
    asm.stp_pre(3, 3, SP, -16)
    emit_mmap_anon(asm, 7, 28, err_code=6)  # x28 = CTX base
    asm.ldp_post(3, 4, SP, 16)
    asm.ldp_post(7, 6, SP, 16)
    asm.ldp_post(9, 12, SP, 16)
    asm.ldp_post(16, 17, SP, 16)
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
    asm.str(16, 28, CTX_H)
    asm.str(17, 28, CTX_C)
    asm.str(3, 28, CTX_C_PAD)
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
    asm.add(10, 10, 14, shift_lsl=3)
    asm.str(10, 28, CTX_CID_IN)
    asm.add(10, 10, 25, shift_lsl=2)
    asm.str(10, 28, CTX_SS_IN)

    # Carve workspace pointers (all 16-byte aligned since N_pad & C_pad are even!)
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

    asm.str(10, 28, CTX_CID_S)
    asm.lsl_imm(11, 9, 2)
    asm.add_imm(11, 11, 15)
    asm.movn(8, 15)
    asm.and_reg(11, 11, 8)
    asm.add(10, 10, 11)

    asm.str(10, 28, CTX_OUT_PTR)
    asm.add_imm(13, 12, 15)
    asm.movn(8, 15)
    asm.and_reg(13, 13, 8)
    asm.add(10, 10, 13)

    asm.cbz(15, "_skip_boot_ptrs")
    asm.str(10, 28, CTX_W_C)
    asm.add(10, 10, 3, shift_lsl=3)
    asm.str(10, 28, CTX_WX_C)
    asm.add(10, 10, 3, shift_lsl=3)
    asm.str(10, 28, CTX_TILE_BUF)
    asm.movz(8, 72)
    asm.mul(11, 6, 8)
    asm.mul(11, 11, 3)
    asm.add(10, 10, 11)
    asm.str(10, 28, CTX_FB_BUF)
    asm.add(10, 10, 3, shift_lsl=5)  # 4 * C_pad * 8
    asm.str(10, 28, CTX_CNT_BUF)
    asm.lsl_imm(11, 3, 2)
    asm.add_imm(11, 11, 15)
    asm.movn(8, 15)
    asm.and_reg(11, 11, 8)
    asm.add(10, 10, 11)
    asm.str(10, 28, CTX_BOOT_MAT)
    asm.label("_skip_boot_ptrs")

    # ---------------- Strict Finiteness, Domain & Survey-Design Validation (exit 7) ----------------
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
    # D >= 0 (mode 1), 0 <= c <= 1 (mode 3), M >= 0 (mode 1)
    asm.ldr(0, 28, CTX_D_PTR)
    asm.ldr(1, 28, CTX_P)
    asm.movz(2, 1)
    asm.bl("_val_finite")
    asm.ldr(0, 28, CTX_C_PTR)
    asm.ldr(1, 28, CTX_P)
    asm.movz(2, 3)
    asm.bl("_val_finite")
    asm.ldr(0, 28, CTX_M_PTR)
    asm.ldr(1, 28, CTX_P)
    asm.movz(2, 1)
    asm.bl("_val_finite")
    # a >= 0, u >= 0, gamma > 0
    asm.ldr(0, 28, CTX_A_PTR)
    asm.ldr(1, 28, CTX_S)
    asm.movz(2, 1)
    asm.bl("_val_finite")
    asm.ldr(0, 28, CTX_U_PTR)
    asm.ldr(1, 28, CTX_S)
    asm.movz(2, 1)
    asm.bl("_val_finite")
    asm.ldr(0, 28, CTX_GAMMA_PTR)
    asm.ldr(1, 28, CTX_G)
    asm.movz(2, 2)
    asm.bl("_val_finite")

    # Verify cluster_id[i] < C for all i < N
    asm.ldr(9, 28, CTX_CID_IN)
    asm.ldr(10, 28, CTX_N)
    asm.ldr(11, 28, CTX_C)
    asm.label("_chk_cid_loop")
    asm.cbz(10, "_chk_cid_done")
    asm.ldr_w_post(12, 9, 4)
    asm.cmp(12, 11)
    asm.b_cond("lo", "_chk_cid_ok")
    emit_exit(asm, 7)
    asm.label("_chk_cid_ok")
    asm.sub_imm(10, 10, 1)
    asm.b("_chk_cid_loop")
    asm.label("_chk_cid_done")

    # Verify stratum_sizes[h] >= 1 and sum(stratum_sizes) == C
    asm.ldr(9, 28, CTX_SS_IN)
    asm.ldr(10, 28, CTX_H)
    asm.ldr(11, 28, CTX_C)
    asm.movz(12, 0)  # sum
    asm.label("_chk_ss_loop")
    asm.cbz(10, "_chk_ss_done")
    asm.ldr_w_post(13, 9, 4)
    asm.cbnz(13, "_chk_ss_nz")
    emit_exit(asm, 7)
    asm.label("_chk_ss_nz")
    asm.adds(12, 12, 13)
    asm.b_cond("cc", "_chk_ss_noovf")
    emit_exit(asm, 7)
    asm.label("_chk_ss_noovf")
    asm.cmp(12, 11)
    asm.b_cond("ls", "_chk_ss_le")
    emit_exit(asm, 7)
    asm.label("_chk_ss_le")
    asm.sub_imm(10, 10, 1)
    asm.b("_chk_ss_loop")
    asm.label("_chk_ss_done")
    asm.cmp(12, 11)
    asm.b_cond("eq", "_chk_ss_eq")
    emit_exit(asm, 7)
    asm.label("_chk_ss_eq")

    # Verify M[p] >= D[p] for all p, and find max_M (d4)
    asm.ldr(9, 28, CTX_D_PTR)
    asm.ldr(10, 28, CTX_M_PTR)
    asm.ldr(11, 28, CTX_P)
    asm.ldr_d_lit(4, c_zero)
    asm.label("_chk_md_loop")
    asm.cbz(11, "_chk_md_done")
    asm.ldr_d_post(0, 9, 8)
    asm.ldr_d_post(1, 10, 8)
    asm.fcmp_d(1, 0)
    asm.b_cond("ge", "_chk_md_ok")
    emit_exit(asm, 7)
    asm.label("_chk_md_ok")
    asm.fmax_d(4, 4, 1)
    asm.sub_imm(11, 11, 1)
    asm.b("_chk_md_loop")
    asm.label("_chk_md_done")

    # Verify gamma_g * max_M <= 600.0 for all g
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

    # Verify sum(w_i * x_i) > 0 and sum(w_i) > 0 and both finite
    asm.ldr(9, 28, CTX_X_IN)
    asm.ldr(10, 28, CTX_W_IN)
    asm.ldr(11, 28, CTX_N)
    asm.ldr_d_lit(0, c_zero)
    asm.ldr_d_lit(1, c_zero)
    asm.label("_chk_wx_loop")
    asm.cbz(11, "_chk_wx_done")
    asm.ldr_d_post(2, 9, 8)
    asm.ldr_d_post(3, 10, 8)
    asm.fmadd_d(0, 2, 3, 0)
    asm.fadd_d(1, 1, 3)
    asm.sub_imm(11, 11, 1)
    asm.b("_chk_wx_loop")
    asm.label("_chk_wx_done")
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
    # STAGE 1: Copy (x, w, inc, cid) -> workspace, conditional heapsort by ascending x,
    #          sequential W_tot (exact match with cum_w[N-1]), quantile indices, PSU w_c/wx_c
    # =========================================================================
    asm.ldr(9, 28, CTX_X_IN)
    asm.ldr(10, 28, CTX_W_IN)
    asm.ldr(11, 28, CTX_INC_IN)
    asm.ldr(6, 28, CTX_CID_IN)
    asm.ldr(12, 28, CTX_X_S)
    asm.ldr(13, 28, CTX_W_S)
    asm.ldr(14, 28, CTX_INC_S)
    asm.ldr(7, 28, CTX_CID_S)
    asm.ldr(15, 28, CTX_N)
    asm.movz(16, 1)  # is_sorted = 1
    asm.ldr_d_lit(3, c_zero)  # prev_x = 0.0

    asm.label("_copy_loop")
    asm.cbz(15, "_copy_done")
    asm.ldr_d_post(0, 9, 8)
    asm.ldr_d_post(1, 10, 8)
    asm.ldr_d_post(2, 11, 8)
    asm.ldr_w_post(8, 6, 4)
    asm.str_d_post(0, 12, 8)
    asm.str_d_post(1, 13, 8)
    asm.str_d_post(2, 14, 8)
    asm.str_w_post(8, 7, 4)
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
    asm.movz(8, 0)
    asm.str_d(0, 12, 0)
    asm.str_d(0, 13, 0)
    asm.str_d(0, 14, 0)
    asm.str_w(8, 7, 0)
    asm.label("_no_odd_pad")

    # Conditional heapsort only if input x was unsorted
    asm.cbnz(16, "_already_sorted")
    asm.ldr(0, 28, CTX_X_S)
    asm.ldr(1, 28, CTX_W_S)
    asm.ldr(2, 28, CTX_INC_S)
    asm.ldr(3, 28, CTX_CID_S)
    asm.ldr(4, 28, CTX_N)
    asm.bl("_heapsort_xwic")
    asm.label("_already_sorted")

    # Sequential pass: build thresh[i], w_inc[i], W_inc_pos, AND exact sequential W_tot!
    asm.ldr(10, 28, CTX_W_S)
    asm.ldr(11, 28, CTX_INC_S)
    asm.ldr(12, 28, CTX_THRESH)
    asm.ldr(13, 28, CTX_W_INC)
    asm.ldr(14, 28, CTX_N)

    asm.ldr_d_lit(0, c_zero)   # W_tot (exact sequential sum == cum_w[N-1]!)
    asm.ldr_d_lit(2, c_zero)   # W_inc_pos
    asm.ldr_d_lit(3, c_tenth)  # 0.10
    asm.ldr_d_lit(4, c_huge)   # 1e300
    asm.ldr_d_lit(5, c_zero)   # 0.0

    asm.label("_prep_loop")
    asm.cbz(14, "_prep_done")
    asm.ldr_d_post(7, 10, 8)   # w_i
    asm.ldr_d_post(8, 11, 8)   # inc_i
    asm.fadd_d(0, 0, 7)        # W_tot += w_i (exact sequential order!)
    asm.fcmp_d_zero(8)
    asm.b_cond("gt", "_prep_inc_pos")
    asm.str_d_post(4, 12, 8)
    asm.str_d_post(5, 13, 8)
    asm.b("_prep_next")
    asm.label("_prep_inc_pos")
    asm.fmul_d(8, 8, 3)
    asm.str_d_post(8, 12, 8)
    asm.str_d_post(7, 13, 8)
    asm.fadd_d(2, 2, 7)
    asm.label("_prep_next")
    asm.sub_imm(14, 14, 1)
    asm.b("_prep_loop")
    asm.label("_prep_done")

    asm.ldr(9, 28, CTX_N)
    asm.ldr(10, 28, CTX_N_PAD)
    asm.cmp(9, 10)
    asm.b_cond("eq", "_prep_nopad")
    asm.str_d(4, 12, 0)
    asm.str_d(5, 13, 0)
    asm.label("_prep_nopad")

    # Compute X_tot in 2-lane NEON .2d (matches Pass 1 lane pairing)
    asm.ldr(9, 28, CTX_X_S)
    asm.ldr(10, 28, CTX_W_S)
    asm.ldr(14, 28, CTX_N_PAD)
    asm.lsr_imm(14, 14, 1)
    asm.movi_2d_zero(1)        # v1 = X_tot.2d
    asm.label("_prep_xtot_loop")
    asm.ldr_q_post(6, 9, 16)
    asm.ldr_q_post(7, 10, 16)
    asm.fmla_2d(1, 6, 7)
    asm.subs_imm(14, 14, 1)
    asm.b_cond("ne", "_prep_xtot_loop")
    asm.faddp_d(1, 1)          # d1 = X_tot

    asm.str_d(0, 28, CTX_W_TOT)
    asm.str_d(1, 28, CTX_X_TOT)
    asm.str_d(2, 28, CTX_W_INC_POS)

    # Exact survey-weighted quantile indices i90, i95, i99 and W_at_i95 (d0 = sequential W_tot)
    asm.ldr_d_lit(3, c_q90)
    asm.fmul_d(3, 3, 0)
    asm.ldr_d_lit(4, c_q95)
    asm.fmul_d(4, 4, 0)
    asm.ldr_d_lit(5, c_q99)
    asm.fmul_d(5, 5, 0)

    asm.ldr(9, 28, CTX_W_S)
    asm.ldr(10, 28, CTX_N)
    asm.sub_imm(11, 10, 1)
    asm.mov(12, 11)
    asm.mov(13, 11)
    asm.mov(14, 11)
    asm.movz(15, 0)
    asm.movz(16, 0)
    asm.ldr_d_lit(6, c_zero)
    asm.fmov_d(7, 0)

    asm.label("_qidx_loop")
    asm.cmp(16, 10)
    asm.b_cond("hs", "_qidx_done")
    asm.ldr_d_post(1, 9, 8)
    asm.fadd_d(6, 6, 1)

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

    # If B > 0: aggregate PSU-level w_c[0..C-1] and wx_c[0..C-1]
    asm.ldr(9, 28, CTX_B)
    asm.cbz(9, "_skip_psu_wx")
    asm.ldr(9, 28, CTX_W_C)
    asm.ldr(10, 28, CTX_WX_C)
    asm.ldr(11, 28, CTX_C_PAD)
    asm.lsr_imm(11, 11, 1)
    asm.movi_2d_zero(0)
    asm.label("_zero_wc_loop")
    asm.str_q_post(0, 9, 16)
    asm.str_q_post(0, 10, 16)
    asm.subs_imm(11, 11, 1)
    asm.b_cond("ne", "_zero_wc_loop")

    asm.ldr(9, 28, CTX_X_S)
    asm.ldr(10, 28, CTX_W_S)
    asm.ldr(11, 28, CTX_CID_S)
    asm.ldr(12, 28, CTX_W_C)
    asm.ldr(13, 28, CTX_WX_C)
    asm.ldr(14, 28, CTX_N)
    asm.label("_agg_wc_loop")
    asm.cbz(14, "_skip_psu_wx")
    asm.ldr_d_post(0, 9, 8)   # x_i
    asm.ldr_d_post(1, 10, 8)  # w_i
    asm.ldr_w_post(15, 11, 4) # cid_i
    asm.ldr_d_reg_lsl3(2, 12, 15)
    asm.fadd_d(2, 2, 1)
    asm.str_d_reg_lsl3(2, 12, 15)
    asm.ldr_d_reg_lsl3(3, 13, 15)
    asm.fmadd_d(3, 0, 1, 3)
    asm.str_d_reg_lsl3(3, 13, 15)
    asm.sub_imm(14, 14, 1)
    asm.b("_agg_wc_loop")
    asm.label("_skip_psu_wx")

    # =========================================================================
    # STAGE 2 & STAGE 3: Tile over plans
    # =========================================================================
    asm.movz(9, 0)
    asm.str(9, 28, CTX_P0)

    asm.label("_tile_outer_loop")
    asm.ldr(9, 28, CTX_P0)
    asm.ldr(10, 28, CTX_P)
    asm.cmp(9, 10)
    asm.b_cond("hs", "_all_plans_done")

    asm.sub(11, 10, 9)
    asm.ldr(12, 28, CTX_B)
    asm.cbz(12, "_tile_len_set")
    asm.ldr(13, 28, CTX_P_TILE)
    asm.cmp(11, 13)
    asm.csel(11, 11, 13, "lo")
    asm.label("_tile_len_set")
    asm.str(11, 28, CTX_TILE_LEN)

    # ---------------- Loop t = 0 .. tile_len - 1 (Point Estimates + PSU Aggregation) ----------------
    asm.movz(9, 0)
    asm.str(9, 28, CTX_CUR_T)

    asm.label("_plan_loop")
    asm.ldr(19, 28, CTX_CUR_T)
    asm.ldr(10, 28, CTX_TILE_LEN)
    asm.cmp(19, 10)
    asm.b_cond("hs", "_tile_pts_done")

    asm.ldr(20, 28, CTX_P0)
    asm.add(20, 20, 19)       # x20 = p = p0 + t
    asm.str(20, 28, CTX_CUR_P)

    asm.ldr(21, 28, CTX_OOP_BUF)
    asm.ldr(22, 28, CTX_PAY_BUF)

    # Compute tbase = TILE_BUF + t * 9 * C_pad * 8 if B > 0
    asm.ldr(9, 28, CTX_B)
    asm.movz(23, 0)
    asm.cbz(9, "_tbase_done")
    asm.ldr(9, 28, CTX_TILE_BUF)
    asm.ldr(10, 28, CTX_C_PAD)
    asm.movz(11, 72)          # 9 * 8
    asm.mul(11, 19, 11)
    asm.mul(11, 11, 10)
    asm.add(23, 9, 11)        # x23 = tbase
    # Zero all 9 * C_pad doubles at tbase
    asm.mov(12, 23)
    asm.movz(11, 9)
    asm.mul(11, 11, 10)
    asm.lsr_imm(11, 11, 1)    # (9 * C_pad) / 2 16-byte chunks
    asm.movi_2d_zero(0)
    asm.label("_zero_tbase_loop")
    asm.str_q_post(0, 12, 16)
    asm.subs_imm(11, 11, 1)
    asm.b_cond("ne", "_zero_tbase_loop")
    asm.label("_tbase_done")
    asm.str(23, 28, CTX_CUR_TBASE)

    # -------------------------------------------------------------------------
    # FUSED PASS 1: Branchless NEON .2d Adjudication + AV + OOP + Catastrophic
    #               + First min(S, 4) Stop-Loss Layers
    # -------------------------------------------------------------------------
    asm.ldr(9, 28, CTX_D_PTR)
    asm.ldr_d_reg_lsl3(28, 9, 20)
    asm.dup_2d_elem0(28, 28)

    asm.ldr(9, 28, CTX_C_PTR)
    asm.ldr_d_reg_lsl3(29, 9, 20)
    asm.dup_2d_elem0(29, 29)

    asm.ldr(9, 28, CTX_M_PTR)
    asm.ldr_d_reg_lsl3(30, 9, 20)
    asm.dup_2d_elem0(30, 30)

    asm.movi_2d_zero(31)
    asm.movi_2d_zero(24)
    asm.movi_2d_zero(25)
    asm.movi_2d_zero(26)
    for reg in (16, 17, 18, 19):
        asm.movi_2d_zero(reg)

    asm.ldr(9, 28, CTX_A_PTR)
    asm.ldr(10, 28, CTX_U_PTR)
    asm.ldr(11, 28, CTX_S)
    for s_idx in range(4):
        asm.movi_2d_zero(8 + s_idx)
        asm.movi_2d_zero(12 + s_idx)
        skip_s = f"_p1_sl_skip_{s_idx}"
        asm.cmp_imm(11, s_idx)
        asm.b_cond("ls", skip_s)
        asm.ldr_d(8 + s_idx, 9, s_idx * 8)
        asm.dup_2d_elem0(8 + s_idx, 8 + s_idx)
        asm.ldr_d(12 + s_idx, 10, s_idx * 8)
        asm.dup_2d_elem0(12 + s_idx, 12 + s_idx)
        asm.label(skip_s)

    asm.ldr(9, 28, CTX_X_S)
    asm.ldr(10, 28, CTX_W_S)
    asm.ldr(11, 28, CTX_THRESH)
    asm.ldr(12, 28, CTX_W_INC)
    asm.mov(13, 21)
    asm.mov(14, 22)
    asm.ldr(15, 28, CTX_N_PAD)
    asm.lsr_imm(15, 15, 1)

    asm.label("_p1_loop")
    asm.ldr_q_post(0, 9, 16)
    asm.ldr_q_post(3, 10, 16)
    asm.ldr_q_post(4, 11, 16)
    asm.ldr_q_post(5, 12, 16)

    asm.fmin_2d(1, 0, 28)
    asm.fsub_2d(2, 0, 28)
    asm.fmax_2d(2, 2, 31)
    asm.fmla_2d(1, 2, 29)
    asm.fmin_2d(1, 1, 30)
    asm.fsub_2d(2, 0, 1)

    asm.str_q_post(1, 13, 16)
    asm.str_q_post(2, 14, 16)

    asm.fmla_2d(24, 3, 2)
    asm.fmla_2d(25, 3, 1)

    asm.fcmgt_2d(6, 1, 4)
    asm.and_v16b(6, 6, 5)
    asm.fadd_2d(26, 26, 6)

    for s_idx in range(4):
        asm.fsub_2d(6, 2, 8 + s_idx)
        asm.fmax_2d(6, 6, 31)
        asm.fmin_2d(6, 6, 12 + s_idx)
        asm.fmla_2d(16 + s_idx, 3, 6)

    asm.subs_imm(15, 15, 1)
    asm.b_cond("ne", "_p1_loop")

    asm.ldr_d(5, 28, CTX_W_TOT)
    for s_idx in range(4):
        asm.faddp_d(0, 16 + s_idx)
        asm.fdiv_d(0, 0, 5)
        asm.str_d(0, 28, CTX_SL_ACC + s_idx * 8)

    # Extra stop-loss layers if S > 4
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
    asm.movi_2d_zero(16)
    asm.mov(13, 22)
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

    # Output row pointer for plan p
    asm.ldr(9, 28, CTX_OUT_PTR)
    asm.add_imm(9, 9, HDR_BYTES)
    asm.ldr(10, 28, CTX_PT_STRIDE)
    asm.mul(10, 20, 10)
    asm.add(24, 9, 10, shift_lsl=3)  # x24 = out_row

    asm.faddp_d(0, 24)
    asm.ldr_d(1, 28, CTX_X_TOT)
    asm.fdiv_d(0, 0, 1)
    asm.str_d(0, 24, 0)

    asm.faddp_d(0, 25)
    asm.ldr_d(1, 28, CTX_W_TOT)
    asm.fdiv_d(0, 0, 1)
    asm.str_d(0, 24, 8)

    asm.ldr(9, 28, CTX_I90)
    asm.ldr_d_reg_lsl3(0, 21, 9)
    asm.str_d(0, 24, 16)

    asm.ldr(9, 28, CTX_I95)
    asm.ldr_d_reg_lsl3(2, 21, 9)
    asm.str_d(2, 24, 24)

    asm.ldr(10, 28, CTX_I99)
    asm.ldr_d_reg_lsl3(0, 21, 10)
    asm.str_d(0, 24, 32)

    asm.ldr_d(1, 28, CTX_W_TOT)
    asm.ldr_d_lit(3, c_q95)
    asm.fmul_d(3, 3, 1)
    asm.ldr_d(4, 28, CTX_W_AT_I95)
    asm.fsub_d(4, 4, 3)
    asm.fmul_d(0, 4, 2)

    asm.add_imm(9, 9, 1)
    asm.ldr(10, 28, CTX_N)
    asm.cmp(9, 10)
    asm.b_cond("hs", "_es95_done")
    asm.sub(10, 10, 9)
    asm.add(12, 21, 9, shift_lsl=3)
    asm.ldr(11, 28, CTX_W_S)
    asm.add(11, 11, 9, shift_lsl=3)
    asm.label("_es95_loop")
    asm.ldr_d_post(2, 12, 8)
    asm.ldr_d_post(3, 11, 8)
    asm.fmadd_d(0, 2, 3, 0)
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", "_es95_loop")
    asm.label("_es95_done")
    asm.ldr_d_lit(3, c_005)
    asm.fmul_d(3, 3, 1)
    asm.fdiv_d(0, 0, 3)
    asm.str_d(0, 24, 40)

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

    asm.ldr(10, 28, CTX_S)
    asm.movz(9, 0)
    asm.add_imm(11, 28, CTX_SL_ACC)
    asm.add_imm(12, 24, 56)
    asm.label("_sl_copy_out")
    asm.cmp(9, 10)
    asm.b_cond("hs", "_sl_copy_done")
    asm.ldr_d_post(0, 11, 8)
    asm.str_d_post(0, 12, 8)
    asm.add_imm(9, 9, 1)
    asm.b("_sl_copy_out")
    asm.label("_sl_copy_done")

    # If B > 0: scatter-accumulate Y_oop (slot 0) and Y_pay (slot 1) by PSU
    asm.cbz(23, "_skip_agg_op")
    asm.mov(9, 21)            # oop_buf
    asm.mov(10, 22)           # pay_buf
    asm.ldr(11, 28, CTX_W_S)
    asm.ldr(12, 28, CTX_CID_S)
    asm.ldr(13, 28, CTX_C_PAD)
    asm.add(14, 23, 13, shift_lsl=3)  # x14 = Y_pay (slot 1)
    asm.ldr(15, 28, CTX_N)
    asm.label("_agg_op_loop")
    asm.ldr_d_post(0, 9, 8)   # oop_i
    asm.ldr_d_post(1, 10, 8)  # pay_i
    asm.ldr_d_post(2, 11, 8)  # w_i
    asm.ldr_w_post(16, 12, 4) # cid_i
    asm.ldr_d_reg_lsl3(3, 23, 16)
    asm.fmadd_d(3, 0, 2, 3)
    asm.str_d_reg_lsl3(3, 23, 16)
    asm.ldr_d_reg_lsl3(4, 14, 16)
    asm.fmadd_d(4, 1, 2, 4)
    asm.str_d_reg_lsl3(4, 14, 16)
    asm.subs_imm(15, 15, 1)
    asm.b_cond("ne", "_agg_op_loop")
    asm.label("_skip_agg_op")

    # -------------------------------------------------------------------------
    # PASS 2: CARA Certainty-Equivalent Risk Premium (with 4th-order cumulant
    #         stabilization when gamma_g * (max_oop - min_oop) < 1e-3)
    # -------------------------------------------------------------------------
    asm.ldr(9, 28, CTX_N)
    asm.sub_imm(9, 9, 1)
    asm.ldr_d_reg_lsl3(7, 21, 9)  # d7 = m_p = oop[N - 1]
    asm.ldr_d(0, 21, 0)           # d0 = min_p = oop[0]
    asm.fsub_d(1, 7, 0)           # d1 = delta_p = m_p - min_p
    asm.dup_2d_elem0(7, 7)        # v7 = [m_p, m_p]

    # Build small_mask in x25 (bit g set if gamma_g * delta_p < 1e-3)
    asm.movz(25, 0)
    asm.ldr(9, 28, CTX_GAMMA_PTR)
    asm.ldr(10, 28, CTX_G)
    asm.movz(11, 0)
    asm.ldr_d_lit(2, c_cum_thresh)
    asm.label("_smask_loop")
    asm.cmp(11, 10)
    asm.b_cond("hs", "_smask_done")
    asm.ldr_d_reg_lsl3(3, 9, 11)
    asm.fmul_d(3, 3, 1)           # gamma_g * delta_p
    asm.fcmp_d(3, 2)
    asm.b_cond("ge", "_smask_next")
    asm.movz(12, 1)
    asm.cbz(11, "_smask_set0")
    asm.mov(13, 11)
    asm.label("_smask_shl")
    asm.lsl_imm(12, 12, 1)
    asm.subs_imm(13, 13, 1)
    asm.b_cond("ne", "_smask_shl")
    asm.label("_smask_set0")
    asm.orr_reg(25, 25, 12)
    asm.label("_smask_next")
    asm.add_imm(11, 11, 1)
    asm.b("_smask_loop")
    asm.label("_smask_done")
    asm.str(25, 28, CTX_CUR_SMASK)

    # Save m_p, mean_oop, smask into tile arrays if B > 0
    asm.cbz(23, "_skip_save_mt")
    asm.add_imm(10, 28, CTX_M_TILE)
    asm.str_d_reg_lsl3(7, 10, 19)
    asm.ldr_d(0, 24, 8)           # mean_oop
    asm.add_imm(10, 28, CTX_MU_TILE)
    asm.str_d_reg_lsl3(0, 10, 19)
    asm.add_imm(10, 28, CTX_SMASK_TILE)
    asm.str_reg_lsl3(25, 10, 19)
    asm.label("_skip_save_mt")

    # If small_mask != 0: compute centered moments mu2, mu3, k4 (and PSU Y_m2, Y_m3, Y_m4 if B > 0)
    asm.cbz(25, "_skip_cum_moments")
    asm.ldr_d(8, 24, 8)           # d8 = mean_oop
    asm.ldr_d_lit(9, c_zero)      # s2
    asm.ldr_d_lit(10, c_zero)     # s3
    asm.ldr_d_lit(11, c_zero)     # s4
    asm.mov(9, 21)                # oop_buf
    asm.ldr(10, 28, CTX_W_S)
    asm.ldr(11, 28, CTX_CID_S)
    asm.ldr(12, 28, CTX_N)
    # Prepare Y_m2 (x13), Y_m3 (x14), Y_m4 (x15) if B > 0
    asm.cbz(23, "_cum_no_psu_ptrs")
    asm.ldr(6, 28, CTX_C_PAD)
    asm.lsl_imm(6, 6, 3)          # C_pad * 8
    asm.movz(16, 6)
    asm.mul(16, 16, 6)
    asm.add(13, 23, 16)           # Y_m2 = slot 6
    asm.add(14, 13, 6)            # Y_m3 = slot 7
    asm.add(15, 14, 6)            # Y_m4 = slot 8
    asm.label("_cum_no_psu_ptrs")

    asm.label("_cum_mom_loop")
    asm.cbz(12, "_cum_mom_done")
    asm.ldr_d_post(0, 9, 8)       # oop_i
    asm.ldr_d_post(1, 10, 8)      # w_i
    asm.fsub_d(0, 0, 8)           # d = oop - mean_oop
    asm.fmul_d(2, 0, 0)           # d2
    asm.fmul_d(3, 2, 0)           # d3
    asm.fmul_d(4, 2, 2)           # d4
    asm.fmadd_d(9, 1, 2, 9)       # s2 += w * d2
    asm.fmadd_d(10, 1, 3, 10)     # s3 += w * d3
    asm.fmadd_d(11, 1, 4, 11)     # s4 += w * d4
    asm.cbz(23, "_cum_mom_next")
    asm.ldr_w_post(16, 11, 4)     # cid_i
    asm.ldr_d_reg_lsl3(5, 13, 16)
    asm.fmadd_d(5, 1, 2, 5)
    asm.str_d_reg_lsl3(5, 13, 16)
    asm.ldr_d_reg_lsl3(5, 14, 16)
    asm.fmadd_d(5, 1, 3, 5)
    asm.str_d_reg_lsl3(5, 14, 16)
    asm.ldr_d_reg_lsl3(5, 15, 16)
    asm.fmadd_d(5, 1, 4, 5)
    asm.str_d_reg_lsl3(5, 15, 16)
    asm.label("_cum_mom_next")
    asm.sub_imm(12, 12, 1)
    asm.b("_cum_mom_loop")

    asm.label("_cum_mom_done")
    asm.ldr_d(1, 28, CTX_W_TOT)
    asm.fdiv_d(9, 9, 1)           # mu2
    asm.fdiv_d(10, 10, 1)         # mu3
    asm.fdiv_d(11, 11, 1)         # mu4
    asm.fmul_d(2, 9, 9)           # mu2^2
    asm.ldr_d_lit(3, c_three)
    asm.fmsub_d(11, 2, 3, 11)     # k4 = mu4 - 3 * mu2^2
    asm.str_d(9, 28, CTX_CUR_MU2)
    asm.str_d(10, 28, CTX_CUR_MU3)
    asm.str_d(11, 28, CTX_CUR_K4)
    asm.label("_skip_cum_moments")

    # Initialize CTX_CARA_S[0..3] = 1.0 (safe default for unused or small-gamma slots)
    asm.ldr_d_lit(0, c_one)
    asm.add_imm(9, 28, CTX_CARA_S)
    for g_idx in range(4):
        asm.str_d(0, 9, g_idx * 8)

    # Hoist all 18 exp_2d constants into v12..v14, v17..v31 ONCE per plan
    emit_exp_2d_preload_regs(asm, exp_labels)

    asm.movz(12, 0)               # g = 0
    asm.ldr(13, 28, CTX_G)
    asm.label("_cara_g_loop")
    asm.cmp(12, 13)
    asm.b_cond("hs", "_cara_g_done")

    # Skip exp_2d if bit g of small_mask (x25) is set
    asm.movz(9, 1)
    asm.cbz(12, "_cg_bit0")
    asm.mov(10, 12)
    asm.label("_cg_shl")
    asm.lsl_imm(9, 9, 1)
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", "_cg_shl")
    asm.label("_cg_bit0")
    asm.and_reg(9, 25, 9)
    asm.cbnz(9, "_cara_g_next")

    # Broadcast gamma_g into v6.2d
    asm.ldr(9, 28, CTX_GAMMA_PTR)
    asm.ldr_d_reg_lsl3(6, 9, 12)
    asm.dup_2d_elem0(6, 6)

    asm.movi_2d_zero(8)           # v8 = S_acc = 0.0
    asm.mov(9, 21)                # oop_ptr
    asm.ldr(10, 28, CTX_W_S)      # w_ptr
    asm.ldr(15, 28, CTX_N_PAD)
    asm.lsr_imm(15, 15, 1)        # vec_iters = N_pad / 2

    asm.cbnz(23, "_cara_inner_psu_init")

    # Fast point-only inner loop (zero scatter)
    asm.label("_cara_inner_nostore")
    asm.ldr_q_post(11, 9, 16)
    asm.ldr_q_post(10, 10, 16)
    asm.fsub_2d(0, 11, 7)
    asm.fmul_2d(0, 0, 6)
    emit_exp_2d_inline_hoisted(asm)
    asm.fmla_2d(8, 10, 0)
    asm.subs_imm(15, 15, 1)
    asm.b_cond("ne", "_cara_inner_nostore")
    asm.b("_cara_inner_done")

    # Bootstrap PSU-aggregating inner loop: accumulates Y_e[g][cid] = sum w * exp(...)
    asm.label("_cara_inner_psu_init")
    asm.ldr(14, 28, CTX_C_PAD)
    asm.add_imm(6, 12, 2)         # slot = 2 + g
    asm.mul(14, 14, 6)
    asm.add(14, 23, 14, shift_lsl=3)  # x14 = Y_e[g] base
    asm.ldr(16, 28, CTX_CID_S)    # x16 = cid_s ptr
    asm.label("_cara_inner_psu")
    asm.ldr_q_post(11, 9, 16)
    asm.ldr_q_post(10, 10, 16)
    asm.fsub_2d(0, 11, 7)
    asm.fmul_2d(0, 0, 6)
    emit_exp_2d_inline_hoisted(asm)
    asm.fmla_2d(8, 10, 0)
    asm.fmul_2d(1, 10, 0)         # v1 = [w0*ev0, w1*ev1]
    asm.ext_v16b(2, 1, 1, 8)      # d2 = w1*ev1
    asm.ldr_w_post(6, 16, 4)      # cid0
    asm.ldr_w_post(7, 16, 4)      # cid1
    asm.ldr_d_reg_lsl3(3, 14, 6)
    asm.fadd_d(3, 3, 1)
    asm.str_d_reg_lsl3(3, 14, 6)
    asm.ldr_d_reg_lsl3(3, 14, 7)
    asm.fadd_d(3, 3, 2)
    asm.str_d_reg_lsl3(3, 14, 7)
    asm.subs_imm(15, 15, 1)
    asm.b_cond("ne", "_cara_inner_psu")

    asm.label("_cara_inner_done")
    asm.faddp_d(0, 8)
    asm.ldr_d(1, 28, CTX_W_TOT)
    asm.fdiv_d(0, 0, 1)
    asm.add_imm(9, 28, CTX_CARA_S)
    asm.str_d_reg_lsl3(0, 9, 12)

    asm.label("_cara_g_next")
    asm.add_imm(12, 12, 1)
    asm.b("_cara_g_loop")
    asm.label("_cara_g_done")

    # Apply branch-free NEON .2d _ln_2d on pair (0,1) and pair (2,3)
    asm.add_imm(9, 28, CTX_CARA_S)
    asm.ldr_q(0, 9, 0)
    asm.bl("_ln_2d")
    asm.str_q(0, 9, 0)
    asm.ldr_q(0, 9, 16)
    asm.bl("_ln_2d")
    asm.str_q(0, 9, 16)

    # Finalize CARA_p[g] -> out_row[7 + S + g]
    asm.ldr_d(8, 24, 8)           # MeanOOP_p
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
    asm.ldr_d_post(0, 9, 8)       # ln(S/W_tot)
    asm.ldr_d_post(1, 12, 8)      # gamma_g

    # Check if bit g of small_mask (x25) is set
    asm.movz(6, 1)
    asm.cbz(14, "_co_bit0")
    asm.mov(15, 14)
    asm.label("_co_shl")
    asm.lsl_imm(6, 6, 1)
    asm.subs_imm(15, 15, 1)
    asm.b_cond("ne", "_co_shl")
    asm.label("_co_bit0")
    asm.and_reg(6, 25, 6)
    asm.cbnz(6, "_cara_out_cum")

    # Standard log-sum-exp formula
    asm.fdiv_d(0, 0, 1)
    asm.fadd_d(0, 0, 7)
    asm.fsub_d(0, 0, 8)
    asm.b("_cara_out_store")

    # 4th-order cumulant formula: 0.5*g*mu2 + (1/6)*g^2*mu3 + (1/24)*g^3*k4
    asm.label("_cara_out_cum")
    asm.ldr_d(2, 28, CTX_CUR_MU2)
    asm.ldr_d(3, 28, CTX_CUR_MU3)
    asm.ldr_d(4, 28, CTX_CUR_K4)
    asm.ldr_d_lit(5, c_half)
    asm.fmul_d(0, 5, 1)
    asm.fmul_d(0, 0, 2)           # 0.5 * g * mu2
    asm.fmul_d(6, 1, 1)           # g^2
    asm.ldr_d_lit(5, c_sixth)
    asm.fmul_d(5, 5, 6)
    asm.fmadd_d(0, 5, 3, 0)       # + (1/6) * g^2 * mu3
    asm.fmul_d(6, 6, 1)           # g^3
    asm.ldr_d_lit(5, c_24th)
    asm.fmul_d(5, 5, 6)
    asm.fmadd_d(0, 5, 4, 0)       # + (1/24) * g^3 * k4

    asm.label("_cara_out_store")
    asm.str_d_post(0, 11, 8)
    asm.add_imm(14, 14, 1)
    asm.b("_cara_out_loop")
    asm.label("_cara_out_done")

    asm.add_imm(19, 19, 1)
    asm.str(19, 28, CTX_CUR_T)
    asm.b("_plan_loop")

    asm.label("_tile_pts_done")

    # =========================================================================
    # STAGE 3: Rao-Wu Stratified-Cluster Survey-Design Bootstrap (B > 0)
    #          24-Accumulator 4-Replicate x 6-Channel NEON .2d FMLA Kernel over C_pad PSUs!
    # =========================================================================
    asm.ldr(9, 28, CTX_B)
    asm.cbz(9, "_tile_boot_done")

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

    # Generate `batch` Rao-Wu PSU factor vectors f_0..f_{batch-1} via SplitMix64
    asm.movz(21, 0)  # r = 0
    asm.label("_boot_gen_r")
    asm.cmp(21, 20)
    asm.b_cond("hs", "_boot_gen_done")

    # Zero cnt_buf[0..C_pad-1] (uint32) using 16-byte paired stores (round up to 16 B; CNT_BUF is align16!)
    asm.ldr(9, 28, CTX_CNT_BUF)
    asm.ldr(10, 28, CTX_C_PAD)
    asm.add_imm(10, 10, 3)
    asm.lsr_imm(10, 10, 2)           # number of 16-byte chunks (4 uint32s per store)
    asm.movi_2d_zero(0)
    asm.label("_cnt_zero_loop")
    asm.str_q_post(0, 9, 16)
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", "_cnt_zero_loop")

    # Compute f_r base pointer -> x22
    asm.ldr(9, 28, CTX_FB_BUF)
    asm.ldr(10, 28, CTX_C_PAD)
    asm.mul(11, 21, 10)
    asm.add(22, 9, 11, shift_lsl=3)  # x22 = f_r base

    # Loop over strata h = 0 .. H-1
    asm.ldr(9, 28, CTX_RNG_STATE)    # x9  = rng state
    asm.ldr(10, 28, CTX_SS_IN)       # x10 = stratum_sizes ptr
    asm.ldr(11, 28, CTX_CNT_BUF)     # x11 = cnt_buf
    asm.ldr(12, 28, CTX_H)           # x12 = remaining strata
    asm.mov_imm64(13, 0x9E3779B97F4A7C15)
    asm.mov_imm64(14, 0xBF58476D1CE4E5B9)
    asm.mov_imm64(15, 0x94D049BB133111EB)
    asm.movz(23, 0)                  # x23 = off (cluster offset)

    asm.label("_rw_stratum_loop")
    asm.ldr_w_post(24, 10, 4)        # x24 = mh = stratum_sizes[h]
    asm.cmp_imm(24, 1)
    asm.b_cond("hi", "_rw_mh_ge2")

    # Singleton stratum (mh == 1): f_r[off] = 1.0, 0 RNG draws
    asm.ldr_d_lit(0, c_one)
    asm.str_d_reg_lsl3(0, 22, 23)
    asm.add_imm(23, 23, 1)
    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", "_rw_stratum_loop")
    asm.b("_rw_strata_done")

    # mh >= 2: draw (mh - 1) PSUs via SplitMix64, then f_r[off + j] = cnt[off + j] * (mh / (mh - 1))
    asm.label("_rw_mh_ge2")
    asm.sub_imm(25, 24, 1)           # x25 = draws = mh - 1
    asm.mov(16, 25)                  # x16 = draw counter
    asm.label("_rw_draw_loop")
    asm.add(9, 9, 13)
    asm.mov(6, 9)
    asm.eor_reg_lsr(6, 6, 6, 30)
    asm.mul(6, 6, 14)
    asm.eor_reg_lsr(6, 6, 6, 27)
    asm.mul(6, 6, 15)
    asm.eor_reg_lsr(6, 6, 6, 31)
    asm.udiv(7, 6, 24)
    asm.msub(6, 7, 24, 6)            # j = z % mh
    asm.add(6, 6, 23)                # off + j
    asm.ldr_w_reg_lsl2(7, 11, 6)
    asm.add_imm(7, 7, 1)
    asm.str_w_reg_lsl2(7, 11, 6)
    asm.subs_imm(16, 16, 1)
    asm.b_cond("ne", "_rw_draw_loop")

    # scale = (double)mh / (double)(mh - 1) -> d1
    asm.ucvtf_d_x(0, 24)
    asm.ucvtf_d_x(1, 25)
    asm.fdiv_d(1, 0, 1)

    # Materialize f_r[off .. off + mh - 1]
    asm.movz(16, 0)                  # j = 0
    asm.label("_rw_scale_loop")
    asm.add(6, 23, 16)
    asm.ldr_w_reg_lsl2(7, 11, 6)
    asm.ucvtf_d_x(0, 7)
    asm.fmul_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 22, 6)
    asm.add_imm(16, 16, 1)
    asm.cmp(16, 24)
    asm.b_cond("lo", "_rw_scale_loop")

    asm.add(23, 23, 24)              # off += mh
    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", "_rw_stratum_loop")

    asm.label("_rw_strata_done")
    asm.str(9, 28, CTX_RNG_STATE)

    # Zero odd pad slot f_r[C] if C_pad > C
    asm.ldr(10, 28, CTX_C)
    asm.ldr(11, 28, CTX_C_PAD)
    asm.cmp(10, 11)
    asm.b_cond("eq", "_fb_nopad")
    asm.ldr_d_lit(0, c_zero)
    asm.str_d_reg_lsl3(0, 22, 10)
    asm.label("_fb_nopad")

    # Accumulate W_b[r] & X_b[r] in 2-lane NEON .2d over C_pad PSUs
    asm.mov(9, 22)
    asm.ldr(12, 28, CTX_W_C)
    asm.ldr(13, 28, CTX_WX_C)
    asm.lsr_imm(14, 11, 1)
    asm.movi_2d_zero(0)
    asm.movi_2d_zero(1)
    asm.label("_wb_sum_loop")
    asm.ldr_q_post(2, 9, 16)
    asm.ldr_q_post(3, 12, 16)
    asm.ldr_q_post(4, 13, 16)
    asm.fmla_2d(0, 2, 3)
    asm.fmla_2d(1, 2, 4)
    asm.subs_imm(14, 14, 1)
    asm.b_cond("ne", "_wb_sum_loop")
    asm.faddp_d(0, 0)                # d0 = W_b[r]
    asm.faddp_d(1, 1)                # d1 = X_b[r]

    # GUARD (Astra MAJOR #2): reject zero-weight or zero-expenditure replicate with exit 7!
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_wb_w_ok")
    emit_exit(asm, 7)
    asm.label("_wb_w_ok")
    asm.fcmp_d_zero(1)
    asm.b_cond("gt", "_wb_x_ok")
    emit_exit(asm, 7)
    asm.label("_wb_x_ok")

    asm.add_imm(9, 28, CTX_WB_WTOT)
    asm.str_d_reg_lsl3(0, 9, 21)
    asm.add_imm(9, 28, CTX_WB_XTOT)
    asm.str_d_reg_lsl3(1, 9, 21)

    asm.add_imm(21, 21, 1)
    asm.b("_boot_gen_r")
    asm.label("_boot_gen_done")

    # For each plan t = 0 .. tile_len - 1: 24-accumulator 4-rep x 6-channel NEON .2d FMLA over C_pad!
    asm.movz(21, 0)  # t = 0
    asm.label("_boot_plan_loop")
    asm.ldr(10, 28, CTX_TILE_LEN)
    asm.cmp(21, 10)
    asm.b_cond("hs", "_boot_batch_next")

    asm.ldr(9, 28, CTX_FB_BUF)       # f0
    asm.ldr(10, 28, CTX_C_PAD)
    asm.lsl_imm(11, 10, 3)           # stride_bytes = C_pad * 8
    asm.add(12, 9, 11)               # f1
    asm.add(13, 12, 11)              # f2
    asm.add(14, 13, 11)              # f3
    asm.cmp_imm(20, 2)
    asm.csel(12, 12, 9, "hs")
    asm.cmp_imm(20, 3)
    asm.csel(13, 13, 9, "hs")
    asm.cmp_imm(20, 4)
    asm.csel(14, 14, 9, "hs")

    # Base pointers for plan t's 6 primary PSU vectors: Y_oop, Y_pay, Y_e0..Y_e3
    asm.ldr(15, 28, CTX_TILE_BUF)
    asm.movz(6, 9)
    asm.mul(6, 21, 6)
    asm.mul(6, 6, 11)
    asm.add(0, 15, 6)                # x0 = Y_oop (slot 0)
    asm.add(1, 0, 11)                # x1 = Y_pay (slot 1)
    asm.add(2, 1, 11)                # x2 = Y_e0  (slot 2)
    asm.ldr(7, 28, CTX_G)
    asm.add(3, 2, 11)                # x3 = Y_e1
    asm.add(4, 3, 11)                # x4 = Y_e2
    asm.add(5, 4, 11)                # x5 = Y_e3
    asm.cmp_imm(7, 2)
    asm.csel(3, 3, 2, "hs")
    asm.cmp_imm(7, 3)
    asm.csel(4, 4, 2, "hs")
    asm.cmp_imm(7, 4)
    asm.csel(5, 5, 2, "hs")

    for vreg in range(8, 32):
        asm.movi_2d_zero(vreg)

    asm.lsr_imm(15, 10, 1)           # vec_iters = C_pad / 2

    # HOT 24-ACCUMULATOR NEON .2d KERNEL (4 reps x 6 channels = 48 FP64 FMAs / iter,
    # pipelined across v4..v7 to hide L1 load-to-use latency!)
    asm.label("_boot_dot24_loop")
    asm.ldr_q_post(0, 9, 16)
    asm.ldr_q_post(1, 12, 16)
    asm.ldr_q_post(2, 13, 16)
    asm.ldr_q_post(3, 14, 16)

    asm.ldr_q_post(4, 1, 16)
    asm.ldr_q_post(5, 0, 16)
    asm.ldr_q_post(6, 2, 16)
    asm.ldr_q_post(7, 3, 16)

    for r_idx in range(4):
        asm.fmla_2d(8 + r_idx, r_idx, 4)
    asm.ldr_q_post(4, 4, 16)
    for r_idx in range(4):
        asm.fmla_2d(12 + r_idx, r_idx, 5)
    asm.ldr_q_post(5, 5, 16)
    for r_idx in range(4):
        asm.fmla_2d(16 + r_idx, r_idx, 6)
    for r_idx in range(4):
        asm.fmla_2d(20 + r_idx, r_idx, 7)
    for r_idx in range(4):
        asm.fmla_2d(24 + r_idx, r_idx, 4)
    for r_idx in range(4):
        asm.fmla_2d(28 + r_idx, r_idx, 5)

    asm.subs_imm(15, 15, 1)
    asm.b_cond("ne", "_boot_dot24_loop")

    # Spill horizontal sums of all 24 accumulators to stack [SP+0..184] (reserve 288 B for +12 cumulant sums)
    asm.sub_imm(SP, SP, 288)
    for idx, vreg in enumerate(range(8, 32)):
        asm.faddp_d(0, vreg)
        asm.str_d(0, SP, idx * 8)

    # Check small_mask_tile[t] -> x26; if non-zero, also run 12-acc dot over Y_m2, Y_m3, Y_m4 (slots 6,7,8)
    asm.add_imm(9, 28, CTX_SMASK_TILE)
    asm.ldr_reg_lsl3(26, 9, 21)      # x26 = smask_tile[t]
    asm.cbz(26, "_boot_no_cum_dot")

    asm.ldr(9, 28, CTX_FB_BUF)
    asm.ldr(10, 28, CTX_C_PAD)
    asm.lsl_imm(11, 10, 3)
    asm.add(12, 9, 11)
    asm.add(13, 12, 11)
    asm.add(14, 13, 11)
    asm.cmp_imm(20, 2)
    asm.csel(12, 12, 9, "hs")
    asm.cmp_imm(20, 3)
    asm.csel(13, 13, 9, "hs")
    asm.cmp_imm(20, 4)
    asm.csel(14, 14, 9, "hs")

    asm.ldr(15, 28, CTX_TILE_BUF)
    asm.movz(6, 9)
    asm.mul(6, 21, 6)
    asm.add_imm(6, 6, 6)             # slot 6 = t * 9 + 6
    asm.mul(6, 6, 11)
    asm.add(0, 15, 6)                # Y_m2
    asm.add(1, 0, 11)                # Y_m3
    asm.add(2, 1, 11)                # Y_m4

    for vreg in range(8, 20):
        asm.movi_2d_zero(vreg)

    asm.lsr_imm(15, 10, 1)
    asm.label("_boot_dot12_loop")
    asm.ldr_q_post(0, 9, 16)
    asm.ldr_q_post(1, 12, 16)
    asm.ldr_q_post(2, 13, 16)
    asm.ldr_q_post(3, 14, 16)
    asm.ldr_q_post(4, 0, 16)
    for r_idx in range(4):
        asm.fmla_2d(8 + r_idx, r_idx, 4)
    asm.ldr_q_post(4, 1, 16)
    for r_idx in range(4):
        asm.fmla_2d(12 + r_idx, r_idx, 4)
    asm.ldr_q_post(4, 2, 16)
    for r_idx in range(4):
        asm.fmla_2d(16 + r_idx, r_idx, 4)
    asm.subs_imm(15, 15, 1)
    asm.b_cond("ne", "_boot_dot12_loop")

    for idx, vreg in enumerate(range(8, 20)):
        asm.faddp_d(0, vreg)
        asm.str_d(0, SP, 192 + idx * 8)

    asm.label("_boot_no_cum_dot")

    # Store bootstrap replicate metrics for r = 0 .. batch - 1 into BOOT_MAT
    asm.ldr(22, 28, CTX_G)
    asm.add_imm(23, 22, 2)           # x23 = n_metrics = 2 + G
    asm.ldr(24, 28, CTX_B)           # x24 = B
    asm.ldr(9, 28, CTX_BOOT_MAT)
    asm.mul(10, 21, 23)
    asm.mul(10, 10, 24)
    asm.add(25, 9, 10, shift_lsl=3)  # x25 = BOOT_MAT[t][0][0]
    asm.add_imm(9, 28, CTX_M_TILE)
    asm.ldr_d_reg_lsl3(7, 9, 21)     # d7 = m_t
    asm.add_imm(9, 28, CTX_MU_TILE)
    asm.ldr_d_reg_lsl3(15, 9, 21)    # d15 = mu_t (preserved across _ln_2d!)

    asm.movz(12, 0)  # r = 0
    asm.label("_boot_store_r")
    asm.cmp(12, 20)
    asm.b_cond("hs", "_boot_store_done")

    asm.add(13, 19, 12)              # b_idx = b + r
    asm.add_imm(9, 28, CTX_WB_WTOT)
    asm.ldr_d_reg_lsl3(8, 9, 12)     # d8 = W_b[r]
    asm.add_imm(9, 28, CTX_WB_XTOT)
    asm.ldr_d_reg_lsl3(9, 9, 12)     # d9 = X_b[r]

    # AV_b = sp[r] / X_b[r]
    asm.ldr_d_reg_lsl3(0, SP, 12)
    asm.fdiv_d(0, 0, 9)
    asm.str_d_reg_lsl3(0, 25, 13)

    # MeanOOP_b = so[r] / W_b[r] (keep in d10)
    asm.add_imm(9, SP, 32)
    asm.ldr_d_reg_lsl3(10, 9, 12)
    asm.fdiv_d(10, 10, 8)
    asm.add(14, 25, 24, shift_lsl=3)
    asm.str_d_reg_lsl3(10, 14, 13)

    # Prepare S_b[0..3] / W_b[r] in CTX_CARA_S (pad unused or small-gamma slots with 1.0)
    asm.add_imm(15, 28, CTX_CARA_S)
    asm.ldr_d_lit(11, c_one)
    for g_idx in range(4):
        asm.add_imm(9, SP, 64 + g_idx * 32)
        asm.ldr_d_reg_lsl3(0, 9, 12)
        asm.fdiv_d(0, 0, 8)
        skip_g = f"_bs_g_pad_{g_idx}"
        done_g = f"_bs_g_st_{g_idx}"
        asm.cmp_imm(22, g_idx)
        asm.b_cond("ls", skip_g)
        asm.tbnz(26, g_idx, skip_g)
        asm.b(done_g)
        asm.label(skip_g)
        asm.fmov_d(0, 11)
        asm.label(done_g)
        asm.str_d(0, 15, g_idx * 8)

    # Branch-free NEON .2d _ln_2d (preserves v7..v31 & GP)
    asm.ldr_q(0, 15, 0)
    asm.bl("_ln_2d")
    asm.str_q(0, 15, 0)
    asm.ldr_q(0, 15, 16)
    asm.bl("_ln_2d")
    asm.str_q(0, 15, 16)

    # If smask != 0, compute bootstrap centered cumulants: d12=mu2_b, d13=mu3_b, d14=k4_b
    asm.cbz(26, "_boot_skip_cum_calc")
    asm.add_imm(9, SP, 192)
    asm.ldr_d_reg_lsl3(0, 9, 12)     # sm2[r]
    asm.fdiv_d(0, 0, 8)              # d0 = m2_b
    asm.add_imm(9, SP, 224)
    asm.ldr_d_reg_lsl3(1, 9, 12)     # sm3[r]
    asm.fdiv_d(1, 1, 8)              # d1 = m3_b
    asm.add_imm(9, SP, 256)
    asm.ldr_d_reg_lsl3(2, 9, 12)     # sm4[r]
    asm.fdiv_d(2, 2, 8)              # d2 = m4_b
    asm.fsub_d(3, 10, 15)            # d3 = db = moop_b - mu_t
    asm.fmul_d(4, 3, 3)              # d4 = db2
    asm.fsub_d(12, 0, 4)             # d12 = mu2_b = m2_b - db2
    asm.fcmp_d_zero(12)
    asm.b_cond("gt", "_boot_cum_pos")
    asm.ldr_d_lit(12, c_zero)
    asm.ldr_d_lit(13, c_zero)
    asm.ldr_d_lit(14, c_zero)
    asm.b("_boot_skip_cum_calc")
    asm.label("_boot_cum_pos")
    # mu3_b = m3_b - 3*m2_b*db + 2*db^3
    asm.fmul_d(5, 0, 3)              # m2_b * db
    asm.ldr_d_lit(6, c_three)
    asm.fmsub_d(13, 5, 6, 1)         # m3_b - 3*m2_b*db
    asm.fmul_d(5, 4, 3)              # db^3
    asm.ldr_d_lit(6, c_two)
    asm.fmadd_d(13, 5, 6, 13)        # d13 = mu3_b
    # mu4_b = m4_b - 4*m3_b*db + 6*m2_b*db^2 - 3*db^4
    asm.fmul_d(5, 1, 3)              # m3_b * db
    asm.ldr_d_lit(6, c_four)
    asm.fmsub_d(14, 5, 6, 2)         # m4_b - 4*m3_b*db
    asm.fmul_d(5, 0, 4)              # m2_b * db^2
    asm.ldr_d_lit(6, c_six)
    asm.fmadd_d(14, 5, 6, 14)        # + 6*m2_b*db^2
    asm.fmul_d(5, 4, 4)              # db^4
    asm.ldr_d_lit(6, c_three)
    asm.fmsub_d(14, 5, 6, 14)        # mu4_b
    # k4_b = mu4_b - 3*mu2_b^2
    asm.fmul_d(5, 12, 12)
    asm.fmsub_d(14, 5, 6, 14)        # d14 = k4_b
    asm.label("_boot_skip_cum_calc")

    # Write CARA_b[g] -> BOOT_MAT[t][2+g][b_idx]
    asm.ldr(11, 28, CTX_GAMMA_PTR)
    asm.movz(16, 0)
    asm.label("_boot_cara_wr")
    asm.cmp(16, 22)
    asm.b_cond("hs", "_boot_cara_wr_done")
    asm.ldr_d_reg_lsl3(0, 15, 16)    # ln(S_b/W_b)
    asm.ldr_d_reg_lsl3(1, 11, 16)    # gamma_g

    # Check bit g of smask (x26)
    asm.movz(6, 1)
    asm.cbz(16, "_bcw_bit0")
    asm.mov(7, 16)
    asm.label("_bcw_shl")
    asm.lsl_imm(6, 6, 1)
    asm.subs_imm(7, 7, 1)
    asm.b_cond("ne", "_bcw_shl")
    asm.label("_bcw_bit0")
    asm.and_reg(6, 26, 6)
    asm.cbnz(6, "_boot_cara_wr_cum")

    asm.fdiv_d(0, 0, 1)
    asm.fadd_d(0, 0, 7)
    asm.fsub_d(0, 0, 10)
    asm.b("_boot_cara_wr_st")

    asm.label("_boot_cara_wr_cum")
    asm.fcmp_d_zero(12)
    asm.b_cond("gt", "_bcw_cum_pos")
    asm.ldr_d_lit(0, c_zero)
    asm.b("_boot_cara_wr_st")
    asm.label("_bcw_cum_pos")
    asm.ldr_d_lit(2, c_half)
    asm.fmul_d(0, 2, 1)
    asm.fmul_d(0, 0, 12)             # 0.5 * g * mu2_b
    asm.fmul_d(3, 1, 1)              # g^2
    asm.ldr_d_lit(2, c_sixth)
    asm.fmul_d(2, 2, 3)
    asm.fmadd_d(0, 2, 13, 0)         # + (1/6) * g^2 * mu3_b
    asm.fmul_d(3, 3, 1)              # g^3
    asm.ldr_d_lit(2, c_24th)
    asm.fmul_d(2, 2, 3)
    asm.fmadd_d(0, 2, 14, 0)         # + (1/24) * g^3 * k4_b

    asm.label("_boot_cara_wr_st")
    asm.add(14, 14, 24, shift_lsl=3)
    asm.str_d_reg_lsl3(0, 14, 13)
    asm.add_imm(16, 16, 1)
    asm.b("_boot_cara_wr")
    asm.label("_boot_cara_wr_done")

    asm.add_imm(12, 12, 1)
    asm.b("_boot_store_r")
    asm.label("_boot_store_done")

    asm.add_imm(SP, SP, 288)
    asm.add_imm(21, 21, 1)
    asm.b("_boot_plan_loop")

    asm.label("_boot_batch_next")
    asm.add(19, 19, 20)
    asm.b("_boot_batch_loop")

    # ---------------- Summarize Bootstrap SE & 95% CI (2.5%, 97.5%) ----------------
    asm.label("_boot_summarize")
    asm.ldr(22, 28, CTX_G)
    asm.add_imm(23, 22, 2)
    asm.ldr(24, 28, CTX_B)
    asm.ldr(25, 28, CTX_TILE_LEN)

    asm.ldr(9, 28, CTX_OUT_PTR)
    asm.add_imm(9, 9, HDR_BYTES)
    asm.ldr(10, 28, CTX_P)
    asm.ldr(11, 28, CTX_PT_STRIDE)
    asm.mul(10, 10, 11)
    asm.add(26, 9, 10, shift_lsl=3)

    asm.movz(19, 0)
    asm.label("_bsum_t_loop")
    asm.cmp(19, 25)
    asm.b_cond("hs", "_tile_boot_done")

    asm.ldr(9, 28, CTX_P0)
    asm.add(9, 9, 19)
    asm.ldr(10, 28, CTX_BT_STRIDE)
    asm.mul(9, 9, 10)
    asm.add(27, 26, 9, shift_lsl=3)

    asm.movz(20, 0)
    asm.label("_bsum_k_loop")
    asm.cmp(20, 23)
    asm.b_cond("hs", "_bsum_t_next")

    asm.mul(9, 19, 23)
    asm.add(9, 9, 20)
    asm.mul(9, 9, 24)
    asm.ldr(10, 28, CTX_BOOT_MAT)
    asm.add(21, 10, 9, shift_lsl=3)

    asm.cmp_imm(24, 2)
    asm.b_cond("hs", "_bsum_sd_ge2")
    asm.ldr_d_lit(8, c_zero)
    asm.b("_bsum_sd_done")
    asm.label("_bsum_sd_ge2")
    asm.mov(9, 21)
    asm.mov(10, 24)
    asm.ldr_d_lit(0, c_zero)
    asm.label("_bsum_mean_loop")
    asm.ldr_d_post(1, 9, 8)
    asm.fadd_d(0, 0, 1)
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", "_bsum_mean_loop")
    asm.ucvtf_d_x(2, 24)
    asm.fdiv_d(2, 0, 2)
    asm.mov(9, 21)
    asm.mov(10, 24)
    asm.ldr_d_lit(0, c_zero)
    asm.label("_bsum_var_loop")
    asm.ldr_d_post(1, 9, 8)
    asm.fsub_d(1, 1, 2)
    asm.fmadd_d(0, 1, 1, 0)
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", "_bsum_var_loop")
    asm.sub_imm(11, 24, 1)
    asm.ucvtf_d_x(3, 11)
    asm.fdiv_d(0, 0, 3)
    asm.fsqrt_d(8, 0)
    asm.label("_bsum_sd_done")

    asm.mov(0, 21)
    asm.mov(1, 24)
    asm.bl("_heapsort_f64")

    asm.sub_imm(9, 24, 1)
    asm.ucvtf_d_x(5, 9)

    for q_lbl, dst_d in ((c_025, 9), (c_975, 10)):
        asm.ldr_d_lit(0, q_lbl)
        asm.fmul_d(0, 0, 5)
        asm.fcvtms_x_d(10, 0)
        asm.fcvtps_x_d(11, 0)
        asm.scvtf_d_x(1, 10)
        asm.fsub_d(1, 0, 1)
        asm.ldr_d_reg_lsl3(2, 21, 10)
        asm.ldr_d_reg_lsl3(3, 21, 11)
        asm.fsub_d(3, 3, 2)
        asm.fmadd_d(dst_d, 1, 3, 2)

    asm.str_d_post(8, 27, 8)
    asm.str_d_post(9, 27, 8)
    asm.str_d_post(10, 27, 8)

    asm.add_imm(20, 20, 1)
    asm.b("_bsum_k_loop")

    asm.label("_bsum_t_next")
    asm.add_imm(19, 19, 1)
    asm.b("_bsum_t_loop")

    asm.label("_tile_boot_done")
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
    asm.sub(11, 9, 11)

    asm.mov_imm64(12, 1_000_000_000)
    asm.udiv(13, 11, 10)
    asm.msub(14, 13, 10, 11)
    asm.mul(13, 13, 12)
    asm.mul(14, 14, 12)
    asm.udiv(14, 14, 10)
    asm.add(13, 13, 14)
    asm.str(13, 28, CTX_ELAPSED_NS)

    # Write 64-byte output header (PLAVOUT1, version 2)
    asm.ldr(9, 28, CTX_OUT_PTR)
    asm.mov_imm64(14, OUT_MAGIC)
    asm.str(14, 9, 0)
    asm.movz(14, PROTO_VERSION)
    asm.str_w(14, 9, 8)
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
    asm.str(11, 9, 32)
    asm.str(10, 9, 40)
    asm.str(13, 9, 48)
    asm.movz(14, 0)
    asm.str(14, 9, 56)

    # TOCTOU-safe write <output.bin>: open(O_WRONLY|O_CREAT), fstat64 vs (in_dev, in_ino), ftruncate(0), write
    asm.ldr(0, 28, CTX_OUT_PATH)
    asm.ldr(1, 28, CTX_OUT_PTR)
    asm.ldr(2, 28, CTX_OUT_SIZE)
    asm.ldr(3, 28, CTX_IN_DEV)
    asm.ldr(4, 28, CTX_IN_INO)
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
    emit_heapsort_xwic_subroutine(asm, "_heapsort_xwic")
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
