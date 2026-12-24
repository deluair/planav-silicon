"""Strict mathematical parity, deterministic exit-code safety (1..7), TOCTOU/hardlink/symlink
aliasing protection, Astra numerical edge-case regressions, Rao-Wu survey-design SE verification,
and empirical health-economics consistency tests for planav-silicon.
"""

from __future__ import annotations

import hashlib
import math
import os
import pathlib
import resource
import signal
import struct
import subprocess

import numpy as np
import pandas as pd
import pytest

from silicon.oracle import (
    DEFAULT_GAMMAS,
    DEFAULT_STOPLOSS_A,
    DEFAULT_STOPLOSS_U,
    compute_taylor_se,
    pack_input_bin,
    read_output_bin,
    run_python_oracle,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
BIN_ARM64 = ROOT / "dist" / "planav_arm64"
BIN_NEON_C = ROOT / "build" / "planav_c_simd"
BIN_SCALAR_C = ROOT / "build" / "planav_c"
ALL_BINS = [
    pytest.param(BIN_ARM64, id="arm64"),
    pytest.param(BIN_NEON_C, id="neon_c"),
    pytest.param(BIN_SCALAR_C, id="scalar_c"),
]


def _make_small_valid_bin(path: pathlib.Path, **overrides) -> pathlib.Path:
    params = dict(
        x=np.array([0.0, 1200.0, 5400.0, 22000.0, 145000.0], dtype=np.float64),
        w=np.array([10.0, 20.0, 15.0, 8.0, 2.0], dtype=np.float64),
        inc=np.array([40000.0, -5000.0, 55000.0, 80000.0, 120000.0], dtype=np.float64),
        D=np.array([1500.0, 6000.0], dtype=np.float64),
        c=np.array([0.20, 0.40], dtype=np.float64),
        M=np.array([5000.0, 9000.0], dtype=np.float64),
        a=DEFAULT_STOPLOSS_A,
        u=DEFAULT_STOPLOSS_U,
        gamma=DEFAULT_GAMMAS,
        B=10,
        seed=20261224,
    )
    params.update(overrides)
    return pack_input_bin(path, **params)


# =============================================================================
# 1. Exact Deterministic Exit-Code & Safety Tests (1..7) Across ALL 3 Binaries
# =============================================================================


@pytest.mark.parametrize("exe", ALL_BINS)
def test_exit_1_wrong_argc(exe: pathlib.Path) -> None:
    r0 = subprocess.run([str(exe)], capture_output=True, check=False)
    assert r0.returncode == 1
    r1 = subprocess.run([str(exe), "only_one_arg"], capture_output=True, check=False)
    assert r1.returncode == 1


@pytest.mark.parametrize("exe", ALL_BINS)
def test_exit_2_missing_or_short_input(exe: pathlib.Path, tmp_path: pathlib.Path) -> None:
    r_miss = subprocess.run(
        [str(exe), str(tmp_path / "does_not_exist.bin"), str(tmp_path / "out.bin")],
        capture_output=True,
        check=False,
    )
    assert r_miss.returncode == 2

    short_p = tmp_path / "short.bin"
    short_p.write_bytes(b"short")
    r_short = subprocess.run(
        [str(exe), str(short_p), str(tmp_path / "out.bin")],
        capture_output=True,
        check=False,
    )
    assert r_short.returncode == 2


@pytest.mark.parametrize("exe", ALL_BINS)
def test_exit_3_corrupt_header_bounds_and_truncated_payload(exe: pathlib.Path, tmp_path: pathlib.Path) -> None:
    valid = _make_small_valid_bin(tmp_path / "valid.bin")
    raw = bytearray(valid.read_bytes())

    cases = []
    # Bad magic
    b = bytearray(raw)
    b[0] ^= 0xFF
    cases.append(("bad_magic", bytes(b)))
    # Bad version (1 and 3; protocol is v2)
    for bad_v in (1, 3):
        b = bytearray(raw)
        struct.pack_into("<I", b, 8, bad_v)
        cases.append((f"bad_ver_{bad_v}", bytes(b)))
    # Non-zero reserved[0] and reserved[1] (offsets 48, 56)
    for off in (48, 56):
        b = bytearray(raw)
        struct.pack_into("<Q", b, off, 1)
        cases.append((f"bad_res_{off}", bytes(b)))
    # Lower and upper bound violations (N, P, S, G, B, H, C)
    for off, val, name in [
        (12, 0, "n0"),
        (12, 2_000_001, "n_ovf"),
        (16, 0, "p0"),
        (16, 100_001, "p_ovf"),
        (20, 0, "s0"),
        (20, 9, "s9"),
        (24, 0, "g0"),
        (24, 5, "g5"),
        (28, 100_001, "b_ovf"),
        (40, 0, "h0"),
        (40, 6, "h_gt_n"),
        (44, 0, "c_lt_h"),
        (44, 6, "c_gt_n"),
    ]:
        b = bytearray(raw)
        struct.pack_into("<I", b, off, val)
        cases.append((name, bytes(b)))
    # Truncated & trailing payload
    cases.append(("truncated", bytes(raw[:-4])))
    cases.append(("trailing", bytes(raw) + b"\x00" * 4))

    for name, payload in cases:
        inp = tmp_path / f"bad_{name}.bin"
        inp.write_bytes(payload)
        r = subprocess.run([str(exe), str(inp), str(tmp_path / f"o_{name}.bin")], capture_output=True, check=False)
        assert r.returncode == 3, f"{exe.name} case={name}: expected rc=3, got {r.returncode}"


@pytest.mark.parametrize("exe", ALL_BINS)
def test_exit_4_aliasing_path_symlink_hardlink_and_open_error(exe: pathlib.Path, tmp_path: pathlib.Path) -> None:
    inp = _make_small_valid_bin(tmp_path / "in.bin")
    orig_sha = hashlib.sha256(inp.read_bytes()).hexdigest()

    # Exact same path
    r_same = subprocess.run([str(exe), str(inp), str(inp)], capture_output=True, check=False)
    assert r_same.returncode == 4
    assert hashlib.sha256(inp.read_bytes()).hexdigest() == orig_sha

    # Symlink resolving to same (st_dev, st_ino)
    sym = tmp_path / "alias_symlink.bin"
    sym.symlink_to(inp)
    r_sym = subprocess.run([str(exe), str(inp), str(sym)], capture_output=True, check=False)
    assert r_sym.returncode == 4
    assert hashlib.sha256(inp.read_bytes()).hexdigest() == orig_sha

    # Hard link resolving to same (st_dev, st_ino)
    hlink = tmp_path / "alias_hardlink.bin"
    os.link(inp, hlink)
    r_hl = subprocess.run([str(exe), str(inp), str(hlink)], capture_output=True, check=False)
    assert r_hl.returncode == 4
    assert hashlib.sha256(inp.read_bytes()).hexdigest() == orig_sha

    # Output path cannot be opened (existing directory) -> exit 4
    r_dir = subprocess.run([str(exe), str(inp), str(tmp_path)], capture_output=True, check=False)
    assert r_dir.returncode == 4


@pytest.mark.parametrize("exe", ALL_BINS)
def test_exit_5_write_error_under_fsize_limit(exe: pathlib.Path, tmp_path: pathlib.Path) -> None:
    inp = _make_small_valid_bin(tmp_path / "in5.bin", B=0)

    def _limit_fsize() -> None:
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))

    r = subprocess.run(
        [str(exe), str(inp), str(tmp_path / "out5.bin")],
        preexec_fn=_limit_fsize,
        capture_output=True,
        check=False,
    )
    assert r.returncode == 5, f"{exe.name}: expected rc=5 under RLIMIT_FSIZE=0, got {r.returncode}"


@pytest.mark.parametrize("exe", ALL_BINS)
def test_exit_6_workspace_cap_exceeded(exe: pathlib.Path, tmp_path: pathlib.Path) -> None:
    # N=250,000, C=250,000, P=16, B=1 -> TILE_BUF alone is 16*9*250,000*8 = 288 MB > 256 MiB cap -> exit 6
    N = 250_000
    P = 16
    inp = pack_input_bin(
        tmp_path / "oom6.bin",
        x=np.ones(N, dtype=np.float64),
        w=np.ones(N, dtype=np.float64),
        inc=np.full(N, 10_000.0, dtype=np.float64),
        D=np.full(P, 100.0, dtype=np.float64),
        c=np.full(P, 0.2, dtype=np.float64),
        M=np.full(P, 500.0, dtype=np.float64),
        a=np.array([100.0]),
        u=np.array([200.0]),
        gamma=np.array([1e-4]),
        B=1,
        seed=1,
    )
    r = subprocess.run([str(exe), str(inp), str(tmp_path / "out6.bin")], capture_output=True, check=False)
    assert r.returncode == 6, f"{exe.name}: expected rc=6 on >256 MiB workspace, got {r.returncode}"


@pytest.mark.parametrize("exe", ALL_BINS)
def test_exit_7_nan_inf_domain_survey_and_zero_spend_boot(exe: pathlib.Path, tmp_path: pathlib.Path) -> None:
    bad_cases: list[tuple[str, dict]] = [
        ("x_nan", {"x": np.array([0.0, math.nan, 100.0, 200.0, 300.0])}),
        ("x_pinf", {"x": np.array([0.0, math.inf, 100.0, 200.0, 300.0])}),
        ("x_ninf", {"x": np.array([0.0, -math.inf, 100.0, 200.0, 300.0])}),
        ("x_neg", {"x": np.array([-1.0, 100.0, 200.0, 300.0, 400.0])}),
        ("w_nan", {"w": np.array([1.0, math.nan, 1.0, 1.0, 1.0])}),
        ("w_inf", {"w": np.array([1.0, math.inf, 1.0, 1.0, 1.0])}),
        ("w_zero", {"w": np.array([1.0, 0.0, 1.0, 1.0, 1.0])}),
        ("w_neg", {"w": np.array([1.0, -2.0, 1.0, 1.0, 1.0])}),
        ("inc_nan", {"inc": np.array([1.0, math.nan, 1.0, 1.0, 1.0])}),
        ("inc_inf", {"inc": np.array([1.0, -math.inf, 1.0, 1.0, 1.0])}),
        ("c_gt1", {"c": np.array([0.2, 1.01])}),
        ("c_neg", {"c": np.array([-0.01, 0.2])}),
        ("M_lt_D", {"D": np.array([5000.0, 6000.0]), "M": np.array([4000.0, 9000.0])}),
        ("a_neg", {"a": np.array([-10.0, 100.0]), "u": np.array([100.0, 200.0])}),
        ("gamma_zero", {"gamma": np.array([0.0, 1e-4])}),
        ("gamma_huge", {"gamma": np.array([0.1, 1e-4])}),
        ("all_x_zero", {"x": np.zeros(5)}),
        ("cid_oob", {"cluster_id": np.array([0, 1, 2, 3, 5], dtype="<u4"), "stratum_sizes": np.array([5], dtype="<u4")}),
        ("ss_zero", {"cluster_id": np.array([0, 0, 1, 1, 2], dtype="<u4"), "stratum_sizes": np.array([3, 0], dtype="<u4")}),
        # Astra MAJOR #2 regression: zero-expenditure bootstrap replicate MUST exit 7 (never silent NaN!)
        (
            "zero_spend_boot",
            {
                "x": np.array([0.0, 1.0]),
                "w": np.array([1.0, 1.0]),
                "inc": np.array([100.0, 100.0]),
                "B": 2,
                "seed": 2,
            },
        ),
    ]
    for name, ov in bad_cases:
        inp = _make_small_valid_bin(tmp_path / f"dom_{name}.bin", **ov)
        r = subprocess.run([str(exe), str(inp), str(tmp_path / f"o_{name}.bin")], capture_output=True, check=False)
        assert r.returncode == 7, f"{exe.name} case={name}: expected rc=7, got {r.returncode}"


# =============================================================================
# 2. Astra Numerical Regression Tests (P95 Reduction Order & CARA Tiny-Gamma)
# =============================================================================


def test_astra_p95_reduction_order_4way_agreement(tmp_path: pathlib.Path) -> None:
    """Astra MAJOR #3: [1, 2, 3, 100] with weights [.002, .001, .016, .001] must give P95 == 3.0 everywhere."""
    x = np.array([1.0, 2.0, 3.0, 100.0])
    w = np.array([0.002, 0.001, 0.016, 0.001])
    inc = np.full(4, 1000.0)
    D = np.array([100.0])
    c = np.array([0.0])
    M = np.array([100.0])

    inp = pack_input_bin(tmp_path / "p95.bin", x, w, inc, D, c, M, B=0)
    py = run_python_oracle(x, w, inc, D, c, M, B=0)
    assert py["p95"][0] == 3.0

    for exe in (BIN_ARM64, BIN_NEON_C, BIN_SCALAR_C):
        outp = tmp_path / f"p95_{exe.name}.bin"
        subprocess.run([str(exe), str(inp), str(outp)], check=True, capture_output=True)
        res = read_output_bin(outp)
        assert res["p95"][0] == 3.0, f"{exe.name} P95={res['p95'][0]} != 3.0"


def test_astra_cara_tiny_gamma_stability_point_and_bootstrap(tmp_path: pathlib.Path) -> None:
    """Astra MAJOR #4: equal-weight OOP [0, 1000] at gamma=1e-20 must return ~1.25e-15 (not $500!)."""
    x = np.array([0.0, 1000.0])
    w = np.array([1.0, 1.0])
    inc = np.array([10_000.0, 10_000.0])
    D = np.array([1000.0])
    c = np.array([0.0])
    M = np.array([1000.0])
    gamma = np.array([1e-20, 1e-9, 1e-7, 1e-4])

    inp = pack_input_bin(tmp_path / "cara.bin", x, w, inc, D, c, M, gamma=gamma, B=0)
    py = run_python_oracle(x, w, inc, D, c, M, gamma=gamma, B=0)
    assert abs(py["cara"][0, 0] - 1.25e-15) / 1.25e-15 < 1e-14

    for exe in (BIN_ARM64, BIN_NEON_C, BIN_SCALAR_C):
        outp = tmp_path / f"cara_{exe.name}.bin"
        subprocess.run([str(exe), str(inp), str(outp)], check=True, capture_output=True)
        res = read_output_bin(outp)
        assert abs(res["cara"][0, 0] - 1.25e-15) / 1.25e-15 < 1e-12
        rel = float(np.max(np.abs(res["cara"] - py["cara"]) / np.maximum(np.abs(py["cara"]), 1e-300)))
        assert rel < 1e-12, f"{exe.name} CARA tiny-gamma point rel err {rel}"

    # Also verify tiny-gamma WITH bootstrap (unsorted, mixed small + regular gamma)
    x4 = np.array([0.0, 1000.0, 200.0, 800.0])
    w4 = np.ones(4)
    g3 = np.array([1e-20, 1e-8, 1e-4])
    inp_b = pack_input_bin(tmp_path / "cara_b.bin", x4, w4, np.full(4, 1e4), D, c, M, gamma=g3, B=50, seed=42)
    py_b = run_python_oracle(x4, w4, np.full(4, 1e4), D, c, M, gamma=g3, B=50, seed=42)
    for exe in (BIN_ARM64, BIN_NEON_C, BIN_SCALAR_C):
        outp = tmp_path / f"cara_b_{exe.name}.bin"
        subprocess.run([str(exe), str(inp_b), str(outp)], check=True, capture_output=True)
        res = read_output_bin(outp)
        bt_rel = float(np.max(np.abs(res["boot_raw"] - py_b["boot_raw"]) / np.maximum(np.abs(py_b["boot_raw"]), 1.0)))
        assert bt_rel < 1e-12, f"{exe.name} tiny-gamma bootstrap rel err {bt_rel}"


# =============================================================================
# 3. Edge Cases: Unsorted Multi-Stratum Input, Singleton Stratum, S=6, G=3, B=5, N=1
# =============================================================================


def test_unsorted_multistratum_and_edge_dimensions(tmp_path: pathlib.Path) -> None:
    rng = np.random.default_rng(42)
    N = 17
    x = rng.exponential(scale=12000.0, size=N)
    w = rng.uniform(500.0, 5000.0, size=N)
    inc = rng.uniform(-10000.0, 120000.0, size=N)
    # 3 strata: stratum 1 has 2 PSUs, stratum 2 has 1 PSU (singleton), stratum 3 has 4 PSUs -> C=7
    stratum = np.array([1, 1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3])
    psu = np.array([1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 4])
    D = np.array([0.0, 2500.0, 8000.0])
    c = np.array([0.2, 0.3, 0.5])
    M = np.array([3000.0, 7500.0, 10000.0])
    a = np.array([1000.0, 5000.0, 10000.0, 25000.0, 50000.0, 100000.0])
    u = np.array([4000.0, 10000.0, 20000.0, 50000.0, 100000.0, 200000.0])
    gamma = np.array([1e-4, 4e-4, 9e-4])

    inp = pack_input_bin(
        tmp_path / "edge.bin", x, w, inc, D, c, M, a=a, u=u, gamma=gamma, B=5, seed=777, stratum=stratum, psu=psu
    )
    py = run_python_oracle(
        x, w, inc, D, c, M, a=a, u=u, gamma=gamma, B=5, seed=777, stratum=stratum, psu=psu
    )

    for exe in (BIN_ARM64, BIN_NEON_C, BIN_SCALAR_C):
        outp = tmp_path / f"edge_{exe.name}.bin"
        r = subprocess.run([str(exe), str(inp), str(outp)], capture_output=True, text=True, check=True)
        assert "planav_ok" in r.stdout
        res = read_output_bin(outp)
        pt_rel = float(np.max(np.abs(res["points_raw"] - py["points_raw"]) / np.maximum(np.abs(py["points_raw"]), 1.0)))
        bt_rel = float(np.max(np.abs(res["boot_raw"] - py["boot_raw"]) / np.maximum(np.abs(py["boot_raw"]), 1.0)))
        assert pt_rel < 1e-12, f"{exe.name} edge point rel err {pt_rel}"
        assert bt_rel < 1e-12, f"{exe.name} edge boot rel err {bt_rel}"


@pytest.mark.parametrize("exe", ALL_BINS)
def test_minimal_n1_all_binaries(exe: pathlib.Path, tmp_path: pathlib.Path) -> None:
    inp1 = pack_input_bin(
        tmp_path / "n1.bin",
        x=np.array([5000.0]),
        w=np.array([100.0]),
        inc=np.array([-100.0]),
        D=np.array([1000.0]),
        c=np.array([0.2]),
        M=np.array([4000.0]),
        a=np.array([1000.0]),
        u=np.array([5000.0]),
        gamma=np.array([2e-4]),
        B=1,
        seed=1,
    )
    out1 = tmp_path / f"n1_{exe.name}.bin"
    subprocess.run([str(exe), str(inp1), str(out1)], check=True, capture_output=True)
    res1 = read_output_bin(out1)
    assert res1["catastrophic"][0] == 0.0
    assert res1["mean_oop"][0] == pytest.approx(1800.0, rel=1e-15)
    assert res1["av"][0] == pytest.approx(3200.0 / 5000.0, rel=1e-15)
    assert res1["cara"][0, 0] == 0.0
    assert res1["boot_raw"][0, 0] == 0.0


# =============================================================================
# 4. Real-Data Class-A Parity (All 3 Binaries), Rao-Wu vs Taylor SE & Monotonicity
# =============================================================================


def test_real_meps_cms_parity_taylor_se_and_monotonicity(tmp_path: pathlib.Path) -> None:
    meps = pd.read_csv(ROOT / "data" / "meps_hc256_2024.csv")
    plans = pd.read_csv(ROOT / "data" / "cms_py2026_benchmark_plans.csv")
    x = meps["TOTEXP24"].to_numpy(dtype=np.float64)
    w = meps["PERWT24F"].to_numpy(dtype=np.float64)
    inc = meps["FAMINC24"].to_numpy(dtype=np.float64)
    st = meps["VARSTR"].to_numpy(dtype=np.int64)
    ps = meps["VARPSU"].to_numpy(dtype=np.int64)
    D = plans["deductible"].to_numpy(dtype=np.float64)
    c = plans["coinsurance"].to_numpy(dtype=np.float64)
    M = plans["moop"].to_numpy(dtype=np.float64)

    inp = pack_input_bin(tmp_path / "real.bin", x, w, inc, D, c, M, B=1000, seed=20261224, stratum=st, psu=ps)
    py = run_python_oracle(x, w, inc, D, c, M, B=1000, seed=20261224, stratum=st, psu=ps)
    taylor = compute_taylor_se(x, w, D, c, M, st, ps)

    outs = {}
    for name, exe in [("arm64", BIN_ARM64), ("neon_c", BIN_NEON_C), ("scalar_c", BIN_SCALAR_C)]:
        outp = tmp_path / f"real_{name}.bin"
        subprocess.run([str(exe), str(inp), str(outp)], check=True, capture_output=True)
        outs[name] = read_output_bin(outp)
        assert outs[name]["cntfrq_hz"] > 0
        assert outs[name]["elapsed_ns"] > 0

    arm = outs["arm64"]
    # Class-A (< 1e-12) parity vs independent Python NumPy/SciPy oracle on BOTH point & bootstrap outputs
    pt_rel_py = float(np.max(np.abs(arm["points_raw"] - py["points_raw"]) / np.maximum(np.abs(py["points_raw"]), 1.0)))
    bt_rel_py = float(np.max(np.abs(arm["boot_raw"] - py["boot_raw"]) / np.maximum(np.abs(py["boot_raw"]), 1.0)))
    assert pt_rel_py < 1e-12, f"Point parity vs Python failed Class A: {pt_rel_py:.3e}"
    assert bt_rel_py < 1e-12, f"Bootstrap parity vs Python failed Class A: {bt_rel_py:.3e}"

    # Machine-epsilon parity vs matched NEON-C
    pt_rel_nc = float(
        np.max(np.abs(arm["points_raw"] - outs["neon_c"]["points_raw"]) / np.maximum(np.abs(outs["neon_c"]["points_raw"]), 1.0))
    )
    bt_rel_nc = float(
        np.max(np.abs(arm["boot_raw"] - outs["neon_c"]["boot_raw"]) / np.maximum(np.abs(outs["neon_c"]["boot_raw"]), 1.0))
    )
    assert pt_rel_nc < 1e-14, f"Point parity vs NEON-C: {pt_rel_nc:.3e}"
    assert bt_rel_nc < 1e-14, f"Bootstrap parity vs NEON-C: {bt_rel_nc:.3e}"

    # Explicit real-data parity assertions for Scalar-C (Astra MINOR #11)
    pt_rel_sc = float(
        np.max(np.abs(arm["points_raw"] - outs["scalar_c"]["points_raw"]) / np.maximum(np.abs(outs["scalar_c"]["points_raw"]), 1.0))
    )
    bt_rel_sc = float(
        np.max(np.abs(arm["boot_raw"] - outs["scalar_c"]["boot_raw"]) / np.maximum(np.abs(outs["scalar_c"]["boot_raw"]), 1.0))
    )
    assert pt_rel_sc < 1e-11, f"Point parity vs Scalar-C: {pt_rel_sc:.3e}"
    assert bt_rel_sc < 1e-12, f"Bootstrap parity vs Scalar-C: {bt_rel_sc:.3e}"

    # Design-based Rao-Wu SE consistency against exact Taylor-linearized SEs (within 5% at B=1,000)
    for p in range(len(plans)):
        if taylor["mean_oop_se"][p] > 0.0:
            rw_oop_se = arm["boot_raw"][p, 3]
            rw_av_se = arm["boot_raw"][p, 0]
            assert abs(rw_oop_se - taylor["mean_oop_se"][p]) / taylor["mean_oop_se"][p] < 0.05
            assert abs(rw_av_se - taylor["av_se"][p]) / taylor["av_se"][p] < 0.05

    # Economic consistency checks across the 8 tiers
    by_tier = {row["tier"]: idx for idx, row in plans.iterrows()}
    av = arm["av"]
    assert av[by_tier["Bronze"]] < av[by_tier["Expanded Bronze"]] < av[by_tier["Silver"]] < av[by_tier["Gold"]] < av[by_tier["Platinum"]]
    assert av[by_tier["Silver"]] < av[by_tier["Silver CSR-73"]] < av[by_tier["Silver CSR-87"]] < av[by_tier["Silver CSR-94"]]

    # Stop-loss liability strictly decreases in attachment point ($45k > $50k > $100k > $250k)
    sl = arm["stoploss"]
    assert np.all(sl[:, 3] > sl[:, 0])
    assert np.all(sl[:, 0] > sl[:, 1])
    assert np.all(sl[:, 1] > sl[:, 2])

    # CARA risk premium strictly increases in gamma on every plan with positive OOP variance
    cara = arm["cara"]
    for p in range(len(plans)):
        if arm["mean_oop"][p] > 0.0:
            assert cara[p, 0] < cara[p, 1] < cara[p, 2] < cara[p, 3]
