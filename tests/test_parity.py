"""Strict mathematical parity, deterministic exit-code safety, aliasing protection,
unsorted-input handling, and empirical health-economics consistency tests for planav-silicon.
"""

from __future__ import annotations

import hashlib
import math
import pathlib
import struct
import subprocess

import numpy as np
import pandas as pd
import pytest

from silicon.oracle import (
    DEFAULT_GAMMAS,
    DEFAULT_STOPLOSS_A,
    DEFAULT_STOPLOSS_U,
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
# 1. Exact Deterministic Exit-Code & Safety Tests Across ALL 3 Native Binaries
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
def test_exit_3_corrupt_header_and_truncated_payload(exe: pathlib.Path, tmp_path: pathlib.Path) -> None:
    valid = _make_small_valid_bin(tmp_path / "valid.bin")
    raw = bytearray(valid.read_bytes())

    cases = []
    # Bad magic
    b = bytearray(raw)
    b[0] ^= 0xFF
    cases.append(("bad_magic", bytes(b)))
    # Bad version
    b = bytearray(raw)
    struct.pack_into("<I", b, 8, 2)
    cases.append(("bad_ver", bytes(b)))
    # Non-zero reserved
    b = bytearray(raw)
    struct.pack_into("<Q", b, 40, 1)
    cases.append(("bad_res", bytes(b)))
    # N == 0, P == 0, S == 0, S == 9, G == 0, G == 5
    for off, val, name in [
        (12, 0, "n0"),
        (16, 0, "p0"),
        (20, 0, "s0"),
        (20, 9, "s9"),
        (24, 0, "g0"),
        (24, 5, "g5"),
    ]:
        b = bytearray(raw)
        struct.pack_into("<I", b, off, val)
        cases.append((name, bytes(b)))
    # Truncated payload
    cases.append(("truncated", bytes(raw[:-8])))
    # Trailing garbage
    cases.append(("trailing", bytes(raw) + b"\x00" * 8))

    for name, payload in cases:
        inp = tmp_path / f"bad_{name}.bin"
        inp.write_bytes(payload)
        r = subprocess.run([str(exe), str(inp), str(tmp_path / f"o_{name}.bin")], capture_output=True, check=False)
        assert r.returncode == 3, f"{exe.name} case={name}: expected rc=3, got {r.returncode}"


@pytest.mark.parametrize("exe", ALL_BINS)
def test_exit_4_input_output_aliasing_path_and_symlink(exe: pathlib.Path, tmp_path: pathlib.Path) -> None:
    inp = _make_small_valid_bin(tmp_path / "in.bin")
    orig_sha = hashlib.sha256(inp.read_bytes()).hexdigest()

    # Exact same path
    r_same = subprocess.run([str(exe), str(inp), str(inp)], capture_output=True, check=False)
    assert r_same.returncode == 4
    assert hashlib.sha256(inp.read_bytes()).hexdigest() == orig_sha

    # Different path string resolving to same (st_dev, st_ino) via symlink
    sym = tmp_path / "alias_link.bin"
    sym.symlink_to(inp)
    r_sym = subprocess.run([str(exe), str(inp), str(sym)], capture_output=True, check=False)
    assert r_sym.returncode == 4
    assert hashlib.sha256(inp.read_bytes()).hexdigest() == orig_sha


@pytest.mark.parametrize("exe", ALL_BINS)
def test_exit_7_nan_inf_and_domain_guards(exe: pathlib.Path, tmp_path: pathlib.Path) -> None:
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
        ("a_neg", {"a": np.array([-10.0, 100.0]) , "u": np.array([100.0, 200.0])}),
        ("gamma_zero", {"gamma": np.array([0.0, 1e-4])}),
        ("gamma_huge", {"gamma": np.array([0.1, 1e-4])}),  # 0.1 * 9000 = 900 > 600 guard
        ("all_x_zero", {"x": np.zeros(5)}),
    ]
    for name, ov in bad_cases:
        inp = _make_small_valid_bin(tmp_path / f"dom_{name}.bin", **ov)
        r = subprocess.run([str(exe), str(inp), str(tmp_path / f"o_{name}.bin")], capture_output=True, check=False)
        assert r.returncode == 7, f"{exe.name} case={name}: expected rc=7, got {r.returncode}"


# =============================================================================
# 2. Edge Cases: Unsorted Input, Odd N=1/N=3, S=6 (>4), G=1/G=3, B=1/B=5, All inc<=0
# =============================================================================


def test_unsorted_input_and_edge_dimensions(tmp_path: pathlib.Path) -> None:
    rng = np.random.default_rng(42)
    # Test unsorted N=17, P=3, S=6 (>4 extra stop-loss loop), G=3 (odd ln_2d pair), B=5 (non-mult of 4)
    N = 17
    x = rng.exponential(scale=12000.0, size=N)
    w = rng.uniform(500.0, 5000.0, size=N)
    inc = rng.uniform(-10000.0, 120000.0, size=N)
    D = np.array([0.0, 2500.0, 8000.0])
    c = np.array([0.2, 0.3, 0.5])
    M = np.array([3000.0, 7500.0, 10000.0])
    a = np.array([1000.0, 5000.0, 10000.0, 25000.0, 50000.0, 100000.0])
    u = np.array([4000.0, 10000.0, 20000.0, 50000.0, 100000.0, 200000.0])
    gamma = np.array([1e-4, 4e-4, 9e-4])

    inp = pack_input_bin(tmp_path / "edge.bin", x, w, inc, D, c, M, a=a, u=u, gamma=gamma, B=5, seed=777)
    py = run_python_oracle(x, w, inc, D, c, M, a=a, u=u, gamma=gamma, B=5, seed=777)

    for exe in (BIN_ARM64, BIN_NEON_C, BIN_SCALAR_C):
        outp = tmp_path / f"edge_{exe.name}.bin"
        r = subprocess.run([str(exe), str(inp), str(outp)], capture_output=True, text=True, check=True)
        assert "planav_ok" in r.stdout
        res = read_output_bin(outp)
        pt_rel = float(np.max(np.abs(res["points_raw"] - py["points_raw"]) / np.maximum(np.abs(py["points_raw"]), 1.0)))
        bt_rel = float(np.max(np.abs(res["boot_raw"] - py["boot_raw"]) / np.maximum(np.abs(py["boot_raw"]), 1.0)))
        assert pt_rel < 1e-12, f"{exe.name} edge point rel err {pt_rel}"
        assert bt_rel < 1e-11, f"{exe.name} edge boot rel err {bt_rel}"

    # Minimal N=1, G=1, B=1, all inc <= 0 (catastrophic must be 0.0, SE must be 0.0)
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
    out1 = tmp_path / "n1_arm64.bin"
    subprocess.run([str(BIN_ARM64), str(inp1), str(out1)], check=True, capture_output=True)
    res1 = read_output_bin(out1)
    assert res1["catastrophic"][0] == 0.0
    assert res1["mean_oop"][0] == pytest.approx(1800.0, rel=1e-15)
    assert res1["av"][0] == pytest.approx(3200.0 / 5000.0, rel=1e-15)
    assert res1["boot_raw"][0, 0] == 0.0  # SE == 0 when B == 1


# =============================================================================
# 3. Full Real-Data Class-A Parity (AHRQ MEPS HC-256 2024 + CMS PY2026 Plans)
# =============================================================================


def test_real_meps_cms_parity_and_economic_monotonicity(tmp_path: pathlib.Path) -> None:
    meps = pd.read_csv(ROOT / "data" / "meps_hc256_2024.csv")
    plans = pd.read_csv(ROOT / "data" / "cms_py2026_benchmark_plans.csv")
    x = meps["TOTEXP24"].to_numpy(dtype=np.float64)
    w = meps["PERWT24F"].to_numpy(dtype=np.float64)
    inc = meps["FAMINC24"].to_numpy(dtype=np.float64)
    D = plans["deductible"].to_numpy(dtype=np.float64)
    c = plans["coinsurance"].to_numpy(dtype=np.float64)
    M = plans["moop"].to_numpy(dtype=np.float64)

    inp = pack_input_bin(tmp_path / "real.bin", x, w, inc, D, c, M, B=200, seed=20261224)
    py = run_python_oracle(x, w, inc, D, c, M, B=200, seed=20261224)

    outs = {}
    for name, exe in [("arm64", BIN_ARM64), ("neon_c", BIN_NEON_C), ("scalar_c", BIN_SCALAR_C)]:
        outp = tmp_path / f"real_{name}.bin"
        subprocess.run([str(exe), str(inp), str(outp)], check=True, capture_output=True)
        outs[name] = read_output_bin(outp)
        assert outs[name]["cntfrq_hz"] > 0
        assert outs[name]["elapsed_ns"] > 0

    arm = outs["arm64"]
    # Class-A (< 1e-12) parity vs independent Python NumPy/SciPy logsumexp oracle on all point metrics
    pt_rel_py = float(np.max(np.abs(arm["points_raw"] - py["points_raw"]) / np.maximum(np.abs(py["points_raw"]), 1.0)))
    bt_rel_py = float(np.max(np.abs(arm["boot_raw"] - py["boot_raw"]) / np.maximum(np.abs(py["boot_raw"]), 1.0)))
    assert pt_rel_py < 1e-12, f"Point parity vs Python failed Class A: {pt_rel_py:.3e}"
    assert bt_rel_py < 1e-11, f"Bootstrap parity vs Python failed: {bt_rel_py:.3e}"

    # Machine-epsilon parity vs matched NEON-C
    pt_rel_nc = float(
        np.max(np.abs(arm["points_raw"] - outs["neon_c"]["points_raw"]) / np.maximum(np.abs(outs["neon_c"]["points_raw"]), 1.0))
    )
    bt_rel_nc = float(
        np.max(np.abs(arm["boot_raw"] - outs["neon_c"]["boot_raw"]) / np.maximum(np.abs(outs["neon_c"]["boot_raw"]), 1.0))
    )
    assert pt_rel_nc < 1e-14, f"Point parity vs NEON-C: {pt_rel_nc:.3e}"
    assert bt_rel_nc < 1e-14, f"Bootstrap parity vs NEON-C: {bt_rel_nc:.3e}"

    # Economic consistency checks across the 8 tiers (Bronze, ExpBronze, Silver, CSR73, CSR87, CSR94, Gold, Platinum)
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
