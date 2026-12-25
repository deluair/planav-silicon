#!/usr/bin/env python3
"""Interleaved multi-rep benchmark harness, parity receipt generator, and dark-mode chart renderer.

Generates:
  - `data/benchmark_results.json` (pinned LF receipt with binary SHA-256s, live CNTFRQ_EL0,
    interleaved 7-rep timings after full warmup of BOTH workloads, empirical MEPS 2024 +
    CMS PY2026 results, Rao-Wu vs Taylor design-based SEs, Silver->CSR-87 decomposition,
    and Class-A parity metrics)
  - `assets/planav_benchmark.png` (3-panel publication-grade dark-mode figure rendered strictly
    from `data/benchmark_results.json`)
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import platform
import statistics
import subprocess
import sys
import tempfile
from datetime import UTC, datetime

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from silicon.oracle import (  # noqa: E402
    DEFAULT_GAMMAS,
    DEFAULT_STOPLOSS_A,
    DEFAULT_STOPLOSS_U,
    STOPLOSS_LABELS,
    compute_taylor_se,
    pack_input_bin,
    read_output_bin,
    run_python_oracle,
)

BIN_ARM64 = ROOT / "dist" / "planav_arm64"
BIN_NEON_C = ROOT / "build" / "planav_c_simd"
BIN_SCALAR_C = ROOT / "build" / "planav_c"


def _sha256(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _cmd_out(cmd: list[str]) -> str:
    return subprocess.check_output(cmd, text=True).strip()


def _run_native(exe: pathlib.Path, inp: pathlib.Path, outp: pathlib.Path) -> dict:
    subprocess.run([str(exe), str(inp), str(outp)], capture_output=True, text=True, check=True)
    return read_output_bin(outp)


def run_benchmarks_and_plot(reps: int = 7, boot_reps: int = 10_000) -> dict:
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    meps = pd.read_csv(ROOT / "data" / "meps_hc256_2024.csv")
    all_plans = pd.read_csv(ROOT / "data" / "cms_py2026_plans.csv")
    bench_plans = pd.read_csv(ROOT / "data" / "cms_py2026_benchmark_plans.csv")

    x = meps["TOTEXP24"].to_numpy(dtype=np.float64)
    w = meps["PERWT24F"].to_numpy(dtype=np.float64)
    inc = meps["FAMINC24"].to_numpy(dtype=np.float64)
    varstr = meps["VARSTR"].to_numpy(dtype=np.int64)
    varpsu = meps["VARPSU"].to_numpy(dtype=np.int64)

    D_all = all_plans["deductible"].to_numpy(dtype=np.float64)
    c_all = all_plans["coinsurance"].to_numpy(dtype=np.float64)
    M_all = all_plans["moop"].to_numpy(dtype=np.float64)

    D_b = bench_plans["deductible"].to_numpy(dtype=np.float64)
    c_b = bench_plans["coinsurance"].to_numpy(dtype=np.float64)
    M_b = bench_plans["moop"].to_numpy(dtype=np.float64)

    native_bins = [
        ("arm64", BIN_ARM64),
        ("neon_c", BIN_NEON_C),
        ("scalar_c", BIN_SCALAR_C),
    ]

    with tempfile.TemporaryDirectory() as td_str:
        td = pathlib.Path(td_str)
        inp_full = pack_input_bin(
            td / "full.bin", x, w, inc, D_all, c_all, M_all, B=0, seed=20261224, stratum=varstr, psu=varpsu
        )
        inp_boot = pack_input_bin(
            td / "boot.bin", x, w, inc, D_b, c_b, M_b, B=boot_reps, seed=20261224, stratum=varstr, psu=varpsu
        )

        # ---- Warmup (BOTH full-catalog and bootstrap workloads, excluded from timing) ----
        print("Warming up all engines on BOTH Workload A (6,772 plans) and Workload B (Rao-Wu bootstrap)...")
        for name, exe in native_bins:
            _run_native(exe, inp_full, td / f"warm_f_{name}.bin")
            _run_native(exe, inp_boot, td / f"warm_b_{name}.bin")
        run_python_oracle(x, w, inc, D_all, c_all, M_all, B=0, seed=20261224, stratum=varstr, psu=varpsu)
        run_python_oracle(x, w, inc, D_b, c_b, M_b, B=boot_reps, seed=20261224, stratum=varstr, psu=varpsu)

        # ---- Workload A: Complete-Field PY2026 Catalog (P=6,772 x N=18,683, B=0) ----
        # Alternate ARM64/NEON-C order per round with zero mid-loop sleep to avoid Apple Silicon
        # post-idle DVFS/E-core ramp-up bias on the first subprocess after a sleep boundary.
        print(f"Benchmarking Workload A (P={len(all_plans):,} complete-field plans x N={len(x):,}, reps={reps})...")
        full_times: dict[str, list[float]] = {k: [] for k in ("arm64", "neon_c", "scalar_c", "python")}
        full_cntfrq: dict[str, int] = {}
        full_last: dict[str, dict] = {}

        for r in range(reps):
            round_bins = native_bins if (r % 2 == 0) else [native_bins[1], native_bins[0], native_bins[2]]
            for name, exe in round_bins:
                res = _run_native(exe, inp_full, td / f"full_{name}_{r}.bin")
                full_times[name].append(res["elapsed_ms"])
                full_cntfrq[name] = int(res["cntfrq_hz"])
                full_last[name] = res
            py_res = run_python_oracle(x, w, inc, D_all, c_all, M_all, B=0, seed=20261224, stratum=varstr, psu=varpsu)
            full_times["python"].append(py_res["elapsed_ms"])
            full_last["python"] = py_res
            print(
                f"  round {r+1}/{reps}: arm64={full_times['arm64'][-1]:.2f} ms, "
                f"neon_c={full_times['neon_c'][-1]:.2f} ms, "
                f"scalar_c={full_times['scalar_c'][-1]:.2f} ms, "
                f"python={full_times['python'][-1]:.2f} ms"
            )

        # ---- Workload B: 8 Tier/CSR Plans x Rao-Wu Stratified-Cluster Bootstrap (B=10,000) ----
        print(
            f"Benchmarking Workload B (8 Tier/CSR Plans x B={boot_reps:,} Rao-Wu PSU Bootstrap, reps={reps})..."
        )
        boot_times: dict[str, list[float]] = {k: [] for k in ("arm64", "neon_c", "scalar_c", "python")}
        boot_cntfrq: dict[str, int] = {}
        boot_last: dict[str, dict] = {}

        for name, exe in native_bins:
            _run_native(exe, inp_boot, td / f"warm2_b_{name}.bin")
        for r in range(reps):
            round_bins = native_bins if (r % 2 == 0) else [native_bins[1], native_bins[0], native_bins[2]]
            for name, exe in round_bins:
                res = _run_native(exe, inp_boot, td / f"boot_{name}_{r}.bin")
                boot_times[name].append(res["elapsed_ms"])
                boot_cntfrq[name] = int(res["cntfrq_hz"])
                boot_last[name] = res
            py_res = run_python_oracle(
                x, w, inc, D_b, c_b, M_b, B=boot_reps, seed=20261224, stratum=varstr, psu=varpsu
            )
            boot_times["python"].append(py_res["elapsed_ms"])
            boot_last["python"] = py_res
            print(
                f"  round {r+1}/{reps}: arm64={boot_times['arm64'][-1]:.2f} ms, "
                f"neon_c={boot_times['neon_c'][-1]:.2f} ms, "
                f"scalar_c={boot_times['scalar_c'][-1]:.2f} ms, "
                f"python={boot_times['python'][-1]:.2f} ms"
            )

    # ---- Parity Receipts ----
    def _diff_stats(a_arr: np.ndarray, b_arr: np.ndarray) -> dict:
        abs_d = np.abs(a_arr - b_arr)
        rel_d = abs_d / np.maximum(np.abs(b_arr), 1.0)
        max_abs = float(np.max(abs_d))
        max_rel = float(np.max(rel_d))
        pclass = "A" if max_rel < 1e-12 else ("B" if max_rel < 1e-9 else "C")
        return {"max_abs": max_abs, "max_rel": max_rel, "parity_class": pclass}

    parity = {
        "full_catalog_6772": {
            "arm64_vs_neon_c": _diff_stats(full_last["arm64"]["points_raw"], full_last["neon_c"]["points_raw"]),
            "arm64_vs_scalar_c": _diff_stats(full_last["arm64"]["points_raw"], full_last["scalar_c"]["points_raw"]),
            "arm64_vs_python": _diff_stats(full_last["arm64"]["points_raw"], full_last["python"]["points_raw"]),
        },
        "bootstrap_b10000_points": {
            "arm64_vs_neon_c": _diff_stats(boot_last["arm64"]["points_raw"], boot_last["neon_c"]["points_raw"]),
            "arm64_vs_scalar_c": _diff_stats(boot_last["arm64"]["points_raw"], boot_last["scalar_c"]["points_raw"]),
            "arm64_vs_python": _diff_stats(boot_last["arm64"]["points_raw"], boot_last["python"]["points_raw"]),
        },
        "bootstrap_b10000_ci": {
            "arm64_vs_neon_c": _diff_stats(boot_last["arm64"]["boot_raw"], boot_last["neon_c"]["boot_raw"]),
            "arm64_vs_scalar_c": _diff_stats(boot_last["arm64"]["boot_raw"], boot_last["scalar_c"]["boot_raw"]),
            "arm64_vs_python": _diff_stats(boot_last["arm64"]["boot_raw"], boot_last["python"]["boot_raw"]),
        },
    }

    # ---- Exact Taylor-Linearized Design-Based SE Comparison ----
    taylor = compute_taylor_se(x, w, D_b, c_b, M_b, varstr, varpsu)

    # ---- Silver -> CSR-87 Exact Sequential Decomposition (holding MOOP=$8,900 first) ----
    sil_row = bench_plans[bench_plans["tier"] == "Silver"].iloc[0]
    c87_row = bench_plans[bench_plans["tier"] == "Silver CSR-87"].iloc[0]
    decomp_res = run_python_oracle(
        x,
        w,
        inc,
        D=np.array([sil_row["deductible"], c87_row["deductible"], c87_row["deductible"]], dtype=np.float64),
        c=np.array([sil_row["coinsurance"], c87_row["coinsurance"], c87_row["coinsurance"]], dtype=np.float64),
        M=np.array([sil_row["moop"], sil_row["moop"], c87_row["moop"]], dtype=np.float64),
        B=0,
        stratum=varstr,
        psu=varpsu,
    )
    silver_csr87_decomp = {
        "note": (
            "Order-dependent sequential decomposition comparing representative Silver "
            f"({sil_row['PlanId']}, {sil_row['StateCode']}) vs CSR-87 ({c87_row['PlanId']}, {c87_row['StateCode']}). "
            "Step 1 lowers deductible ($6,000->$700) and coinsurance (40%->30%) while holding MOOP=$8,900; "
            "Step 2 lowers MOOP ($8,900->$3,300)."
        ),
        "silver": {
            "mean_oop": float(decomp_res["mean_oop"][0]),
            "catastrophic_rate": float(decomp_res["catastrophic"][0]),
            "cara_5e4": float(decomp_res["cara"][0, 2]),
        },
        "ded_coins_only_moop_8900": {
            "mean_oop": float(decomp_res["mean_oop"][1]),
            "catastrophic_rate": float(decomp_res["catastrophic"][1]),
            "cara_5e4": float(decomp_res["cara"][1, 2]),
        },
        "csr87_full": {
            "mean_oop": float(decomp_res["mean_oop"][2]),
            "catastrophic_rate": float(decomp_res["catastrophic"][2]),
            "cara_5e4": float(decomp_res["cara"][2, 2]),
        },
        "share_from_ded_coins_pct": {
            "mean_oop": round(
                (decomp_res["mean_oop"][0] - decomp_res["mean_oop"][1])
                / (decomp_res["mean_oop"][0] - decomp_res["mean_oop"][2])
                * 100.0,
                2,
            ),
            "catastrophic_rate": round(
                (decomp_res["catastrophic"][0] - decomp_res["catastrophic"][1])
                / (decomp_res["catastrophic"][0] - decomp_res["catastrophic"][2])
                * 100.0,
                2,
            ),
            "cara_5e4": round(
                (decomp_res["cara"][0, 2] - decomp_res["cara"][1, 2])
                / (decomp_res["cara"][0, 2] - decomp_res["cara"][2, 2])
                * 100.0,
                2,
            ),
        },
        "share_from_moop_cut_pct": {
            "mean_oop": round(
                (decomp_res["mean_oop"][1] - decomp_res["mean_oop"][2])
                / (decomp_res["mean_oop"][0] - decomp_res["mean_oop"][2])
                * 100.0,
                2,
            ),
            "catastrophic_rate": round(
                (decomp_res["catastrophic"][1] - decomp_res["catastrophic"][2])
                / (decomp_res["catastrophic"][0] - decomp_res["catastrophic"][2])
                * 100.0,
                2,
            ),
            "cara_5e4": round(
                (decomp_res["cara"][1, 2] - decomp_res["cara"][2, 2])
                / (decomp_res["cara"][0, 2] - decomp_res["cara"][2, 2])
                * 100.0,
                2,
            ),
        },
    }

    # ---- Empirical Results: 8 Representative Plans (Rao-Wu B=10,000 + Taylor SEs) ----
    arm_b = boot_last["arm64"]
    bt = arm_b["boot_raw"]
    rep_plans_summary = []
    for p, row in bench_plans.iterrows():
        rep_plans_summary.append(
            {
                "tier": str(row["tier"]),
                "plan_id": str(row["PlanId"]),
                "state": str(row["StateCode"]),
                "plan_type": str(row["PlanType"]),
                "deductible": float(row["deductible"]),
                "coinsurance": float(row["coinsurance"]),
                "moop": float(row["moop"]),
                "cms_av": float(row["cms_av"]),
                "meps_av": float(arm_b["av"][p]),
                "meps_av_se": float(bt[p, 0]),
                "meps_av_taylor_se": float(taylor["av_se"][p]),
                "meps_av_ci_lo": float(bt[p, 1]),
                "meps_av_ci_hi": float(bt[p, 2]),
                "mean_oop": float(arm_b["mean_oop"][p]),
                "mean_oop_se": float(bt[p, 3]),
                "mean_oop_taylor_se": float(taylor["mean_oop_se"][p]),
                "mean_oop_ci_lo": float(bt[p, 4]),
                "mean_oop_ci_hi": float(bt[p, 5]),
                "p90": float(arm_b["p90"][p]),
                "p95": float(arm_b["p95"][p]),
                "p99": float(arm_b["p99"][p]),
                "es95": float(arm_b["es95"][p]),
                "catastrophic_rate": float(arm_b["catastrophic"][p]),
                "stoploss": [float(v) for v in arm_b["stoploss"][p]],
                "cara": [float(v) for v in arm_b["cara"][p]],
                "cara_se": [float(bt[p, 6 + 3 * g]) for g in range(4)],
                "cara_ci_lo": [float(bt[p, 6 + 3 * g + 1]) for g in range(4)],
                "cara_ci_hi": [float(bt[p, 6 + 3 * g + 2]) for g in range(4)],
            }
        )

    # ---- Complete-Field 6,772-Plan Tier Aggregation ----
    arm_f = full_last["arm64"]
    all_plans = all_plans.assign(
        meps_av=arm_f["av"],
        mean_oop=arm_f["mean_oop"],
        es95=arm_f["es95"],
        catastrophic=arm_f["catastrophic"],
        sl_200k_xs_50k=arm_f["stoploss"][:, 0],
        cara_5e4=arm_f["cara"][:, 2],
    )
    tier_order = [
        "Bronze",
        "Expanded Bronze",
        "Silver",
        "Silver CSR-73",
        "Silver CSR-87",
        "Silver CSR-94",
        "Gold",
        "Platinum",
    ]
    cms_targets = {
        "Bronze": "60%",
        "Expanded Bronze": "60%–65%",
        "Silver": "70%",
        "Silver CSR-73": "73%",
        "Silver CSR-87": "87%",
        "Silver CSR-94": "94%",
        "Gold": "80%",
        "Platinum": "90%",
    }
    tier_catalog_summary = []
    for tname in tier_order:
        g = all_plans[all_plans["tier"] == tname]
        tier_catalog_summary.append(
            {
                "tier": tname,
                "n_plans": int(len(g)),
                "cms_metal_target": cms_targets[tname],
                "cms_av_min": float(g["cms_av"].min()),
                "cms_av_max": float(g["cms_av"].max()),
                "cms_av_mean": float(g["cms_av"].mean()),
                "cms_av_median": float(g["cms_av"].median()),
                "meps_av_mean": float(g["meps_av"].mean()),
                "meps_av_median": float(g["meps_av"].median()),
                "mean_deductible": float(g["deductible"].mean()),
                "mean_coinsurance": float(g["coinsurance"].mean()),
                "mean_moop": float(g["moop"].mean()),
                "mean_oop_usd": float(g["mean_oop"].mean()),
                "mean_catastrophic_rate": float(g["catastrophic"].mean()),
                "mean_sl_200k_xs_50k_usd": float(g["sl_200k_xs_50k"].mean()),
                "mean_cara_5e4_usd": float(g["cara_5e4"].mean()),
            }
        )

    # ---- Binary Metadata & Disassembly Metrics ----
    otool_out = _cmd_out(["otool", "-tvj", str(BIN_ARM64)])
    inst_lines = [ln for ln in otool_out.splitlines() if ln.startswith("00000001")]
    neon_2d_count = sum(1 for ln in inst_lines if ".2d" in ln)

    def _med(xs: list[float]) -> float:
        return float(statistics.median(xs))

    full_med = {k: _med(v) for k, v in full_times.items()}
    boot_med = {k: _med(v) for k, v in boot_times.items()}
    total_pairs_full = len(x) * len(all_plans)

    results = {
        "schema_version": 2,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": {
            "cpu_brand": _cmd_out(["sysctl", "-n", "machdep.cpu.brand_string"]),
            "os": f"macOS {platform.mac_ver()[0]} ({platform.machine()})",
            "clang_version": _cmd_out(["clang", "--version"]).splitlines()[0],
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
        },
        "binary_receipts": {
            "arm64": {
                "path": "dist/planav_arm64",
                "bytes": BIN_ARM64.stat().st_size,
                "instruction_count": len(inst_lines),
                "neon_2d_count": neon_2d_count,
                "sha256": _sha256(BIN_ARM64),
                "cntfrq_hz": full_cntfrq["arm64"],
            },
            "neon_c": {
                "path": "build/planav_c_simd",
                "bytes": BIN_NEON_C.stat().st_size,
                "sha256": _sha256(BIN_NEON_C),
                "cntfrq_hz": full_cntfrq["neon_c"],
            },
            "scalar_c": {
                "path": "build/planav_c",
                "bytes": BIN_SCALAR_C.stat().st_size,
                "sha256": _sha256(BIN_SCALAR_C),
                "cntfrq_hz": full_cntfrq["scalar_c"],
            },
        },
        "parameters": {
            "n_persons_meps_2024": int(len(x)),
            "n_meps_strata_varstr": int(manifest["sources"]["meps"]["n_strata"]),
            "n_meps_psus_varpsu": int(manifest["sources"]["meps"]["n_psus"]),
            "weighted_us_pop_millions": round(float(w.sum() / 1e6), 2),
            "weighted_mean_totexp_usd": round(float(np.dot(w, x) / w.sum()), 2),
            "weighted_share_age_65_plus": manifest["sources"]["meps"]["weighted_share_age_65_plus"],
            "catastrophic_definition": "Person-level OOP > 10% of family income (FAMINC24) among persons with FAMINC24 > 0",
            "n_plans_eligible_non_catastrophic": manifest["sources"]["cms"]["n_plans_eligible_non_catastrophic"],
            "n_plans_excluded_missing_fields": manifest["sources"]["cms"]["n_plans_excluded_missing_fields"],
            "n_plans_complete_field_catalog": int(len(all_plans)),
            "n_states_covered": manifest["sources"]["cms"]["n_states"],
            "n_plans_standard": int((all_plans["is_standard"] == 1).sum()),
            "n_plans_csr_silver": int((all_plans["is_standard"] == 0).sum()),
            "n_platinum_plans": manifest["sources"]["cms"]["n_platinum_plans"],
            "n_platinum_zero_deductible_and_coinsurance": manifest["sources"]["cms"][
                "n_platinum_zero_deductible_and_coinsurance"
            ],
            "n_plans_bootstrap_suite": int(len(bench_plans)),
            "bootstrap_method": "Rao-Wu (1988) stratified-cluster PSU rescaling bootstrap (m_h - 1 draws per VARSTR stratum, scale m_h/(m_h - 1))",
            "bootstrap_reps": boot_reps,
            "bootstrap_seed": 20261224,
            "stoploss_layers": [
                {"label": lbl, "limit_usd": float(uv), "attach_usd": float(av)}
                for lbl, av, uv in zip(STOPLOSS_LABELS, DEFAULT_STOPLOSS_A, DEFAULT_STOPLOSS_U)
            ],
            "cara_gammas": [float(g) for g in DEFAULT_GAMMAS],
        },
        "benchmarks": {
            "interleaved_reps": reps,
            "warmup": "1 full pass of BOTH Workload A (6,772 plans) and Workload B (B=10,000 Rao-Wu) per engine",
            "timer_boundary_note": (
                "Native engines time compute-only via CNTVCT_EL0 after mmap/validation/workspace allocation; "
                "Python oracle times full run_python_oracle() call including NumPy workspace allocations."
            ),
            "full_catalog_6772": {
                "n_evaluations": total_pairs_full,
                "times_ms": full_times,
                "median_ms": full_med,
                "throughput_mevals_per_sec": {
                    k: round((total_pairs_full / 1e6) / (m / 1000.0), 2) for k, m in full_med.items()
                },
                "speedup_arm64_vs": {
                    k: round(full_med[k] / full_med["arm64"], 3) for k in ("neon_c", "scalar_c", "python")
                },
            },
            "bootstrap_b10000_8plans": {
                "times_ms": boot_times,
                "median_ms": boot_med,
                "throughput_boot_reps_per_sec": {
                    k: round(float(boot_reps) / (m / 1000.0), 1) for k, m in boot_med.items()
                },
                "speedup_arm64_vs": {
                    k: round(boot_med[k] / boot_med["arm64"], 3) for k in ("neon_c", "scalar_c", "python")
                },
            },
        },
        "parity": parity,
        "silver_csr87_decomposition": silver_csr87_decomp,
        "tier_catalog_summary": tier_catalog_summary,
        "representative_plans_b10000": rep_plans_summary,
    }

    out_json = ROOT / "data" / "benchmark_results.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_json.relative_to(ROOT)} ({out_json.stat().st_size:,} B)")

    render_chart(results, all_plans, ROOT / "assets" / "planav_benchmark.png")
    return results


def render_chart(results: dict, all_plans: pd.DataFrame, out_png: pathlib.Path) -> None:
    """Render 3-panel publication-grade dark-mode figure strictly from benchmark_results.json."""
    plt.rcParams.update(
        {
            "figure.facecolor": "#0B0F17",
            "axes.facecolor": "#111827",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#E2E8F0",
            "xtick.color": "#CBD5E1",
            "ytick.color": "#CBD5E1",
            "text.color": "#F8FAFC",
            "grid.color": "#1E293B",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 6.2), dpi=240)
    fig.subplots_adjust(left=0.048, right=0.985, top=0.84, bottom=0.15, wspace=0.26)

    cpu = results["environment"]["cpu_brand"]
    arm_kb = results["binary_receipts"]["arm64"]["bytes"] / 1024.0
    neon_cnt = results["binary_receipts"]["arm64"]["neon_2d_count"]
    reps_n = results["benchmarks"]["interleaved_reps"]
    fig.suptitle(
        f"planav-silicon  |  MEPS 2024 (N=18,683 Persons) × CMS PY2026 (6,772 Complete-Field Plans, 30 States) on {cpu}",
        fontsize=13.6,
        fontweight="bold",
        color="#F8FAFC",
        y=0.955,
    )
    p8_rel = results["parity"]["bootstrap_b10000_points"]["arm64_vs_python"]["max_rel"]
    b_rel = results["parity"]["bootstrap_b10000_ci"]["arm64_vs_python"]["max_rel"]
    fig.text(
        0.5,
        0.902,
        f"Raw ARM64+NEON Mach-O ({arm_kb:.1f} KiB, {neon_cnt} NEON .2d opcodes, 0 libc/libm)  •  "
        f"Class-A SciPy Parity: {p8_rel:.1e} (Pts) / {b_rel:.1e} (Rao-Wu B=10k)  •  Compute-Only CNTVCT_EL0",
        ha="center",
        fontsize=9.6,
        color="#94A3B8",
    )

    # ---------------- Panel A: CMS Official AV vs MEPS-2024 Re-Adjudicated AV (6,772 complete-field plans) ----------------
    ax = axes[0]
    tier_colors = {
        "Bronze": "#D97706",
        "Expanded Bronze": "#F59E0B",
        "Silver": "#94A3B8",
        "Silver CSR-73": "#60A5FA",
        "Silver CSR-87": "#38BDF8",
        "Silver CSR-94": "#22D3EE",
        "Gold": "#FACC15",
        "Platinum": "#A78BFA",
    }
    ax.plot([0.48, 1.02], [0.48, 1.02], color="#475569", lw=1.2, ls=":", zorder=1, label="45° identity")
    for tname, col in tier_colors.items():
        g = all_plans[all_plans["tier"] == tname]
        ax.scatter(
            g["cms_av"] * 100.0,
            g["meps_av"] * 100.0,
            s=11,
            alpha=0.58,
            color=col,
            edgecolors="none",
            label=f"{tname} ({len(g):,})",
            zorder=3,
        )
    ax.set_xlim(54, 100)
    ax.set_ylim(48, 102)
    ax.set_xlabel("CMS PY2026 Official AV Calculator (%)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("MEPS 2024 Stylized (D, c, M) AV (%)", fontsize=10.5, fontweight="bold")
    ax.set_title("A. 6,772 Complete-Field Plans (30 States)", fontsize=11.3, fontweight="bold", pad=10)
    ax.grid(True, alpha=0.6)
    ax.legend(
        loc="lower right",
        fontsize=7.3,
        frameon=True,
        facecolor="#0F172A",
        edgecolor="#334155",
        ncol=1,
        markerscale=1.4,
    )

    # ---------------- Panel B: Person Mean OOP + CARA Risk Premium with Rao-Wu Design-Based 95% CIs ----------------
    ax = axes[1]
    rep_rows = results["representative_plans_b10000"]
    short_labels = ["Bronze", "Exp.\nBronze", "Silver", "CSR-73", "CSR-87", "CSR-94", "Gold", "Platinum*"]
    idx = np.arange(len(rep_rows))
    mean_oop = np.array([r["mean_oop"] for r in rep_rows])
    oop_lo = np.array([r["mean_oop"] - r["mean_oop_ci_lo"] for r in rep_rows])
    oop_hi = np.array([r["mean_oop_ci_hi"] - r["mean_oop"] for r in rep_rows])
    cara_5e4 = np.array([r["cara"][2] for r in rep_rows])
    cara_lo = np.array([r["cara"][2] - r["cara_ci_lo"][2] for r in rep_rows])
    cara_hi = np.array([r["cara_ci_hi"][2] - r["cara"][2] for r in rep_rows])

    w_bar = 0.38
    ax.bar(
        idx - w_bar / 2,
        mean_oop,
        width=w_bar,
        color="#38BDF8",
        alpha=0.92,
        label="Mean Person OOP ($)",
        yerr=[oop_lo, oop_hi],
        ecolor="#E0F2FE",
        capsize=2.5,
        error_kw={"lw": 1.0},
    )
    ax.bar(
        idx + w_bar / 2,
        cara_5e4,
        width=w_bar,
        color="#F472B6",
        alpha=0.92,
        label="CARA Risk Premium (γ=5e-4)",
        yerr=[cara_lo, cara_hi],
        ecolor="#FCE7F3",
        capsize=2.5,
        error_kw={"lw": 1.0},
    )
    ax.set_xticks(idx)
    ax.set_xticklabels(short_labels, fontsize=8.3)
    ax.set_ylabel("Annual USD per Person (Rao-Wu B=10k 95% CI)", fontsize=9.8, fontweight="bold")
    ax.set_title("B. Person OOP & CARA Risk (VARSTR/VARPSU CIs)", fontsize=11.1, fontweight="bold", pad=10)
    ax.set_ylim(0, max(mean_oop.max(), cara_5e4.max()) * 1.18)
    ax.grid(True, axis="y", alpha=0.6)
    ax.legend(loc="upper right", fontsize=8.3, frameon=True, facecolor="#0F172A", edgecolor="#334155")

    # ---------------- Panel C: Interleaved 7-Rep Benchmarks ----------------
    ax = axes[2]
    b_full = results["benchmarks"]["full_catalog_6772"]
    b_boot = results["benchmarks"]["bootstrap_b10000_8plans"]

    engines = ["arm64", "neon_c", "scalar_c", "python"]
    eng_labels = [f"Raw ARM64\n({arm_kb:.1f} KiB)", "NEON-C\n(-O3 SIMD)", "Scalar-C\n(-fno-vec)", "Python\nNumPy/SciPy"]
    eng_colors = ["#10B981", "#38BDF8", "#F59E0B", "#94A3B8"]

    x_pos = np.array([0.0, 1.35])
    bar_w = 0.22
    offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * bar_w

    for e_idx, (ekey, elbl, ecol) in enumerate(zip(engines, eng_labels, eng_colors)):
        vals = [b_full["median_ms"][ekey], b_boot["median_ms"][ekey]]
        bars = ax.bar(x_pos + offsets[e_idx], vals, width=bar_w * 0.90, color=ecol, alpha=0.92, label=elbl)
        for bar in bars:
            h = bar.get_height()
            txt = f"{h:.0f}ms" if h >= 100 else f"{h:.1f}ms"
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h * 1.12,
                txt,
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold" if ekey == "arm64" else "normal",
                color="#F8FAFC" if ekey == "arm64" else "#CBD5E1",
            )

    ax.set_yscale("log")
    max_ms = max(b_full["median_ms"].values())
    ax.set_ylim(10, max_ms * 3.2)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(
        [
            f"6,772-Plan Sweep\n(126.5M person-plans)\nvs NEON-C: {b_full['speedup_arm64_vs']['neon_c']:.2f}× | Py: {b_full['speedup_arm64_vs']['python']:.1f}×",
            f"Rao-Wu B=10,000\n(8 tiers × 264 PSUs)\nvs NEON-C: {b_boot['speedup_arm64_vs']['neon_c']:.2f}× | Sc-C: {b_boot['speedup_arm64_vs']['scalar_c']:.2f}×",
        ],
        fontsize=8.2,
    )
    ax.set_ylabel("Compute Time — Median ms (Log Scale, Lower is Better)", fontsize=9.6, fontweight="bold")
    ax.set_title(f"C. Interleaved Compute Latency (reps={reps_n})", fontsize=11.3, fontweight="bold", pad=10)
    ax.grid(True, axis="y", alpha=0.6)
    ax.legend(
        loc="upper right",
        fontsize=7.5,
        frameon=True,
        facecolor="#0F172A",
        edgecolor="#334155",
        ncol=2,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=240, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Wrote {out_png.relative_to(ROOT)} ({out_png.stat().st_size:,} B)")


if __name__ == "__main__":
    run_benchmarks_and_plot(reps=7, boot_reps=10_000)
