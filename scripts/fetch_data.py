#!/usr/bin/env python3
"""Primary-source federal health economics data fetcher and SHA-256 verifier.

Primary sources (zero mock/synthetic data):
  1. AHRQ MEPS Full-Year Consolidated Public Use File HC-256 (2024):
     https://meps.ahrq.gov/mepsweb/data_files/pufs/h256/h256dta.zip
  2. CMS Health Insurance Exchange Plan Attributes PUF (PY2026):
     https://download.cms.gov/marketplace-puf/2026/plan-attributes-puf.zip

By default (no flags or `--verify`), this script runs strictly read-only and fails
closed if `data/manifest.json` is missing, empty, or any pinned file fails LF or
SHA-256 verification. Pass `--refresh` to re-download / rebuild derived CSVs.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import pathlib
import re
import sys
import urllib.request
import zipfile
from datetime import UTC, datetime

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MANIFEST_PATH = DATA_DIR / "manifest.json"

MEPS_URL = "https://meps.ahrq.gov/mepsweb/data_files/pufs/h256/h256dta.zip"
CMS_URL = "https://download.cms.gov/marketplace-puf/2026/plan-attributes-puf.zip"

TIER_ORDER = {
    "Bronze": 0,
    "Expanded Bronze": 1,
    "Silver": 2,
    "Silver CSR-73": 3,
    "Silver CSR-87": 4,
    "Silver CSR-94": 5,
    "Gold": 6,
    "Platinum": 7,
}

TEXT_FILES = {
    "data/meps_hc256_2024.csv",
    "data/cms_py2026_plans.csv",
    "data/cms_py2026_benchmark_plans.csv",
}

EXPECTED_MANIFEST_FILES = frozenset(
    {
        "data/raw/h256dta.zip",
        "data/raw/plan-attributes-puf.zip",
        "data/meps_hc256_2024.csv",
        "data/cms_py2026_plans.csv",
        "data/cms_py2026_benchmark_plans.csv",
    }
)


def sha256_file(path: pathlib.Path) -> tuple[str, int]:
    raw = path.read_bytes()
    return hashlib.sha256(raw).hexdigest(), len(raw)


def _parse_usd(val: object) -> float:
    if pd.isna(val):
        return float("nan")
    m = re.search(r"\$([0-9,]+(?:\.[0-9]+)?)", str(val))
    return float(m.group(1).replace(",", "")) if m else float("nan")


def _parse_pct(val: object) -> float:
    if pd.isna(val):
        return float("nan")
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*%", str(val))
    return float(m.group(1)) / 100.0 if m else float("nan")


def _download(url: str, dst: pathlib.Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "planav-silicon/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        dst.write_bytes(resp.read())


def verify_manifest() -> int:
    if not MANIFEST_PATH.is_file():
        print(f"FAIL: missing manifest {MANIFEST_PATH}", file=sys.stderr)
        return 1
    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"FAIL: corrupt manifest JSON: {exc}", file=sys.stderr)
        return 1
    files = manifest.get("files")
    if not isinstance(files, dict) or set(files.keys()) != EXPECTED_MANIFEST_FILES:
        got_keys = sorted(files.keys()) if isinstance(files, dict) else []
        print(
            f"FAIL: manifest 'files' keys {got_keys} do not match exact required set "
            f"{sorted(EXPECTED_MANIFEST_FILES)}",
            file=sys.stderr,
        )
        return 1
    for rel in sorted(EXPECTED_MANIFEST_FILES):
        meta = files[rel]
        if not isinstance(meta, dict):
            print(f"FAIL: invalid metadata for {rel}", file=sys.stderr)
            return 1
        p = ROOT / rel
        if not p.is_file():
            print(f"FAIL: missing pinned file {rel}", file=sys.stderr)
            return 1
        raw = p.read_bytes()
        if rel in TEXT_FILES and b"\r" in raw:
            print(f"FAIL: non-LF line ending detected in {rel}", file=sys.stderr)
            return 1
        got_sha = hashlib.sha256(raw).hexdigest()
        got_sz = len(raw)
        if got_sha != meta.get("sha256") or got_sz != meta.get("bytes"):
            print(
                f"FAIL: {rel} mismatch (bytes {got_sz} vs {meta.get('bytes')}, "
                f"sha256 {got_sha} vs {meta.get('sha256')})",
                file=sys.stderr,
            )
            return 1
        print(f"  OK {rel}: {got_sz:,} B sha256={got_sha[:16]}...")
    print(f"PASS: verified {len(files)} pinned primary-source & derived files.")
    return 0


def refresh_data(reuse_local_raw: pathlib.Path | None = None) -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    meps_zip = RAW_DIR / "h256dta.zip"
    cms_zip = RAW_DIR / "plan-attributes-puf.zip"

    if reuse_local_raw is not None:
        src_meps = reuse_local_raw / "h256dta.zip"
        src_cms = reuse_local_raw / "plan-attributes-puf.zip"
        if src_meps.is_file() and not meps_zip.is_file():
            meps_zip.write_bytes(src_meps.read_bytes())
        if src_cms.is_file() and not cms_zip.is_file():
            cms_zip.write_bytes(src_cms.read_bytes())

    prev_raw_hashes: dict[str, str] = {}
    if MANIFEST_PATH.is_file():
        try:
            old_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            for rel in ("data/raw/h256dta.zip", "data/raw/plan-attributes-puf.zip"):
                old_sha = old_manifest.get("files", {}).get(rel, {}).get("sha256")
                if isinstance(old_sha, str):
                    prev_raw_hashes[rel] = old_sha
        except Exception:
            pass

    if not meps_zip.is_file():
        print(f"Downloading AHRQ MEPS HC-256 (2024) from {MEPS_URL} ...")
        _download(MEPS_URL, meps_zip)
    if not cms_zip.is_file():
        print(f"Downloading CMS PY2026 Plan Attributes PUF from {CMS_URL} ...")
        _download(CMS_URL, cms_zip)

    for rel, path in (("data/raw/h256dta.zip", meps_zip), ("data/raw/plan-attributes-puf.zip", cms_zip)):
        cur_sha, _ = sha256_file(path)
        if rel in prev_raw_hashes:
            if cur_sha == prev_raw_hashes[rel]:
                print(f"  RAW CHECK {rel}: unchanged ({cur_sha[:16]}...)")
            else:
                print(
                    f"  WARNING {rel}: upstream hash CHANGED from {prev_raw_hashes[rel][:16]}... "
                    f"to {cur_sha[:16]}...",
                    file=sys.stderr,
                )

    # 1. Extract clean AHRQ MEPS 2024 person-level expenditure, income & survey-design file
    with zipfile.ZipFile(meps_zip) as zf:
        dta_name = [n for n in zf.namelist() if n.lower().endswith(".dta")][0]
        with zf.open(dta_name) as f:
            meps_raw = pd.read_stata(io.BytesIO(f.read()), convert_categoricals=False)

    keep_meps = [
        "DUPERSID",
        "TOTEXP24",
        "TOTSLF24",
        "PERWT24F",
        "FAMINC24",
        "POVLEV24",
        "INSCOV24",
        "AGELAST",
        "VARSTR",
        "VARPSU",
    ]
    meps = meps_raw[keep_meps].copy()
    meps = meps[meps["PERWT24F"] > 0].copy()
    meps["DUPERSID"] = meps["DUPERSID"].astype(str).str.strip()
    meps["TOTEXP24"] = meps["TOTEXP24"].astype(np.float64)
    meps["TOTSLF24"] = meps["TOTSLF24"].astype(np.float64)
    meps["PERWT24F"] = meps["PERWT24F"].astype(np.float64)
    meps["FAMINC24"] = meps["FAMINC24"].astype(np.float64)
    meps["POVLEV24"] = meps["POVLEV24"].astype(np.float64)
    meps["INSCOV24"] = meps["INSCOV24"].astype(int)
    meps["AGELAST"] = meps["AGELAST"].astype(int)
    assert not meps["VARSTR"].isna().any() and not meps["VARPSU"].isna().any()
    meps["VARSTR"] = meps["VARSTR"].astype(int)
    meps["VARPSU"] = meps["VARPSU"].astype(int)
    assert (meps["VARSTR"] > 0).all() and (meps["VARPSU"] > 0).all()
    assert np.isfinite(meps[["TOTEXP24", "TOTSLF24", "PERWT24F", "FAMINC24", "POVLEV24"]].to_numpy()).all()
    assert (meps["TOTEXP24"] >= 0).all()
    assert (meps["PERWT24F"] > 0).all()

    # Sort deterministically by ascending TOTEXP24 (with DUPERSID tie-breaker)
    meps = meps.sort_values(["TOTEXP24", "DUPERSID"], kind="mergesort").reset_index(drop=True)
    meps_csv = DATA_DIR / "meps_hc256_2024.csv"
    meps.to_csv(meps_csv, index=False, lineterminator="\n", float_format="%.6f")

    # 2. Extract clean CMS PY2026 Individual On-Exchange Medical plans (Standard + CSR 73/87/94)
    with zipfile.ZipFile(cms_zip) as zf:
        csv_name = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
        with zf.open(csv_name) as f:
            cms_raw = pd.read_csv(f, low_memory=False)

    cms = cms_raw[
        (cms_raw["MarketCoverage"] == "Individual") & (cms_raw["DentalOnlyPlan"] == "No")
    ].copy()

    def classify_tier(row: pd.Series) -> str | None:
        csr = str(row["CSRVariationType"])
        metal = str(row["MetalLevel"])
        if re.match(r"^Standard .* On Exchange Plan$", csr):
            if metal in {"Bronze", "Expanded Bronze", "Silver", "Gold", "Platinum"}:
                return metal
            return None
        if csr == "73% AV Level Silver Plan":
            return "Silver CSR-73"
        if csr == "87% AV Level Silver Plan":
            return "Silver CSR-87"
        if csr == "94% AV Level Silver Plan":
            return "Silver CSR-94"
        return None

    cms["tier"] = cms.apply(classify_tier, axis=1)
    cms = cms[cms["tier"].notna()].copy()
    n_plans_eligible = int(len(cms))
    cms["deductible"] = cms["TEHBDedInnTier1Individual"].map(_parse_usd)
    cms["coinsurance"] = cms["TEHBDedInnTier1Coinsurance"].map(_parse_pct)
    cms["moop"] = cms["TEHBInnTier1IndividualMOOP"].map(_parse_usd)
    cms["cms_av"] = pd.to_numeric(cms["AVCalculatorOutputNumber"], errors="coerce")

    cms = cms.dropna(subset=["deductible", "coinsurance", "moop", "cms_av"]).copy()
    cms = cms[
        (cms["deductible"] >= 0.0)
        & (cms["moop"] >= cms["deductible"])
        & (cms["coinsurance"] >= 0.0)
        & (cms["coinsurance"] <= 1.0)
        & (cms["cms_av"] > 0.0)
        & (cms["cms_av"] <= 1.0)
    ].copy()

    cms["is_standard"] = (~cms["tier"].str.startswith("Silver CSR-")).astype(int)
    cms["tier_rank"] = cms["tier"].map(TIER_ORDER)
    cms = cms.sort_values(["tier_rank", "StateCode", "PlanId"], kind="mergesort").reset_index(drop=True)

    keep_cms = [
        "PlanId",
        "StateCode",
        "MetalLevel",
        "CSRVariationType",
        "tier",
        "is_standard",
        "PlanType",
        "deductible",
        "coinsurance",
        "moop",
        "cms_av",
    ]
    cms_out = cms[keep_cms].copy()
    cms_csv = DATA_DIR / "cms_py2026_plans.csv"
    cms_out.to_csv(cms_csv, index=False, lineterminator="\n")

    # 3. Deterministic representative benchmark catalog (8 real CMS PY2026 plans, 1 per tier):
    #    For each of the 8 tiers (Bronze, Expanded Bronze, Silver, CSR-73/87/94, Gold, Platinum),
    #    select the single real CMS plan minimizing standardized L1 distance to the tier's
    #    median (deductible, coinsurance, MOOP, CMS AV) with deterministic PlanId tie-breaking.
    bench_rows = []
    for tier_name in sorted(TIER_ORDER, key=TIER_ORDER.__getitem__):
        g = cms_out[cms_out["tier"] == tier_name].copy()
        med_d = float(g["deductible"].median())
        med_c = float(g["coinsurance"].median())
        med_m = float(g["moop"].median())
        med_av = float(g["cms_av"].median())
        # Standardized L1 distance to tier medians (avoiding /0 when IQR is 0)
        sd_d = max(float(g["deductible"].std(ddof=0)), 1.0)
        sd_c = max(float(g["coinsurance"].std(ddof=0)), 0.01)
        sd_m = max(float(g["moop"].std(ddof=0)), 1.0)
        sd_av = max(float(g["cms_av"].std(ddof=0)), 0.005)
        dist = (
            (g["deductible"] - med_d).abs() / sd_d
            + (g["coinsurance"] - med_c).abs() / sd_c
            + (g["moop"] - med_m).abs() / sd_m
            + (g["cms_av"] - med_av).abs() / sd_av
        )
        g = g.assign(_dist=dist).sort_values(["_dist", "PlanId"], kind="mergesort")
        bench_rows.append(g.iloc[0].drop("_dist"))
    bench_df = pd.DataFrame(bench_rows).reset_index(drop=True)
    bench_csv = DATA_DIR / "cms_py2026_benchmark_plans.csv"
    bench_df.to_csv(bench_csv, index=False, lineterminator="\n")

    # Build immutable SHA-256 manifest
    pinned_rels = [
        "data/raw/h256dta.zip",
        "data/raw/plan-attributes-puf.zip",
        "data/meps_hc256_2024.csv",
        "data/cms_py2026_plans.csv",
        "data/cms_py2026_benchmark_plans.csv",
    ]
    files_meta = {}
    for rel in pinned_rels:
        h, sz = sha256_file(ROOT / rel)
        files_meta[rel] = {"bytes": sz, "sha256": h}

    w_tot = float(meps["PERWT24F"].sum())
    w_mean_exp = float((meps["PERWT24F"] * meps["TOTEXP24"]).sum() / w_tot)
    n_strata = int(meps["VARSTR"].nunique())
    n_psus = int(len(meps.groupby(["VARSTR", "VARPSU"])))
    age65_w_share = float(meps.loc[meps["AGELAST"] >= 65, "PERWT24F"].sum() / w_tot)
    plat_df = cms_out[cms_out["tier"] == "Platinum"]
    n_plat_zero_dc = int(((plat_df["deductible"] == 0.0) & (plat_df["coinsurance"] == 0.0)).sum())
    manifest = {
        "schema_version": 2,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sources": {
            "meps": {
                "name": "AHRQ MEPS 2024 Full-Year Consolidated Public Use File (HC-256)",
                "url": MEPS_URL,
                "n_persons_raw": int(len(meps_raw)),
                "n_persons_positive_weight": int(len(meps)),
                "n_strata": n_strata,
                "n_psus": n_psus,
                "weighted_us_population": round(w_tot, 2),
                "weighted_mean_totexp_usd": round(w_mean_exp, 4),
                "n_positive_family_income": int((meps["FAMINC24"] > 0).sum()),
                "weighted_share_age_65_plus": round(age65_w_share, 6),
            },
            "cms": {
                "name": "CMS Health Insurance Exchange Plan Attributes PUF (PY2026)",
                "url": CMS_URL,
                "n_plans_eligible_non_catastrophic": n_plans_eligible,
                "n_plans_excluded_missing_fields": int(n_plans_eligible - len(cms_out)),
                "n_plans_total": int(len(cms_out)),
                "n_states": int(cms_out["StateCode"].nunique()),
                "n_plans_standard_on_exchange": int((cms_out["is_standard"] == 1).sum()),
                "n_plans_csr_silver": int((cms_out["is_standard"] == 0).sum()),
                "n_platinum_plans": int(len(plat_df)),
                "n_platinum_zero_deductible_and_coinsurance": n_plat_zero_dc,
                "n_benchmark_tier_plans": int(len(bench_df)),
            },
        },
        "files": files_meta,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {MANIFEST_PATH} with {len(files_meta)} pinned files.")
    return verify_manifest()


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify or refresh pinned MEPS HC-256 + CMS PY2026 datasets.")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Read-only SHA-256 & LF verification (default).")
    mode.add_argument("--refresh", action="store_true", help="Download primary sources and rebuild CSVs/manifest.")
    ap.add_argument("--local-raw-dir", type=pathlib.Path, default=None, help="Optional cached raw zip directory.")
    args = ap.parse_args()
    if args.refresh:
        return refresh_data(reuse_local_raw=args.local_raw_dir)
    return verify_manifest()


if __name__ == "__main__":
    raise SystemExit(main())
