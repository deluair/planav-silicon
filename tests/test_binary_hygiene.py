"""Strict Mach-O binary hygiene, disassembly reg-31/NaN/x18 safety, fail-closed manifest SHA-256,
LF consistency, and zero-personal-path/email/machine leak checks for planav-silicon.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
BIN = ROOT / "dist" / "planav_arm64"

TEXT_EXTS = {".py", ".c", ".h", ".md", ".toml", ".json", ".sh"}
LEAK_RE = re.compile(
    r"/Users/[A-Za-z0-9_.-]+|/Volumes/[A-Za-z0-9_.-]+|@gmail\.com|"
    r"\bdulalm[45]\b|\bmacmini\b|\bagentbox[23]?\b|\$HOME/dotfiles|~/dotfiles"
)


def test_binary_size_and_permissions() -> None:
    assert BIN.exists(), f"Missing binary: {BIN}"
    size = BIN.stat().st_size
    assert 0 < size <= 65536, f"Binary size {size} exceeds 65,536 B limit"
    assert (BIN.stat().st_mode & 0o111) != 0, "Binary is not executable"


def test_zero_external_symbols_nm_u() -> None:
    res = subprocess.run(["nm", "-u", str(BIN)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"nm -u failed: {res.stderr}"
    lines = [
        ln.strip()
        for ln in (res.stdout + "\n" + res.stderr).splitlines()
        if ln.strip() and "no symbols" not in ln.lower()
    ]
    assert len(lines) == 0, f"Found unexpected external symbols: {lines}"


def test_valid_adhoc_codesign() -> None:
    res = subprocess.run(["codesign", "-vvv", str(BIN)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"codesign verification failed: {res.stderr}"


def test_disassembly_neon_reg31_nan_and_x18_safety() -> None:
    dis = subprocess.check_output(["otool", "-tvj", str(BIN)], text=True)
    lines = [ln for ln in dis.splitlines() if ln.startswith("00000001")]
    assert len(lines) >= 500, f"Disassembly unexpectedly short: {len(lines)}"

    bad_undef = [ln for ln in lines if ".long" in ln.lower() or "\tudf\t" in ln.lower()]
    assert len(bad_undef) == 0, f"Undefined/unrecognized opcodes: {bad_undef}"

    neon_2d_lines = [ln for ln in lines if ".2d" in ln]
    assert len(neon_2d_lines) >= 120, f"Expected >= 120 NEON .2d opcodes, got {len(neon_2d_lines)}"
    for req_op in ("fmin.2d", "fmax.2d", "fsub.2d", "fmla.2d", "fcmgt.2d", "shl.2d", "sshr.2d", "scvtf.2d"):
        assert any(req_op in ln for ln in lines), f"Missing required NEON opcode: {req_op}"

    bad_fmaxnm = [ln for ln in lines if "fmaxnm" in ln or "fminnm" in ln]
    assert len(bad_fmaxnm) == 0, f"Forbidden NaN-swallowing fmaxnm/fminnm found: {bad_fmaxnm}"

    reg31_bad = []
    x18_bad = []
    unordered_fp_branch = []
    prev_was_fcmp = False
    for ln in lines:
        low = ln.lower()
        parts = low.split("\t")
        if len(parts) < 3:
            continue
        mnem = parts[2].strip()
        ops = parts[3].strip() if len(parts) > 3 else ""

        if mnem == "mov" and ("xzr" in ops or "wzr" in ops):
            reg31_bad.append(ln)
        if mnem in ("sub", "subs", "add", "adds"):
            op_list = [o.strip() for o in ops.split(",")]
            if len(op_list) >= 3 and op_list[2] in ("sp", "wsp"):
                reg31_bad.append(ln)
        if re.search(r"\b[xw]18\b", ops):
            x18_bad.append(ln)
        if prev_was_fcmp and mnem in ("b.lt", "b.le"):
            unordered_fp_branch.append(ln)
        prev_was_fcmp = mnem == "fcmp"

    assert len(reg31_bad) == 0, f"Illegal reg-31 instructions found: {reg31_bad}"
    assert len(x18_bad) == 0, f"Darwin reserved x18 register used: {x18_bad}"
    assert len(unordered_fp_branch) == 0, f"Unordered b.lt/b.le after fcmp: {unordered_fp_branch}"


def test_pinned_manifest_hashes_and_lf_readonly() -> None:
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "fetch_data.py"), "--verify"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"fetch_data.py --verify failed: {res.stderr}"

    manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["files"]) == 5
    meps_meta = manifest["sources"]["meps"]
    cms_meta = manifest["sources"]["cms"]
    assert meps_meta["n_persons_positive_weight"] == 18683
    assert meps_meta["n_strata"] == 105
    assert meps_meta["n_psus"] == 264
    assert cms_meta["n_plans_eligible_non_catastrophic"] == 8328
    assert cms_meta["n_plans_excluded_missing_fields"] == 1556
    assert cms_meta["n_plans_total"] == 6772
    assert cms_meta["n_states"] == 30
    assert cms_meta["n_platinum_plans"] == 24
    assert cms_meta["n_platinum_zero_deductible_and_coinsurance"] == 22

    for rel_path, meta in manifest["files"].items():
        p = ROOT / rel_path
        assert p.exists(), f"Manifest file missing: {rel_path}"
        raw = p.read_bytes()
        assert len(raw) == meta["bytes"], f"{rel_path}: byte mismatch"
        assert hashlib.sha256(raw).hexdigest() == meta["sha256"], f"{rel_path}: sha256 mismatch"
        if p.suffix in {".csv", ".json"}:
            assert b"\r" not in raw, f"CRLF detected in {rel_path}"


def test_fetch_data_fails_closed_on_corrupt_subset_and_conflicting_flags(tmp_path: pathlib.Path) -> None:
    real_manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    one_key = "data/cms_py2026_benchmark_plans.csv"
    subset_manifest = {"files": {one_key: real_manifest["files"][one_key]}}
    subset_path = tmp_path / "subset_manifest.json"
    subset_path.write_text(json.dumps(subset_manifest), encoding="utf-8")

    code = (
        "import pathlib, sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "import scripts.fetch_data as fd\n"
        f"p = pathlib.Path({str(tmp_path / 'empty_manifest.json')!r})\n"
        "p.write_text('{\"files\": {}}', encoding='utf-8')\n"
        "fd.MANIFEST_PATH = p\n"
        "assert fd.verify_manifest() == 1\n"
        f"fd.MANIFEST_PATH = pathlib.Path({str(subset_path)!r})\n"
        "assert fd.verify_manifest() == 1, 'Subset manifest must fail closed'\n"
        f"fd.MANIFEST_PATH = pathlib.Path({str(tmp_path / 'missing.json')!r})\n"
        "assert fd.verify_manifest() == 1\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"fail-closed check failed: {res.stderr}"

    # Combining --verify and --refresh must be rejected by argparse (mutually exclusive)
    res_cli = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "fetch_data.py"), "--verify", "--refresh"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_cli.returncode != 0, "--verify --refresh must be mutually exclusive"


def test_zero_personal_leaks_and_zero_github_workflows() -> None:
    workflows_dir = ROOT / ".github" / "workflows"
    assert not workflows_dir.exists(), ".github/workflows must not exist (CI is strictly local)"

    leaks: list[str] = []
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT)
        if any(
            part in {".git", ".venv", "__pycache__", "build", ".pytest_cache", ".ruff_cache"}
            for part in rel.parts
        ):
            continue
        if p.suffix not in TEXT_EXTS:
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), start=1):
            m = LEAK_RE.search(line)
            if m:
                if rel.as_posix() == "tests/test_binary_hygiene.py" and ("LEAK_RE" in line or "r\"" in line):
                    continue
                leaks.append(f"{rel}:{lineno}: {m.group(0)}")
    assert len(leaks) == 0, f"Personal path/email/machine leaks detected: {leaks}"
