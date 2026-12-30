#!/usr/bin/env bash
# Keep Python assertions active even when the caller enables optimization.
unset PYTHONOPTIMIZE
# Mandatory 6-Gate Local Verification Pipeline for planav-silicon (100% local, $0 CI spend).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -x "$ROOT/.venv/bin/python" ]]; then
  PY="$ROOT/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY="$(command -v python3)"
else
  echo "ERROR: python3 not found" >&2
  exit 1
fi

echo "=== Gate 1/6: Read-only pinned dataset SHA-256 & LF verification (data/manifest.json) ==="
"$PY" scripts/fetch_data.py --verify

echo ""
echo "=== Gate 2/6: Build raw ARM64+NEON Mach-O binary & verify hygiene ==="
"$PY" silicon/build_planav.py
BIN_BYTES=$(stat -f%z dist/planav_arm64)
if (( BIN_BYTES > 65536 )); then
  echo "FAIL: dist/planav_arm64 is $BIN_BYTES B (> 65536 B)" >&2
  exit 1
fi
# Check nm -u exit code explicitly without masking failure
if ! NM_RAW=$(nm -u dist/planav_arm64 2>&1); then
  echo "FAIL: nm -u returned non-zero exit code: $NM_RAW" >&2
  exit 1
fi
NM_SYMS=$(printf '%s\n' "$NM_RAW" | grep -vi "no symbols" | grep -v '^[[:space:]]*$' || true)
if [[ -n "$NM_SYMS" ]]; then
  echo "FAIL: external symbols found in dist/planav_arm64: $NM_SYMS" >&2
  exit 1
fi
codesign -vvv dist/planav_arm64
NEON_CNT=$(otool -tvj dist/planav_arm64 | grep -c '\.2d')
echo "  OK dist/planav_arm64: ${BIN_BYTES} B, 0 external symbols, codesign valid, ${NEON_CNT} NEON .2d opcodes"

echo ""
echo "=== Gate 3/6: Compile matched Scalar-C (-fno-tree-vectorize) & NEON-Intrinsics C baselines ==="
mkdir -p build
clang -O3 -fno-tree-vectorize -fno-slp-vectorize -mcpu=native -Wall -Wextra -Werror baselines/c/planav_c.c -lm -o build/planav_c
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/planav_c_simd.c -lm -o build/planav_c_simd
echo "  OK build/planav_c & build/planav_c_simd compiled cleanly (-Wall -Wextra -Werror)"

echo ""
echo "=== Gate 4/6: Strict pytest hygiene, safety exit codes (1..7), aliasing, and Class-A parity suite ==="
"$PY" -m pytest -v tests/test_binary_hygiene.py tests/test_parity.py

echo ""
echo "=== Gate 5/6: Verify benchmark receipts, binary SHA-256 match, visual assets, Ruff lint & LF ==="
"$PY" - <<'PY'
import hashlib, json, pathlib

root = pathlib.Path(".")
bench = json.loads((root / "data" / "benchmark_results.json").read_text(encoding="utf-8"))

# Verify built binaries match benchmark_results.json SHA-256 receipts exactly
for key, rel in (
    ("arm64", "dist/planav_arm64"),
    ("neon_c", "build/planav_c_simd"),
    ("scalar_c", "build/planav_c"),
):
    got_sha = hashlib.sha256((root / rel).read_bytes()).hexdigest()
    exp_sha = bench["binary_receipts"][key]["sha256"]
    assert got_sha == exp_sha, f"Binary SHA-256 mismatch for {rel}: built={got_sha} vs json={exp_sha}"

assert bench["parity"]["full_catalog_6772"]["arm64_vs_neon_c"]["parity_class"] == "A"
assert bench["parity"]["full_catalog_6772"]["arm64_vs_python"]["max_rel"] < 1e-10
assert bench["parity"]["bootstrap_b10000_points"]["arm64_vs_python"]["parity_class"] == "A"
assert bench["parity"]["bootstrap_b10000_ci"]["arm64_vs_neon_c"]["parity_class"] == "A"
assert bench["parity"]["bootstrap_b10000_ci"]["arm64_vs_python"]["parity_class"] == "A"
assert bench["binary_receipts"]["arm64"]["cntfrq_hz"] > 0
assert bench["binary_receipts"]["neon_c"]["cntfrq_hz"] > 0
assert bench["binary_receipts"]["scalar_c"]["cntfrq_hz"] > 0

png = root / "assets" / "planav_benchmark.png"
jpg = root / "assets" / "header.jpg"
assert png.exists() and png.stat().st_size > 20_000, "Missing/invalid assets/planav_benchmark.png"
assert jpg.exists() and jpg.stat().st_size > 15_000, "Missing/invalid assets/header.jpg"
for rel in (
    "data/meps_hc256_2024.csv",
    "data/cms_py2026_plans.csv",
    "data/cms_py2026_benchmark_plans.csv",
    "data/manifest.json",
    "data/benchmark_results.json",
):
    raw = (root / rel).read_bytes()
    assert b"\r" not in raw, f"Non-LF line ending detected in {rel}"
print(
    f"  OK benchmark_results.json (dist/build SHA-256 verified) + "
    f"planav_benchmark.png ({png.stat().st_size:,} B) + header.jpg ({jpg.stat().st_size:,} B), all LF clean"
)
PY
if command -v ruff >/dev/null 2>&1; then
  ruff check silicon scripts tests
elif [[ -x "$ROOT/.venv/bin/ruff" ]]; then
  "$ROOT/.venv/bin/ruff" check silicon scripts tests
fi

echo ""
echo "=== Gate 6/6: Zero-spend local CI guard (no .github/workflows) ==="
if [[ -d ".github/workflows" ]]; then
  echo "FAIL: .github/workflows must not exist (CI is strictly local)" >&2
  exit 1
fi
echo "BILLABLE: none"
echo ""
echo "ALL 6 VERIFICATION GATES PASSED."
