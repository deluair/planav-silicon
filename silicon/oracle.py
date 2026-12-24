"""Independent Python/NumPy/SciPy reference oracle and binary protocol packager for planav-silicon.

Implements the exact mathematical specification from first principles using NumPy & SciPy
(`scipy.special.logsumexp`) for independent Class-A (< 1e-12) parity verification against
`dist/planav_arm64`, `build/planav_c`, and `build/planav_c_simd`.

Survey inference uses the Rao-Wu (1988) rescaling bootstrap for stratified multi-stage
cluster designs (`VARSTR`/`VARPSU`), resampling `m_h - 1` PSUs with replacement within each
stratum `h` and rescaling PSU weights by `m_h / (m_h - 1)` (or `1.0` for singleton strata).
"""

from __future__ import annotations

import pathlib
import struct
import time
from typing import Any

import numpy as np
from scipy.special import logsumexp

IN_MAGIC = 0x3156414E414C5050   # b"PPLANAV1"
OUT_MAGIC = 0x3154554F56414C50  # b"PLAVOUT1"
PROTO_VERSION = 2
HDR_BYTES = 64
CARA_CUMULANT_THRESH = 1.0e-3

# Canonical ACA / employer stop-loss reinsurance corridors ("limit xs attachment") in USD:
#   Layer 0: $200k xs $50k  ($50k-$250k mid-market specific stop-loss)
#   Layer 1: $400k xs $100k ($100k-$500k large-group specific stop-loss)
#   Layer 2: $750k xs $250k ($250k-$1M catastrophic corridor)
#   Layer 3: $205k xs $45k  ($45k-$250k historic ACA transitional reinsurance corridor)
DEFAULT_STOPLOSS_A = np.array([50_000.0, 100_000.0, 250_000.0, 45_000.0], dtype=np.float64)
DEFAULT_STOPLOSS_U = np.array([200_000.0, 400_000.0, 750_000.0, 205_000.0], dtype=np.float64)
STOPLOSS_LABELS = [
    "$200k xs $50k",
    "$400k xs $100k",
    "$750k xs $250k",
    "$205k xs $45k (ACA)",
]

# Standard health-economics CARA risk-aversion grid (USD^-1; Handel 2013 AER, Cohen & Einav 2007 AER)
DEFAULT_GAMMAS = np.array([1.0e-4, 2.5e-4, 5.0e-4, 1.0e-3], dtype=np.float64)


def encode_survey_design(
    stratum: np.ndarray | None,
    psu: np.ndarray | None,
    n_obs: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode `(stratum, psu)` arrays into contiguous `cluster_id[N]` (`0..C-1`) and `stratum_sizes[H]`.

    If `stratum` and `psu` are both `None`, defaults to a single stratum of `N` singleton PSUs
    (`H=1, C=N, cluster_id=0..N-1, stratum_sizes=[N]`).
    """
    if stratum is None and psu is None:
        return np.arange(n_obs, dtype="<u4"), np.array([n_obs], dtype="<u4")
    if stratum is None or psu is None:
        raise ValueError("Both stratum and psu must be provided together (or both None).")
    s_arr = np.asarray(stratum)
    u_arr = np.asarray(psu)
    if len(s_arr) != n_obs or len(u_arr) != n_obs:
        raise ValueError("stratum and psu must match length N.")

    uniq_s = np.unique(s_arr)
    stratum_sizes: list[int] = []
    cluster_id = np.empty(n_obs, dtype="<u4")
    cid = 0
    for s_val in uniq_s:
        mask_s = s_arr == s_val
        uniq_u = np.unique(u_arr[mask_s])
        stratum_sizes.append(len(uniq_u))
        for u_val in uniq_u:
            cluster_id[mask_s & (u_arr == u_val)] = cid
            cid += 1
    return cluster_id, np.asarray(stratum_sizes, dtype="<u4")


def pack_input_bin(
    path: pathlib.Path,
    x: np.ndarray,
    w: np.ndarray,
    inc: np.ndarray,
    D: np.ndarray,
    c: np.ndarray,
    M: np.ndarray,
    a: np.ndarray = DEFAULT_STOPLOSS_A,
    u: np.ndarray = DEFAULT_STOPLOSS_U,
    gamma: np.ndarray = DEFAULT_GAMMAS,
    B: int = 0,
    seed: int = 20261224,
    stratum: np.ndarray | None = None,
    psu: np.ndarray | None = None,
    cluster_id: np.ndarray | None = None,
    stratum_sizes: np.ndarray | None = None,
) -> pathlib.Path:
    """Serialize person-level microdata, survey design, plan schedule, stop-loss layers, and CARA grid."""
    x = np.ascontiguousarray(x, dtype="<f8")
    w = np.ascontiguousarray(w, dtype="<f8")
    inc = np.ascontiguousarray(inc, dtype="<f8")
    D = np.ascontiguousarray(D, dtype="<f8")
    c = np.ascontiguousarray(c, dtype="<f8")
    M = np.ascontiguousarray(M, dtype="<f8")
    a = np.ascontiguousarray(a, dtype="<f8")
    u = np.ascontiguousarray(u, dtype="<f8")
    gamma = np.ascontiguousarray(gamma, dtype="<f8")

    N = len(x)
    P = len(D)
    S = len(a)
    G = len(gamma)
    assert len(w) == N and len(inc) == N
    assert len(c) == P and len(M) == P
    assert len(u) == S

    if cluster_id is None or stratum_sizes is None:
        cid_arr, ss_arr = encode_survey_design(stratum, psu, N)
    else:
        cid_arr = np.ascontiguousarray(cluster_id, dtype="<u4")
        ss_arr = np.ascontiguousarray(stratum_sizes, dtype="<u4")

    H = len(ss_arr)
    C = int(np.sum(ss_arr, dtype=np.uint64))

    # Header spec (64 B):
    #   magic(Q), ver(I)=2, N(I), P(I), S(I), G(I), B(I), seed(Q), H(I), C(I), reserved[2](2*Q)
    hdr = struct.pack(
        "<QIIIIIIQIIQQ",
        IN_MAGIC,
        PROTO_VERSION,
        N,
        P,
        S,
        G,
        B,
        seed & 0xFFFFFFFFFFFFFFFF,
        H,
        C,
        0,
        0,
    )
    assert len(hdr) == HDR_BYTES
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(hdr)
        for arr in (x, w, inc, D, c, M, a, u, gamma, cid_arr, ss_arr):
            f.write(arr.tobytes())
    return path


def read_output_bin(path: pathlib.Path) -> dict[str, Any]:
    """Parse binary output `<output.bin>` produced by ARM64, NEON-C, or Scalar-C."""
    raw = path.read_bytes()
    assert len(raw) >= HDR_BYTES, f"Output file too short: {len(raw)} B"
    magic, ver, N, P, S, G, B, ticks, freq, elapsed_ns, res = struct.unpack("<QIIIIIIQQQQ", raw[:HDR_BYTES])
    assert magic == OUT_MAGIC, f"Bad output magic: {hex(magic)}"
    assert ver == PROTO_VERSION, f"Bad output version: {ver}"
    assert res == 0

    pt_stride = 7 + S + G
    bt_stride = 3 * (2 + G)
    pt_count = P * pt_stride
    bt_count = P * bt_stride if B > 0 else 0
    expected = HDR_BYTES + 8 * (pt_count + bt_count)
    assert len(raw) == expected, f"Output size mismatch: {len(raw)} != {expected}"

    vals = np.frombuffer(raw, dtype="<f8", offset=HDR_BYTES)
    pts = vals[:pt_count].reshape(P, pt_stride).copy()
    boot = vals[pt_count:].reshape(P, bt_stride).copy() if B > 0 else None

    return {
        "N": N,
        "P": P,
        "S": S,
        "G": G,
        "B": B,
        "cntvct_ticks": ticks,
        "cntfrq_hz": freq,
        "elapsed_ns": elapsed_ns,
        "elapsed_ms": elapsed_ns / 1e6,
        "av": pts[:, 0],
        "mean_oop": pts[:, 1],
        "p90": pts[:, 2],
        "p95": pts[:, 3],
        "p99": pts[:, 4],
        "es95": pts[:, 5],
        "catastrophic": pts[:, 6],
        "stoploss": pts[:, 7 : 7 + S],
        "cara": pts[:, 7 + S : 7 + S + G],
        "points_raw": pts,
        "boot_raw": boot,
    }


def _rao_wu_splitmix64_factors(stratum_sizes: np.ndarray, B: int, seed: int) -> np.ndarray:
    """Exact 64-bit SplitMix64 Rao-Wu stratified-cluster PSU rescaling matrix (B, C).

    For each stratum `h` of size `m_h`:
      - If `m_h == 1`: deterministic multiplier `1.0` (0 RNG draws).
      - If `m_h >= 2`: draw `m_h - 1` PSU indices uniformly via SplitMix64 (`z % m_h`) and
        set `f[b, start_h + j] = count[j] * (m_h / (m_h - 1))`.
    Matches ARM64, NEON-C, and Scalar-C bit-for-bit.
    """
    ss = [int(v) for v in stratum_sizes]
    C = sum(ss)
    draws_per_rep = sum(mh - 1 for mh in ss if mh >= 2)
    factors = np.zeros((B, C), dtype=np.float64)

    mask64 = np.uint64(0xFFFFFFFFFFFFFFFF)
    c1 = np.uint64(0x9E3779B97F4A7C15)
    c2 = np.uint64(0xBF58476D1CE4E5B9)
    c3 = np.uint64(0x94D049BB133111EB)

    total_draws = B * draws_per_rep
    if total_draws > 0:
        steps = np.arange(1, total_draws + 1, dtype=np.uint64)
        z = (np.uint64(seed & 0xFFFFFFFFFFFFFFFF) + steps * c1) & mask64
        z = (z ^ (z >> np.uint64(30))) * c2
        z = (z ^ (z >> np.uint64(27))) * c3
        z = (z ^ (z >> np.uint64(31))).reshape(B, draws_per_rep)
    else:
        z = np.empty((B, 0), dtype=np.uint64)

    off = 0
    draw_pos = 0
    for mh in ss:
        if mh == 1:
            factors[:, off] = 1.0
        else:
            n_d = mh - 1
            scale = float(mh) / float(mh - 1)
            idx = (z[:, draw_pos : draw_pos + n_d] % np.uint64(mh)).astype(np.int64)
            # Vectorized count accumulation across all B replicates simultaneously
            cnt = np.zeros((B, mh), dtype=np.int64)
            row_idx = np.arange(B, dtype=np.int64)[:, None]
            np.add.at(cnt, (row_idx, idx), 1)
            factors[:, off : off + mh] = cnt.astype(np.float64) * scale
            draw_pos += n_d
        off += mh
    return factors


def compute_taylor_se(
    x: np.ndarray,
    w: np.ndarray,
    D: np.ndarray,
    c: np.ndarray,
    M: np.ndarray,
    stratum: np.ndarray,
    psu: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute exact design-based Taylor-linearized SEs for AV and Mean OOP across P plans."""
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    D = np.asarray(D, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    M = np.asarray(M, dtype=np.float64)
    cid, ss = encode_survey_design(stratum, psu, len(x))
    C = int(np.sum(ss))
    P = len(D)
    av_se = np.zeros(P, dtype=np.float64)
    oop_se = np.zeros(P, dtype=np.float64)
    W_tot = float(np.sum(w))
    X_tot = float(np.dot(w, x))

    def _ratio_se(y: np.ndarray, z: np.ndarray, Z_hat: float) -> float:
        R = float(np.dot(w, y)) / Z_hat
        e = w * (y - R * z) / Z_hat
        e_c = np.bincount(cid, weights=e, minlength=C)
        var = 0.0
        off = 0
        for mh in ss:
            m_int = int(mh)
            if m_int >= 2:
                vals = e_c[off : off + m_int]
                var += (m_int / (m_int - 1.0)) * float(np.sum((vals - vals.mean()) ** 2))
            off += m_int
        return float(np.sqrt(var))

    ones = np.ones_like(x)
    for p in range(P):
        oop = np.minimum(M[p], np.minimum(x, D[p]) + c[p] * np.maximum(x - D[p], 0.0))
        pay = x - oop
        oop_se[p] = _ratio_se(oop, ones, W_tot)
        av_se[p] = _ratio_se(pay, x, X_tot)
    return {"av_se": av_se, "mean_oop_se": oop_se}


def run_python_oracle(
    x: np.ndarray,
    w: np.ndarray,
    inc: np.ndarray,
    D: np.ndarray,
    c: np.ndarray,
    M: np.ndarray,
    a: np.ndarray = DEFAULT_STOPLOSS_A,
    u: np.ndarray = DEFAULT_STOPLOSS_U,
    gamma: np.ndarray = DEFAULT_GAMMAS,
    B: int = 0,
    seed: int = 20261224,
    stratum: np.ndarray | None = None,
    psu: np.ndarray | None = None,
    cluster_id: np.ndarray | None = None,
    stratum_sizes: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run independent NumPy/SciPy reference oracle matching the exact mathematical spec."""
    t0 = time.perf_counter_ns()

    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    inc = np.asarray(inc, dtype=np.float64)
    D = np.asarray(D, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    M = np.asarray(M, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    gamma = np.asarray(gamma, dtype=np.float64)

    N = len(x)
    P = len(D)
    S = len(a)
    G = len(gamma)

    if cluster_id is None or stratum_sizes is None:
        cid, ss = encode_survey_design(stratum, psu, N)
    else:
        cid = np.asarray(cluster_id, dtype=np.int64)
        ss = np.asarray(stratum_sizes, dtype=np.int64)
    cid = cid.astype(np.int64, copy=False)
    ss = ss.astype(np.int64, copy=False)
    C = int(np.sum(ss))

    # Sort by ascending x (only if not already sorted)
    if N > 1 and np.any(x[1:] < x[:-1]):
        order = np.argsort(x, kind="mergesort")
        x = x[order]
        w = w[order]
        inc = inc[order]
        cid = cid[order]

    # Exact sequential cumulative sum matches ARM64 / NEON-C / Scalar-C reduction order identically
    cum_w = np.cumsum(w)
    W_tot = float(cum_w[-1])
    X_tot = float(np.dot(w, x))
    inc_pos = inc > 0.0
    W_inc_pos = float(np.sum(w[inc_pos]))
    thresh = np.where(inc_pos, 0.10 * inc, 1e300)
    w_inc = np.where(inc_pos, w, 0.0)

    i90 = int(min(np.searchsorted(cum_w, 0.90 * W_tot, side="left"), N - 1))
    i95 = int(min(np.searchsorted(cum_w, 0.95 * W_tot, side="left"), N - 1))
    i99 = int(min(np.searchsorted(cum_w, 0.99 * W_tot, side="left"), N - 1))
    W_at_i95 = float(cum_w[i95])

    pt_stride = 7 + S + G
    pts = np.zeros((P, pt_stride), dtype=np.float64)

    if B > 0:
        factors = _rao_wu_splitmix64_factors(ss, B, seed)  # (B, C)
        w_c = np.bincount(cid, weights=w, minlength=C)
        wx_c = np.bincount(cid, weights=w * x, minlength=C)
        W_tot_b = factors @ w_c  # (B,)
        X_tot_b = factors @ wx_c  # (B,)
        if np.any(~(W_tot_b > 0.0)) or np.any(~(X_tot_b > 0.0)):
            raise ValueError("Zero-expenditure or zero-weight bootstrap replicate encountered.")
        bt_stride = 3 * (2 + G)
        boot = np.zeros((P, bt_stride), dtype=np.float64)
    else:
        factors = None
        W_tot_b = None
        X_tot_b = None
        boot = None

    for p in range(P):
        oop = np.minimum(M[p], np.minimum(x, D[p]) + c[p] * np.maximum(x - D[p], 0.0))
        pay = x - oop

        av_p = float(np.dot(w, pay) / X_tot)
        moop_p = float(np.dot(w, oop) / W_tot)
        p90_p = float(oop[i90])
        p95_p = float(oop[i95])
        p99_p = float(oop[i99])

        tail_sum = (W_at_i95 - 0.95 * W_tot) * oop[i95]
        if i95 + 1 < N:
            tail_sum += float(np.dot(w[i95 + 1 :], oop[i95 + 1 :]))
        es95_p = float(tail_sum / (0.05 * W_tot))
        cat_p = float(np.sum(w_inc[oop > thresh]) / W_inc_pos) if W_inc_pos > 0.0 else 0.0

        pts[p, 0] = av_p
        pts[p, 1] = moop_p
        pts[p, 2] = p90_p
        pts[p, 3] = p95_p
        pts[p, 4] = p99_p
        pts[p, 5] = es95_p
        pts[p, 6] = cat_p

        for s in range(S):
            layer = np.minimum(np.maximum(pay - a[s], 0.0), u[s])
            pts[p, 7 + s] = float(np.dot(w, layer) / W_tot)

        # CARA certainty-equivalent risk premium:
        #   - When gamma * (max_oop - min_oop) < 1e-3: exact 4th-order centered cumulant expansion
        #     (zero cancellation even at gamma = 1e-20; relative error < 3e-13 across all small gamma).
        #   - Otherwise: independent SciPy logsumexp.
        m_p = float(oop[N - 1])
        delta_p = m_p - float(oop[0])
        small_mask = (gamma * delta_p) < CARA_CUMULANT_THRESH
        if np.any(small_mask):
            d_oop = oop - moop_p
            d2 = d_oop * d_oop
            d3 = d2 * d_oop
            d4 = d2 * d2
            mu2 = float(np.dot(w, d2) / W_tot)
            mu3 = float(np.dot(w, d3) / W_tot)
            mu4 = float(np.dot(w, d4) / W_tot)
            k4 = mu4 - 3.0 * mu2 * mu2
        else:
            d_oop = d2 = d3 = d4 = None
            mu2 = mu3 = k4 = 0.0

        for g in range(G):
            gg = float(gamma[g])
            if small_mask[g]:
                pts[p, 7 + S + g] = (
                    0.5 * gg * mu2
                    + (1.0 / 6.0) * (gg * gg) * mu3
                    + (1.0 / 24.0) * (gg * gg * gg) * k4
                )
            else:
                lse = float(logsumexp(gg * oop, b=w)) - np.log(W_tot)
                pts[p, 7 + S + g] = lse / gg - moop_p

        if B > 0:
            assert factors is not None and W_tot_b is not None and X_tot_b is not None and boot is not None
            pay_c = np.bincount(cid, weights=w * pay, minlength=C)
            oop_c = np.bincount(cid, weights=w * oop, minlength=C)
            av_b = (factors @ pay_c) / X_tot_b
            moop_b = (factors @ oop_c) / W_tot_b
            metrics = [av_b, moop_b]

            if np.any(small_mask):
                assert d2 is not None and d3 is not None and d4 is not None
                m2_c = np.bincount(cid, weights=w * d2, minlength=C)
                m3_c = np.bincount(cid, weights=w * d3, minlength=C)
                m4_c = np.bincount(cid, weights=w * d4, minlength=C)
                m2_b = (factors @ m2_c) / W_tot_b
                m3_b = (factors @ m3_c) / W_tot_b
                m4_b = (factors @ m4_c) / W_tot_b
                db = moop_b - moop_p
                db2 = db * db
                mu2_b = np.maximum(0.0, m2_b - db2)
                mu3_b = m3_b - 3.0 * m2_b * db + 2.0 * db2 * db
                mu4_b = m4_b - 4.0 * m3_b * db + 6.0 * m2_b * db2 - 3.0 * db2 * db2
                k4_b = mu4_b - 3.0 * mu2_b * mu2_b
            else:
                mu2_b = mu3_b = k4_b = None

            for g in range(G):
                gg = float(gamma[g])
                if small_mask[g]:
                    assert mu2_b is not None and mu3_b is not None and k4_b is not None
                    cara_b = np.where(
                        mu2_b <= 0.0,
                        0.0,
                        0.5 * gg * mu2_b
                        + (1.0 / 6.0) * (gg * gg) * mu3_b
                        + (1.0 / 24.0) * (gg * gg * gg) * k4_b,
                    )
                else:
                    e_vec = np.exp(gg * (oop - m_p))
                    e_c = np.bincount(cid, weights=w * e_vec, minlength=C)
                    s_b = (factors @ e_c) / W_tot_b
                    cara_b = m_p + np.log(s_b) / gg - moop_b
                metrics.append(cara_b)

            for k, arr in enumerate(metrics):
                se = float(np.std(arr, ddof=1)) if B >= 2 else 0.0
                lo, hi = np.quantile(arr, [0.025, 0.975], method="linear")
                boot[p, 3 * k : 3 * k + 3] = [se, float(lo), float(hi)]

    elapsed_ns = time.perf_counter_ns() - t0
    return {
        "N": N,
        "P": P,
        "S": S,
        "G": G,
        "B": B,
        "elapsed_ns": elapsed_ns,
        "elapsed_ms": elapsed_ns / 1e6,
        "av": pts[:, 0],
        "mean_oop": pts[:, 1],
        "p90": pts[:, 2],
        "p95": pts[:, 3],
        "p99": pts[:, 4],
        "es95": pts[:, 5],
        "catastrophic": pts[:, 6],
        "stoploss": pts[:, 7 : 7 + S],
        "cara": pts[:, 7 + S : 7 + S + G],
        "points_raw": pts,
        "boot_raw": boot,
    }
