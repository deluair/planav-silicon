"""Independent Python/NumPy/SciPy reference oracle and binary protocol packager for planav-silicon.

Implements the exact mathematical specification from first principles using NumPy & SciPy
(`scipy.special.logsumexp`) for independent Class-A (< 1e-12) parity verification against
`dist/planav_arm64`, `build/planav_c`, and `build/planav_c_simd`.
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
HDR_BYTES = 64

# Canonical ACA / employer stop-loss reinsurance corridors (attach a, limit u) in USD:
#   Layer 0: $50k x $200k  ($50k-$250k mid-market specific stop-loss)
#   Layer 1: $100k x $400k ($100k-$500k large-group specific stop-loss)
#   Layer 2: $250k x $750k ($250k-$1M catastrophic corridor)
#   Layer 3: $45k x $205k  ($45k-$250k historic ACA transitional reinsurance corridor)
DEFAULT_STOPLOSS_A = np.array([50_000.0, 100_000.0, 250_000.0, 45_000.0], dtype=np.float64)
DEFAULT_STOPLOSS_U = np.array([200_000.0, 400_000.0, 750_000.0, 205_000.0], dtype=np.float64)
STOPLOSS_LABELS = [
    "$50k xs $200k",
    "$100k xs $400k",
    "$250k xs $750k",
    "$45k xs $205k (ACA)",
]

# Standard health-economics CARA risk-aversion grid (USD^-1; Handel 2013 AER, Cohen & Einav 2007 AER)
DEFAULT_GAMMAS = np.array([1.0e-4, 2.5e-4, 5.0e-4, 1.0e-3], dtype=np.float64)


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
) -> pathlib.Path:
    """Serialize household microdata, plan schedule, stop-loss layers, and CARA grid to `<input.bin>`."""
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

    # Header spec (64 B): magic(Q), ver(I), N(I), P(I), S(I), G(I), B(I), seed(Q), reserved[3](3*Q)
    hdr = struct.pack(
        "<QIIIIIIQQQQ",
        IN_MAGIC,
        1,
        N,
        P,
        S,
        G,
        B,
        seed & 0xFFFFFFFFFFFFFFFF,
        0,
        0,
        0,
    )
    assert len(hdr) == HDR_BYTES
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(hdr)
        for arr in (x, w, inc, D, c, M, a, u, gamma):
            f.write(arr.tobytes())
    return path


def read_output_bin(path: pathlib.Path) -> dict[str, Any]:
    """Parse binary output `<output.bin>` produced by ARM64, NEON-C, or Scalar-C."""
    raw = path.read_bytes()
    assert len(raw) >= HDR_BYTES, f"Output file too short: {len(raw)} B"
    magic, ver, N, P, S, G, B, ticks, freq, elapsed_ns, res = struct.unpack("<QIIIIIIQQQQ", raw[:HDR_BYTES])
    assert magic == OUT_MAGIC, f"Bad output magic: {hex(magic)}"
    assert ver == 1, f"Bad output version: {ver}"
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


def _splitmix64_counts_vec(N: int, B: int, seed: int) -> np.ndarray:
    """Exact 64-bit SplitMix64 replicate count matrix (B, N) matching ARM64 & C bit-for-bit."""
    mask64 = 0xFFFFFFFFFFFFFFFF
    c1 = 0x9E3779B97F4A7C15
    c2 = 0xBF58476D1CE4E5B9
    c3 = 0x94D049BB133111EB

    # Vectorized SplitMix64 in uint64 arithmetic (exact modular 2^64 arithmetic in NumPy!)
    total = B * N
    steps = np.arange(1, total + 1, dtype=np.uint64)
    z = (np.uint64(seed & mask64) + steps * np.uint64(c1))
    z = (z ^ (z >> np.uint64(30))) * np.uint64(c2)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(c3)
    z = z ^ (z >> np.uint64(31))
    idx = (z % np.uint64(N)).reshape(B, N)

    counts = np.zeros((B, N), dtype=np.float64)
    for b in range(B):
        counts[b] = np.bincount(idx[b], minlength=N)
    return counts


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

    # Sort by ascending x (only if not already sorted)
    if N > 1 and np.any(x[1:] < x[:-1]):
        order = np.argsort(x, kind="mergesort")
        x = x[order]
        w = w[order]
        inc = inc[order]

    W_tot = float(np.sum(w))
    X_tot = float(np.sum(w * x))
    inc_pos = inc > 0.0
    W_inc_pos = float(np.sum(w[inc_pos]))
    thresh = np.where(inc_pos, 0.10 * inc, 1e300)
    w_inc = np.where(inc_pos, w, 0.0)

    cum_w = np.cumsum(w)
    i90 = int(min(np.searchsorted(cum_w, 0.90 * W_tot, side="left"), N - 1))
    i95 = int(min(np.searchsorted(cum_w, 0.95 * W_tot, side="left"), N - 1))
    i99 = int(min(np.searchsorted(cum_w, 0.99 * W_tot, side="left"), N - 1))
    W_at_i95 = float(cum_w[i95])

    pt_stride = 7 + S + G
    pts = np.zeros((P, pt_stride), dtype=np.float64)

    if B > 0:
        counts = _splitmix64_counts_vec(N, B, seed)
        wb = counts * w[None, :]  # (B, N)
        W_tot_b = wb.sum(axis=1)  # (B,)
        X_tot_b = wb @ x          # (B,)
        bt_stride = 3 * (2 + G)
        boot = np.zeros((P, bt_stride), dtype=np.float64)
    else:
        wb = None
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

        # Independent SciPy logsumexp for CARA certainty-equivalent risk premium
        for g in range(G):
            lse = float(logsumexp(gamma[g] * oop, b=w)) - np.log(W_tot)
            pts[p, 7 + S + g] = lse / gamma[g] - moop_p

        if B > 0:
            assert wb is not None and W_tot_b is not None and X_tot_b is not None and boot is not None
            av_b = (wb @ pay) / X_tot_b
            moop_b = (wb @ oop) / W_tot_b
            metrics = [av_b, moop_b]
            m_p = float(oop[N - 1])
            for g in range(G):
                e_vec = np.exp(gamma[g] * (oop - m_p))
                s_b = (wb @ e_vec) / W_tot_b
                cara_b = m_p + np.log(s_b) / gamma[g] - moop_b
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
