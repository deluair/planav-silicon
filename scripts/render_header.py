#!/usr/bin/env python3
"""Render crisp dark-mode editorial repository banner `assets/header.jpg` (zero AI-slop, zero badges)."""

from __future__ import annotations

import pathlib

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]


def render_header(out_jpg: pathlib.Path) -> None:
    fig = plt.figure(figsize=(16.0, 4.8), dpi=150, facecolor="#0B0F17")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="#0B0F17")
    ax.set_xlim(0.0, 16.0)
    ax.set_ylim(0.0, 4.8)
    ax.axis("off")

    # Subtle architectural silicon grid in the background
    for gx in np.linspace(0.5, 15.5, 31):
        ax.plot([gx, gx], [0.2, 4.6], color="#131C2E", lw=0.6, zorder=1)
    for gy in np.linspace(0.4, 4.4, 9):
        ax.plot([0.2, 15.8], [gy, gy], color="#131C2E", lw=0.6, zorder=1)

    # Subtle glowing radial accent behind the right-hand actuarial curves
    yy, xx = np.mgrid[0:4.8:240j, 0:16.0:800j]
    glow1 = np.exp(-((xx - 12.2) ** 2 / 7.5 + (yy - 2.3) ** 2 / 3.2))
    glow2 = np.exp(-((xx - 14.0) ** 2 / 5.0 + (yy - 3.3) ** 2 / 2.2))
    rgba = np.zeros((240, 800, 4), dtype=np.float32)
    rgba[..., 0] = 0.06 * glow1 + 0.96 * 0.14 * glow2
    rgba[..., 1] = 0.72 * 0.16 * glow1 + 0.45 * 0.10 * glow2
    rgba[..., 2] = 0.97 * 0.20 * glow1 + 0.71 * 0.14 * glow2
    rgba[..., 3] = np.clip(0.55 * glow1 + 0.40 * glow2, 0.0, 0.55)
    ax.imshow(rgba, extent=(0.0, 16.0, 0.0, 4.8), origin="lower", aspect="auto", zorder=2)

    # Right-hand panel: Real piecewise-convex ACA cost-sharing schedules OOP(x) across metal tiers
    px0, px1 = 9.45, 15.35
    py0, py1 = 0.78, 4.05
    ax.plot([px0, px1], [py0, py0], color="#334155", lw=1.1, zorder=3)
    ax.plot([px0, px0], [py0, py1], color="#334155", lw=1.1, zorder=3)

    x_grid = np.linspace(0.0, 26000.0, 600)
    schedules = [
        ("Bronze  ($10.6k / 0% / $10.6k)", 10600.0, 0.0, 10600.0, "#F59E0B"),
        ("Silver  ($6.0k / 40% / $8.9k)", 6000.0, 0.4, 8900.0, "#38BDF8"),
        ("Gold    ($2.0k / 25% / $8.2k)", 2000.0, 0.25, 8200.0, "#FACC15"),
        ("CSR-87  ($0.7k / 30% / $3.3k)", 700.0, 0.30, 3300.0, "#10B981"),
        ("CSR-94  ($0.0k / 25% / $2.0k)", 0.0, 0.25, 2000.0, "#F472B6"),
    ]
    for label, D, c, M, col in schedules:
        oop = np.minimum(M, np.minimum(x_grid, D) + c * np.maximum(x_grid - D, 0.0))
        xs = px0 + (x_grid / 26000.0) * (px1 - px0)
        ys = py0 + (oop / 11500.0) * (py1 - py0)
        # Soft outer glow + crisp core line
        ax.plot(xs, ys, color=col, lw=5.5, alpha=0.14, zorder=4)
        ax.plot(xs, ys, color=col, lw=2.1, alpha=0.95, zorder=5)
        ax.text(
            px1 - 0.06,
            ys[-1] + 0.06,
            label.split()[0],
            ha="right",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=col,
            zorder=6,
        )

    ax.text(
        (px0 + px1) / 2.0,
        py0 - 0.26,
        r"Annual Medical Expenditure $x$  (\$0 → \$26,000)",
        ha="center",
        va="top",
        fontsize=8.3,
        color="#64748B",
    )
    ax.text(
        px0 - 0.18,
        (py0 + py1) / 2.0,
        "Household OOP(x)",
        ha="right",
        va="center",
        rotation=90,
        fontsize=8.3,
        color="#64748B",
    )

    # Left-hand typography
    ax.text(
        0.72,
        3.58,
        "RAW APPLE SILICON  •  ARM64 + 128-BIT NEON FP64",
        fontsize=9.2,
        fontweight="bold",
        color="#10B981",
        family="DejaVu Sans Mono",
        zorder=6,
    )
    ax.text(
        0.70,
        2.55,
        "planav-silicon",
        fontsize=44,
        fontweight="bold",
        color="#F8FAFC",
        family="DejaVu Sans",
        zorder=6,
    )
    ax.text(
        0.72,
        1.78,
        "ACA Plan Actuarial Value, Out-of-Pocket Tail Risk,",
        fontsize=14.2,
        color="#CBD5E1",
        zorder=6,
    )
    ax.text(
        0.72,
        1.30,
        "Stop-Loss Reinsurance & CARA Certainty-Equivalent Risk Premium",
        fontsize=14.2,
        color="#94A3B8",
        zorder=6,
    )

    # Bottom technical pill strip (factual architecture only, zero badges)
    pills = [
        ("16.2 KiB Mach-O", "#10B981"),
        ("Zero libc / libm", "#38BDF8"),
        ("AHRQ MEPS 2024", "#A78BFA"),
        ("CMS PY2026 PUF", "#F59E0B"),
    ]
    cx = 0.72
    for txt, col in pills:
        ax.text(
            cx,
            0.58,
            txt,
            fontsize=8.8,
            fontweight="bold",
            color=col,
            family="DejaVu Sans Mono",
            bbox=dict(
                boxstyle="round,pad=0.35,rounding_size=0.18",
                facecolor="#111827",
                edgecolor=col,
                linewidth=0.9,
            ),
            zorder=6,
        )
        cx += len(txt) * 0.118 + 0.48

    tmp_png = out_jpg.with_suffix(".tmp.png")
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(tmp_png, dpi=150, facecolor="#0B0F17")
    plt.close(fig)

    img = Image.open(tmp_png).convert("RGB")
    img.save(out_jpg, format="JPEG", quality=93, optimize=True)
    tmp_png.unlink()
    print(f"Wrote {out_jpg.relative_to(ROOT)} ({img.size[0]}x{img.size[1]}, {out_jpg.stat().st_size:,} B)")


if __name__ == "__main__":
    render_header(ROOT / "assets" / "header.jpg")
