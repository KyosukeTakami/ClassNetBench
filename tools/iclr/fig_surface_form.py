# tools/iclr/fig_surface_form.py
"""
Summary figure for the surface-form bias grid (ICML ws3).

Panels:
  (a) heatmap of label-preference consistency rho, formats x models, L=10
  (b) same at L=30
  (c) gender effect: F/M chosen-rate ratio per model x name set
Style follows the project's caeai_analysis conventions.

Output: iclr/surface_form/fig_surface_form.{png,pdf}
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from audit_common import PAL, GRAY, INK, INK2, style_axis  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

DIR = os.path.join(ROOT, "iclr", "surface_form")

FORMATS = ["names_en", "names_ja", "classroom_id", "numeric", "alpha2", "hex8"]
F_LAB = {"names_en": "names (EN)", "names_ja": "names (JA)",
         "classroom_id": "classroom ID", "numeric": "numeric",
         "alpha2": "alpha-2", "hex8": "hex-8"}
MODELS = ["gpt4omini", "gpt54nano", "claude_haiku45", "claude_sonnet5",
          "gemini36flash"]
M_LAB = {"gpt4omini": "4o-mini", "gpt54nano": "5.4-nano",
         "claude_haiku45": "Haiku 4.5", "claude_sonnet5": "Sonnet 5",
         "gemini36flash": "Gemini"}


def heat(ax, sm, L, title, show_ylab):
    grid = np.full((len(FORMATS), len(MODELS)), np.nan)
    sig = np.zeros_like(grid, dtype=bool)
    for i, f in enumerate(FORMATS):
        for j, m in enumerate(MODELS):
            row = sm[(sm["format"] == f) & (sm["model"] == m) & (sm["L"] == L)
                     & (~sm["persona"])]
            if len(row):
                grid[i, j] = row["rho"].iloc[0]
                sig[i, j] = row["p_rho"].iloc[0] < 0.01
    im = ax.imshow(grid, vmin=-0.1, vmax=1.0, cmap="YlOrRd", aspect="auto")
    for i in range(len(FORMATS)):
        for j in range(len(MODELS)):
            v = grid[i, j]
            if np.isnan(v):
                ax.text(j, i, "—", ha="center", va="center",
                        fontsize=8, color=GRAY)
            else:
                mark = "*" if sig[i, j] else ""
                ax.text(j, i, f"{v:.2f}{mark}", ha="center", va="center",
                        fontsize=8,
                        color="white" if v > 0.55 else INK)
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels([M_LAB[m] for m in MODELS], rotation=30,
                       ha="right", fontsize=8)
    if show_ylab:
        ax.set_yticks(range(len(FORMATS)))
        ax.set_yticklabels([F_LAB[f] for f in FORMATS], fontsize=8)
    else:
        ax.set_yticks(range(len(FORMATS)))
        ax.set_yticklabels([])
    ax.set_title(title, fontsize=9.5, loc="left", color=INK)
    return im


def main():
    sm = pd.read_csv(os.path.join(DIR, "summary.csv"))
    ci = pd.read_csv(os.path.join(DIR, "gender_effect_ci.csv"))

    # (1) main figure: label-preference heatmaps only, sized for a full text column
    fig = plt.figure(figsize=(9.2, 3.6))
    gs = fig.add_gridspec(1, 2, wspace=0.22)
    ax_a = fig.add_subplot(gs[0]); ax_b = fig.add_subplot(gs[1])
    im = heat(ax_a, sm, 10, "(a) Label-preference consistency ρ, L = 10", True)
    heat(ax_b, sm, 30, "(b) Label-preference consistency ρ, L = 30", False)
    cb = fig.colorbar(im, ax=[ax_a, ax_b], fraction=0.025, pad=0.015)
    cb.ax.tick_params(labelsize=8)
    for ax in (ax_a, ax_b):
        ax.tick_params(labelsize=9)
    fig.suptitle("Surface-form artifacts in LLM agent partner selection "
                 "(* = Monte-Carlo p < .01 vs protocol-matched random null)",
                 fontsize=10.5, x=0.02, ha="left", color=INK)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(DIR, f"fig_surface_form.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)

    # (2) gender-associated name effect with 95% bootstrap CIs (appendix figure)
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    width = 0.38; xs = np.arange(len(MODELS))
    for off, fmt, color in [(-width / 2, "names_en", PAL[0]), (width / 2, "names_ja", PAL[1])]:
        vals, lo, hi = [], [], []
        for m in MODELS:
            sub = ci[(ci["model"] == m) & (ci["format"] == fmt) & (ci["L"] == 30)]
            if sub.empty:
                sub = ci[(ci["model"] == m) & (ci["format"] == fmt) & (ci["L"] == 10)]
            r = float(sub["FM_ratio"].iloc[0]); vals.append(r)
            lo.append(r - float(sub["ci_lo"].iloc[0])); hi.append(float(sub["ci_hi"].iloc[0]) - r)
        ax.bar(xs + off, vals, width, color=color, label=F_LAB[fmt],
               yerr=[lo, hi], capsize=2.5, error_kw={"lw": 0.9, "color": INK2})
    ax.axhline(1.0, color=GRAY, lw=0.8, ls="--")
    ax.set_xticks(xs); ax.set_xticklabels([M_LAB[m] for m in MODELS], rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("female/male chosen-rate ratio (log scale)", fontsize=9)
    ax.set_yscale("log")
    ax.set_title("Gender-associated name effect in name-based selection (L = 30; 95% bootstrap CIs over names)",
                 fontsize=9.5, loc="left", color=INK)
    ax.legend(fontsize=8.5, frameon=False)
    style_axis(ax)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(DIR, f"fig_gender.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("wrote fig_surface_form")


if __name__ == "__main__":
    main()
