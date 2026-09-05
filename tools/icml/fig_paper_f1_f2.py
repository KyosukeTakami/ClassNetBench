# tools/icml/fig_paper_f1_f2.py
"""Paper figures F1 (framework schematic) and F2 (identifiability matrix
with attribution flags) -> icml/paper/fig_{framework,matrix}.pdf"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from audit_common import PAL, GRAY, INK, INK2  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch  # noqa: E402

OUT = os.path.join(ROOT, "icml", "paper")


def box(ax, x, y, w, h, text, fc, fontsize=8.3, tc=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012",
                                fc=fc, ec="none"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, color=tc or INK, linespacing=1.35)


def arrow(ax, x0, y0, x1, y1, text=None, color=GRAY, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                 mutation_scale=11, color=color, lw=1.3,
                                 linestyle=ls))
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.035, text, ha="center",
                fontsize=7.2, color=INK2)


def f1():
    fig, ax = plt.subplots(figsize=(6.8, 2.9))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    # architecture block
    box(ax, 0.01, 0.56, 0.26, 0.40,
        "Architecture $A$\n$I$ information exposure\n$C$ choice protocol\n"
        "$D$ edge dynamics", "#e8effb")
    box(ax, 0.01, 0.07, 0.115, 0.30, "policy\n$\\pi$\n(LLM)", "#dcecdd")
    box(ax, 0.155, 0.07, 0.115, 0.30, "twin\n$\\rho_A$\n(random)", "#fdeadb")
    box(ax, 0.36, 0.30, 0.17, 0.42,
        "simulate\n$\\rightarrow$ graph\n(density-\nconditioned)", "#f1f0ea")
    box(ax, 0.60, 0.30, 0.17, 0.42,
        "components $\\Phi$\ndegree, modularity,\ncoupling, clustering,\n"
        "assortativity, isolation", "#f1f0ea", fontsize=7.4)
    box(ax, 0.84, 0.56, 0.15, 0.40,
        "Def.\\,1\npolicy-\nidentifiable?\n$\\pi \\prec \\rho_A$", "#e8effb")
    box(ax, 0.84, 0.05, 0.15, 0.40,
        "Def.\\,2\nsocially\nattributable?\nlabel-perm.\ninvariant", "#fbe7e5",
        fontsize=7.6)
    arrow(ax, 0.125, 0.37, 0.36, 0.47)
    arrow(ax, 0.22, 0.37, 0.37, 0.42)
    arrow(ax, 0.27, 0.70, 0.36, 0.60)
    arrow(ax, 0.53, 0.51, 0.60, 0.51)
    arrow(ax, 0.77, 0.60, 0.84, 0.70)
    arrow(ax, 0.77, 0.42, 0.84, 0.28)
    ax.text(0.5, 0.02, "references: conditional ER (chance) $\\cdot$ "
                       "degree-preserving (diagnostic) $\\cdot$ trait-logit "
                       "(attribute-signal upper reference)",
            ha="center", fontsize=7.2, color=INK2)
    fig.savefig(os.path.join(OUT, "fig_framework.pdf"), bbox_inches="tight")
    plt.close(fig)


CELLS = {  # (arch, comp): (symbol, flag)
    ("T0", "d_modularity"): ("~", ""), ("T1", "d_modularity"): ("~", ""),
    ("T2", "d_modularity"): ("~", ""), ("T3", "d_modularity"): (">", "social"),
    ("T2", "d_clustering"): (">", "social"),
    ("T4", "d_clustering"): ("~", ""),
    ("T5", "d_clustering"): (">", "predom.\nsocial"),
}
ARCHS = ["T0", "T1", "T2", "T3", "T4", "T5"]
ALAB = {"T0": "T0 standard", "T1": "T1 +volume", "T2": "T2 +traits",
        "T3": "T3 +memory", "T4": "T4 all", "T5": "T5 backbone"}
COMPS = ["ks_degree", "d_modularity", "d_r_E_deg", "d_clustering",
         "d_assortativity", "d_isolation"]
CLAB = {"ks_degree": "degree\nKS", "d_modularity": "modularity",
        "d_r_E_deg": "coupling\nr(focal,deg)", "d_clustering": "clustering",
        "d_assortativity": "assorta-\ntivity", "d_isolation": "isolation"}


def f2():
    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    ax.set_xlim(-0.5, len(COMPS) - 0.5); ax.set_ylim(-0.5, len(ARCHS) - 0.5)
    for yi, arch in enumerate(ARCHS):
        y = len(ARCHS) - 1 - yi
        for xi, comp in enumerate(COMPS):
            sym, flag = CELLS.get((arch, comp), ("0", ""))
            color = {"0": "#f4f3ee", "~": "#fce3c8", ">": "#e34948"}[sym]
            ax.add_patch(plt.Rectangle((xi - 0.47, y - 0.44), 0.94, 0.88,
                                       fc=color, ec="white", lw=2))
            label = {"0": "–", "~": "machinery", ">": "identifiable"}[sym]
            tc = "white" if sym == ">" else (INK2 if sym == "0" else INK)
            ax.text(xi, y + (0.14 if flag else 0), label, ha="center",
                    va="center", fontsize=7.6, color=tc,
                    fontweight="bold" if sym == ">" else "normal")
            if flag:
                ax.text(xi, y - 0.21, f"[{flag}]", ha="center", va="center",
                        fontsize=6.4, color="white")
    ax.set_xticks(range(len(COMPS)))
    ax.set_xticklabels([CLAB[c] for c in COMPS], fontsize=7.6)
    ax.set_yticks(range(len(ARCHS)))
    ax.set_yticklabels([ALAB[a] for a in reversed(ARCHS)], fontsize=7.8)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.savefig(os.path.join(OUT, "fig_matrix.pdf"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    f1(); f2()
    print("wrote fig_framework.pdf, fig_matrix.pdf")
