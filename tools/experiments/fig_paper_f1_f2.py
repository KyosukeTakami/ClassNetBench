# tools/experiments/fig_paper_f1_f2.py
"""Paper figures F1 (framework schematic) and F2 (identifiability matrix
with attribution flags) -> experiments/paper/fig_{framework,matrix}.pdf"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from audit_common import PAL, GRAY, INK, INK2  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch  # noqa: E402

OUT = os.path.join(ROOT, "experiments", "paper")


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


def _toy_graph(ax, kind, color, seed=3):
    """Tiny illustrative graph on an inset axis (no data encoded)."""
    import networkx as nx
    rng = np.random.default_rng(seed)
    if kind == "clustered":       # policy: convergent core, a few hubs
        G = nx.Graph(); G.add_nodes_from(range(12))
        core = [0, 1, 2, 3]
        for i in core:
            for j in core:
                if i < j: G.add_edge(i, j)
        for k in range(4, 12):
            G.add_edge(k, core[k % 4]); 
            if k % 3 == 0: G.add_edge(k, (k + 1) % 12)
    elif kind == "random":        # twin: same edge count, no structure
        G = nx.gnm_random_graph(12, 14, seed=seed)
    else:                          # observed: two loose communities
        G = nx.Graph(); G.add_nodes_from(range(12))
        A, B = range(0, 6), range(6, 12)
        for grp in (A, B):
            for i in grp:
                for j in grp:
                    if i < j and rng.random() < 0.55: G.add_edge(i, j)
        G.add_edge(2, 8); G.add_edge(5, 6)
    pos = nx.spring_layout(G, seed=seed, k=0.7)
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color=color, alpha=0.55, width=1.0)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=22, node_color=color, linewidths=0)
    ax.set_xticks([]); ax.set_yticks([]); ax.axis("off")


def f1():
    fig = plt.figure(figsize=(7.2, 3.15))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    GREEN, ORANGE, BLUE, GREY = "#dcecdd", "#fdeadb", "#e8effb", "#efeee8"
    cG, cO, cB = "#2e7d4f", "#c8681f", "#2a78d6"

    # --- column 1: the two inputs -------------------------------------------
    box(ax, 0.005, 0.60, 0.165, 0.30,
        "Agent policy $\\pi$\n(LLM reads the prompt,\nscores the candidates)", GREEN, fontsize=7.4)
    box(ax, 0.005, 0.12, 0.165, 0.30,
        "Random twin $\\rho_A$\n(same score scale, same\nvolumes; identity by chance)", ORANGE, fontsize=7.4)

    # --- column 2: ONE shared architecture box --------------------------------
    box(ax, 0.225, 0.08, 0.20, 0.86, "", BLUE)
    ax.text(0.325, 0.885, "the SAME architecture $A$", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color=INK)
    for y, t in [(0.72, "$I$  information exposure\n(what the agent is shown)"),
                 (0.51, "$C$  choice protocol\n(who acts, how many picks)"),
                 (0.30, "$D$  edge dynamics\n(weights accumulate)")]:
        ax.text(0.325, y, t, ha="center", va="center", fontsize=7.0, color=INK, linespacing=1.3)
    ax.text(0.325, 0.125, "project to common\nedge count $m^{*}$", ha="center", va="center",
            fontsize=6.8, color=INK2, style="italic", linespacing=1.2)

    # --- column 3: the two generated graphs -----------------------------------
    ax.text(0.545, 0.955, "generated network", ha="center", fontsize=7.0, color=INK2)
    for (y0, kind, col, lab) in [(0.56, "clustered", cG, "graph($\\pi$)"),
                                 (0.15, "random", cO, "graph($\\rho_A$)")]:
        ia = fig.add_axes([0.475, y0, 0.14, 0.34]); _toy_graph(ia, kind, col)
        ax.text(0.545, y0 - 0.035, lab, ha="center", va="top", fontsize=7.0, color=INK)

    # --- column 4: the observed network (unchanged) ---------------------------
    box(ax, 0.66, 0.26, 0.135, 0.48, "", GREY)
    ia = fig.add_axes([0.665, 0.34, 0.125, 0.30]); _toy_graph(ia, "observed", GRAY)
    ax.text(0.7275, 0.705, "observed\nnetwork", ha="center", va="center", fontsize=7.0, color=INK, linespacing=1.2)
    ax.text(0.7275, 0.285, "(unchanged)", ha="center", va="center", fontsize=6.4, color=INK2)

    # --- column 5: the three questions ----------------------------------------
    box(ax, 0.835, 0.66, 0.16, 0.28,
        "1  Detectable?\n$\\mathrm{err}(\\pi)\\neq\\mathrm{err}(\\rho_A)$\nelse equivalent /\nundetermined", BLUE, fontsize=6.8)
    box(ax, 0.835, 0.36, 0.16, 0.26,
        "2  Better or worse?\nimproving vs.\ndegrading fidelity", GREEN, fontsize=6.8)
    box(ax, 0.835, 0.04, 0.16, 0.28,
        "3  Whose effect?\nsurvives label\npermutation and\nfollows persons", "#fbe7e5", fontsize=6.8)

    # --- arrows ---------------------------------------------------------------
    arrow(ax, 0.17, 0.75, 0.225, 0.75)          # policy -> A
    arrow(ax, 0.17, 0.27, 0.225, 0.27)          # twin   -> A
    arrow(ax, 0.425, 0.75, 0.475, 0.75)         # A -> graph(pi)
    arrow(ax, 0.425, 0.27, 0.475, 0.27)         # A -> graph(twin)
    arrow(ax, 0.615, 0.72, 0.66, 0.58, text=None)   # graph(pi) -> observed
    arrow(ax, 0.615, 0.28, 0.66, 0.42, text=None)   # graph(twin) -> observed
    ax.text(0.64, 0.685, "$\\mathrm{err}_\\varphi(\\pi)$", ha="center", fontsize=6.8, color=cG)
    ax.text(0.64, 0.30, "$\\mathrm{err}_\\varphi(\\rho_A)$", ha="center", fontsize=6.8, color=cO)
    arrow(ax, 0.795, 0.50, 0.835, 0.50)         # compare -> questions
    ax.text(0.815, 0.545, "compare", ha="center", fontsize=6.4, color=INK2)

    ax.text(0.5, 0.005,
            "Whatever structure the twin produces, the machinery produces on its own.",
            ha="center", va="bottom", fontsize=6.6, color=INK2)
    fig.savefig(os.path.join(OUT, "fig_framework.pdf"), bbox_inches="tight")
    plt.close(fig)


ARCHS = ["T0", "T1", "T2", "T3", "T4", "T5"]
ALAB = {"T0": "T0 minimal", "T1": "T1 +volume", "T2": "T2 +traits",
        "T3": "T3 +memory", "T4": "T4 all", "T5": "T5 backbone"}
COMPS = ["ks_degree", "d_modularity", "d_r_E_deg", "d_clustering",
         "d_assortativity", "d_isolation"]
CLAB = {"ks_degree": "degree\nKS", "d_modularity": "modularity",
        "d_r_E_deg": "coupling\nr(focal,deg)", "d_clustering": "clustering",
        "d_assortativity": "assorta-\ntivity", "d_isolation": "isolation"}
STYLE = {  # code -> (fill, label, text color, bold)
    "0=": ("#f4f3ee", "no effect\n(equivalent)", INK2, False),
    "0?": ("#f4f3ee", "no effect\n(undetermined)", INK2, False),
    "0":  ("#f4f3ee", "no effect", INK2, False),
    "±":  ("#e9e6dc", "effect,\nmixed sign", INK, False),
    "+":  ("#bfe3cf", "improves\nvs twin", INK, True),
    "++": ("#1c7a4a", "improves\nvs twin+ER", "white", True),
    "-":  ("#e34948", "degrades", "white", True),
    "A":  ("#fce3c8", "improves,\nlabel-dep.", INK, True),
    "?":  ("white", "", INK2, False),
}


def _density_col(D):
    """Edge-volume shortfall per architecture (mean over 20 runs) for the LLM
    and its twin: fraction of m_obs missing when a run has fewer distinct
    edges than the observed network (density_shortfall.csv)."""
    import pandas as pd
    sh = pd.read_csv(os.path.join(D, "density_shortfall.csv"))
    out = {}
    for arch in ARCHS:
        a = sh[(sh.arch == arch) & (sh.scorer == "llm")]["shortfall"].mean()
        t = sh[(sh.arch == arch) & (sh.scorer == "twin")]["shortfall"].mean()
        out[arch] = (a, t)
    return out


def _draw(mat, flags, path, title=None, density=None):
    ncol = len(COMPS) + (1 if density else 0)
    off = 1 if density else 0
    fig, ax = plt.subplots(figsize=(6.4 + (1.05 if density else 0), 2.9))
    ax.set_xlim(-0.5, ncol - 0.5); ax.set_ylim(-0.5, len(ARCHS) - 0.5)
    for yi, arch in enumerate(ARCHS):
        y = len(ARCHS) - 1 - yi
        if density:
            a, t = density[arch]
            gap = a - t
            # red: the LLM falls short of the observed edge count by at least
            # 5 points more than its twin (T0/T1 gaps are < 1 point; the
            # smallest flagged gap, T4, is 9.7 points)
            if gap >= 0.05:
                fill, tc, bold = "#e34948", "white", True
            elif a > 0.10:
                fill, tc, bold = "#e9e6dc", INK, False
            else:
                fill, tc, bold = "#f4f3ee", INK2, False
            ax.add_patch(plt.Rectangle((-0.47, y - 0.44), 0.94, 0.88, fc=fill, ec="white", lw=2))
            label = f"LLM \u2212{a:.0%}\ntwin \u2212{t:.0%}"
            ax.text(0, y, label, ha="center", va="center", fontsize=7.3, color=tc,
                    fontweight="bold" if bold else "normal", linespacing=1.1)
        for xi0, comp in enumerate(COMPS):
            xi = xi0 + off
            code = str(mat.loc[arch, comp]) if arch in mat.index else "?"
            fill, label, tc, bold = STYLE.get(code, STYLE["?"])
            ax.add_patch(plt.Rectangle((xi - 0.47, y - 0.44), 0.94, 0.88, fc=fill, ec="white", lw=2))
            flag = flags.get((arch, comp), "") if code in ("+", "++") else ""
            ax.text(xi, y + (0.16 if flag else 0), label, ha="center", va="center",
                    fontsize=7.3, color=tc, fontweight="bold" if bold else "normal", linespacing=1.1)
            if flag:
                ax.text(xi, y - 0.27, f"[{flag}]", ha="center", va="center", fontsize=6.4, color=tc)
    xt = (["distinct ties\nvs. observed"] if density else []) + [CLAB[c] for c in COMPS]
    ax.set_xticks(range(ncol)); ax.set_xticklabels(xt, fontsize=8.4)
    if density:
        ax.axvline(0.5, color="white", lw=4)
        ax.axvline(0.5, color=INK2, lw=0.8, ls=":")
    ax.set_yticks(range(len(ARCHS))); ax.set_yticklabels([ALAB[a] for a in reversed(ARCHS)], fontsize=8.6)
    ax.tick_params(length=0)
    if title:
        ax.set_title(title, fontsize=8, loc="left", color=INK2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def f2():
    import pandas as pd
    D = os.path.join(ROOT, "experiments", "arch_eval")
    # primary: density-matched (common edge count m*)
    mat = pd.read_csv(os.path.join(D, "density_attribution_matrix.csv"), index_col=0)
    fl = pd.read_csv(os.path.join(D, "density_attribution_flags.csv"))
    flags = {(r.arch, r.component): r.flag.replace("perm-robust", "perm.-robust") for r in fl.itertuples()}
    _draw(mat, flags, os.path.join(OUT, "fig_matrix.pdf"), density=_density_col(D))
    # appendix: observed-density projection (pre-audit reading)
    mat0 = pd.read_csv(os.path.join(D, "attribution_matrix.csv"), index_col=0)
    flags0 = {("T3", "d_modularity"): "perm.-robust", ("T2", "d_clustering"): "perm.-robust",
              ("T5", "d_clustering"): "perm.-robust"}
    _draw(mat0, flags0, os.path.join(OUT, "fig_matrix_mobs.pdf"),
          title="Observed-density projection (before matching edge counts)")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    f1(); f2()
    print("wrote fig_framework.pdf, fig_matrix.pdf")
