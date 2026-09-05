# tools/audit_common.py
"""
Shared statistics + figure style for the Simulator Identifiability Audit.

Extracted verbatim from tools/caeai_analysis.py so that the public release
(ClassNetBench + audit tools) does not depend on the in-vivo CaEAI analysis
module. caeai_analysis.py re-exports these names for backward compatibility.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# site labels used by the stratified tests ("class" column)
CLASSES = ["A", "B", "C", "D"]

# ---- palette (colorblind-validated, light mode) ----
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
       "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
GRAY = "#898781"
GRID = "#e1e0d9"
INK = "#0b0b0b"
INK2 = "#52514e"

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 300,
    "font.family": "sans-serif", "font.size": 9,
    "axes.edgecolor": "#c3c2b7", "axes.linewidth": 0.8,
    "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "legend.frameon": False,
})

N_BOOT = 10_000
N_PERM = 10_000


# ---------- statistics ----------

def boot_ci(x, rng, n=N_BOOT):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return (np.nan, np.nan)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    means = x[idx].mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def pooled_stat(df, col="sfi5"):
    """Mean over classes of per-class means (balances unequal n per class)."""
    return df.groupby("class")[col].mean().mean()


def strat_perm_test(df_a, df_b, col, rng, n=N_PERM, alternative="two-sided"):
    """Class-stratified permutation test on pooled means (a - b)."""
    obs = pooled_stat(df_a, col) - pooled_stat(df_b, col)
    joined = {c: (df_a[df_a["class"] == c][col].to_numpy(),
                  df_b[df_b["class"] == c][col].to_numpy()) for c in CLASSES}
    diffs = np.empty(n)
    for i in range(n):
        da, db = [], []
        for c in CLASSES:
            xa, xb = joined[c]
            pool = np.concatenate([xa, xb])
            perm = rng.permutation(pool)
            da.append(perm[:len(xa)].mean())
            db.append(perm[len(xa):].mean())
        diffs[i] = np.mean(da) - np.mean(db)
    if alternative == "less":       # a < b
        p = (np.sum(diffs <= obs) + 1) / (n + 1)
    elif alternative == "greater":
        p = (np.sum(diffs >= obs) + 1) / (n + 1)
    else:
        p = (np.sum(np.abs(diffs) >= abs(obs)) + 1) / (n + 1)
    return float(obs), float(p)


def cliffs_delta_by_class(df_a, df_b, col):
    """Cliff's delta within each class, averaged (negative: a < b)."""
    ds = []
    for c in CLASSES:
        xa = df_a[df_a["class"] == c][col].to_numpy()
        xb = df_b[df_b["class"] == c][col].to_numpy()
        if len(xa) == 0 or len(xb) == 0:
            continue
        gt = sum((a > b) for a in xa for b in xb)
        lt = sum((a < b) for a in xa for b in xb)
        ds.append((gt - lt) / (len(xa) * len(xb)))
    return float(np.mean(ds)) if ds else np.nan


def holm(pvals):
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


# ---------- figures ----------

def style_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", visible=False)
