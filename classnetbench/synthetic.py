# classnetbench/synthetic.py
"""
Planted-mechanism synthetic generator for ClassNetBench.

Directed arc log-odds:
  logit P(i->j) = b0 + beta_h * (-mean_k |z_ik - z_jk|)        (homophily)
                + beta_p * z_j0                                 (popularity on trait_0)
                + block_bonus * 1[block_i == block_j]           (community)
plus reciprocity: each sampled arc spawns the reverse arc with prob recip_boost.
b0 is solved by bisection so expected density matches the target.

Ground-truth knobs live in meta -> component-wise mechanism-recovery tests:
  homophily -> clustering/assortativity; popularity -> r(focal, deg) + degree
  spread; blocks -> modularity; recip_boost -> reciprocity.

NOT a realism stand-in (circularity documented in the design doc): a
controlled stress test with known mechanisms.
"""
import numpy as np
import pandas as pd

PRESETS = {
    # name suffix: (beta_h, beta_p, block_bonus, recip_boost)
    "synthetic_null":      (0.0, 0.0, 0.0, 0.0),
    "synthetic_homophily": (2.0, 0.0, 0.0, 0.3),
    "synthetic_popularity": (0.0, 1.5, 0.0, 0.3),
    "synthetic_blocks":    (0.0, 0.0, 2.0, 0.3),
    "synthetic_full":      (1.2, 1.0, 1.2, 0.4),
}


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def generate(n=40, k_traits=4, beta_h=1.2, beta_p=1.0, block_bonus=1.2,
             n_blocks=3, recip_boost=0.4, density=0.12, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, k_traits))
    blocks = rng.integers(0, n_blocks, size=n)
    ids = [f"Y{i+1:03d}" for i in range(n)]

    # dyadic linear predictor (excluding b0)
    hom = -np.abs(z[:, None, :] - z[None, :, :]).mean(axis=2)
    pop = z[None, :, 0].repeat(n, axis=0)
    blk = (blocks[:, None] == blocks[None, :]).astype(float)
    lin = beta_h * hom + beta_p * pop + block_bonus * blk
    np.fill_diagonal(lin, -np.inf)

    # solve b0 for target density of the directed base process
    lo, hi = -12.0, 6.0
    for _ in range(60):
        b0 = (lo + hi) / 2
        p = _sigmoid(b0 + lin)
        if p[np.isfinite(lin)].mean() > density:
            hi = b0
        else:
            lo = b0
    p = _sigmoid(b0 + lin)
    p[~np.isfinite(lin)] = 0.0

    arcs = rng.random((n, n)) < p
    # reciprocity boost
    rev = arcs.T & (~arcs) & (rng.random((n, n)) < recip_boost)
    arcs = arcs | rev
    np.fill_diagonal(arcs, False)

    src, dst = np.where(arcs)
    edges = pd.DataFrame({"source": [ids[i] for i in src],
                          "target": [ids[j] for j in dst]})
    nodes = pd.DataFrame({"student_id": ids,
                          **{f"trait{k}_z": z[:, k] for k in range(k_traits)}})
    traits = [c for c in nodes.columns if c != "student_id"]
    return {"name": f"synthetic(n={n},seed={seed})", "nodes": nodes,
            "edges": edges, "focal_trait": "trait0_z", "traits": traits,
            "meta": {"beta_h": beta_h, "beta_p": beta_p,
                     "block_bonus": block_bonus, "n_blocks": n_blocks,
                     "recip_boost": recip_boost, "density_target": density,
                     "blocks": blocks.tolist(), "seed": seed, "b0": float(b0)}}


def load_synthetic(name, n=40, seed=0, **kw):
    if name in PRESETS:
        bh, bp, bb, rb = PRESETS[name]
        d = generate(n=n, beta_h=bh, beta_p=bp, block_bonus=bb,
                     recip_boost=rb, seed=seed, **kw)
        d["name"] = name
        return d
    return generate(n=n, seed=seed, **kw)
