# tools/experiments/arch_defs.py
"""
Architecture definitions for ws2 (single source of truth for the calibrator,
the run scripts, and the analysis). See docs/architecture_comparison_design.md.

Axes: I = alter traits, C = variable choice volume, M = interaction history,
B = fitted-quota backbone.
"""

ARCHS = {
    # id: fixed simulate.py params defining the architecture
    "T0": {"choice_mode": "topk", "llm_candidate_traits": 0,
           "llm_history": 0, "quota_mode": 0},                       # baseline
    "T1": {"choice_mode": "variable", "llm_candidate_traits": 0,
           "llm_history": 0, "quota_mode": 0},                       # C
    "T2": {"choice_mode": "variable", "llm_candidate_traits": 1,
           "llm_history": 0, "quota_mode": 0},                       # I+C
    "T3": {"choice_mode": "topk", "llm_candidate_traits": 0,
           "llm_history": 1, "quota_mode": 0},                       # M
    "T4": {"choice_mode": "variable", "llm_candidate_traits": 1,
           "llm_history": 1, "quota_mode": 0},                       # I+C+M
    "T5": {"choice_mode": "topk", "llm_candidate_traits": 1,
           "llm_history": 0, "quota_mode": 1},                       # I+B
}

# calibration search spaces ------------------------------------------------

EDGE_SPACE = {
    "alpha": (0.2, 3.0),
    "p_new": (0.05, 1.0),
    "weight_rule": ["rank", "score", "rank_score"],
    "rank_weights": ["1.0,0.7,0.5,0.3,0.2", "1.0,0.5,0.25,0.2,0.1",
                     "1.0,0.8,0.6,0.4,0.2", None],
    "add_if_absent": [0, 1],
}

def arch_space(arch):
    """Architecture-specific searchable params (beyond EDGE_SPACE)."""
    if arch == "T5":
        return {"quota_mu": (0.8, 2.8), "quota_sigma": (0.3, 1.0)}
    if ARCHS[arch]["choice_mode"] == "variable":
        # threshold form: top_k = max volume; select_threshold trims by score
        return {"top_k": [3, 4, 5, 6], "select_threshold": (0.45, 0.95)}
    return {"top_k": [2, 3, 4, 5]}


def sample_params(arch, rng):
    p = dict(ARCHS[arch])
    p["alpha"] = round(rng.uniform(*EDGE_SPACE["alpha"]), 3)
    p["p_new"] = round(rng.uniform(*EDGE_SPACE["p_new"]), 3)
    p["weight_rule"] = rng.choice(EDGE_SPACE["weight_rule"])
    p["rank_weights"] = rng.choice(EDGE_SPACE["rank_weights"])
    # ws2 runs always start from an empty graph, where add_if_absent=0 is
    # degenerate (no edge can ever form) — fixed to 1 by design.
    p["add_if_absent"] = 1
    for k, v in arch_space(arch).items():
        if isinstance(v, tuple):
            p[k] = round(rng.uniform(*v), 3)
        else:
            p[k] = int(rng.choice(v))
    if arch == "T5":
        p["top_k"] = 1  # per-slot selection; volume set by the quota schedule
    return p
