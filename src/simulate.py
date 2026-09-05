# src/simulate.py
import argparse
import os
import json
import random
from typing import Dict, Optional, Any, List

import pandas as pd
import networkx as nx

from metrics import compute_basic_metrics
from utils import ensure_dir, set_seed
from llm_agent import LLMConfig, build_llm


# ======== 追加: LLMに渡したい主要特徴量（列名の期待値）========
REQUIRED_TRAIT_KEYS = [
    # Big Five (z)
    "BFI_E_z", "BFI_A_z", "BFI_C_z", "BFI_N_z", "BFI_O_z",
    # Classroom climate (z)
    "CCI_friction_z", "CCI_satisfaction_z", "CCI_closeness_z",
]


def _safe_get_float(d: Dict[str, Any], key: str, default: float = 0.0) -> float:
    """
    dictから数値を安全に取り出す。
    - keyが無い / None / NaN / 文字列NaN のとき default
    """
    v = d.get(key, None)
    if v is None:
        return float(default)
    try:
        vf = float(v)
        if pd.isna(vf):
            return float(default)
        return float(vf)
    except Exception:
        return float(default)


def _parse_rank_weights(s: Optional[str], top_k: int) -> List[float]:
    # ここが重要：None や "None" を安全に扱う
    if s is None:
        return [1.0 / (i + 1) for i in range(top_k)]
    if isinstance(s, str) and s.strip().lower() in ("none", ""):
        return [1.0 / (i + 1) for i in range(top_k)]

    ws = [float(x.strip()) for x in str(s).split(",") if x.strip() != ""]
    if len(ws) == 0:
        return [1.0 / (i + 1) for i in range(top_k)]
    if len(ws) < top_k:
        ws = ws + [ws[-1]] * (top_k - len(ws))
    return ws[:top_k]


def _update_edge_weight(G: nx.Graph, i: str, j: str, delta: float, add_if_absent: bool = True):
    a, b = sorted([i, j])
    if G.has_edge(a, b):
        G[a][b]["weight"] = float(G[a][b].get("weight", 0.0)) + float(delta)
    else:
        if add_if_absent:
            G.add_edge(a, b, weight=float(delta))


def run_simulate(
    nodes: pd.DataFrame,
    observed_edges: pd.DataFrame,
    outdir: str,
    T: int,
    params: Dict[str, Any],
    seed: int = 123,
    use_persona: bool = True,
    use_climate: bool = True,
    llm_cfg: Optional[LLMConfig] = None,
    init_graph: str = "observed",  # observed|empty
) -> str:
    """
    community削除版：
    - 重要：agent/LLMに community/cand_community を渡さない
    - 各iは top_k 人を選ぶ
    - weight_rule に従って重み更新
    - init_graph:
        - observed: 観測辺を初期として入れる
        - empty: 空グラフから生成（構造も生成対象にしたいとき）
    """
    set_seed(seed)
    ensure_dir(outdir)

    # ---- build graph (undirected) ----
    G = nx.Graph()
    for _, r in nodes.iterrows():
        G.add_node(r["student_id"], **r.to_dict())

    if init_graph not in ("observed", "empty"):
        raise ValueError(f"Unknown init_graph: {init_graph}")

    if init_graph == "observed":
        for _, r in observed_edges.iterrows():
            u = r["source"]
            v = r["target"]
            w = float(r.get("weight", 1.0))
            a, b = sorted([u, v])
            if G.has_edge(a, b):
                G[a][b]["weight"] = float(G[a][b].get("weight", 0.0)) + w
            else:
                G.add_edge(a, b, weight=w)

    # ---- LLM ----
    if llm_cfg is None:
        llm_cfg = LLMConfig(provider="dummy", seed=seed)
    llm = build_llm(llm_cfg)

    ids = nodes["student_id"].tolist()

    top_k = int(params.get("top_k", 3))

    # ID permutation 制御実験用: run 単位の全単射 real_id -> pseudo_id
    # （LLM の任意の ID 選好が実IDと結びつくのを切る。seed 依存で run ごとに異なる）
    id_permutation = None
    if bool(int(params.get("llm_id_permute", 0))):
        all_ids = sorted(ids)
        shuf = all_ids.copy()
        random.Random(seed + 424242).shuffle(shuf)
        id_permutation = dict(zip(all_ids, shuf))

    # ---- ws2 architecture axes ----
    choice_mode = str(params.get("choice_mode", "topk"))          # topk|variable
    use_history = bool(int(params.get("llm_history", 0)))         # M axis
    # T5 backbone: per-agent out-choice budgets Q_i ~ round(LogNormal(mu, sigma)),
    # spread uniformly over rounds -> per-(agent, round) slot counts s_it.
    quota_schedule = None
    if bool(int(params.get("quota_mode", 0))):
        qmu = float(params.get("quota_mu", 2.0))
        qsigma = float(params.get("quota_sigma", 0.6))
        qrng = random.Random(seed + 515151)
        quota_schedule = {}
        for i in sorted(ids):
            q = max(1, min(len(ids) - 1, round(qrng.lognormvariate(qmu, qsigma))))
            for _ in range(q):
                t_slot = qrng.randint(1, T)
                quota_schedule[(i, t_slot)] = quota_schedule.get((i, t_slot), 0) + 1
    # volume-matched random twin: per-decision selection counts drawn from an
    # LLM run's empirical count list (JSON array of ints)
    twin_counts = None
    if params.get("twin_counts_file"):
        with open(str(params["twin_counts_file"])) as f:
            twin_counts = json.load(f)
        assert twin_counts, "twin_counts_file is empty"
    twin_scores = None
    if params.get("twin_score_dist_file"):
        with open(str(params["twin_score_dist_file"])) as f:
            twin_scores = json.load(f)
        assert twin_scores, "twin_score_dist_file is empty"

    # directed interaction history (M axis): applied choices only
    hist_out: Dict[tuple, int] = {}
    decision_counts = []  # (t, agent, n_chosen) incl. zero-selections

    # trait-aware 変種用: 候補者特性の lookup（communityは除外）
    # trait_keys: データセット固有の特性列（既定は in-vivo の BFI/CCI）
    trait_keys = list(params.get("trait_keys") or REQUIRED_TRAIT_KEYS)
    candidate_traits = None
    if bool(int(params.get("llm_candidate_traits", 0))):
        candidate_traits = {}
        for _, r in nodes.iterrows():
            candidate_traits[r["student_id"]] = {
                k: _safe_get_float(r.to_dict(), k, default=0.0)
                for k in trait_keys
            }

    # ---- weight update rule ----
    weight_rule = str(params.get("weight_rule", "rank")).lower()  # rank|score|rank_score
    alpha = float(params.get("alpha", 1.0))
    add_if_absent = bool(int(params.get("add_if_absent", 1)))
    p_new = float(params.get("p_new", 1.0))  # 「新規エッジ生成」の確率ゲート（任意）

    rank_weights = _parse_rank_weights(params.get("rank_weights", None), top_k)

    logs = []

    # ---- simulate ----
    for t in range(1, T + 1):
        random.shuffle(ids)
        for i in ids:
            row = nodes.loc[nodes["student_id"] == i].iloc[0].to_dict()

            # ★ communityを入力から除去（rowには入っていてもOK）
            row.pop("community", None)

            candidates = [j for j in ids if j != i]

            ctx = dict(row)
            ctx.update(params)

            # ======== 追加: 特性を「必ず」「floatで」「NaNなし」で載せる ========
            for k in trait_keys:
                ctx[k] = _safe_get_float(row, k, default=0.0)
            ctx["trait_keys"] = trait_keys

            # ★ cand_community を渡さない
            ctx.update(
                {
                    "use_persona": use_persona,
                    "use_climate": use_climate,
                    "rng_seed": int(seed + 100000 * t + hash(str(i)) % 10000),
                "llm_include_params": False,
                }
            )
            if candidate_traits is not None:
                ctx["candidate_traits"] = candidate_traits
            if id_permutation is not None:
                ctx["id_permutation"] = id_permutation

            # ws2: per-decision top_k (quota backbone), skipping idle agents
            k_this = top_k
            if quota_schedule is not None:
                k_this = quota_schedule.get((i, t), 0)
                if k_this == 0:
                    decision_counts.append({"t": t, "agent": i, "n_chosen": 0})
                    continue
            if use_history:
                ctx["candidate_history"] = {
                    j: {"past_interactions": hist_out.get((i, j), 0)
                                             + hist_out.get((j, i), 0),
                        "reciprocated": (hist_out.get((i, j), 0) > 0
                                         and hist_out.get((j, i), 0) > 0)}
                    for j in candidates}
            if twin_counts is not None:
                ctx["twin_count"] = random.Random(
                    int(ctx["rng_seed"]) + 999_331).choice(twin_counts)
            if twin_scores is not None:
                ctx["twin_scores"] = twin_scores
            if llm_cfg.provider == "synthetic":
                # oracle state for ground-truth mechanism policies (audit
                # validation); never exposed to LLM or random policies
                ctx["oracle_graph"] = G
                ctx["oracle_hist"] = hist_out

            

            ctx.pop("llm_fallback", None)

            scores = llm.score_candidates(ctx, candidates, k_this)
            llm_fallback = bool(ctx.get("llm_fallback", False))

            # volume-matched twins size their own selection via twin_count;
            # do not re-truncate to top_k in that case
            limit = None if ctx.get("twin_count") is not None else k_this
            items = list(scores.items())[:limit]
            # ws2 C axis (threshold form): keep only scores >= theta; selection
            # volume then emerges from the score distribution (0..k_this)
            if choice_mode == "variable" and ctx.get("twin_count") is None:
                theta = float(params.get("select_threshold", 0.0))
                items = [(j, s_) for j, s_ in items if float(s_) >= theta]
            decision_counts.append({"t": t, "agent": i, "n_chosen": len(items)})

            for rank_idx, (j, s) in enumerate(items):
                s = float(s)
                a_r = float(rank_weights[rank_idx]) if rank_idx < len(rank_weights) else float(rank_weights[-1])

                if weight_rule == "rank":
                    delta = alpha * a_r
                elif weight_rule == "score":
                    delta = alpha * s
                elif weight_rule in ("rank_score", "rank*score"):
                    delta = alpha * a_r * s
                else:
                    raise ValueError(f"Unknown weight_rule: {weight_rule}")

                # --- p_new gate（新規エッジだけ抑制したい場合）
                is_new = not G.has_edge(*sorted([i, j]))
                if is_new and add_if_absent:
                    # 新規エッジ生成を確率で抑える
                    # 再現性：rng_seedから乱数を作る
                    rnd = random.Random(int(ctx["rng_seed"]) + 17 * (rank_idx + 1))
                    if rnd.random() > p_new:
                        # ログだけ残してスキップ
                        logs.append(
                            {
                                "t": t,
                                "source": i,
                                "target": j,
                                "rank": int(rank_idx + 1),
                                "score": s,
                                "delta_w": 0.0,
                                "skipped_new_edge": True,
                                "weight_rule": weight_rule,
                                "alpha": alpha,
                                "rank_weight": a_r,
                                "top_k": top_k,
                                "p_new": p_new,
                                "llm_provider": llm_cfg.provider,
                                "llm_model": llm_cfg.model,
                                "llm_temperature": float(llm_cfg.temperature),
                                "llm_fallback": llm_fallback,
                                "init_graph": init_graph,
                            }
                        )
                        continue

                logs.append(
                    {
                        "t": t,
                        "source": i,
                        "target": j,
                        "rank": int(rank_idx + 1),
                        "score": s,
                        "delta_w": float(delta),
                        "skipped_new_edge": False,
                        "weight_rule": weight_rule,
                        "alpha": alpha,
                        "rank_weight": a_r,
                        "top_k": top_k,
                        "p_new": p_new,
                        "llm_provider": llm_cfg.provider,
                        "llm_model": llm_cfg.model,
                        "llm_temperature": float(llm_cfg.temperature),
                        "llm_fallback": llm_fallback,
                        "init_graph": init_graph,
                    }
                )

                hist_out[(i, j)] = hist_out.get((i, j), 0) + 1
                _update_edge_weight(G, i, j, delta=delta, add_if_absent=add_if_absent)

    # ---- outputs ----
    edges_out = os.path.join(outdir, "edges_sim.csv")
    rows = [{"source": u, "target": v, "weight": d.get("weight", 0.0)} for u, v, d in G.edges(data=True)]
    pd.DataFrame(rows, columns=["source", "target", "weight"]).to_csv(edges_out, index=False)

    log_path = os.path.join(outdir, "interaction_log.csv")
    pd.DataFrame(logs).to_csv(log_path, index=False)

    # ws2: per-decision selection counts (incl. zero-selections in variable /
    # quota modes) — used for volume-matched random twins
    pd.DataFrame(decision_counts).to_csv(
        os.path.join(outdir, "decision_counts.csv"), index=False)

    return edges_out


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--nodes", required=True)
    ap.add_argument("--edges", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--T", type=int, default=20)
    ap.add_argument("--seed", type=int, default=123)

    # init graph
    ap.add_argument("--init_graph", type=str, default="observed")  # observed|empty

    # --- params (interaction model / selection) ---
    ap.add_argument("--param.base_rate", dest="param_base_rate", type=float, default=0.15)
    ap.add_argument("--param.beta_E", dest="param_beta_E", type=float, default=0.15)
    ap.add_argument("--param.beta_friction", dest="param_beta_friction", type=float, default=0.2)
    ap.add_argument("--param.top_k", dest="param_top_k", type=int, default=3)

    # --- params (weight update) ---
    ap.add_argument("--param.weight_rule", dest="param_weight_rule", type=str, default="rank")  # rank|score|rank_score
    ap.add_argument("--param.rank_weights", dest="param_rank_weights", type=str, default=None)
    ap.add_argument("--param.alpha", dest="param_alpha", type=float, default=1.0)
    ap.add_argument("--param.add_if_absent", dest="param_add_if_absent", type=int, default=1)
    ap.add_argument("--param.p_new", dest="param_p_new", type=float, default=1.0)

    # --- ablation ---
    ap.add_argument("--ablate.persona", dest="ablate_persona", type=int, default=0)
    ap.add_argument("--ablate.climate", dest="ablate_climate", type=int, default=0)

    # --- best params ---
    ap.add_argument("--use_best", type=str, default=None)

    # --- LLM config ---
    ap.add_argument("--llm.provider", dest="llm_provider", type=str, default="dummy")  # dummy|openai
    ap.add_argument("--llm.model", dest="llm_model", type=str, default="gpt-4o-mini")
    ap.add_argument("--llm.temperature", dest="llm_temperature", type=float, default=0.0)
    ap.add_argument("--llm.seed", dest="llm_seed", type=int, default=None)
    ap.add_argument("--llm.max_tokens", dest="llm_max_tokens", type=int, default=256)
    ap.add_argument("--llm.top_p", dest="llm_top_p", type=float, default=1.0)

    ap.add_argument("--param.llm_include_params", dest="param_llm_include_params", type=int, default=0)
    ap.add_argument("--param.llm_candidate_pool", dest="param_llm_candidate_pool", type=int, default=30)
    ap.add_argument("--param.llm_candidate_traits", dest="param_llm_candidate_traits", type=int, default=0)
    ap.add_argument("--param.llm_id_permute", dest="param_llm_id_permute", type=int, default=0)

    # --- ws2 architecture axes ---
    ap.add_argument("--param.choice_mode", dest="param_choice_mode", type=str,
                    default="topk")  # topk|variable(threshold)|variable_prompt
    ap.add_argument("--param.select_threshold", dest="param_select_threshold",
                    type=float, default=0.0)
    ap.add_argument("--param.llm_history", dest="param_llm_history", type=int, default=0)
    ap.add_argument("--param.quota_mode", dest="param_quota_mode", type=int, default=0)
    ap.add_argument("--param.quota_mu", dest="param_quota_mu", type=float, default=2.0)
    ap.add_argument("--param.quota_sigma", dest="param_quota_sigma", type=float, default=0.6)
    ap.add_argument("--param.twin_counts_file", dest="param_twin_counts_file",
                    type=str, default=None)
    ap.add_argument("--param.twin_score_dist_file", dest="param_twin_score_dist_file",
                    type=str, default=None)

    args = ap.parse_args()

    nodes = pd.read_csv(args.nodes)
    edges = pd.read_csv(args.edges)

    params: Dict[str, Any] = {
        "base_rate": args.param_base_rate,
        "beta_E": args.param_beta_E,
        "beta_friction": args.param_beta_friction,
        "top_k": args.param_top_k,
        "weight_rule": args.param_weight_rule,
        "rank_weights": args.param_rank_weights,
        "alpha": args.param_alpha,
        "add_if_absent": args.param_add_if_absent,
        "p_new": args.param_p_new,
        "llm_include_params": int(args.param_llm_include_params),
    "llm_candidate_pool": int(args.param_llm_candidate_pool),
        "llm_candidate_traits": int(args.param_llm_candidate_traits),
        "llm_id_permute": int(args.param_llm_id_permute),
        "choice_mode": str(args.param_choice_mode),
        "select_threshold": float(args.param_select_threshold),
        "llm_history": int(args.param_llm_history),
        "quota_mode": int(args.param_quota_mode),
        "quota_mu": float(args.param_quota_mu),
        "quota_sigma": float(args.param_quota_sigma),
        "twin_counts_file": args.param_twin_counts_file,
        "twin_score_dist_file": args.param_twin_score_dist_file,
    }

    if args.use_best:
        with open(args.use_best, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        if "top_k" in loaded:
            try:
                loaded["top_k"] = int(float(loaded["top_k"]))
            except Exception:
                pass
        params.update(loaded)

    llm_seed = args.seed if args.llm_seed is None else args.llm_seed
    llm_cfg = LLMConfig(
        provider=args.llm_provider,
        model=args.llm_model,
        temperature=float(args.llm_temperature),
        top_p=float(args.llm_top_p),
        max_tokens=int(args.llm_max_tokens),
        seed=int(llm_seed),
    )

    edges_out = run_simulate(
        nodes=nodes,
        observed_edges=edges,
        outdir=args.outdir,
        T=int(args.T),
        params=params,
        seed=int(args.seed),
        use_persona=(args.ablate_persona == 0),
        use_climate=(args.ablate_climate == 0),
        llm_cfg=llm_cfg,
        init_graph=str(args.init_graph),
    )

    sim_edges = pd.read_csv(edges_out)
    log_path = os.path.join(args.outdir, "interaction_log.csv")
    sim_metrics = compute_basic_metrics(nodes, sim_edges, log_path=log_path)

    with open(os.path.join(args.outdir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(sim_metrics, f, ensure_ascii=False, indent=2)

    print(json.dumps(sim_metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

