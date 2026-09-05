# classnetbench/datasets.py
"""
Standardized dataset interface for ClassNetBench.

load(name) -> dict:
  nodes       : DataFrame [student_id, <z-scored trait columns...>]
  edges       : DataFrame [source, target]  (directed nominations)
  focal_trait : column name used for the coupling component r(focal, degree)
  traits      : list of trait column names
  name, meta

Public datasets are fetched by classnetbench/fetch.sh into data_public/raw/
(never committed, never redistributed). Provenance / required citations:
  knecht_klas12b  SIENA archive; Knecht (2008, PhD thesis, Utrecht) and
                  Snijders, van de Bunt & Steglich (2010) Social Networks 32:44-60.
  glasgow_s50     SIENA archive; 50-girl excerpt of the Teenage Friends and
                  Lifestyle Study: West & Sweeting (1995), Michell & Amos (1997),
                  Pearson & Michell (2000).
See DATA_TERMS.md in the public release for terms of use. Missing trait codes (0) are mean-imputed (z = 0) and
counted in meta["n_imputed"].
"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data_public", "raw")


def _z(col: pd.Series) -> pd.Series:
    """z-score with 0 = missing -> NaN -> mean imputation (z=0)."""
    v = col.astype(float).replace(0.0, np.nan)
    mu, sd = v.mean(), v.std(ddof=0)
    if not np.isfinite(sd) or sd < 1e-12:
        return pd.Series(np.zeros(len(v)), index=v.index)
    return ((v - mu) / sd).fillna(0.0)


def _adj_to_edges(mat: np.ndarray, ids) -> pd.DataFrame:
    src, dst = np.where(mat == 1)
    return pd.DataFrame({"source": [ids[i] for i in src],
                         "target": [ids[j] for j in dst]})


def load_knecht_klas12b(wave: int = 3):
    """Knecht (2008) Dutch classroom 12b; friendship wave C (net-3) default.
    Adjacency codes: 0/1 valid, 9 incidental missing, 10 structural missing
    -> 9/10 treated as no-edge; actors with a fully-missing row are retained
    (isolation is an evaluated component, but missing != isolated: rows that
    are ALL 9/10 are dropped from the actor set)."""
    d = os.path.join(RAW, "klas12b")
    mat = np.loadtxt(os.path.join(d, f"klas12b-net-{wave}.dat"))
    n = mat.shape[0]
    ids = [f"K{i+1:03d}" for i in range(n)]

    demo = np.loadtxt(os.path.join(d, "klas12b-demographics.dat"))
    delinq = np.loadtxt(os.path.join(d, "klas12b-delinquency.dat"))
    alcohol = np.loadtxt(os.path.join(d, "klas12b-alcohol.dat"))
    nodes = pd.DataFrame({
        "student_id": ids,
        "sex_z": _z(pd.Series(demo[:, 0])),
        "age_z": _z(pd.Series(demo[:, 1])),
        "ethnicity_z": _z(pd.Series(demo[:, 2])),
        "religion_z": _z(pd.Series(demo[:, 3])),
        # delinquency: cols = waves A..D -> wave C = col index 2
        "delinquency_z": _z(pd.Series(delinq[:, min(wave - 1, 3)])),
        # alcohol: cols = waves B,C,D -> wave C = col index 1
        "alcohol_z": _z(pd.Series(alcohol[:, min(max(wave - 2, 0), 2)])),
    })
    n_imputed = int((demo == 0).sum() + (delinq[:, min(wave - 1, 3)] == 0).sum())

    valid_row = ~np.all((mat == 9) | (mat == 10), axis=1)
    keep = np.where(valid_row)[0]
    mat01 = np.where(mat == 1, 1, 0)
    mat01 = mat01[np.ix_(keep, keep)]
    kept_ids = [ids[i] for i in keep]
    nodes = nodes[nodes["student_id"].isin(kept_ids)].reset_index(drop=True)
    traits = [c for c in nodes.columns if c != "student_id"]
    return {"name": "knecht_klas12b", "nodes": nodes,
            "edges": _adj_to_edges(mat01, kept_ids),
            "focal_trait": "delinquency_z", "traits": traits,
            "meta": {"wave": wave, "n": len(kept_ids),
                     "n_dropped_missing": int(n - len(kept_ids)),
                     "n_imputed_trait_values": n_imputed,
                     "source": "SIENA public datasets (Knecht 2008)"}}


def load_glasgow_s50(wave: int = 1):
    """Teenage Friends and Lifestyle s50 excerpt (50 girls), wave-1 default."""
    d = os.path.join(RAW, "s50")
    mat = np.loadtxt(os.path.join(d, f"s50-network{wave}.dat"))
    n = mat.shape[0]
    ids = [f"S{i+1:03d}" for i in range(n)]
    cols = {"alcohol": "s50-alcohol.dat", "drugs": "s50-drugs.dat",
            "smoke": "s50-smoke.dat", "sport": "s50-sport.dat"}
    nodes = pd.DataFrame({"student_id": ids})
    for name, fn in cols.items():
        arr = np.loadtxt(os.path.join(d, fn))
        w = arr[:, min(wave - 1, arr.shape[1] - 1)]
        nodes[f"{name}_z"] = _z(pd.Series(w))
    fam = np.loadtxt(os.path.join(d, "s50-familyevent.dat"))
    nodes["familyevent_z"] = _z(pd.Series(fam if fam.ndim == 1 else fam[:, 0]))
    traits = [c for c in nodes.columns if c != "student_id"]
    return {"name": "glasgow_s50", "nodes": nodes,
            "edges": _adj_to_edges(np.where(mat == 1, 1, 0), ids),
            "focal_trait": "sport_z", "traits": traits,
            "meta": {"wave": wave, "n": n,
                     "source": "SIENA public datasets (Teenage Friends and "
                               "Lifestyle study, s50 excerpt)"}}


LOADERS = {
    "knecht_klas12b": load_knecht_klas12b,
    "glasgow_s50": load_glasgow_s50,
}


def load(name: str, **kw):
    if name.startswith("synthetic"):
        from synthetic import load_synthetic
        return load_synthetic(name, **kw)
    return LOADERS[name](**kw)
