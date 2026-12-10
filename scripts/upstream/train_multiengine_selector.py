#!/usr/bin/env python3
"""Component-grouped OOF selector for cross-engine Top-K pose pools."""

from __future__ import annotations

import argparse
import os
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = [
    "ranking_score", "method_score_z", "method_rank_pct",
    "ligand_heavy_atoms", "protein_heavy_atoms", "min_protein_distance",
    "mean_nearest_distance", "contacts_4a", "contacts_4p5a", "contacts_6a",
    "contacted_ligand_fraction", "contact_residues", "contact_residues_per_ligand_atom",
    "polar_contacts_2p4_3p6a", "polar_contacts_per_ligand_atom",
    "hydrophobic_contacts_4p5a", "clashes_1p5a", "close_contacts_2a",
    "ligand_centroid_nearest", "protein_anchor_alignment_rmsd",
    "centroid_consensus_mean", "centroid_consensus_median",
    "centroid_support_2a", "centroid_support_4a", "centroid_support_8a",
    "method_support_2a", "method_support_4a", "method_support_8a",
]
KEYS = ["target", "ligand_instance_chain"]


def estimators(seed: int):
    numeric_scaled = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    numeric = SimpleImputer(strategy="median")
    categorical = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    prep_scaled = ColumnTransformer([("num", numeric_scaled, NUMERIC), ("method", categorical, ["method"])])
    prep = ColumnTransformer([("num", numeric, NUMERIC), ("method", categorical, ["method"])])
    return {
        "logistic": Pipeline([("prep", prep_scaled), ("model", LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=3000, random_state=seed))]),
        "histgb": Pipeline([("prep", prep), ("model", HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=250, max_leaf_nodes=15,
            l2_regularization=1.0, random_state=seed))]),
        "random_forest": Pipeline([("prep", prep), ("model", RandomForestClassifier(
            n_estimators=500, min_samples_leaf=5, max_features=0.7, n_jobs=8,
            class_weight="balanced_subsample", random_state=seed))]),
        "extra_trees": Pipeline([("prep", prep), ("model", ExtraTreesClassifier(
            n_estimators=500, min_samples_leaf=5, max_features=0.8, n_jobs=8,
            class_weight="balanced", random_state=seed))]),
    }


def selected(frame: pd.DataFrame, score: str) -> pd.DataFrame:
    return frame.loc[frame.groupby(KEYS)[score].idxmax()]


def report(frame: pd.DataFrame, score: str) -> dict:
    pick = selected(frame, score)
    return {
        "groups": len(pick), "top1_success_lt2": float((pick.rmsd < 2).mean()),
        "top1_mean_rmsd": float(pick.rmsd.mean()), "top1_median_rmsd": float(pick.rmsd.median()),
        "method_mix": {k: int(v) for k, v in pick.method.value_counts().items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261127)
    args = ap.parse_args()
    out = args.output_dir.resolve(); cwd = Path.cwd().resolve()
    if cwd not in [out, *out.parents]:
        raise SystemExit("refusing output outside project")
    out.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.input)
    data = data[(data.parse_status == "ok") & data.rmsd.notna()].reset_index(drop=True)
    data["label_lt2"] = (data.rmsd < 2).astype(int)
    missing = sorted(set(NUMERIC + ["method"]) - set(data.columns))
    if missing:
        raise ValueError(f"missing features: {missing}")
    splitter = GroupKFold(n_splits=args.folds)
    reports, fitted = {}, {}
    for name, model in estimators(args.seed).items():
        pred = np.full(len(data), np.nan)
        for train, valid in splitter.split(data, data.label_lt2, groups=data.component_id):
            model.fit(data.iloc[train], data.label_lt2.iloc[train])
            pred[valid] = model.predict_proba(data.iloc[valid])[:, 1]
        data[f"oof_{name}"] = pred
        reports[name] = {
            "candidate_roc_auc": float(roc_auc_score(data.label_lt2, pred)),
            "candidate_average_precision": float(average_precision_score(data.label_lt2, pred)),
            **report(data, f"oof_{name}"),
        }
        model.fit(data, data.label_lt2); fitted[name] = model
    af3 = data[data.method == "af3"]
    baseline = report(af3, "ranking_score")
    oracle = data.loc[data.groupby(KEYS).rmsd.idxmin()]
    oracle_report = {"groups": len(oracle), "top1_success_lt2": float((oracle.rmsd < 2).mean()),
                     "top1_mean_rmsd": float(oracle.rmsd.mean())}
    best = max(reports, key=lambda x: (reports[x]["top1_success_lt2"], -reports[x]["top1_mean_rmsd"]))
    payload = {"rows": len(data), "groups": int(data[KEYS].drop_duplicates().shape[0]),
               "components": int(data.component_id.nunique()), "features": NUMERIC + ["method"],
               "models": reports, "af3_native_baseline": baseline,
               "pool_oracle": oracle_report, "selected_model": best,
               "protocol": "5-fold component-grouped OOF on seven-engine Top-10 pool"}
    data.to_csv(out / "oof_predictions.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    joblib.dump({"model": fitted[best], "features": NUMERIC + ["method"], "metadata": payload}, out / "selector.joblib")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
