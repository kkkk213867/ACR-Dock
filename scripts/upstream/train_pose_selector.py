#!/usr/bin/env python3
"""Target-grouped OOF evaluation for label-free pose selector features."""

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
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "ranking_score", "ligand_heavy_atoms", "protein_heavy_atoms",
    "min_protein_distance", "mean_nearest_distance", "contacts_4a",
    "contacts_4p5a", "contacts_6a", "contacted_ligand_fraction",
    "contact_residues", "contact_residues_per_ligand_atom",
    "polar_contacts_2p4_3p6a", "polar_contacts_per_ligand_atom",
    "hydrophobic_contacts_4p5a", "clashes_1p5a", "close_contacts_2a",
    "ligand_centroid_nearest", "protein_anchor_alignment_rmsd",
    "consensus_rmsd_mean", "consensus_rmsd_median",
    "consensus_support_2a", "consensus_support_4a",
    "ensemble_ranking_mean", "ensemble_ranking_std", "ensemble_ranking_z",
]


def models(seed: int):
    prep_scaled = ColumnTransformer([("num", Pipeline([
        ("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
    ]), FEATURES)])
    prep = ColumnTransformer([("num", SimpleImputer(strategy="median"), FEATURES)])
    return {
        "logistic": Pipeline([("prep", prep_scaled), ("model", LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=3000, random_state=seed))]),
        "histgb": Pipeline([("prep", prep), ("model", HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=250, max_leaf_nodes=15,
            l2_regularization=1.0, random_state=seed))]),
        "random_forest": Pipeline([("prep", prep), ("model", RandomForestClassifier(
            n_estimators=400, min_samples_leaf=5, max_features=0.7,
            class_weight="balanced_subsample", n_jobs=1, random_state=seed))]),
        "extra_trees": Pipeline([("prep", prep), ("model", ExtraTreesClassifier(
            n_estimators=400, min_samples_leaf=5, max_features=0.8,
            class_weight="balanced", n_jobs=1, random_state=seed))]),
    }


def selection_metrics(frame: pd.DataFrame, score: str) -> dict:
    keys = ["target", "ligand_instance_chain"]
    chosen = frame.loc[frame.groupby(keys)[score].idxmax()]
    oracle = frame.loc[frame.groupby(keys)["rmsd"].idxmin()]
    return {
        "groups": int(len(chosen)),
        "top1_success_lt2": float((chosen.rmsd < 2).mean()),
        "top1_mean_rmsd": float(chosen.rmsd.mean()),
        "top1_median_rmsd": float(chosen.rmsd.median()),
        "oracle_success_lt2": float((oracle.rmsd < 2).mean()),
        "oracle_mean_rmsd": float(oracle.rmsd.mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261127)
    args = ap.parse_args()
    out = args.output_dir.resolve()
    cwd = Path.cwd().resolve()
    if cwd not in [out, *out.parents]:
        raise SystemExit("refusing output outside project")
    out.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(args.input)
    data = data[(data.parse_status == "ok") & data.rmsd.notna()].reset_index(drop=True)
    data["label_lt2"] = (data.rmsd < 2).astype(int)
    missing = sorted(set(FEATURES) - set(data.columns))
    if missing:
        raise ValueError(f"missing features: {missing}")
    splitter = GroupKFold(n_splits=args.folds)
    reports, fitted = {}, {}
    for name, estimator in models(args.seed).items():
        pred = np.full(len(data), np.nan)
        for train, valid in splitter.split(data, data.label_lt2, groups=data.component_id):
            estimator.fit(data.iloc[train], data.label_lt2.iloc[train])
            pred[valid] = estimator.predict_proba(data.iloc[valid])[:, 1]
        data[f"oof_{name}"] = pred
        report = {
            "candidate_roc_auc": float(roc_auc_score(data.label_lt2, pred)),
            "candidate_average_precision": float(average_precision_score(data.label_lt2, pred)),
            **selection_metrics(data, f"oof_{name}"),
        }
        reports[name] = report
        estimator.fit(data, data.label_lt2)
        fitted[name] = estimator

    reports["ranking_score"] = {
        "candidate_roc_auc": float(roc_auc_score(data.label_lt2, data.ranking_score)),
        "candidate_average_precision": float(average_precision_score(data.label_lt2, data.ranking_score)),
        **selection_metrics(data, "ranking_score"),
    }
    learned = [x for x in reports if x != "ranking_score"]
    best = max(learned, key=lambda x: (
        reports[x]["top1_success_lt2"], -reports[x]["top1_mean_rmsd"],
        reports[x]["candidate_roc_auc"],
    ))
    payload = {
        "protocol": "5-fold component-grouped OOF; label is RMSD<2A; no RMSD-derived feature",
        "features": FEATURES, "rows": len(data),
        "target_ligand_groups": int(data[["target", "ligand_instance_chain"]].drop_duplicates().shape[0]),
        "components": int(data.component_id.nunique()), "positive_fraction": float(data.label_lt2.mean()),
        "models": reports, "selected_model": best,
    }
    data.to_csv(out / "oof_predictions.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    joblib.dump({"model": fitted[best], "features": FEATURES, "metadata": payload}, out / "selector.joblib")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
