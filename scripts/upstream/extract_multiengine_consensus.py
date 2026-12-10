#!/usr/bin/env python3
"""Extract cross-engine consensus features from each engine's Top-K pose pool."""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from extract_rnp_pose_features import METHODS, PREDICTION_ROOT, RNP, align_ligands, parse_pose

KEYS = ["target", "ligand_instance_chain"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=Path, default=Path("splits/dev_preliminary.csv"))
    ap.add_argument("--split", choices=["train", "val", "cal"], default="train")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--max-groups", type=int)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    split = pd.read_csv(args.splits)
    split = split[split.split == args.split]
    pools, group_sets = [], []
    for method, (csv_name, directory) in METHODS.items():
        data = pd.read_csv(RNP / "predictions" / csv_name)
        data = data[data.ligand_is_proper.fillna(False)].merge(
            split[["system_id", "ligand_instance_chain", "component_id"]],
            left_on=KEYS, right_on=["system_id", "ligand_instance_chain"], how="inner",
        )
        data = data[data.rmsd.notna() & data.ranking_score.notna()].copy()
        group_sets.append(set(map(tuple, data[KEYS].drop_duplicates().itertuples(index=False, name=None))))
        data["method"] = method
        data["prediction"] = [
            str(PREDICTION_ROOT / directory / str(target) /
                f"seed-{int(seed)}_sample-{int(sample)}.cif")
            for target, seed, sample in data[["target", "seed", "sample"]].itertuples(index=False, name=None)
        ]
        pools.append(data)
    common = set.intersection(*group_sets)
    if args.max_groups:
        common = set(sorted(common)[:args.max_groups])
    selected = []
    for data in pools:
        data = data[[tuple(x) in common for x in data[KEYS].itertuples(index=False, name=None)]].copy()
        data = data.sort_values("ranking_score", ascending=False).groupby(KEYS).head(args.top_k)
        group = data.groupby(KEYS).ranking_score
        data["method_score_z"] = group.transform(lambda x: (x - x.mean()) / max(float(x.std(ddof=0)), 1e-8))
        data["method_rank_pct"] = group.rank(ascending=False, method="first") / group.transform("size")
        selected.append(data)
    data = pd.concat(selected, ignore_index=True)
    columns = [
        "method", "target", "ligand_instance_chain", "component_id", "seed", "sample",
        "ranking_score", "method_score_z", "method_rank_pct", "rmsd", "lddt_pli", "bb_rmsd",
        "model_ligand_chain_rmsd", "model_ligand_smiles", "prediction",
    ]
    items = data[columns].to_dict(orient="records")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(parse_pose, items, chunksize=2))
    grouped = {}
    for row in rows:
        grouped.setdefault((row["target"], row["ligand_instance_chain"]), []).append(row)
    for group in grouped.values():
        align_ligands(group)
    for row in rows:
        for key in list(row):
            if key.startswith("_"):
                del row[key]
    result = pd.DataFrame(rows)
    output = args.output.resolve()
    cwd = Path.cwd().resolve()
    if cwd not in [output, *output.parents]:
        raise SystemExit("refusing output outside project")
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(result.groupby("parse_status").size().to_string())
    print(f"wrote {len(result)} poses, {len(grouped)} groups, {len(METHODS)} methods, top-k={args.top_k}")


if __name__ == "__main__":
    main()
