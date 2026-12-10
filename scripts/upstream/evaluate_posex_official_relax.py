#!/usr/bin/env python3
"""Evaluate PoseX official relaxation and its native-free adoption gate."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from posebusters_utils import PB_FIELDS, run_posebusters, truthy


ROOT = Path(__file__).resolve().parents[2]
POSEX_CORE = [
    "mol_pred_loaded", "sanitization", "all_atoms_connected", "no_radicals",
    "bond_lengths", "bond_angles", "internal_steric_clash",
    "protein-ligand_maximum_distance", "minimum_distance_to_protein",
    "volume_overlap_with_protein",
]


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def jsonable(value):
    if isinstance(value, (np.bool_,)): return bool(value)
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (np.floating,)): return None if not np.isfinite(value) else float(value)
    if pd.isna(value): return None
    return value


def valid(pb: dict, fields: list[str]) -> bool:
    return all(truthy(pb.get(f"pb_{field}")) for field in fields)


def evaluate(job: dict) -> dict:
    checkpoint = Path(job["checkpoint"])
    identity_paths = ["raw_sdf", "native_sdf", "raw_receptor"]
    if job["relax_available"]:
        identity_paths += ["relaxed_sdf", "relaxed_receptor"]
    identity = hashlib.sha256(json.dumps({
        key: file_sha256(Path(job[key])) for key in identity_paths
    }, sort_keys=True).encode()).hexdigest()
    if checkpoint.exists():
        prior = json.loads(checkpoint.read_text(encoding="utf-8"))
        if prior.get("identity_sha256") == identity:
            prior["resumed"] = True
            return prior
        raise RuntimeError(f"checkpoint identity mismatch: {checkpoint}")
    result = {
        "case_idx": job["case_idx"], "case": job["case"],
        "identity_sha256": identity, "resumed": False,
        "relax_available": bool(job["relax_available"]),
    }
    try:
        raw_bench = run_posebusters(Path(job["raw_sdf"]), Path(job["native_sdf"]), Path(job["raw_receptor"]))
        raw_self = run_posebusters(Path(job["raw_sdf"]), Path(job["raw_sdf"]), Path(job["raw_receptor"]))
        blocks = {
            "raw_bench": raw_bench, "raw_self": raw_self,
        }
        if job["relax_available"]:
            relax_official = run_posebusters(Path(job["relaxed_sdf"]), Path(job["native_sdf"]), Path(job["relaxed_receptor"]))
            relax_fixed = run_posebusters(Path(job["relaxed_sdf"]), Path(job["native_sdf"]), Path(job["raw_receptor"]))
            relax_self_official = run_posebusters(Path(job["relaxed_sdf"]), Path(job["raw_sdf"]), Path(job["relaxed_receptor"]))
            relax_self_fixed = run_posebusters(Path(job["relaxed_sdf"]), Path(job["raw_sdf"]), Path(job["raw_receptor"]))
            blocks.update({
                "relax_official": relax_official, "relax_fixed": relax_fixed,
                "relax_self_official": relax_self_official, "relax_self_fixed": relax_self_fixed,
            })
        for prefix, block in blocks.items():
            for key, value in block.items():
                result[f"{prefix}_{key}"] = jsonable(value)
        raw_rmsd = float(raw_bench["pb_rmsd"])
        result.update({
            "raw_rmsd": raw_rmsd,
            "raw_accuracy": raw_rmsd < 2.0,
            "raw_physical": valid(raw_bench, POSEX_CORE),
            "raw_label_free_valid": valid(raw_self, PB_FIELDS),
        })
        for arm in ["relax_official", "relax_fixed"]:
            result[f"{arm}_rmsd"] = None
            result[f"{arm}_accuracy"] = False
            result[f"{arm}_physical"] = False
            result[f"{arm}_label_free_valid"] = False
            result[f"{arm}_joint"] = False
        if job["relax_available"]:
            for arm, block, self_block in [
                ("relax_official", relax_official, relax_self_official),
                ("relax_fixed", relax_fixed, relax_self_fixed),
            ]:
                rmsd = float(block["pb_rmsd"])
                result[f"{arm}_rmsd"] = rmsd
                result[f"{arm}_accuracy"] = rmsd < 2.0
                result[f"{arm}_physical"] = valid(block, POSEX_CORE)
                result[f"{arm}_label_free_valid"] = valid(self_block, PB_FIELDS)
                result[f"{arm}_joint"] = bool(rmsd < 2.0 and result[f"{arm}_physical"])
        result["raw_joint"] = bool(result["raw_accuracy"] and result["raw_physical"])
        result["status"] = "succeeded"
    except Exception as exc:
        result.update({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
    atomic_json(checkpoint, result)
    return result


def exact_mcnemar(left: pd.Series, right: pd.Series) -> dict:
    gains = int((~left & right).sum()); losses = int((left & ~right).sum()); n = gains + losses
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(gains, losses) + 1)) / 2**n)
    return {"gains": gains, "losses": losses, "p_exact_two_sided": p}


def metrics(frame: pd.DataFrame, arm: str, adopt: pd.Series | None = None) -> dict:
    if adopt is None:
        accuracy = frame[f"{arm}_accuracy"].astype(bool)
        physical = frame[f"{arm}_physical"].astype(bool)
        joint = frame[f"{arm}_joint"].astype(bool)
        rmsd = frame[f"{arm}_rmsd"]
        adopted = len(frame) if arm != "raw" else 0
    else:
        accuracy = frame.raw_accuracy.where(~adopt, frame[f"{arm}_accuracy"]).astype(bool)
        physical = frame.raw_physical.where(~adopt, frame[f"{arm}_physical"]).astype(bool)
        joint = frame.raw_joint.where(~adopt, frame[f"{arm}_joint"]).astype(bool)
        rmsd = frame.raw_rmsd.where(~adopt, frame[f"{arm}_rmsd"])
        adopted = int(adopt.sum())
    return {
        "adopt_n": adopted, "accuracy_n": int(accuracy.sum()), "physical_n": int(physical.sum()),
        "joint_n": int(joint.sum()), "joint_rate": float(joint.mean()),
        "mean_rmsd": float(pd.to_numeric(rmsd, errors="coerce").mean()),
        "joint_paired_vs_raw": exact_mcnemar(frame.raw_joint.astype(bool), joint),
        "accuracy_paired_vs_raw": exact_mcnemar(frame.raw_accuracy.astype(bool), accuracy),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--relax-generation", type=Path, required=True)
    parser.add_argument("--relax-metrics", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--expected-count", type=int, default=614)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    prefix = args.output_prefix.resolve(); prefix.relative_to(ROOT.resolve())
    checkpoint_dir = args.checkpoint_dir.resolve(); checkpoint_dir.relative_to(ROOT.resolve())
    manifest = pd.read_csv(args.manifest).rename(columns={"target_dir": "case"}).sort_values("case_idx")
    if len(manifest) != args.expected_count: raise ValueError("fixed denominator mismatch")
    generation = pd.read_csv(args.relax_generation).rename(columns={"target_dir": "case"})
    if args.limit is not None:
        manifest = manifest.head(args.limit)
        generation = generation.loc[generation.case_idx.isin(manifest.case_idx)]
    table = manifest.merge(generation, on=["case_idx", "case"], how="left", suffixes=("", "_relax"), validate="one_to_one")
    successful = table.extract_ok.fillna(False).astype(bool)
    jobs = []
    for row in table.to_dict("records"):
        relax_value = row.get("extract_ok", False)
        relax_available = bool(pd.notna(relax_value) and relax_value)
        jobs.append({
            "case_idx": int(row["case_idx"]), "case": row["case"],
            "raw_sdf": row["outfile"],
            "relaxed_sdf": row["outfile_relax"] if relax_available else "",
            "native_sdf": row["ligand_sdf"], "raw_receptor": row["receptor_pdb"],
            "relaxed_receptor": row["receptor_pdb_relax"] if relax_available else "",
            "relax_available": relax_available,
            "checkpoint": str(checkpoint_dir / f"case_{int(row['case_idx']):04d}.json"),
        })
    if args.workers == 1:
        rows = [evaluate(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(evaluate, jobs))
    evaluated = pd.DataFrame(rows)
    if len(evaluated) and not evaluated.status.eq("succeeded").all():
        raise RuntimeError("one or more PoseX relaxation evaluations failed")
    frame = table[["case_idx", "case"]].merge(evaluated, on=["case_idx", "case"], how="left", validate="one_to_one")
    for arm in ["raw", "relax_official", "relax_fixed"]:
        for metric_name in ["accuracy", "physical", "joint", "label_free_valid"]:
            column = f"{arm}_{metric_name}"
            if column in frame: frame[column] = frame[column].fillna(False).astype(bool)
        rmsd_column = f"{arm}_rmsd"
        if rmsd_column in frame: frame[rmsd_column] = pd.to_numeric(frame[rmsd_column], errors="coerce")
    if args.limit is not None:
        print(json.dumps({"rows": len(frame), "evaluated": len(evaluated), "status": "smoke_succeeded"}, indent=2))
        return
    summaries = {"raw": metrics(frame, "raw")}
    for arm in ["relax_official", "relax_fixed"]:
        summaries[arm] = metrics(frame, arm)
        gate = ~frame.raw_label_free_valid & frame[f"{arm}_label_free_valid"]
        frame[f"adopt_{arm}"] = gate
        summaries[f"gated_{arm}"] = metrics(frame, arm, gate)
    runtime = pd.read_csv(args.relax_metrics)
    elapsed = pd.to_numeric(runtime.elapsed_seconds, errors="coerce").dropna()
    summary = {
        "rows": len(frame), "relax_success_n": int(successful.sum()),
        "raw_evaluation_success_n": len(evaluated),
        "relax_evaluation_success_n": int(evaluated.relax_available.astype(bool).sum()),
        "native_coordinates_used_by_gate": False,
        "gate": "NOT raw_label_free_valid AND relaxed_label_free_valid (no CTMP certificate)",
        "posex_core_fields": POSEX_CORE, "policies": summaries,
        "runtime": {"total_seconds": float(elapsed.sum()), "mean_seconds": float(elapsed.mean()),
                    "median_seconds": float(elapsed.median()), "p95_seconds": float(elapsed.quantile(.95))},
    }
    frame.to_csv(prefix.with_name(prefix.name + "_paired.csv"), index=False)
    atomic_json(prefix.with_name(prefix.name + "_summary.json"), summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
