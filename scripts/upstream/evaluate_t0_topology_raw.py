#!/usr/bin/env python3
"""Evaluate topology-only reconstructed T0 raw poses with native GT offline."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from posebusters_utils import PB_FIELDS, run_posebusters, truthy

ROOT = Path(__file__).resolve().parents[2]
RNP = Path(os.environ.get("ACR_RNP_ROOT", str(ROOT / "data/runs_n_poses")))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def evaluate(job: dict) -> dict:
    checkpoint = Path(job["checkpoint"])
    identity = hashlib.sha256(
        (sha256(Path(job["raw_sdf"])) + sha256(Path(job["true_sdf"])) + sha256(Path(job["receptor_pdb"]))).encode()
    ).hexdigest()
    if checkpoint.is_file():
        prior = json.loads(checkpoint.read_text(encoding="utf-8"))
        if prior.get("identity_sha256") == identity and prior.get("status") == "succeeded":
            return prior
    result = {key: value for key, value in job.items() if key != "checkpoint"}
    result["identity_sha256"] = identity
    try:
        report = run_posebusters(Path(job["raw_sdf"]), Path(job["true_sdf"]), Path(job["receptor_pdb"]))
        result.update(report)
        result["pb_valid_all"] = all(truthy(report.get(f"pb_{field}")) for field in PB_FIELDS)
        result["raw_accuracy"] = bool(float(job["rmsd"]) < 2.0)
        result["joint_success"] = bool(result["raw_accuracy"] and result["pb_valid_all"])
        result["status"] = "succeeded"
    except Exception as error:
        result.update(status="error", error=f"{type(error).__name__}:{error}", pb_valid_all=False,
                      raw_accuracy=bool(float(job["rmsd"]) < 2.0), joint_success=False)
    atomic_json(checkpoint, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--expected-count", type=int, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    checkpoint_dir = args.checkpoint_dir.resolve()
    output_prefix = args.output_prefix.resolve()
    checkpoint_dir.relative_to(ROOT.resolve())
    output_prefix.relative_to(ROOT.resolve())
    if args.workers > (os.cpu_count() or 1) - 30:
        raise ValueError("workers must leave at least 30 logical CPUs unassigned")
    table = pd.read_csv(args.metadata).sort_values("case")
    if len(table) != args.expected_count:
        raise RuntimeError(f"expected {args.expected_count} rows, found {len(table)}")
    if args.limit is not None:
        table = table.head(args.limit)
    jobs = []
    for row in table.to_dict("records"):
        true_sdf = RNP / "ground_truth" / str(row["target"]) / "ligand_files" / f"{row['ligand_instance_chain']}.sdf"
        jobs.append(dict(case=str(row["case"]), target=str(row["target"]),
                         ligand_instance_chain=str(row["ligand_instance_chain"]),
                         model_ligand_chain_rmsd=str(row["model_ligand_chain_rmsd"]),
                         prediction=str(row["prediction"]), pb_file=str(row["pb_file"]),
                         raw_sdf=str(row["pb_file"]), receptor_pdb=str(row["receptor_pdb"]),
                         true_sdf=str(true_sdf), rmsd=float(row["rmsd"]), public_lddt_pli=float(row["public_lddt_pli"]),
                         case_idx=int(row["case_idx"]), checkpoint=str(checkpoint_dir / str(row["case"]) / "result.json")))
    if args.workers == 1:
        rows = [evaluate(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(evaluate, jobs))
    frame = pd.DataFrame(rows).sort_values("case")
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_prefix.with_name(output_prefix.name + "_paired.csv.tmp")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, output_prefix.with_name(output_prefix.name + "_paired.csv"))
    summary = dict(requested=len(frame), succeeded=int(frame.status.eq("succeeded").sum()),
                   failures=int((~frame.status.eq("succeeded")).sum()),
                   rmsd_success=int(frame.raw_accuracy.sum()), physical_valid=int(frame.pb_valid_all.sum()),
                   joint_success=int(frame.joint_success.sum()), fixed_denominator=args.expected_count,
                   native_coordinates_used="offline_evaluator_only")
    atomic_json(output_prefix.with_name(output_prefix.name + "_summary.json"), summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    if summary["failures"]:
        raise SystemExit(f"{summary['failures']} evaluation failures")


if __name__ == "__main__":
    main()
