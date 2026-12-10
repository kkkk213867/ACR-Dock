#!/usr/bin/env python3
"""Official paired OST/PoseBusters evaluation of frozen RnP CTMP outputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from posebusters_utils import PB_FIELDS, run_posebusters, truthy


ROOT = Path(__file__).resolve().parents[2]
GT_ROOT = Path(os.environ.get("ACR_REFERENCE_ROOT", str(ROOT / "data/runs_n_poses/ground_truth")))
OST = Path(os.environ.get("ACR_OST", "ost"))
CHEMLIB = Path(os.environ.get("OST_COMPOUNDS_CHEMLIB", str(ROOT / "data/compounds.chemlib")))
CONVERTER = (ROOT / "scripts/transfer_coordinates.py").resolve()


def within_project(path: Path) -> Path:
    resolved = path.resolve()
    resolved.relative_to(ROOT.resolve())
    return resolved


def jsonable(value):
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if pd.isna(value):
        return None
    return value


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=jsonable) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def assigned_score(block: dict, reference_name: str) -> float | None:
    rows = [
        row for row in block.get("assigned_scores", [])
        if Path(str(row.get("reference_ligand", ""))).name == reference_name
    ]
    return float(rows[0]["score"]) if rows else None


def evaluate(job: dict) -> dict:
    checkpoint = Path(job["checkpoint"])
    if checkpoint.is_file():
        prior = json.loads(checkpoint.read_text(encoding="utf-8"))
        if prior.get("status") == "succeeded":
            if "ost_assigned" not in prior:
                prior["ost_assigned"] = bool(
                    prior.get("ctmp_rmsd") is not None
                    and prior.get("ctmp_lddt_pli") is not None
                )
                atomic_json(checkpoint, prior)
            return prior
    result = {key: jsonable(value) for key, value in job.items() if key != "checkpoint"}
    converted = Path(job["converted_cif"])
    ost_json = Path(job["ost_json"])
    try:
        converted.parent.mkdir(parents=True, exist_ok=True)
        if not converted.is_file() or converted.stat().st_size == 0:
            command = [
                sys.executable, str(CONVERTER),
                "--original-cif", job["original_cif"],
                "--input-sdf", job["raw_sdf"],
                "--minimized-sdf", job["ctmp_sdf"],
                "--output-cif", str(converted),
                "--ligand-chain", job["model_ligand_chain"],
            ]
            completed = subprocess.run(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, timeout=120,
            )
            if completed.returncode:
                raise RuntimeError(f"coordinate transfer failed: {completed.stdout[-1500:]}")

        ligand_files = sorted(Path(job["truth_ligand_dir"]).glob("*.sdf"))
        ost_json.parent.mkdir(parents=True, exist_ok=True)
        command = [
            str(OST), "compare-ligand-structures", "-m", str(converted),
            "-rl", *map(str, ligand_files), "-r", job["truth_receptor"],
            "-o", str(ost_json), "--lddt-pli", "--rmsd", "--lddt-pli-amc",
        ]
        environment = os.environ.copy()
        environment["OST_COMPOUNDS_CHEMLIB"] = str(CHEMLIB)
        completed = subprocess.run(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, timeout=300, env=environment,
        )
        if completed.returncode:
            raise RuntimeError(f"OST failed: {completed.stdout[-1500:]}")
        report = json.loads(ost_json.read_text(encoding="utf-8"))
        reference_name = f"{job['truth_ligand_chain']}.sdf"
        ctmp_rmsd = assigned_score(report["rmsd"], reference_name)
        ctmp_lddt = assigned_score(report["lddt_pli"], reference_name)

        pb = run_posebusters(
            Path(job["ctmp_sdf"]), Path(job["truth_sdf"]), Path(job["receptor_pdb"])
        )
        ctmp_physical = all(truthy(pb.get(f"pb_{field}")) for field in PB_FIELDS)
        ost_assigned = ctmp_rmsd is not None and ctmp_lddt is not None
        result.update({key: jsonable(value) for key, value in pb.items()})
        result.update(
            {
                "status": "succeeded",
                "ost_assigned": bool(ost_assigned),
                "ctmp_rmsd": None if ctmp_rmsd is None else float(ctmp_rmsd),
                "ctmp_lddt_pli": None if ctmp_lddt is None else float(ctmp_lddt),
                "ctmp_accuracy": bool(ost_assigned and ctmp_rmsd < 2.0),
                "ctmp_physical": bool(ctmp_physical),
                "ctmp_joint": bool(ost_assigned and ctmp_rmsd < 2.0 and ctmp_physical),
            }
        )
    except Exception as exc:
        result.update({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
    atomic_json(checkpoint, result)
    return result


def exact_mcnemar(left: pd.Series, right: pd.Series) -> dict:
    gains = int((~left & right).sum())
    losses = int((left & ~right).sum())
    n = gains + losses
    if n:
        tail = sum(math.comb(n, k) for k in range(min(gains, losses) + 1)) / (2 ** n)
        p_value = min(1.0, 2.0 * tail)
    else:
        p_value = 1.0
    return {"gains": gains, "losses": losses, "p_exact_two_sided": p_value}


def paired_bootstrap(values: np.ndarray, samples: int = 20000) -> list[float]:
    rng = np.random.default_rng(481133)
    draws = rng.integers(0, len(values), size=(samples, len(values)))
    means = values[draws].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--ctmp-generation", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--expected-count", type=int, default=152)
    args = parser.parse_args()
    checkpoint_dir = within_project(args.checkpoint_dir)
    output_prefix = within_project(args.output_prefix)

    metadata = pd.read_csv(args.metadata).sort_values("case")
    generation = pd.read_csv(args.ctmp_generation).rename(
        columns={"target_dir": "case", "outfile": "ctmp_sdf"}
    )
    table = metadata.merge(
        generation[["case", "ctmp_sdf"]], on="case", validate="one_to_one"
    )
    if len(table) != args.expected_count:
        raise RuntimeError(
            f"expected fixed denominator {args.expected_count}, found {len(table)}"
        )
    if args.limit is not None:
        table = table.head(args.limit)

    jobs = []
    for row in table.to_dict("records"):
        case = str(row["case"])
        target = str(row["target"])
        truth_chain = str(row["ligand_instance_chain"])
        model_chain = str(row["model_ligand_chain_rmsd"])
        truth_dir = GT_ROOT / target
        case_dir = checkpoint_dir / case
        key = hashlib.sha256(case.encode()).hexdigest()[:12]
        jobs.append(
            {
                "case": case,
                "target": target,
                "truth_ligand_chain": truth_chain,
                "model_ligand_chain": model_chain,
                "original_cif": str(Path(row["prediction"]).resolve()),
                "raw_sdf": str(Path(row["pb_file"]).resolve()),
                "ctmp_sdf": str(Path(row["ctmp_sdf"]).resolve()),
                "receptor_pdb": str(Path(row["receptor_pdb"]).resolve()),
                "truth_sdf": str((truth_dir / "ligand_files" / f"{truth_chain}.sdf").resolve()),
                "truth_ligand_dir": str((truth_dir / "ligand_files").resolve()),
                "truth_receptor": str((truth_dir / "receptor.cif").resolve()),
                "raw_rmsd": float(row["rmsd"]),
                "raw_accuracy": bool(float(row["rmsd"]) < 2.0),
                "raw_physical": bool(row["pb_valid_all"]),
                "raw_joint": bool(row["joint_success"]),
                "converted_cif": str(case_dir / f"ctmp_{key}_model_0.cif"),
                "ost_json": str(case_dir / "ost.json"),
                "checkpoint": str(case_dir / "result.json"),
            }
        )
    if args.workers == 1:
        rows = [evaluate(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(evaluate, jobs))
    frame = pd.DataFrame(rows).sort_values("case")
    failures = int((~frame["status"].eq("succeeded")).sum())
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_prefix.with_name(output_prefix.name + "_paired.csv"), index=False)

    summary = {
        "requested_denominator": int(len(table)),
        "completed_pairs": int(len(frame) - failures),
        "evaluation_failures": failures,
        "pb_fields": PB_FIELDS,
    }
    if failures == 0:
        for prefix in ("raw", "ctmp"):
            summary[prefix] = {
                "accuracy_count": int(frame[f"{prefix}_accuracy"].sum()),
                "accuracy_rate": float(frame[f"{prefix}_accuracy"].mean()),
                "physical_count": int(frame[f"{prefix}_physical"].sum()),
                "physical_rate": float(frame[f"{prefix}_physical"].mean()),
                "joint_count": int(frame[f"{prefix}_joint"].sum()),
                "joint_rate": float(frame[f"{prefix}_joint"].mean()),
                "mean_rmsd": float(frame[f"{prefix}_rmsd"].mean()),
            }
        summary["ctmp"]["ost_assigned_count"] = int(frame["ost_assigned"].sum())
        summary["ctmp"]["ost_assigned_rate"] = float(frame["ost_assigned"].mean())
        for metric in ("accuracy", "physical", "joint"):
            left = frame[f"raw_{metric}"].astype(bool)
            right = frame[f"ctmp_{metric}"].astype(bool)
            delta = right.astype(float).to_numpy() - left.astype(float).to_numpy()
            summary[f"{metric}_paired"] = {
                **exact_mcnemar(left, right),
                "delta": float(delta.mean()),
                "bootstrap_95_ci": paired_bootstrap(delta),
            }
        assigned = frame["ost_assigned"].astype(bool)
        rmsd_delta = (
            frame.loc[assigned, "ctmp_rmsd"].to_numpy()
            - frame.loc[assigned, "raw_rmsd"].to_numpy()
        )
        summary["rmsd_delta"] = {
            "assigned_pairs": int(assigned.sum()),
            "mean": float(rmsd_delta.mean()),
            "median": float(np.median(rmsd_delta)),
            "bootstrap_95_ci": paired_bootstrap(rmsd_delta),
        }
    atomic_json(output_prefix.with_name(output_prefix.name + "_summary.json"), summary)
    print(json.dumps(summary, indent=2, sort_keys=True, default=jsonable))


if __name__ == "__main__":
    main()
