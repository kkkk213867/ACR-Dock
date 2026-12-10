#!/usr/bin/env python3
"""Run PoseX's official restrained relaxation with per-case checkpoints.

The numerical implementation is imported unchanged from the frozen PoseX wrapper
in the source repository.  This driver adds only bounded parallelism, atomic
checkpoints, and restart handling around independent cases.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


_MODULE = None
_RESIDUE_TABLES = None
_CONFIG = None


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def within_project(path: Path, project: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(project.resolve())
    except ValueError as exc:
        raise ValueError(f"write path escapes project: {resolved}") from exc
    return resolved


def identity(row: dict, platform: str, max_iteration: int, cif_dir: Path | None) -> str:
    pdb_id = str(row.get("pdb_id") or str(row["target_dir"]).split("_", 1)[0]).upper()
    cif = cif_dir / f"{pdb_id}.cif" if cif_dir else None
    payload = {
        "case_idx": int(row["case_idx"]),
        "target_dir": str(row["target_dir"]),
        "source_sdf_sha256": file_sha256(Path(row["outfile"])),
        "receptor_pdb_sha256": file_sha256(Path(row["receptor_pdb"])),
        "platform": platform,
        "max_iteration": max_iteration,
        "cif_sha256": file_sha256(cif) if cif and cif.is_file() else "",
        "protocol": "PoseX_official_restrained_relax_raw_DiffDockL_v1",
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def init_worker(wrapper: str, project: str, outdir: str, checkpoint_dir: str,
                platform: str, max_iteration: int, cif_dir: str | None) -> None:
    global _MODULE, _RESIDUE_TABLES, _CONFIG
    wrapper_path = Path(wrapper)
    spec = importlib.util.spec_from_file_location("posex_official_wrapper", wrapper_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {wrapper_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from dataset.utils.pdb_helper import load_amber_xml

    _MODULE = module
    _RESIDUE_TABLES = load_amber_xml()
    _CONFIG = {
        "project": Path(project),
        "outdir": Path(outdir),
        "checkpoint_dir": Path(checkpoint_dir),
        "platform": platform,
        "max_iteration": max_iteration,
        "cif_dir": Path(cif_dir) if cif_dir else None,
    }


def run_case(row: dict) -> dict:
    assert _MODULE is not None and _RESIDUE_TABLES is not None and _CONFIG is not None
    case_idx = int(row["case_idx"])
    rank = int(row["flowdock_rank"])
    checkpoint = _CONFIG["checkpoint_dir"] / f"case_{case_idx:04d}.json"
    expected_identity = identity(
        row, _CONFIG["platform"], _CONFIG["max_iteration"], _CONFIG["cif_dir"]
    )
    if checkpoint.exists():
        prior = json.loads(checkpoint.read_text(encoding="utf-8"))
        if prior.get("identity_sha256") == expected_identity:
            prior["resumed"] = True
            return prior
        raise RuntimeError(f"checkpoint identity mismatch: {checkpoint}")

    exact_outdir = _CONFIG["outdir"] / f"case_{case_idx:04d}" / f"rank_{rank:02d}"
    if exact_outdir.exists():
        quarantine = (_CONFIG["project"] / "quarantine" / "posex_official_incomplete" /
                      f"case_{case_idx:04d}_rank_{rank:02d}_{int(time.time())}_{os.getpid()}")
        quarantine.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(exact_outdir), str(quarantine))

    args = SimpleNamespace(
        outdir=_CONFIG["outdir"], cif_dir=_CONFIG["cif_dir"],
        platform=_CONFIG["platform"], max_iteration=_CONFIG["max_iteration"],
    )
    record = _MODULE.run_one(row, args, _RESIDUE_TABLES)
    record["identity_sha256"] = expected_identity
    record["resumed"] = False
    record["selection"] = "raw_DiffDockL_rank1_then_PoseX_official_restrained_relax"
    record["protocol_scope"] = "same frozen PoseX-614 raw poses; no native coordinates"
    atomic_json(checkpoint, record)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-generation-table", type=Path, required=True)
    parser.add_argument("--output-metrics", type=Path, required=True)
    parser.add_argument("--official-wrapper", type=Path, required=True)
    parser.add_argument("--cif-dir", type=Path)
    parser.add_argument("--platform", default="CPU:16")
    parser.add_argument("--max-iteration", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--expected-count", type=int, required=True)
    parser.add_argument("--fault-after", type=int)
    args = parser.parse_args()

    project = Path.cwd().resolve()
    outdir = within_project(args.outdir, project)
    checkpoint_dir = within_project(args.checkpoint_dir, project)
    generation_path = within_project(args.output_generation_table, project)
    metrics_path = within_project(args.output_metrics, project)
    if args.workers < 1 or args.workers > max(1, (os.cpu_count() or 1) - 30):
        raise ValueError("worker count must leave at least 30 logical CPUs")
    table = pd.read_csv(args.input_manifest)
    required = {"case_idx", "target_dir", "flowdock_rank", "outfile", "receptor_pdb"}
    if missing := required.difference(table.columns):
        raise ValueError(f"missing manifest columns: {sorted(missing)}")
    if len(table) != args.expected_count:
        raise ValueError(f"expected {args.expected_count} rows, found {len(table)}")
    table = table.sort_values(["case_idx", "target_dir"])
    if args.limit is not None:
        table = table.head(args.limit)

    records = []
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=init_worker,
        initargs=(str(args.official_wrapper.resolve()), str(project), str(outdir),
                  str(checkpoint_dir), args.platform, args.max_iteration,
                  str(args.cif_dir.resolve()) if args.cif_dir else None),
    ) as pool:
        futures = [pool.submit(run_case, row) for row in table.to_dict("records")]
        for future in as_completed(futures):
            records.append(future.result())
            if args.fault_after is not None and len(records) >= args.fault_after:
                for pending in futures:
                    pending.cancel()
                raise RuntimeError(f"injected fault after {len(records)} completed cases")

    frame = pd.DataFrame(records).sort_values(["case_idx", "target_dir"])
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(metrics_path, index=False)
    generation = frame.copy()
    successful = generation["extract_ok"].fillna(False).astype(bool)
    generation.loc[successful, "receptor_pdb"] = generation.loc[successful, "evaluation_receptor_pdb"]
    generation["evaluation_receptor"] = np.where(
        successful, "PoseX_relaxed_receptor", "source_receptor_unrelaxed"
    )
    columns = ["case_idx", "target_dir", "flowdock_rank", "outfile", "receptor_pdb",
               "ligand_sdf", "extract_ok", "selection", "evaluation_receptor"]
    generation[columns].to_csv(generation_path, index=False)
    print(json.dumps({
        "rows_requested": len(frame),
        "rows_ok": int(successful.sum()),
        "rows_failed": int((~successful).sum()),
        "resumed": int(frame["resumed"].fillna(False).sum()),
        "platform": args.platform,
        "workers": args.workers,
    }, indent=2))


if __name__ == "__main__":
    main()
