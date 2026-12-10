#!/usr/bin/env python3
"""Apply PoseX's official restrained OpenMM relaxation to fixed ligand poses."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def coordinates(mol: Chem.Mol) -> np.ndarray:
    return np.asarray(mol.GetConformer().GetPositions(), dtype=float)


def displacement_summary(source: Path, relaxed_output: Path) -> dict[str, float]:
    source_mol = Chem.SDMolSupplier(str(source), removeHs=False)[0]
    relaxed_mol = Chem.SDMolSupplier(str(relaxed_output), removeHs=False)[0]
    if relaxed_mol is None or source_mol is None or source_mol.GetNumAtoms() != relaxed_mol.GetNumAtoms():
        raise ValueError("cannot compare source and relaxed ligand atom coordinates")
    delta = coordinates(relaxed_mol) - coordinates(source_mol)
    heavy = np.asarray([atom.GetAtomicNum() > 1 for atom in relaxed_mol.GetAtoms()], dtype=bool)
    norms = np.linalg.norm(delta[heavy], axis=1)
    return {
        "heavy_atom_displacement_rmsd_a": float(np.sqrt(np.mean(norms**2))),
        "heavy_atom_displacement_max_a": float(np.max(norms)),
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def validate_cuda(platform: str) -> None:
    if platform.startswith("CUDA") and not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("set CUDA_VISIBLE_DEVICES explicitly")


def run_one(row: dict[str, object], args: argparse.Namespace, residue_tables: object) -> dict[str, object]:
    case_idx = int(row["case_idx"])
    target_dir = str(row["target_dir"])
    rank = int(row["flowdock_rank"])
    source_sdf = Path(str(row["outfile"])).resolve()
    receptor_pdb = Path(str(row["receptor_pdb"])).resolve()
    pdb_id = str(row.get("pdb_id") or target_dir.split("_", 1)[0]).upper()
    cif = args.cif_dir / f"{pdb_id}.cif" if args.cif_dir else None
    cif_for_fixer = cif if cif and cif.is_file() else None
    outdir = args.outdir / f"case_{case_idx:04d}" / f"rank_{rank:02d}"
    record: dict[str, object] = {
        "case_idx": case_idx,
        "target_dir": target_dir,
        "flowdock_rank": rank,
        "source_sdf": str(source_sdf),
        "source_sdf_sha256": sha256(source_sdf),
        "source_receptor_pdb": str(receptor_pdb),
        "source_receptor_pdb_sha256": sha256(receptor_pdb),
        "receptor_pdb": str(receptor_pdb),
        "receptor_pdb_sha256": sha256(receptor_pdb),
        "ligand_sdf": str(row.get("ligand_sdf", "")),
        "pdb_id": pdb_id,
        "cif_path": str(cif_for_fixer) if cif_for_fixer else "",
        "cif_sha256": sha256(cif_for_fixer) if cif_for_fixer else "",
        "outfile": "",
        "extract_ok": False,
        "returncode": 1,
        "status": "failed",
        "error": "",
        "elapsed_seconds": "",
        "selection": "rank1_then_PoseX_official_restrained_relax",
        "postprocessor_reference_free": True,
        "posex_ligand_ff": "openff-2.1.0",
        "posex_charge": "mmff94",
        "posex_receptor_ff": "amber14/protein.ff14SB+implicit/obc2",
        "posex_restraint": "mainchain_CA_C_N_O_stiffness_10",
        "posex_platform": args.platform,
        "posex_max_iteration": args.max_iteration,
    }
    try:
        if not source_sdf.is_file() or not receptor_pdb.is_file():
            raise FileNotFoundError("missing frozen input SDF or receptor PDB")
        outdir.mkdir(parents=True, exist_ok=False)
        from dataset.utils.openmm_helper import ProLigRelax
        from dataset.utils.pdb_process import fixer_into_protein_mol, ligand_rdmol_to_file, pdb_to_fixer, protein_mol_to_file

        started = time.monotonic()
        fixer = pdb_to_fixer(receptor_pdb, cif_for_fixer)
        protein = fixer_into_protein_mol(fixer, residue_tables)
        protein_mol_to_file(protein, outdir / "posex_input_prepared_receptor.pdb")
        relaxer = ProLigRelax(
            protein,
            missing_residues=[],
            platform=args.platform,
            ligand_ff="openff",
            charge_name="mmff94",
            is_restrain=(True, "main"),
            max_iteration=args.max_iteration,
        )
        relaxed_receptor, relaxed_ligand = relaxer.prepare_one_cplx_and_relax(source_sdf)
        output_sdf = outdir / "posex_restrained_relax.sdf"
        output_pdb = outdir / "posex_restrained_relax_receptor.pdb"
        ligand_rdmol_to_file(relaxed_ligand, output_sdf)
        protein_mol_to_file(relaxed_receptor, output_pdb)
        record.update(displacement_summary(source_sdf, output_sdf))
        record.update(
            outfile=str(output_sdf.resolve()),
            output_sdf_sha256=sha256(output_sdf),
            relaxed_receptor_pdb=str(output_pdb.resolve()),
            relaxed_receptor_pdb_sha256=sha256(output_pdb),
            evaluation_receptor_pdb=str(output_pdb.resolve()),
            elapsed_seconds=time.monotonic() - started,
            extract_ok=True,
            returncode=0,
            status="ok",
        )
    except Exception as exc:  # Keep the diagnostic cohort auditable even when a protein cannot be parameterized.
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc()
    return record
