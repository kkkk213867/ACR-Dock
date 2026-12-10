#!/usr/bin/env python3
"""Reproduce RnP PoseBusters checks and evaluate locked Boltz-2 T0 Top-1 poses."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from posebusters import PoseBusters
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[2]
RNP = Path(os.environ.get("ACR_RNP_ROOT", str(ROOT / "data/runs_n_poses")))
PRED_ROOT = Path(os.environ.get("ACR_PREDICTION_ROOT", str(RNP / "prediction_files")))
CHECK_ROOT = ROOT / "checkpoints/e02_posebusters"
# The checkpoint key includes both the coordinate-mapping implementation and the
# exact paper protocol.  This prevents stale PB 0.4.4 checkpoints from being
# silently reused after the evaluator is upgraded to the PB 0.6.5 protocol.
MAPPING_VERSION = "connectivity_isomorphism_v2_pb065"
PB_FIELDS = [
    "mol_pred_loaded", "mol_true_loaded", "mol_cond_loaded", "sanitization",
    "molecular_formula", "molecular_bonds",
    "double_bond_stereochemistry", "tetrahedral_chirality", "bond_lengths", "bond_angles",
    "internal_steric_clash", "aromatic_ring_flatness", "double_bond_flatness", "internal_energy",
    "minimum_distance_to_protein", "minimum_distance_to_organic_cofactors",
    "minimum_distance_to_inorganic_cofactors",
    "volume_overlap_with_protein", "volume_overlap_with_organic_cofactors",
    "volume_overlap_with_inorganic_cofactors",
]
STANDARD_RESIDUES = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
}


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(obj, indent=2, sort_keys=True, default=scalar) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def scalar(value: object) -> object:
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if np.isnan(value) else float(value)
    if pd.isna(value):
        return None
    return value


def truthy(value: object) -> bool:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(value)
    return str(value).strip().lower() in {"true", "1", "yes"}


def load_atom_site(path: Path) -> dict[str, list[str]]:
    raw = MMCIF2Dict(str(path))
    return {key.replace("_atom_site.", ""): value for key, value in raw.items() if key.startswith("_atom_site.")}


def chain_matches(chain: str, auth: str, label: str) -> bool:
    return chain in {auth, label, auth.rstrip("0"), label.rstrip("0")}


def extract_ligand_coords(cif_path: Path, chain: str) -> tuple[list[str], np.ndarray]:
    columns = load_atom_site(cif_path)
    n_atoms = len(columns["Cartn_x"])
    auth_chains = columns.get("auth_asym_id", columns.get("label_asym_id"))
    label_chains = columns.get("label_asym_id", columns.get("auth_asym_id"))
    elements, coordinates = [], []
    for index in range(n_atoms):
        if not chain_matches(chain, str(auth_chains[index]), str(label_chains[index])):
            continue
        element = str(columns.get("type_symbol", [""] * n_atoms)[index]).strip().capitalize()
        if element.upper() in {"H", "D"}:
            continue
        elements.append(element)
        coordinates.append([float(columns[axis][index]) for axis in ("Cartn_x", "Cartn_y", "Cartn_z")])
    return elements, np.asarray(coordinates, dtype=float)


def write_receptor_pdb(cif_path: Path, out_path: Path) -> int:
    columns = load_atom_site(cif_path)
    n_atoms = len(columns["Cartn_x"])
    auth_chain = columns.get("auth_asym_id", columns.get("label_asym_id"))
    auth_comp = columns.get("auth_comp_id", columns.get("label_comp_id"))
    auth_atom = columns.get("auth_atom_id", columns.get("label_atom_id"))
    auth_seq = columns.get("auth_seq_id", columns.get("label_seq_id", ["1"] * n_atoms))
    elements = columns.get("type_symbol", [""] * n_atoms)
    serial = 1
    with out_path.open("w", encoding="utf-8") as handle:
        for index in range(n_atoms):
            component = str(auth_comp[index]).strip().upper()
            element = str(elements[index]).strip().upper()
            if component not in STANDARD_RESIDUES or element in {"H", "D"}:
                continue
            atom = str(auth_atom[index]).strip()[:4]
            chain = str(auth_chain[index]).strip()[:1] or "A"
            try:
                residue = int(float(str(auth_seq[index]).replace("?", "1")))
            except ValueError:
                residue = 1
            x, y, z = (float(columns[axis][index]) for axis in ("Cartn_x", "Cartn_y", "Cartn_z"))
            handle.write(
                f"ATOM  {serial:5d} {atom:<4s} {component:>3s} {chain}{residue:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {element[:2]:>2s}\n"
            )
            serial += 1
        handle.write("END\n")
    return serial - 1


def atom_fingerprints(elements: list[str], coordinates: np.ndarray) -> np.ndarray:
    distances = cdist(coordinates, coordinates)
    blocks = []
    for element in sorted(set(elements)):
        mask = np.asarray([item == element for item in elements], dtype=bool)
        rows = [np.sort(distances[index, mask]) for index in range(len(elements))]
        width = max(len(row) for row in rows)
        blocks.append(np.vstack([np.pad(row, (0, width - len(row)), constant_values=99.0) for row in rows]))
    return np.hstack(blocks)


def map_pred_to_template(template: Chem.Mol, elements: list[str], coordinates: np.ndarray) -> tuple[np.ndarray, float, str]:
    molecule = Chem.RemoveHs(template, sanitize=False)
    if molecule.GetNumAtoms() != len(elements):
        return np.array([], dtype=int), np.nan, f"atom_count_mismatch:{molecule.GetNumAtoms()}!={len(elements)}"
    true_elements = [atom.GetSymbol().capitalize() for atom in molecule.GetAtoms()]
    if Counter(true_elements) != Counter(elements):
        return np.array([], dtype=int), np.nan, "element_multiset_mismatch"
    conformer = molecule.GetConformer()
    true_coordinates = np.asarray([
        [conformer.GetAtomPosition(index).x, conformer.GetAtomPosition(index).y, conformer.GetAtomPosition(index).z]
        for index in range(molecule.GetNumAtoms())
    ])
    cost = cdist(
        atom_fingerprints(true_elements, true_coordinates),
        atom_fingerprints(elements, coordinates),
        metric="cityblock",
    )
    true_graph = nx.Graph()
    true_graph.add_nodes_from((atom.GetIdx(), {"element": atom.GetSymbol().capitalize()}) for atom in molecule.GetAtoms())
    true_graph.add_edges_from((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) for bond in molecule.GetBonds())
    best_assignment, best_score = None, np.inf
    for covalent_factor in (1.2, 1.1, 1.3, 1.0, 1.4):
        predicted = Chem.RWMol()
        for element in elements:
            predicted.AddAtom(Chem.Atom(element))
        predicted = predicted.GetMol()
        predicted_conformer = Chem.Conformer(len(elements))
        for index, (x, y, z) in enumerate(coordinates):
            predicted_conformer.SetAtomPosition(index, (float(x), float(y), float(z)))
        predicted.AddConformer(predicted_conformer)
        rdDetermineBonds.DetermineConnectivity(predicted, covFactor=covalent_factor, useVdw=True)
        predicted_graph = nx.Graph()
        predicted_graph.add_nodes_from((atom.GetIdx(), {"element": atom.GetSymbol().capitalize()}) for atom in predicted.GetAtoms())
        predicted_graph.add_edges_from((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) for bond in predicted.GetBonds())
        matcher = nx.algorithms.isomorphism.GraphMatcher(
            true_graph,
            predicted_graph,
            node_match=lambda left, right: left["element"] == right["element"],
        )
        for match_index, mapping in enumerate(matcher.isomorphisms_iter()):
            assignment = np.asarray([mapping[index] for index in range(molecule.GetNumAtoms())], dtype=int)
            score = float(np.mean(cost[np.arange(len(assignment)), assignment]))
            if score < best_score:
                best_assignment, best_score = assignment, score
            if match_index >= 99999:
                break
    if best_assignment is None:
        return np.array([], dtype=int), np.nan, "connectivity_isomorphism_failed"
    return best_assignment, best_score, "ok"


def write_predicted_sdf(template_path: Path, elements: list[str], coordinates: np.ndarray, out_path: Path) -> tuple[bool, float, str]:
    template = Chem.SDMolSupplier(str(template_path), removeHs=False)[0]
    if template is None:
        return False, np.nan, "template_sdf_load_failed"
    molecule = Chem.RemoveHs(template, sanitize=False)
    assignment, cost, status = map_pred_to_template(molecule, elements, coordinates)
    if status != "ok":
        return False, cost, status
    predicted = Chem.Mol(molecule)
    conformer = Chem.Conformer(predicted.GetNumAtoms())
    for atom_index, predicted_index in enumerate(assignment):
        x, y, z = coordinates[predicted_index]
        conformer.SetAtomPosition(atom_index, (float(x), float(y), float(z)))
    predicted.RemoveAllConformers()
    predicted.AddConformer(conformer)
    writer = Chem.SDWriter(str(out_path))
    writer.write(predicted)
    writer.close()
    return True, cost, "ok"


def run_posebusters(predicted_sdf: Path, true_sdf: Path, receptor_pdb: Path) -> dict[str, object]:
    report = PoseBusters(config="redock").bust(
        mol_pred=str(predicted_sdf), mol_true=str(true_sdf), mol_cond=str(receptor_pdb), full_report=True
    ).reset_index().iloc[0]
    return {f"pb_{key}": scalar(value) for key, value in report.items()}


def case_id(job: dict) -> str:
    payload = MAPPING_VERSION + "|" + "|".join(
        str(job.get(key, ""))
        for key in ("system_id", "seed", "sample", "true_chain", "model_chain", "ranker")
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def evaluate(job: dict) -> dict:
    identifier = case_id(job)
    checkpoint = CHECK_ROOT / job["mode"] / f"{identifier}.json"
    if checkpoint.is_file():
        return json.loads(checkpoint.read_text(encoding="utf-8"))
    result = {key: scalar(value) for key, value in job.items() if key != "official"}
    result["case_id"] = identifier
    result["mapping_version"] = MAPPING_VERSION
    work = CHECK_ROOT / "generated_inputs" / job["mode"] / identifier
    work.mkdir(parents=True, exist_ok=True)
    true_sdf = RNP / "ground_truth" / job["system_id"] / "ligand_files" / f"{job['true_chain']}.sdf"
    cif = PRED_ROOT / job["method"] / job["system_id"] / f"seed-{job['seed']}_sample-{job['sample']}.cif"
    result.update({"true_sdf_exists": true_sdf.is_file(), "pred_cif_exists": cif.is_file()})
    try:
        if not true_sdf.is_file() or not cif.is_file():
            result["status"] = "missing_input"
        else:
            elements, coordinates = extract_ligand_coords(cif, job["model_chain"])
            result["pred_ligand_atoms"] = len(elements)
            predicted_sdf, receptor_pdb = work / "predicted.sdf", work / "receptor.pdb"
            ok, mapping_cost, mapping_status = write_predicted_sdf(true_sdf, elements, coordinates, predicted_sdf)
            result.update({"mapping_status": mapping_status, "mapping_cost": scalar(mapping_cost)})
            result["receptor_atoms"] = write_receptor_pdb(cif, receptor_pdb)
            if not ok:
                result["status"] = "mapping_failed"
            else:
                result.update(run_posebusters(predicted_sdf, true_sdf, receptor_pdb))
                result["status"] = "succeeded"
    except Exception as error:
        result.update({"status": "error", "error": f"{type(error).__name__}:{error}", "traceback": traceback.format_exc(limit=8)})
    result["pb_valid_all"] = result.get("status") == "succeeded" and all(truthy(result.get(f"pb_{field}")) for field in PB_FIELDS)
    if job.get("official"):
        agreements = {}
        for field in PB_FIELDS:
            reproduced, official = scalar(result.get(f"pb_{field}")), scalar(job["official"].get(field))
            agreements[field] = reproduced == official
        result.update({"official_fields_compared": len(agreements), "official_fields_agree": sum(agreements.values()), "official_exact_agreement": all(agreements.values())})
        result["official_disagreements"] = [field for field, agrees in agreements.items() if not agrees]
    atomic_json(checkpoint, result)
    return result


def deterministic_head(frame: pd.DataFrame, limit: int) -> pd.DataFrame:
    keys = frame.apply(lambda row: hashlib.sha256(f"{row['system_id']}|{row['seed']}|{row['sample']}|{row['true_chain']}".encode()).hexdigest(), axis=1)
    selected = frame.assign(_selection_hash=keys).sort_values("_selection_hash")
    return selected.head(limit) if limit > 0 else selected


def validation_jobs(limit: int) -> list[dict]:
    official = pd.read_csv(RNP / "posebusters_results/boltz.csv")
    predictions = pd.read_csv(RNP / "predictions/boltz.csv", low_memory=False)
    merged = official.merge(
        predictions,
        left_on=["system_id", "seed", "sample", "ligand_chain", "molecule"],
        right_on=["target", "seed", "sample", "ligand_instance_chain", "model_ligand_chain_rmsd"],
        how="left",
        suffixes=("_official", "_prediction"),
    )
    merged["true_chain"] = merged["ligand_chain"]
    merged["model_chain"] = merged["model_ligand_chain_rmsd"]
    merged = deterministic_head(merged, limit)
    jobs = []
    for _, row in merged.iterrows():
        jobs.append({
            "mode": "validate", "method": "boltz", "system_id": row.system_id,
            "seed": int(row.seed), "sample": int(row["sample"]), "true_chain": row.true_chain,
            "model_chain": row.model_chain, "official": {field: scalar(row[field]) for field in PB_FIELDS},
        })
    return jobs


def boltz2_jobs(limit: int) -> list[dict]:
    frame = pd.read_csv(ROOT / "results/tables/public_boltz2_t0_top1_per_episode.csv")
    frame = frame.rename(columns={
        "target": "system_id",
        "ligand_instance_chain": "true_chain",
        "model_ligand_chain_rmsd": "model_chain",
    })
    frame = deterministic_head(frame, limit)
    return [{
        "mode": "boltz2", "method": "boltz2", "episode_id": row.group_key,
        "system_id": row.system_id, "seed": int(row.seed), "sample": int(row["sample"]),
        "true_chain": row.true_chain, "model_chain": row.model_chain,
        "ranker": row.ranker,
        "public_rmsd": scalar(row.rmsd), "public_lddt_pli": scalar(row.lddt_pli),
    } for _, row in frame.iterrows()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["validate", "boltz2"], required=True)
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    jobs = validation_jobs(args.limit) if args.mode == "validate" else boltz2_jobs(args.limit)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(evaluate, job) for job in jobs]
        for future in as_completed(futures):
            results.append(future.result())
    frame = pd.DataFrame(results).sort_values("case_id")
    table = ROOT / f"results/tables/e02_posebusters_{args.mode}.csv"
    table.parent.mkdir(parents=True, exist_ok=True)
    temporary = table.with_suffix(table.suffix + f".tmp.{os.getpid()}")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, table)
    summary = {
        "mode": args.mode, "requested": len(jobs), "succeeded": int(frame.status.eq("succeeded").sum()),
        "mapping_ok": int(frame.mapping_status.eq("ok").sum()) if "mapping_status" in frame else 0,
        "pb_valid_all_count": int(frame.pb_valid_all.map(truthy).sum()),
        "pb_valid_all_rate_fixed_denominator": float(frame.pb_valid_all.map(truthy).mean()),
        "status_counts": frame.status.value_counts(dropna=False).to_dict(),
        "versions": {
            package: importlib.metadata.version(package)
            for package in ("posebusters", "biopython", "rdkit")
        },
        "mapping_version": MAPPING_VERSION,
        "selection": "ascending sha256(system_id|seed|sample|true_chain)",
    }
    if args.mode == "validate":
        total_fields = int(frame.official_fields_compared.sum())
        agreed_fields = int(frame.official_fields_agree.sum())
        summary.update({
            "official_field_agreement_rate": agreed_fields / max(1, total_fields),
            "official_exact_case_agreement_rate": float(frame.official_exact_agreement.map(truthy).mean()),
            "pass_98pct": agreed_fields / max(1, total_fields) >= 0.98,
        })
    atomic_json(ROOT / f"results/tables/e02_posebusters_{args.mode}.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    if args.mode == "validate" and not summary["pass_98pct"]:
        raise SystemExit("official PoseBusters agreement below 98%")


if __name__ == "__main__":
    main()
