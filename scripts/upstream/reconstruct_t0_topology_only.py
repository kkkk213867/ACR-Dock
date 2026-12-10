#!/usr/bin/env python3
"""Reconstruct frozen RnP-T0 ligand poses without reading native coordinates.

Chemical topology is taken from the public `model_ligand_smiles` field and
coordinates are taken from the prediction CIF. A deterministic ETKDG conformer
is used only to break graph-isomorphism ties. Per-case checkpoints are bound to
input hashes and written atomically, so interrupted runs are resumable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, rdDetermineBonds
from scipy.spatial.distance import cdist

from posebusters_utils import extract_ligand_coords, write_receptor_pdb

ROOT = Path(__file__).resolve().parents[2]
RNP = Path(os.environ.get("ACR_RNP_ROOT", str(ROOT / "data/runs_n_poses")))
PRED_ROOT = Path(os.environ.get("ACR_PREDICTION_ROOT", str(RNP / "prediction_files")))
MAPPING_VERSION = "topology_smiles_etkdg_v1"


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


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def project_path(path: Path) -> Path:
    resolved = path.resolve()
    resolved.relative_to(ROOT.resolve())
    return resolved


def heavy_topology(smiles: str) -> Chem.Mol:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError("smiles_parse_failed")
    parameters = Chem.RemoveHsParameters()
    for name in dir(parameters):
        if name.startswith("remove"):
            try:
                setattr(parameters, name, True)
            except (AttributeError, RuntimeError):
                pass
    molecule = Chem.RemoveHs(molecule, parameters, sanitize=False)
    Chem.SanitizeMol(molecule)
    return molecule


def topology_conformer(molecule: Chem.Mol, seed: int) -> Chem.Mol:
    molecule_h = Chem.AddHs(Chem.Mol(molecule))
    parameters = AllChem.ETKDGv3()
    parameters.randomSeed = seed & 0x7FFFFFFF
    status = AllChem.EmbedMolecule(molecule_h, parameters)
    if status != 0:
        parameters.useRandomCoords = True
        status = AllChem.EmbedMolecule(molecule_h, parameters)
    if status != 0:
        raise RuntimeError("topology_conformer_embedding_failed")
    try:
        if AllChem.MMFFHasAllMoleculeParams(molecule_h):
            AllChem.MMFFOptimizeMolecule(molecule_h, maxIters=300)
        else:
            AllChem.UFFOptimizeMolecule(molecule_h, maxIters=300)
    except Exception:
        pass
    return Chem.RemoveHs(molecule_h, sanitize=False)


def fingerprints(elements: list[str], coordinates: np.ndarray) -> np.ndarray:
    distances = cdist(coordinates, coordinates)
    blocks = []
    for element in sorted(set(elements)):
        mask = np.asarray([item == element for item in elements], dtype=bool)
        rows = [np.sort(distances[index, mask]) for index in range(len(elements))]
        width = max(map(len, rows))
        blocks.append(np.vstack([np.pad(row, (0, width - len(row)), constant_values=99.0) for row in rows]))
    return np.hstack(blocks)


def template_graph(molecule: Chem.Mol) -> nx.Graph:
    graph = nx.Graph()
    graph.add_nodes_from((atom.GetIdx(), {"element": atom.GetSymbol().capitalize()}) for atom in molecule.GetAtoms())
    graph.add_edges_from((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) for bond in molecule.GetBonds())
    return graph


def predicted_graph(elements: list[str], coordinates: np.ndarray, factor: float) -> nx.Graph:
    editable = Chem.RWMol()
    for element in elements:
        editable.AddAtom(Chem.Atom(element))
    molecule = editable.GetMol()
    conformer = Chem.Conformer(len(elements))
    for index, xyz in enumerate(coordinates):
        conformer.SetAtomPosition(index, tuple(map(float, xyz)))
    molecule.AddConformer(conformer)
    rdDetermineBonds.DetermineConnectivity(molecule, covFactor=factor, useVdw=True)
    graph = nx.Graph()
    graph.add_nodes_from((index, {"element": element}) for index, element in enumerate(elements))
    graph.add_edges_from((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) for bond in molecule.GetBonds())
    return graph


def assign(molecule: Chem.Mol, elements: list[str], coordinates: np.ndarray, seed: int):
    template_elements = [atom.GetSymbol().capitalize() for atom in molecule.GetAtoms()]
    if molecule.GetNumAtoms() != len(elements):
        raise ValueError(f"atom_count_mismatch:{molecule.GetNumAtoms()}!={len(elements)}")
    if Counter(template_elements) != Counter(elements):
        raise ValueError("element_multiset_mismatch")
    reference = topology_conformer(molecule, seed)
    conformer = reference.GetConformer()
    reference_xyz = np.asarray(conformer.GetPositions(), dtype=float)
    cost = cdist(fingerprints(template_elements, reference_xyz), fingerprints(elements, coordinates), metric="cityblock")
    left = template_graph(molecule)
    best, best_score, best_factor, considered = None, np.inf, None, 0
    for factor in (1.2, 1.1, 1.3, 1.0, 1.4):
        matcher = nx.algorithms.isomorphism.GraphMatcher(
            left, predicted_graph(elements, coordinates, factor),
            node_match=lambda a, b: a["element"] == b["element"],
        )
        for mapping in matcher.isomorphisms_iter():
            assignment = np.asarray([mapping[index] for index in range(len(elements))], dtype=int)
            score = float(np.mean(cost[np.arange(len(elements)), assignment]))
            considered += 1
            if score < best_score:
                best, best_score, best_factor = assignment, score, factor
            if considered >= 100000:
                break
        if best is not None or considered >= 100000:
            break
    if best is None:
        raise RuntimeError("connectivity_isomorphism_failed")
    return best, best_score, best_factor, considered


def write_sdf(molecule: Chem.Mol, assignment: np.ndarray, coordinates: np.ndarray, path: Path) -> None:
    output = Chem.Mol(molecule)
    conformer = Chem.Conformer(output.GetNumAtoms())
    for atom_index, predicted_index in enumerate(assignment):
        conformer.SetAtomPosition(atom_index, tuple(map(float, coordinates[predicted_index])))
    output.RemoveAllConformers()
    output.AddConformer(conformer)
    temporary = path.with_suffix(f".tmp.{os.getpid()}.sdf")
    writer = Chem.SDWriter(str(temporary))
    writer.write(output)
    writer.close()
    if Chem.SDMolSupplier(str(temporary), removeHs=False)[0] is None:
        temporary.unlink(missing_ok=True)
        raise RuntimeError("unparseable_written_sdf")
    os.replace(temporary, path)


def reconstruct(job: dict) -> dict:
    case_dir = Path(job["case_dir"])
    checkpoint, sdf, receptor = case_dir / "result.json", case_dir / "predicted.sdf", case_dir / "receptor.pdb"
    input_hash = sha256(Path(job["prediction"]))
    identity = hashlib.sha256((MAPPING_VERSION + "|" + input_hash + "|" + job["smiles"]).encode()).hexdigest()
    if checkpoint.is_file() and sdf.is_file() and receptor.is_file():
        prior = json.loads(checkpoint.read_text(encoding="utf-8"))
        if prior.get("identity_sha256") == identity and prior.get("status") == "succeeded":
            prior["resumed"] = True
            return prior
    case_dir.mkdir(parents=True, exist_ok=True)
    result = {key: value for key, value in job.items() if key != "case_dir"}
    result.update(mapping_version=MAPPING_VERSION, identity_sha256=identity, input_cif_sha256=input_hash,
                  native_coordinates_read_by_reconstructor=False, predicted_sdf=str(sdf), receptor_pdb=str(receptor), resumed=False)
    try:
        elements, coordinates = extract_ligand_coords(Path(job["prediction"]), job["model_chain"])
        molecule = heavy_topology(job["smiles"])
        seed = int(hashlib.sha256(job["case"].encode()).hexdigest()[:8], 16)
        assignment, score, factor, considered = assign(molecule, elements, coordinates, seed)
        write_sdf(molecule, assignment, coordinates, sdf)
        receptor_tmp = receptor.with_suffix(f".tmp.{os.getpid()}.pdb")
        receptor_atoms = write_receptor_pdb(Path(job["prediction"]), receptor_tmp)
        os.replace(receptor_tmp, receptor)
        result.update(status="succeeded", mapping_score=score, covalent_factor=factor,
                      isomorphisms_considered=considered, predicted_heavy_atoms=len(elements), receptor_atoms=receptor_atoms)
    except Exception as error:
        result.update(status="error", error=f"{type(error).__name__}:{error}")
    atomic_json(checkpoint, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-csv", type=Path, required=True)
    parser.add_argument("--predictions-csv", type=Path, default=RNP / "predictions/boltz2.csv")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--generation", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--expected-count", type=int, default=217)
    parser.add_argument("--inject-failure-after", type=int)
    args = parser.parse_args()
    output_root, generation_path, metadata_path = map(project_path, (args.output_root, args.generation, args.metadata))
    if args.workers < 1 or args.workers > (os.cpu_count() or 1) - 30:
        raise ValueError("workers must leave at least 30 logical CPUs unassigned")
    source = pd.read_csv(args.source_csv)
    source = source.loc[source["ranker"].eq("ranking_score")].copy()
    if len(source) != args.expected_count or source["case_id"].duplicated().any():
        raise RuntimeError(f"expected {args.expected_count} unique frozen cases, found {len(source)}")
    predictions = pd.read_csv(args.predictions_csv, low_memory=False).rename(
        columns={"target": "system_id", "model_ligand_chain_rmsd": "model_chain"}
    )
    keys = ["system_id", "seed", "sample", "model_chain"]
    predictions = predictions[keys + ["model_ligand_smiles"]].drop_duplicates()
    frame = source.merge(predictions, on=keys, how="left", validate="many_to_one").sort_values("case_id")
    if frame["model_ligand_smiles"].isna().any():
        raise RuntimeError("public SMILES missing")
    if args.limit is not None:
        frame = frame.head(args.limit)
    jobs = []
    for row in frame.to_dict("records"):
        prediction = PRED_ROOT / "boltz2" / str(row["system_id"]) / f"seed-{int(row['seed'])}_sample-{int(row['sample'])}.cif"
        jobs.append(dict(case=str(row["case_id"]), target=str(row["system_id"]), seed=int(row["seed"]),
                         sample=int(row["sample"]), truth_chain=str(row["true_chain"]), model_chain=str(row["model_chain"]),
                         ranker=str(row["ranker"]), public_rmsd=float(row["public_rmsd"]),
                         public_lddt_pli=float(row["public_lddt_pli"]), smiles=str(row["model_ligand_smiles"]),
                         prediction=str(prediction), case_dir=str(output_root / "cases" / str(row["case_id"]))))
    if args.inject_failure_after is not None:
        if args.workers != 1:
            raise ValueError("fault injection requires one worker")
        for index, job in enumerate(jobs, 1):
            reconstruct(job)
            if index >= args.inject_failure_after:
                raise RuntimeError(f"injected_failure_after:{index}")
    elif args.workers == 1:
        rows = [reconstruct(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(reconstruct, jobs))
    results = pd.DataFrame(rows).sort_values("case")
    successful = results.loc[results["status"].eq("succeeded")].copy()
    metadata = successful.rename(columns={"predicted_sdf": "pb_file", "truth_chain": "ligand_instance_chain",
                                          "model_chain": "model_ligand_chain_rmsd", "public_rmsd": "rmsd"})
    metadata["case_idx"] = range(1, len(metadata) + 1)
    generation = pd.DataFrame({"case_idx": metadata["case_idx"], "target_dir": metadata["case"],
                               "outfile": metadata["pb_file"], "receptor_pdb": metadata["receptor_pdb"],
                               "extract_ok": True, "flowdock_rank": 1})
    atomic_csv(metadata_path, metadata)
    atomic_csv(generation_path, generation)
    atomic_csv(output_root / "all_cases.csv", results)
    summary = dict(mapping_version=MAPPING_VERSION, requested=len(results), succeeded=len(successful),
                   failed=len(results) - len(successful), native_coordinates_read_by_reconstructor=False,
                   resumed=int(results.get("resumed", pd.Series(False)).astype(bool).sum()))
    atomic_json(generation_path.with_suffix(".json"), summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    if len(successful) != len(results):
        raise SystemExit(f"{len(results) - len(successful)} topology-only reconstructions failed")


if __name__ == "__main__":
    main()
