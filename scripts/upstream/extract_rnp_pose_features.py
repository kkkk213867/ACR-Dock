#!/usr/bin/env python3
"""Extract label-free pose/ensemble features from Runs-N-Poses Boltz2 CIFs."""

from __future__ import annotations

import argparse
import os
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RNP = Path(os.environ.get("ACR_RNP_ROOT", str(ROOT / "data/runs_n_poses")))
PREDICTION_ROOT = Path(os.environ.get("ACR_PREDICTION_ROOT", str(RNP / "prediction_files")))
METHODS = {
    "af3": ("af3.csv", "af3"),
    "af3_no_template": ("af3_no_template.csv", "af3_no_templ"),
    "boltz": ("boltz.csv", "boltz"),
    "boltz1x": ("boltz1x.csv", "boltz1x"),
    "boltz2": ("boltz2.csv", "boltz2"),
    "chai": ("chai.csv", "chai"),
    "protenix": ("protenix.csv", "protenix"),
}
POLAR = {"N", "O", "S"}


def _coords(atom) -> np.ndarray:
    return np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=np.float64)


def _raw_cif_selection(path: Path, model_chain: str):
    """Fallback for valid Protenix CIFs whose asym naming Gemmi cannot build."""
    block = gemmi.cif.read_file(str(path)).sole_block()
    group = list(block.find_values("_atom_site.group_PDB"))
    elem = list(block.find_values("_atom_site.type_symbol"))
    atom_name = list(block.find_values("_atom_site.label_atom_id"))
    asym = list(block.find_values("_atom_site.label_asym_id"))
    seq = list(block.find_values("_atom_site.label_seq_id"))
    xs = list(block.find_values("_atom_site.Cartn_x"))
    ys = list(block.find_values("_atom_site.Cartn_y"))
    zs = list(block.find_values("_atom_site.Cartn_z"))
    n = len(group)
    if not all(len(x) == n for x in [elem, atom_name, asym, seq, xs, ys, zs]):
        raise ValueError("inconsistent raw _atom_site columns")
    ligand_chains = []
    for i in range(n):
        if group[i].upper() == "HETATM" and elem[i].upper() != "H" and asym[i] not in ligand_chains:
            ligand_chains.append(asym[i])
    index = max(0, ord(str(model_chain)[0].upper()) - ord("B"))
    if index >= len(ligand_chains):
        raise ValueError(f"cannot map model ligand chain {model_chain} onto {ligand_chains}")
    ligand_asym = ligand_chains[index]
    ligand, protein, residue_keys, anchors = [], [], [], {}
    for i in range(n):
        symbol = elem[i].upper()
        if symbol == "H":
            continue
        xyz = np.array([float(xs[i]), float(ys[i]), float(zs[i])], dtype=np.float64)
        if group[i].upper() == "HETATM" and asym[i] == ligand_asym:
            ligand.append((atom_name[i], symbol, xyz))
        elif group[i].upper() == "ATOM":
            protein.append((symbol, xyz))
            residue_keys.append(f"{asym[i]}:{seq[i]}:")
            if atom_name[i] in {"CA", "C4'"}:
                anchors[(asym[i], seq[i], "", atom_name[i])] = xyz
    return ligand, protein, residue_keys, anchors


def parse_pose(item: dict) -> dict:
    target, seed, sample = item["target"], int(item["seed"]), int(item["sample"])
    if not item.get("prediction"):
        raise ValueError("prediction path is required")
    path = Path(item["prediction"])
    result = {**item, "prediction": str(path), "parse_status": "ok"}
    try:
        ligand_chain = str(item["model_ligand_chain_rmsd"])
        try:
            structure = gemmi.read_structure(str(path))
        except RuntimeError as exc:
            if "no structural models" not in str(exc):
                raise
            structure = None
        if structure is None or len(structure) == 0:
            ligand, protein, residue_keys, anchors = _raw_cif_selection(path, ligand_chain)
        else:
            model = structure[0]
            ligand, protein, residue_keys, anchors = [], [], [], {}
            for chain in model:
                for residue in chain:
                    for atom in residue:
                        elem = atom.element.name.upper()
                        if elem == "H":
                            continue
                        xyz = _coords(atom)
                        if chain.name == ligand_chain:
                            ligand.append((atom.name, elem, xyz))
                        elif residue.het_flag == "A":
                            protein.append((elem, xyz))
                            residue_keys.append(f"{chain.name}:{residue.seqid.num}:{residue.seqid.icode}")
                            if atom.name in {"CA", "C4'"}:
                                anchors[(chain.name, residue.seqid.num, residue.seqid.icode, atom.name)] = xyz
        if not ligand or not protein:
            raise ValueError(f"empty selection ligand={len(ligand)} protein={len(protein)}")

        ligand.sort(key=lambda x: x[0])
        lxyz = np.stack([x[2] for x in ligand])
        pxyz = np.stack([x[1] for x in protein])
        lelem = np.array([x[1] for x in ligand], dtype=object)
        pelem = np.array([x[0] for x in protein], dtype=object)
        distances = np.linalg.norm(lxyz[:, None, :] - pxyz[None, :, :], axis=2)
        near45 = distances < 4.5
        near_residues = {residue_keys[j] for j in np.where(near45.any(axis=0))[0]}
        polar_pairs = np.isin(lelem[:, None], list(POLAR)) & np.isin(pelem[None, :], list(POLAR))
        carbon_pairs = (lelem[:, None] == "C") & np.isin(pelem[None, :], ["C", "S"])
        ligand_contacted = near45.any(axis=1)
        min_per_ligand = distances.min(axis=1)
        result.update({
            "ligand_heavy_atoms": len(ligand),
            "protein_heavy_atoms": len(protein),
            "min_protein_distance": float(distances.min()),
            "mean_nearest_distance": float(min_per_ligand.mean()),
            "contacts_4a": int((distances < 4.0).sum()),
            "contacts_4p5a": int(near45.sum()),
            "contacts_6a": int((distances < 6.0).sum()),
            "contacted_ligand_fraction": float(ligand_contacted.mean()),
            "contact_residues": len(near_residues),
            "contact_residues_per_ligand_atom": len(near_residues) / len(ligand),
            "polar_contacts_2p4_3p6a": int((polar_pairs & (distances >= 2.4) & (distances <= 3.6)).sum()),
            "polar_contacts_per_ligand_atom": float((polar_pairs & (distances >= 2.4) & (distances <= 3.6)).sum() / len(ligand)),
            "hydrophobic_contacts_4p5a": int((carbon_pairs & near45).sum()),
            "clashes_1p5a": int((distances < 1.5).sum()),
            "close_contacts_2a": int((distances < 2.0).sum()),
            "ligand_centroid_nearest": float(np.linalg.norm(pxyz - lxyz.mean(axis=0), axis=1).min()),
            "_ligand_names": tuple(x[0] for x in ligand),
            "_ligand_xyz": lxyz,
            "_anchors": anchors,
            "_anchor_sequence": np.stack(list(anchors.values())) if anchors else np.empty((0, 3)),
        })
    except Exception as exc:
        result["parse_status"] = f"error:{type(exc).__name__}:{exc}"
    return result


def align_ligands(group: list[dict]) -> None:
    valid = [x for x in group if x["parse_status"] == "ok"]
    if not valid:
        return
    ref = valid[0]
    ref_anchors = ref["_anchors"]
    aligned = []
    for row in valid:
        common = sorted(set(ref_anchors) & set(row["_anchors"]))
        if len(common) >= 3:
            moving = np.stack([row["_anchors"][k] for k in common])
            fixed = np.stack([ref_anchors[k] for k in common])
        else:
            count = min(len(ref["_anchor_sequence"]), len(row["_anchor_sequence"]))
            if count < 3:
                raise ValueError("fewer than three protein anchors")
            moving = row["_anchor_sequence"][:count]
            fixed = ref["_anchor_sequence"][:count]
        mc, fc = moving.mean(0), fixed.mean(0)
        u, _, vt = np.linalg.svd((moving - mc).T @ (fixed - fc))
        rotation = u @ vt
        if np.linalg.det(rotation) < 0:
            u[:, -1] *= -1
            rotation = u @ vt
        transformed = (row["_ligand_xyz"] - mc) @ rotation + fc
        aligned.append(transformed)
        row["protein_anchor_alignment_rmsd"] = float(
            np.sqrt(np.mean(np.sum((((moving - mc) @ rotation + fc) - fixed) ** 2, axis=1)))
        )

    n = len(valid)
    pair = np.full((n, n), np.nan)
    centroids = np.stack([x.mean(axis=0) for x in aligned])
    centroid_pair = np.linalg.norm(centroids[:, None, :] - centroids[None, :, :], axis=2)
    for i in range(n):
        for j in range(i + 1, n):
            if valid[i]["_ligand_names"] != valid[j]["_ligand_names"]:
                continue
            value = float(np.sqrt(np.mean(np.sum((aligned[i] - aligned[j]) ** 2, axis=1))))
            pair[i, j] = pair[j, i] = value
    for i, row in enumerate(valid):
        distances = pair[i, np.isfinite(pair[i])]
        row["ensemble_size"] = n
        row["consensus_rmsd_mean"] = float(distances.mean()) if len(distances) else 0.0
        row["consensus_rmsd_median"] = float(np.median(distances)) if len(distances) else 0.0
        row["consensus_support_2a"] = float((distances <= 2.0).mean()) if len(distances) else 1.0
        row["consensus_support_4a"] = float((distances <= 4.0).mean()) if len(distances) else 1.0
        centroid_distances = np.delete(centroid_pair[i], i)
        row["centroid_consensus_mean"] = float(centroid_distances.mean()) if len(centroid_distances) else 0.0
        row["centroid_consensus_median"] = float(np.median(centroid_distances)) if len(centroid_distances) else 0.0
        for cutoff, label in [(2.0, "2a"), (4.0, "4a"), (8.0, "8a")]:
            row[f"centroid_support_{label}"] = float((centroid_distances <= cutoff).mean()) if len(centroid_distances) else 1.0
            if all("method" in x for x in valid):
                supported = {valid[j]["method"] for j in range(n) if j != i and centroid_pair[i, j] <= cutoff}
                row[f"method_support_{label}"] = len(supported)

    scores = np.array([float(x["ranking_score"]) for x in valid])
    mean, std = float(scores.mean()), float(scores.std())
    for row in valid:
        row["ensemble_ranking_mean"] = mean
        row["ensemble_ranking_std"] = std
        row["ensemble_ranking_z"] = (float(row["ranking_score"]) - mean) / max(std, 1e-8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val", "cal"], default="train")
    ap.add_argument("--method", choices=sorted(METHODS), default="boltz2")
    ap.add_argument("--splits", type=Path, default=Path("splits/dev_preliminary.csv"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-groups", type=int)
    args = ap.parse_args()

    csv_name, directory = METHODS[args.method]
    labels = pd.read_csv(RNP / "predictions" / csv_name)
    split = pd.read_csv(args.splits)
    split = split[split["split"] == args.split]
    frame = labels.merge(
        split[["system_id", "ligand_instance_chain", "component_id"]],
        left_on=["target", "ligand_instance_chain"],
        right_on=["system_id", "ligand_instance_chain"], how="inner",
    )
    frame = frame[frame["ligand_is_proper"].fillna(False)].copy()
    group_cols = ["target", "ligand_instance_chain"]
    if args.max_groups:
        keep = frame[group_cols].drop_duplicates().head(args.max_groups)
        frame = frame.merge(keep, on=group_cols, how="inner")
    method_root = PREDICTION_ROOT / directory
    frame["prediction"] = [
        str(method_root / str(target) / f"seed-{int(seed)}_sample-{int(sample)}.cif")
        for target, seed, sample in frame[["target", "seed", "sample"]].itertuples(index=False, name=None)
    ]
    columns = [
        "target", "ligand_instance_chain", "component_id", "seed", "sample",
        "ranking_score", "rmsd", "lddt_pli", "bb_rmsd",
        "model_ligand_chain_rmsd", "model_ligand_smiles", "prediction",
    ]
    items = frame[columns].to_dict(orient="records")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(parse_pose, items, chunksize=4))
    grouped: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        grouped.setdefault((row["target"], row["ligand_instance_chain"]), []).append(row)
    for group in grouped.values():
        align_ligands(group)
    for row in rows:
        for key in list(row):
            if key.startswith("_"):
                del row[key]
    output = args.output.resolve()
    cwd = Path.cwd().resolve()
    if cwd not in [output, *output.parents]:
        raise SystemExit("refusing output outside project")
    output.parent.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows).sort_values(group_cols + ["seed", "sample"])
    result.to_csv(output, index=False)
    print(result.groupby("parse_status").size().to_string())
    print(f"wrote {len(result)} poses from {len(grouped)} target-ligand groups to {output}")


if __name__ == "__main__":
    main()
