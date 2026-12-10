#!/usr/bin/env python3
"""Transfer GNINA-minimized coordinates into a Boltz CIF without losing bond tables."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import gemmi
from rdkit import Chem


def read_sdf(path: Path):
    supplier = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=False)
    mol = next((m for m in supplier if m is not None), None)
    if mol is None:
        raise ValueError(f"no readable molecule in {path}")
    return mol


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--original-cif", type=Path, required=True)
    ap.add_argument("--input-sdf", type=Path, required=True,
                    help="Ligand SDF extracted before minimization")
    ap.add_argument("--minimized-sdf", type=Path, required=True)
    ap.add_argument("--output-cif", type=Path, required=True)
    ap.add_argument("--ligand-chain", default="B")
    ap.add_argument("--max-map-distance", type=float, default=0.15)
    args = ap.parse_args()

    before = read_sdf(args.input_sdf)
    after = read_sdf(args.minimized_sdf)
    after_heavy = Chem.RemoveHs(after, sanitize=False)
    if before.GetNumAtoms() != after_heavy.GetNumAtoms():
        raise ValueError(
            f"GNINA changed the heavy-atom count: {before.GetNumAtoms()} -> "
            f"{after_heavy.GetNumAtoms()}"
        )
    match = after_heavy.GetSubstructMatch(before, useChirality=False)
    if len(match) != before.GetNumAtoms():
        # Some GNINA/OpenBabel builds alter formal bond annotations while adding
        # hydrogens. In that case the heavy atoms remain in their input order.
        before_symbols = [a.GetSymbol() for a in before.GetAtoms()]
        after_symbols = [a.GetSymbol() for a in after_heavy.GetAtoms()]
        if before_symbols != after_symbols:
            raise ValueError("could not establish a safe heavy-atom graph mapping")
        match = tuple(range(before.GetNumAtoms()))

    conf0, conf1 = before.GetConformer(), after_heavy.GetConformer()
    sdf_heavy = []
    for i, atom in enumerate(before.GetAtoms()):
        if atom.GetAtomicNum() > 1:
            p = conf0.GetAtomPosition(i)
            q = conf1.GetAtomPosition(match[i])
            sdf_heavy.append((i, atom.GetSymbol().upper(), (p.x, p.y, p.z), (q.x, q.y, q.z)))

    doc = gemmi.cif.read_file(str(args.original_cif))
    block = doc.sole_block()
    asym = block.find_values("_atom_site.label_asym_id")
    elems = block.find_values("_atom_site.type_symbol")
    xs = block.find_values("_atom_site.Cartn_x")
    ys = block.find_values("_atom_site.Cartn_y")
    zs = block.find_values("_atom_site.Cartn_z")
    if not (len(asym) == len(elems) == len(xs) == len(ys) == len(zs)):
        raise ValueError("inconsistent _atom_site columns")

    candidates = []
    for row in range(len(asym)):
        if asym[row] == args.ligand_chain and elems[row].upper() != "H":
            candidates.append((row, elems[row].upper(), (float(xs[row]), float(ys[row]), float(zs[row]))))
    if len(candidates) != len(sdf_heavy):
        raise ValueError(f"heavy atom mismatch: CIF={len(candidates)} SDF={len(sdf_heavy)}")

    # The extraction preserves geometry but may reorder atoms. Element-constrained
    # nearest matching is unambiguous at the sub-millangstrom extraction tolerance.
    unused = set(range(len(sdf_heavy)))
    mapping = []
    for row, elem, xyz in candidates:
        options = []
        for j in unused:
            _, selem, sxyz, _ = sdf_heavy[j]
            if selem != elem:
                continue
            dist = math.dist(xyz, sxyz)
            options.append((dist, j))
        if not options:
            raise ValueError(f"no SDF atom with element {elem} for CIF row {row}")
        dist, j = min(options)
        if dist > args.max_map_distance:
            raise ValueError(f"unsafe coordinate mapping distance {dist:.4f} A at CIF row {row}")
        unused.remove(j)
        mapping.append((row, j, dist))

    for row, j, _ in mapping:
        q = sdf_heavy[j][3]
        xs[row], ys[row], zs[row] = (f"{q[0]:.3f}", f"{q[1]:.3f}", f"{q[2]:.3f}")

    args.output_cif.parent.mkdir(parents=True, exist_ok=True)
    doc.write_file(str(args.output_cif))
    print(f"wrote {args.output_cif}; mapped {len(mapping)} heavy atoms; "
          f"max pre-min distance={max(d for _, _, d in mapping):.6f} A")


if __name__ == "__main__":
    main()
