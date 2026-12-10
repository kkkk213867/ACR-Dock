from __future__ import annotations

from dataclasses import dataclass
import itertools
import math

import torch
from rdkit import Chem

from acrdock.ctmp.certified_projection import (
    CertifiedProjectionConfig,
    clearance_terms,
    max_atom_displacement,
    vdw_radii,
)
from acrdock.ctmp.rigid_projection import rotation_matrix


@dataclass(frozen=True)
class TorsionRotor:
    """A directed acyclic single-bond rotation and its moving atom set."""

    axis_start: int
    axis_end: int
    affected_atoms: tuple[int, ...]


@dataclass(frozen=True)
class TorsionProjectionConfig:
    vdw_scale: float = 0.85
    dual_penalty: float = 30.0
    dual_rate: float = 4.0
    dual_update_interval: int = 5
    max_dual: float = 96.0
    w_displacement: float = 20.0
    w_centroid_anchor: float = 0.1
    w_rotation_regularizer: float = 0.001
    w_torsion_regularizer: float = 0.001
    max_atom_displacement: float = 2.0
    max_translation: float = 1.0
    max_rotation_degrees: float = 15.0
    max_torsion_degrees: float = 30.0
    certificate_clearance_tolerance: float = 0.01
    certificate_bond_tolerance: float = 2e-4
    certificate_angle_tolerance_radians: float = 2e-4
    certificate_anchor_tolerance: float = 4.01
    w_contact_frame: float = 0.0
    contact_anchor_clearance_min: float = 0.02
    contact_anchor_clearance_max: float = 0.80
    contact_anchor_distance_max: float = 5.0
    max_contact_anchors: int = 16
    contact_huber_delta: float = 0.20
    contact_frame_tolerance: float = 1.0


@dataclass(frozen=True)
class ContactFrame:
    ligand_indices: torch.Tensor
    protein_indices: torch.Tensor
    reference_vectors: torch.Tensor


def _heavy_degree(atom: Chem.Atom) -> int:
    return sum(neighbor.GetAtomicNum() > 1 for neighbor in atom.GetNeighbors())


def _component_without_bond(
    adjacency: dict[int, set[int]], start: int, blocked: tuple[int, int]
) -> set[int]:
    left, right = blocked
    pending = [start]
    visited: set[int] = set()
    while pending:
        current = pending.pop()
        if current in visited:
            continue
        visited.add(current)
        for neighbor in adjacency[current]:
            if {current, neighbor} == {left, right}:
                continue
            if neighbor not in visited:
                pending.append(neighbor)
    return visited


def build_torsion_rotors(mol: Chem.Mol) -> tuple[TorsionRotor, ...]:
    """Choose deterministic, non-ring heavy-atom rotors with a minimal moving side."""
    atom_count = mol.GetNumAtoms()
    adjacency = {index: set() for index in range(atom_count)}
    for bond in mol.GetBonds():
        left, right = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        adjacency[left].add(right)
        adjacency[right].add(left)

    rotors: list[TorsionRotor] = []
    all_indices = set(range(atom_count))
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
            continue
        left, right = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        left_atom, right_atom = mol.GetAtomWithIdx(left), mol.GetAtomWithIdx(right)
        if left_atom.GetAtomicNum() == 1 or right_atom.GetAtomicNum() == 1:
            continue
        if _heavy_degree(left_atom) <= 1 or _heavy_degree(right_atom) <= 1:
            continue
        right_component = _component_without_bond(adjacency, right, (left, right))
        left_component = all_indices.difference(right_component)
        if not left_component or not right_component:
            continue
        right_key = (len(right_component), min(right_component))
        left_key = (len(left_component), min(left_component))
        if right_key <= left_key:
            axis_start, axis_end, affected = left, right, right_component
        else:
            axis_start, axis_end, affected = right, left, left_component
        rotors.append(
            TorsionRotor(
                axis_start=axis_start,
                axis_end=axis_end,
                affected_atoms=tuple(sorted(affected)),
            )
        )
    return tuple(rotors)


def build_bond_indices(mol: Chem.Mol) -> torch.Tensor:
    pairs = [(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) for bond in mol.GetBonds()]
    return torch.tensor(pairs, dtype=torch.long) if pairs else torch.empty((0, 2), dtype=torch.long)


def build_angle_indices(mol: Chem.Mol) -> torch.Tensor:
    triples: list[tuple[int, int, int]] = []
    for center in mol.GetAtoms():
        neighbors = sorted(atom.GetIdx() for atom in center.GetNeighbors())
        triples.extend((left, center.GetIdx(), right) for left, right in itertools.combinations(neighbors, 2))
    return torch.tensor(triples, dtype=torch.long) if triples else torch.empty((0, 3), dtype=torch.long)


def _clamp_norm_(vector: torch.Tensor, maximum: float) -> None:
    with torch.no_grad():
        if maximum <= 0:
            vector.zero_()
            return
        norm = torch.linalg.norm(vector)
        if norm > maximum:
            vector.mul_(maximum / norm)


def _global_transform(
    original: torch.Tensor,
    anchor: torch.Tensor,
    translation: torch.Tensor,
    axis_angle: torch.Tensor,
) -> torch.Tensor:
    rotation = rotation_matrix(axis_angle)
    return (original - anchor) @ rotation.T + anchor + translation


def _apply_torsions(
    coords: torch.Tensor, rotors: tuple[TorsionRotor, ...], angles: torch.Tensor
) -> torch.Tensor:
    output = coords
    for rotor, angle in zip(rotors, angles, strict=True):
        origin = output[rotor.axis_start]
        axis = output[rotor.axis_end] - origin
        unit_axis = axis / torch.linalg.vector_norm(axis).clamp_min(1e-8)
        rotation = rotation_matrix(unit_axis * angle)
        indices = torch.tensor(rotor.affected_atoms, dtype=torch.long, device=output.device)
        rotated = (output[indices] - origin) @ rotation.T + origin
        output = output.index_copy(0, indices, rotated)
    return output


def _transform(
    original: torch.Tensor,
    anchor: torch.Tensor,
    translation: torch.Tensor,
    axis_angle: torch.Tensor,
    rotors: tuple[TorsionRotor, ...],
    torsion_angles: torch.Tensor,
) -> torch.Tensor:
    return _apply_torsions(
        _global_transform(original, anchor, translation, axis_angle), rotors, torsion_angles
    )


def _max_bond_error(coords: torch.Tensor, original: torch.Tensor, bonds: torch.Tensor) -> torch.Tensor:
    if not len(bonds):
        return torch.zeros((), dtype=coords.dtype, device=coords.device)
    pairs = bonds.to(device=coords.device)
    current = torch.linalg.vector_norm(coords[pairs[:, 0]] - coords[pairs[:, 1]], dim=-1)
    baseline = torch.linalg.vector_norm(original[pairs[:, 0]] - original[pairs[:, 1]], dim=-1)
    return torch.abs(current - baseline).max()


def _angles(coords: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    left, center, right = indices[:, 0], indices[:, 1], indices[:, 2]
    first = coords[left] - coords[center]
    second = coords[right] - coords[center]
    denominator = torch.linalg.vector_norm(first, dim=-1) * torch.linalg.vector_norm(second, dim=-1)
    cosine = (first * second).sum(dim=-1) / denominator.clamp_min(1e-8)
    return torch.acos(cosine.clamp(-1.0 + 1e-7, 1.0 - 1e-7))


def _max_angle_error(coords: torch.Tensor, original: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    if not len(angles):
        return torch.zeros((), dtype=coords.dtype, device=coords.device)
    indices = angles.to(device=coords.device)
    return torch.abs(_angles(coords, indices) - _angles(original, indices)).max()


def build_safe_contact_frame(
    original: torch.Tensor,
    heavy_indices: torch.Tensor,
    ligand_numbers: torch.Tensor,
    protein_xyz: torch.Tensor,
    protein_numbers: torch.Tensor,
    config: TorsionProjectionConfig,
) -> ContactFrame:
    """Select sparse non-clashing receptor contacts from the input pose only."""
    device = original.device
    empty_indices = torch.empty(0, dtype=torch.long, device=device)
    empty_vectors = torch.empty((0, 3), dtype=original.dtype, device=device)
    if config.max_contact_anchors <= 0:
        return ContactFrame(empty_indices, empty_indices, empty_vectors)

    heavy = heavy_indices.to(device=device, dtype=torch.long)
    distances = torch.cdist(original[heavy], protein_xyz)
    target = config.vdw_scale * (
        vdw_radii(ligand_numbers).to(dtype=original.dtype)[:, None]
        + vdw_radii(protein_numbers).to(dtype=original.dtype)[None, :]
    )
    clearance = distances - target
    midpoint = 0.5 * (config.contact_anchor_clearance_min + config.contact_anchor_clearance_max)
    candidates: list[tuple[float, int, int]] = []
    for local_index, ligand_index in enumerate(heavy.detach().cpu().tolist()):
        row_clearance = clearance[local_index]
        valid = (
            (row_clearance >= config.contact_anchor_clearance_min)
            & (row_clearance <= config.contact_anchor_clearance_max)
            & (distances[local_index] <= config.contact_anchor_distance_max)
        )
        if not bool(valid.any()):
            continue
        protein_index = int(torch.argmin(torch.where(valid, (row_clearance - midpoint).abs(), torch.inf)).item())
        candidates.append((float((row_clearance[protein_index] - midpoint).abs().detach().cpu()), ligand_index, protein_index))

    candidates.sort()
    chosen = candidates[: config.max_contact_anchors]
    if not chosen:
        return ContactFrame(empty_indices, empty_indices, empty_vectors)
    ligand_anchor_indices = torch.tensor([item[1] for item in chosen], dtype=torch.long, device=device)
    protein_anchor_indices = torch.tensor([item[2] for item in chosen], dtype=torch.long, device=device)
    reference_vectors = original[ligand_anchor_indices] - protein_xyz[protein_anchor_indices]
    return ContactFrame(ligand_anchor_indices, protein_anchor_indices, reference_vectors.detach())


def contact_frame_terms(
    coords: torch.Tensor,
    protein_xyz: torch.Tensor,
    contact_frame: ContactFrame,
    config: TorsionProjectionConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not len(contact_frame.ligand_indices):
        zero = torch.zeros((), dtype=coords.dtype, device=coords.device)
        return zero, zero, zero
    current = coords[contact_frame.ligand_indices] - protein_xyz[contact_frame.protein_indices]
    delta = current - contact_frame.reference_vectors
    loss = torch.nn.functional.smooth_l1_loss(
        current,
        contact_frame.reference_vectors,
        beta=max(config.contact_huber_delta, 1e-8),
        reduction="mean",
    )
    distances = torch.linalg.vector_norm(delta, dim=-1)
    return loss, torch.sqrt(delta.square().mean()), distances.max()


def _certificate(
    clearance: dict[str, torch.Tensor],
    bond_error: torch.Tensor,
    angle_error: torch.Tensor,
    anchor_drift: torch.Tensor,
    displacement: torch.Tensor,
    config: TorsionProjectionConfig,
) -> dict[str, bool]:
    checks = {
        "clearance": bool(clearance["max_violation"].detach().cpu() <= config.certificate_clearance_tolerance),
        "bond_geometry": bool(bond_error.detach().cpu() <= config.certificate_bond_tolerance),
        "angle_geometry": bool(angle_error.detach().cpu() <= config.certificate_angle_tolerance_radians),
        "anchor": bool(anchor_drift.detach().cpu() <= config.certificate_anchor_tolerance),
        "displacement": bool(displacement.detach().cpu() <= config.max_atom_displacement + 1e-4),
    }
    checks["passed"] = all(checks.values())
    return checks


def project_torsion_manifold(
    input_coords: torch.Tensor,
    heavy_indices: torch.Tensor,
    ligand_numbers: torch.Tensor,
    protein_xyz: torch.Tensor,
    protein_numbers: torch.Tensor,
    *,
    rotors: tuple[TorsionRotor, ...],
    bond_indices: torch.Tensor,
    angle_indices: torch.Tensor,
    steps: int,
    lr: float,
    config: TorsionProjectionConfig,
    early_stop: bool,
    min_steps: int,
    check_interval: int,
) -> tuple[torch.Tensor, dict[str, object]]:
    """Clear receptor clashes using only SE(3) and acyclic torsion degrees of freedom."""
    if min(steps, min_steps, check_interval) <= 0:
        raise ValueError("steps, min_steps, and check_interval must be positive")
    if min(config.max_translation, config.max_rotation_degrees, config.max_torsion_degrees) < 0:
        raise ValueError("transform bounds must be non-negative")
    if config.contact_anchor_clearance_min < 0 or config.contact_anchor_clearance_max < config.contact_anchor_clearance_min:
        raise ValueError("contact anchor clearance bounds must be non-negative and ordered")

    original = input_coords.detach().clone()
    anchor = original[heavy_indices].mean(dim=0).detach()
    ligand_numbers = ligand_numbers.to(device=original.device, dtype=torch.long)
    protein_numbers = protein_numbers.to(device=original.device, dtype=torch.long)
    translation = torch.zeros(3, dtype=original.dtype, device=original.device, requires_grad=True)
    axis_angle = torch.zeros(3, dtype=original.dtype, device=original.device, requires_grad=True)
    torsion_angles = torch.zeros(len(rotors), dtype=original.dtype, device=original.device, requires_grad=True)
    parameters = [translation]
    if config.max_rotation_degrees > 0:
        parameters.append(axis_angle)
    if len(rotors) and config.max_torsion_degrees > 0:
        parameters.append(torsion_angles)
    optimizer = torch.optim.Adam(parameters, lr=lr)
    dual = torch.zeros(len(heavy_indices), dtype=original.dtype, device=original.device)
    max_rotation_radians = math.radians(config.max_rotation_degrees)
    max_torsion_radians = math.radians(config.max_torsion_degrees)
    history: list[dict[str, object]] = []
    stop_step = steps

    with torch.no_grad():
        initial = clearance_terms(
            original[heavy_indices], ligand_numbers, protein_xyz, protein_numbers, config.vdw_scale
        )
        contact_frame = build_safe_contact_frame(
            original,
            heavy_indices,
            ligand_numbers,
            protein_xyz,
            protein_numbers,
            config,
        )

    def diagnostics(
        coords: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, bool]]:
        clearance = clearance_terms(
            coords[heavy_indices], ligand_numbers, protein_xyz, protein_numbers, config.vdw_scale
        )
        bond_error = _max_bond_error(coords, original, bond_indices)
        angle_error = _max_angle_error(coords, original, angle_indices)
        anchor_drift = torch.linalg.vector_norm(coords[heavy_indices].mean(dim=0) - anchor)
        displacement = max_atom_displacement(coords, original)
        contact_loss, contact_rms, contact_max = contact_frame_terms(coords, protein_xyz, contact_frame, config)
        return clearance, bond_error, angle_error, displacement, contact_loss, contact_rms, contact_max, _certificate(
            clearance, bond_error, angle_error, anchor_drift, displacement, config
        )

    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        coords = _transform(original, anchor, translation, axis_angle, rotors, torsion_angles)
        clearance = clearance_terms(
            coords[heavy_indices], ligand_numbers, protein_xyz, protein_numbers, config.vdw_scale
        )
        displacement = max_atom_displacement(coords, original)
        excess_displacement = torch.relu(displacement - config.max_atom_displacement).pow(2)
        augmented = (
            dual * clearance["violation"] + 0.5 * config.dual_penalty * clearance["violation"].pow(2)
        ).mean()
        torsion_regularizer = torsion_angles.square().mean() if len(rotors) else torch.zeros((), dtype=original.dtype, device=original.device)
        contact_loss, _, _ = contact_frame_terms(coords, protein_xyz, contact_frame, config)
        total = (
            augmented
            + config.w_displacement * excess_displacement
            + config.w_centroid_anchor * translation.square().sum()
            + config.w_rotation_regularizer * axis_angle.square().sum()
            + config.w_torsion_regularizer * torsion_regularizer
            + config.w_contact_frame * contact_loss
        )
        if not torch.isfinite(total):
            raise ValueError("non-finite torsion-manifold objective")
        total.backward()
        optimizer.step()
        _clamp_norm_(translation, config.max_translation)
        _clamp_norm_(axis_angle, max_rotation_radians)
        with torch.no_grad():
            torsion_angles.clamp_(-max_torsion_radians, max_torsion_radians)

        coords = _transform(original, anchor, translation, axis_angle, rotors, torsion_angles)
        if step % config.dual_update_interval == 0:
            with torch.no_grad():
                post = clearance_terms(
                    coords[heavy_indices], ligand_numbers, protein_xyz, protein_numbers, config.vdw_scale
                )
                dual = torch.clamp(dual + config.dual_rate * post["violation"], min=0.0, max=config.max_dual)
        if step == 1 or step % check_interval == 0 or step == steps:
            with torch.no_grad():
                post, bond_error, angle_error, post_displacement, post_contact_loss, post_contact_rms, post_contact_max, checks = diagnostics(coords)
                history.append(
                    {
                        "step": step,
                        "total": float(total.detach().cpu()),
                        "minimum_clearance": float(post["minimum_clearance"].detach().cpu()),
                        "max_violation": float(post["max_violation"].detach().cpu()),
                        "bond_error": float(bond_error.detach().cpu()),
                        "angle_error_radians": float(angle_error.detach().cpu()),
                        "max_displacement": float(post_displacement.detach().cpu()),
                        "translation_norm": float(torch.linalg.vector_norm(translation).detach().cpu()),
                        "rotation_degrees": float(torch.linalg.vector_norm(axis_angle).detach().cpu() * 180.0 / math.pi),
                        "mean_abs_torsion_degrees": float(torsion_angles.abs().mean().detach().cpu() * 180.0 / math.pi) if len(rotors) else 0.0,
                        "contact_frame_loss": float(post_contact_loss.detach().cpu()),
                        "contact_frame_rms": float(post_contact_rms.detach().cpu()),
                        "contact_frame_max": float(post_contact_max.detach().cpu()),
                        "certificate": checks,
                    }
                )
            if early_stop and step >= min_steps and checks["passed"]:
                stop_step = step
                break

    with torch.no_grad():
        output = _transform(original, anchor, translation, axis_angle, rotors, torsion_angles)
        final, bond_error, angle_error, final_displacement, final_contact_loss, final_contact_rms, final_contact_max, checks = diagnostics(output)
    diagnostics_out: dict[str, object] = {
        "steps_used": stop_step,
        "n_rotatable_bonds": len(rotors),
        "initial_minimum_clearance": float(initial["minimum_clearance"].detach().cpu()),
        "initial_max_violation": float(initial["max_violation"].detach().cpu()),
        "final_minimum_clearance": float(final["minimum_clearance"].detach().cpu()),
        "final_max_violation": float(final["max_violation"].detach().cpu()),
        "final_violating_fraction": float(final["violating_fraction"].detach().cpu()),
        "final_bond_error": float(bond_error.detach().cpu()),
        "final_angle_error_radians": float(angle_error.detach().cpu()),
        "final_max_atom_displacement": float(final_displacement.detach().cpu()),
        "torsion_translation_norm": float(torch.linalg.vector_norm(translation).detach().cpu()),
        "torsion_rotation_degrees": float(torch.linalg.vector_norm(axis_angle).detach().cpu() * 180.0 / math.pi),
        "mean_abs_torsion_degrees": float(torsion_angles.abs().mean().detach().cpu() * 180.0 / math.pi) if len(rotors) else 0.0,
        "max_abs_torsion_degrees": float(torsion_angles.abs().max().detach().cpu() * 180.0 / math.pi) if len(rotors) else 0.0,
        "n_safe_contact_anchors": int(len(contact_frame.ligand_indices)),
        "contact_frame_weight": config.w_contact_frame,
        "final_contact_frame_loss": float(final_contact_loss.detach().cpu()),
        "final_contact_frame_rms": float(final_contact_rms.detach().cpu()),
        "final_contact_frame_max": float(final_contact_max.detach().cpu()),
        "contact_frame_within_tolerance": bool(final_contact_max.detach().cpu() <= config.contact_frame_tolerance),
        "certificate_clearance": checks["clearance"],
        "certificate_bond_geometry": checks["bond_geometry"],
        "certificate_angle_geometry": checks["angle_geometry"],
        "certificate_anchor": checks["anchor"],
        "certificate_displacement": checks["displacement"],
        "certificate_passed": checks["passed"],
        "history": history,
    }
    return output.detach(), diagnostics_out
