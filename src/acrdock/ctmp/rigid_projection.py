from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from acrdock.ctmp.certified_projection import (
    CertifiedProjectionConfig,
    certificate,
    clearance_terms,
    max_atom_displacement,
)


@dataclass(frozen=True)
class RigidProjectionConfig:
    vdw_scale: float = 0.85
    dual_penalty: float = 30.0
    dual_rate: float = 4.0
    dual_update_interval: int = 5
    max_dual: float = 96.0
    w_displacement: float = 20.0
    w_centroid_anchor: float = 0.1
    w_rotation_regularizer: float = 0.001
    max_atom_displacement: float = 2.0
    max_translation: float = 1.0
    max_rotation_degrees: float = 15.0
    certificate_clearance_tolerance: float = 0.01
    certificate_shape_tolerance: float = 1e-6
    certificate_anchor_tolerance: float = 4.01


def _skew(vector: torch.Tensor) -> torch.Tensor:
    x, y, z = vector.unbind()
    zero = torch.zeros((), device=vector.device, dtype=vector.dtype)
    return torch.stack(
        (
            torch.stack((zero, -z, y)),
            torch.stack((z, zero, -x)),
            torch.stack((-y, x, zero)),
        )
    )


def rotation_matrix(axis_angle: torch.Tensor) -> torch.Tensor:
    """Rodrigues map from an axis-angle vector to an SO(3) matrix."""
    theta_sq = axis_angle.square().sum()
    theta = torch.sqrt(theta_sq + 1e-12)
    first = torch.sin(theta) / theta
    second = (1.0 - torch.cos(theta)) / (theta_sq + 1e-12)
    skew = _skew(axis_angle)
    identity = torch.eye(3, device=axis_angle.device, dtype=axis_angle.dtype)
    return identity + first * skew + second * (skew @ skew)


def _clamp_norm_(vector: torch.Tensor, maximum: float) -> None:
    with torch.no_grad():
        if maximum <= 0:
            vector.zero_()
            return
        norm = torch.linalg.norm(vector)
        if norm > maximum:
            vector.mul_(maximum / norm)


def _transform(
    original: torch.Tensor,
    anchor: torch.Tensor,
    translation: torch.Tensor,
    axis_angle: torch.Tensor,
) -> torch.Tensor:
    rotation = rotation_matrix(axis_angle)
    return (original - anchor) @ rotation.T + anchor + translation


def _pairwise_distances(coords: torch.Tensor) -> torch.Tensor:
    """Use direct float64 differences; float32 cdist is too noisy for certification."""
    high_precision = coords.to(dtype=torch.float64)
    return torch.linalg.vector_norm(
        high_precision[:, None, :] - high_precision[None, :, :], dim=-1
    )


def _rigid_shape_loss(coords: torch.Tensor, original: torch.Tensor) -> torch.Tensor:
    delta = _pairwise_distances(coords) - _pairwise_distances(original)
    return delta.square().mean().to(dtype=coords.dtype)


def _rigid_pairwise_distance_max_error(coords: torch.Tensor, original: torch.Tensor) -> torch.Tensor:
    return torch.abs(_pairwise_distances(coords) - _pairwise_distances(original)).max()


def _certificate_config(config: RigidProjectionConfig) -> CertifiedProjectionConfig:
    return CertifiedProjectionConfig(
        vdw_scale=config.vdw_scale,
        max_atom_displacement=config.max_atom_displacement,
        certificate_clearance_tolerance=config.certificate_clearance_tolerance,
        certificate_shape_tolerance=config.certificate_shape_tolerance,
        certificate_anchor_tolerance=config.certificate_anchor_tolerance,
    )


def _diagnostics(
    coords: torch.Tensor,
    original: torch.Tensor,
    heavy_indices: torch.Tensor,
    ligand_numbers: torch.Tensor,
    protein_xyz: torch.Tensor,
    protein_numbers: torch.Tensor,
    anchor: torch.Tensor,
    config: RigidProjectionConfig,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, dict[str, bool]]:
    clearance = clearance_terms(
        coords[heavy_indices], ligand_numbers, protein_xyz, protein_numbers, config.vdw_scale
    )
    shape = _rigid_shape_loss(coords, original)
    anchor_drift = torch.linalg.norm(coords[heavy_indices].mean(dim=0) - anchor)
    displacement = max_atom_displacement(coords, original)
    checks = certificate(
        clearance, shape, anchor_drift, displacement, _certificate_config(config)
    )
    return clearance, shape, anchor_drift, displacement, checks


def project_rigid(
    input_coords: torch.Tensor,
    heavy_indices: torch.Tensor,
    ligand_numbers: torch.Tensor,
    protein_xyz: torch.Tensor,
    protein_numbers: torch.Tensor,
    *,
    steps: int,
    lr: float,
    config: RigidProjectionConfig,
    early_stop: bool,
    min_steps: int,
    check_interval: int,
) -> tuple[torch.Tensor, dict[str, object]]:
    """Minimize VDW clearance violations in a rigid ligand SE(3) subspace."""
    if steps <= 0 or min_steps <= 0 or check_interval <= 0:
        raise ValueError("steps, min_steps, and check_interval must be positive")
    if config.max_translation < 0 or config.max_rotation_degrees < 0:
        raise ValueError("rigid transform bounds must be non-negative")

    original = input_coords.detach().clone()
    anchor = original[heavy_indices].mean(dim=0).detach()
    ligand_numbers = ligand_numbers.to(device=original.device, dtype=torch.long)
    protein_numbers = protein_numbers.to(device=original.device, dtype=torch.long)
    translation = torch.zeros(3, dtype=original.dtype, device=original.device, requires_grad=True)
    axis_angle = torch.zeros(3, dtype=original.dtype, device=original.device, requires_grad=True)
    parameters = [translation]
    if config.max_rotation_degrees > 0:
        parameters.append(axis_angle)
    optimizer = torch.optim.Adam(parameters, lr=lr)
    dual = torch.zeros(len(heavy_indices), dtype=original.dtype, device=original.device)
    max_rotation_radians = math.radians(config.max_rotation_degrees)
    history: list[dict[str, object]] = []
    stop_step = steps

    with torch.no_grad():
        initial = clearance_terms(
            original[heavy_indices], ligand_numbers, protein_xyz, protein_numbers, config.vdw_scale
        )

    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        coords = _transform(original, anchor, translation, axis_angle)
        clearance = clearance_terms(
            coords[heavy_indices], ligand_numbers, protein_xyz, protein_numbers, config.vdw_scale
        )
        displacement = max_atom_displacement(coords, original)
        anchor_drift = torch.linalg.norm(translation)
        excess_displacement = torch.relu(displacement - config.max_atom_displacement).pow(2)
        augmented = (
            dual * clearance["violation"]
            + 0.5 * config.dual_penalty * clearance["violation"].pow(2)
        ).mean()
        total = (
            augmented
            + config.w_displacement * excess_displacement
            + config.w_centroid_anchor * anchor_drift.pow(2)
            + config.w_rotation_regularizer * axis_angle.square().sum()
        )
        if not torch.isfinite(total):
            raise ValueError("non-finite rigid augmented-Lagrangian objective")
        total.backward()
        optimizer.step()
        _clamp_norm_(translation, config.max_translation)
        _clamp_norm_(axis_angle, max_rotation_radians)

        coords = _transform(original, anchor, translation, axis_angle)
        if step % config.dual_update_interval == 0:
            with torch.no_grad():
                post = clearance_terms(
                    coords[heavy_indices], ligand_numbers, protein_xyz, protein_numbers, config.vdw_scale
                )
                dual = torch.clamp(
                    dual + config.dual_rate * post["violation"], min=0.0, max=config.max_dual
                )
        if step == 1 or step % check_interval == 0 or step == steps:
            with torch.no_grad():
                post, shape, post_anchor, post_disp, checks = _diagnostics(
                    coords,
                    original,
                    heavy_indices,
                    ligand_numbers,
                    protein_xyz,
                    protein_numbers,
                    anchor,
                    config,
                )
                history.append(
                    {
                        "step": step,
                        "total": float(total.detach().cpu()),
                        "minimum_clearance": float(post["minimum_clearance"].detach().cpu()),
                        "mean_clearance": float(post["mean_clearance"].detach().cpu()),
                        "max_violation": float(post["max_violation"].detach().cpu()),
                        "shape_loss": float(shape.detach().cpu()),
                        "anchor_drift": float(post_anchor.detach().cpu()),
                        "max_displacement": float(post_disp.detach().cpu()),
                        "translation_norm": float(torch.linalg.norm(translation).detach().cpu()),
                        "rotation_degrees": float(torch.linalg.norm(axis_angle).detach().cpu() * 180.0 / math.pi),
                        "certificate": checks,
                    }
                )
            if early_stop and step >= min_steps and checks["passed"]:
                stop_step = step
                break

    with torch.no_grad():
        output = _transform(original, anchor, translation, axis_angle)
        final, shape, anchor_drift, displacement, checks = _diagnostics(
            output,
            original,
            heavy_indices,
            ligand_numbers,
            protein_xyz,
            protein_numbers,
            anchor,
            config,
        )
        pairwise_error = _rigid_pairwise_distance_max_error(output, original)
    diagnostics: dict[str, object] = {
        "steps_used": stop_step,
        "initial_minimum_clearance": float(initial["minimum_clearance"].detach().cpu()),
        "initial_mean_clearance": float(initial["mean_clearance"].detach().cpu()),
        "initial_max_violation": float(initial["max_violation"].detach().cpu()),
        "initial_violating_fraction": float(initial["violating_fraction"].detach().cpu()),
        "final_minimum_clearance": float(final["minimum_clearance"].detach().cpu()),
        "final_mean_clearance": float(final["mean_clearance"].detach().cpu()),
        "final_max_violation": float(final["max_violation"].detach().cpu()),
        "final_violating_fraction": float(final["violating_fraction"].detach().cpu()),
        "final_shape_loss": float(shape.detach().cpu()),
        "final_anchor_drift": float(anchor_drift.detach().cpu()),
        "final_max_atom_displacement": float(displacement.detach().cpu()),
        "rigid_translation_norm": float(torch.linalg.norm(translation).detach().cpu()),
        "rigid_rotation_degrees": float(torch.linalg.norm(axis_angle).detach().cpu() * 180.0 / math.pi),
        "final_pairwise_distance_max_error": float(pairwise_error.detach().cpu()),
        "certificate_clearance": checks["clearance"],
        "certificate_shape": checks["shape"],
        "certificate_anchor": checks["anchor"],
        "certificate_displacement": checks["displacement"],
        "certificate_passed": checks["passed"],
        "history": history,
    }
    return output.detach(), diagnostics
