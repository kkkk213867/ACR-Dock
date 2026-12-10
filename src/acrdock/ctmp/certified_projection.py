from __future__ import annotations

from dataclasses import dataclass

import torch


_VDW_RADII = {
    1: 1.20,
    5: 1.92,
    6: 1.70,
    7: 1.55,
    8: 1.52,
    9: 1.47,
    14: 2.10,
    15: 1.80,
    16: 1.80,
    17: 1.75,
    35: 1.85,
    53: 1.98,
}


@dataclass(frozen=True)
class CertifiedProjectionConfig:
    vdw_scale: float = 0.85
    dual_penalty: float = 18.0
    dual_rate: float = 2.0
    dual_update_interval: int = 5
    max_dual: float = 96.0
    w_shape: float = 60.0
    w_displacement: float = 20.0
    max_atom_displacement: float = 1.0
    w_centroid_anchor: float = 0.1
    center_clip: float = 4.0
    certificate_clearance_tolerance: float = 0.01
    certificate_shape_tolerance: float = 0.004
    certificate_anchor_tolerance: float = 4.01


def vdw_radii(numbers: torch.Tensor) -> torch.Tensor:
    values = [_VDW_RADII.get(int(number), 1.70) for number in numbers.detach().cpu().tolist()]
    return torch.as_tensor(values, dtype=torch.float32, device=numbers.device)


def pairwise_shape_loss(coords: torch.Tensor, original: torch.Tensor) -> torch.Tensor:
    return (torch.cdist(coords, coords) - torch.cdist(original, original)).pow(2).mean()


def max_atom_displacement(coords: torch.Tensor, original: torch.Tensor) -> torch.Tensor:
    return torch.linalg.norm(coords - original, dim=-1).max()


def clearance_terms(
    ligand_xyz: torch.Tensor,
    ligand_numbers: torch.Tensor,
    protein_xyz: torch.Tensor,
    protein_numbers: torch.Tensor,
    scale: float,
) -> dict[str, torch.Tensor]:
    if ligand_xyz.ndim != 2 or protein_xyz.ndim != 2:
        raise ValueError("coordinates must have shape [N, 3]")
    distances = torch.cdist(ligand_xyz, protein_xyz)
    target = scale * (vdw_radii(ligand_numbers)[:, None] + vdw_radii(protein_numbers)[None, :])
    clearance, nearest = (distances - target).min(dim=-1)
    violation = torch.relu(-clearance)
    return {
        "clearance": clearance,
        "violation": violation,
        "nearest_protein_index": nearest,
        "minimum_clearance": clearance.min(),
        "mean_clearance": clearance.mean(),
        "max_violation": violation.max(),
        "mean_violation": violation.mean(),
        "violating_fraction": (violation > 0).float().mean(),
    }


def certificate(
    clearance: dict[str, torch.Tensor],
    shape_loss: torch.Tensor,
    anchor_drift: torch.Tensor,
    displacement: torch.Tensor,
    config: CertifiedProjectionConfig,
) -> dict[str, bool]:
    checks = {
        "clearance": bool(clearance["max_violation"].detach().cpu() <= config.certificate_clearance_tolerance),
        "shape": bool(shape_loss.detach().cpu() <= config.certificate_shape_tolerance),
        "anchor": bool(anchor_drift.detach().cpu() <= config.certificate_anchor_tolerance),
        "displacement": bool(displacement.detach().cpu() <= config.max_atom_displacement + 1e-4),
    }
    checks["passed"] = all(checks.values())
    return checks


def project(
    input_coords: torch.Tensor,
    heavy_indices: torch.Tensor,
    ligand_numbers: torch.Tensor,
    protein_xyz: torch.Tensor,
    protein_numbers: torch.Tensor,
    *,
    steps: int,
    lr: float,
    config: CertifiedProjectionConfig,
    early_stop: bool,
    min_steps: int,
    check_interval: int,
) -> tuple[torch.Tensor, dict[str, object]]:
    if steps <= 0 or min_steps <= 0 or check_interval <= 0:
        raise ValueError("steps, min_steps, and check_interval must be positive")
    original = input_coords.detach().clone()
    coords = original.clone().detach().requires_grad_(True)
    anchor = original[heavy_indices].mean(dim=0)
    ligand_numbers = ligand_numbers.to(device=coords.device, dtype=torch.long)
    protein_numbers = protein_numbers.to(device=coords.device, dtype=torch.long)
    dual = torch.zeros(len(heavy_indices), dtype=coords.dtype, device=coords.device)
    optimizer = torch.optim.Adam([coords], lr=lr)
    history: list[dict[str, object]] = []
    stop_step = steps
    last_certificate = {"clearance": False, "shape": False, "anchor": False, "displacement": False, "passed": False}

    with torch.no_grad():
        initial_clearance = clearance_terms(
            coords[heavy_indices], ligand_numbers, protein_xyz, protein_numbers, config.vdw_scale
        )

    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        clearance = clearance_terms(coords[heavy_indices], ligand_numbers, protein_xyz, protein_numbers, config.vdw_scale)
        shape = pairwise_shape_loss(coords, original)
        displacement = torch.relu(max_atom_displacement(coords, original) - config.max_atom_displacement).pow(2)
        anchor_drift = torch.linalg.norm(coords[heavy_indices].mean(dim=0) - anchor)
        augmented = (dual * clearance["violation"] + 0.5 * config.dual_penalty * clearance["violation"].pow(2)).mean()
        total = augmented + config.w_shape * shape + config.w_displacement * displacement + config.w_centroid_anchor * anchor_drift.pow(2)
        if not torch.isfinite(total):
            raise ValueError("non-finite augmented-Lagrangian objective")
        total.backward()
        optimizer.step()
        if config.center_clip > 0:
            with torch.no_grad():
                shift = coords[heavy_indices].mean(dim=0) - anchor
                shift_norm = torch.linalg.norm(shift)
                if shift_norm > config.center_clip:
                    coords -= shift * (1.0 - config.center_clip / shift_norm)
        if step % config.dual_update_interval == 0:
            with torch.no_grad():
                post = clearance_terms(coords[heavy_indices], ligand_numbers, protein_xyz, protein_numbers, config.vdw_scale)
                dual = torch.clamp(dual + config.dual_rate * post["violation"], min=0.0, max=config.max_dual)
        if step == 1 or step % check_interval == 0 or step == steps:
            with torch.no_grad():
                post = clearance_terms(coords[heavy_indices], ligand_numbers, protein_xyz, protein_numbers, config.vdw_scale)
                post_shape = pairwise_shape_loss(coords, original)
                post_anchor = torch.linalg.norm(coords[heavy_indices].mean(dim=0) - anchor)
                post_disp = max_atom_displacement(coords, original)
                last_certificate = certificate(post, post_shape, post_anchor, post_disp, config)
                history.append(
                    {
                        "step": step,
                        "total": float(total.detach().cpu()),
                        "minimum_clearance": float(post["minimum_clearance"].detach().cpu()),
                        "mean_clearance": float(post["mean_clearance"].detach().cpu()),
                        "max_violation": float(post["max_violation"].detach().cpu()),
                        "shape_loss": float(post_shape.detach().cpu()),
                        "anchor_drift": float(post_anchor.detach().cpu()),
                        "max_displacement": float(post_disp.detach().cpu()),
                        "certificate": last_certificate,
                    }
                )
            if early_stop and step >= min_steps and last_certificate["passed"]:
                stop_step = step
                break

    with torch.no_grad():
        final_clearance = clearance_terms(coords[heavy_indices], ligand_numbers, protein_xyz, protein_numbers, config.vdw_scale)
        final_shape = pairwise_shape_loss(coords, original)
        final_anchor = torch.linalg.norm(coords[heavy_indices].mean(dim=0) - anchor)
        final_disp = max_atom_displacement(coords, original)
        final_certificate = certificate(final_clearance, final_shape, final_anchor, final_disp, config)
    diagnostics: dict[str, object] = {
        "steps_used": stop_step,
        "initial_minimum_clearance": float(initial_clearance["minimum_clearance"].detach().cpu()),
        "initial_mean_clearance": float(initial_clearance["mean_clearance"].detach().cpu()),
        "initial_max_violation": float(initial_clearance["max_violation"].detach().cpu()),
        "initial_violating_fraction": float(initial_clearance["violating_fraction"].detach().cpu()),
        "final_minimum_clearance": float(final_clearance["minimum_clearance"].detach().cpu()),
        "final_mean_clearance": float(final_clearance["mean_clearance"].detach().cpu()),
        "final_max_violation": float(final_clearance["max_violation"].detach().cpu()),
        "final_violating_fraction": float(final_clearance["violating_fraction"].detach().cpu()),
        "final_shape_loss": float(final_shape.detach().cpu()),
        "final_anchor_drift": float(final_anchor.detach().cpu()),
        "final_max_atom_displacement": float(final_disp.detach().cpu()),
        "certificate_clearance": final_certificate["clearance"],
        "certificate_shape": final_certificate["shape"],
        "certificate_anchor": final_certificate["anchor"],
        "certificate_displacement": final_certificate["displacement"],
        "certificate_passed": final_certificate["passed"],
        "history": history,
    }
    return coords.detach(), diagnostics
