"""PoseBusters panels used by adoption and retrospective evaluation."""
from .gate import truthy

DECISION_FIELDS = [
    "mol_pred_loaded", "mol_true_loaded", "mol_cond_loaded", "sanitization",
    "molecular_formula", "molecular_bonds", "double_bond_stereochemistry",
    "tetrahedral_chirality", "bond_lengths", "bond_angles", "internal_steric_clash",
    "aromatic_ring_flatness", "double_bond_flatness", "internal_energy",
    "minimum_distance_to_protein", "minimum_distance_to_organic_cofactors",
    "minimum_distance_to_inorganic_cofactors", "volume_overlap_with_protein",
    "volume_overlap_with_organic_cofactors", "volume_overlap_with_inorganic_cofactors",
]
POSEX_FIELDS = [
    "mol_pred_loaded", "sanitization", "all_atoms_connected", "no_radicals",
    "bond_lengths", "bond_angles", "internal_steric_clash",
    "protein-ligand_maximum_distance", "minimum_distance_to_protein",
    "volume_overlap_with_protein",
]

def run_panel(prediction, comparison, receptor):
    from posebusters import PoseBusters
    row = PoseBusters(config="redock").bust(
        mol_pred=str(prediction), mol_true=str(comparison), mol_cond=str(receptor),
        full_report=True,
    ).reset_index().iloc[0]
    return {key: truthy(row.get(key)) for key in DECISION_FIELDS}, row

def panel_pass(checks):
    return all(truthy(checks.get(key)) for key in DECISION_FIELDS)
