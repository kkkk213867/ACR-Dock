import gzip
from pathlib import Path
import numpy as np
from rdkit import Chem

_ATOMIC_NUMBERS = {
    "H": 1, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "SI": 14, "P": 15,
    "S": 16, "CL": 17, "BR": 35, "I": 53,
}


def resolve_path(value: object) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else Path.cwd() / path


def atom_xyz(line: str) -> tuple[float, float, float] | None:
    try:
        return float(line[30:38]), float(line[38:46]), float(line[46:54])
    except ValueError:
        return None


def read_receptor(path: Path) -> tuple[np.ndarray, np.ndarray]:
    coords: list[tuple[float, float, float]] = []
    numbers: list[int] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.startswith("ATOM"):
            continue
        resname = line[17:20].strip().upper()
        if resname in {"HOH", "WAT"}:
            continue
        symbol = (line[76:78].strip() or line[12:16].strip()[0]).upper()
        number = _ATOMIC_NUMBERS.get(symbol, _ATOMIC_NUMBERS.get(symbol[:1], 6))
        if number == 1:
            continue
        xyz = atom_xyz(line)
        if xyz is not None:
            coords.append(xyz)
            numbers.append(number)
    if not coords:
        raise ValueError(f"no receptor heavy atoms in {path}")
    return np.asarray(coords, dtype=np.float32), np.asarray(numbers, dtype=np.int64)


def load_first_mol(path: Path) -> Chem.Mol:
    handle = None
    if path.suffix == ".gz":
        handle = gzip.open(path, "rb")
        supplier = Chem.ForwardSDMolSupplier(handle, sanitize=False, removeHs=False)
    else:
        supplier = Chem.SDMolSupplier(str(path), sanitize=False, removeHs=False)
    try:
        mol = next((item for item in supplier if item is not None and item.GetNumConformers() > 0), None)
    finally:
        if handle is not None:
            handle.close()
    if mol is None:
        raise ValueError(f"no ligand conformer in {path}")
    return Chem.Mol(mol)


def ligand_arrays(mol: Chem.Mol) -> tuple[np.ndarray, list[int], np.ndarray]:
    conf = mol.GetConformer()
    coords = np.asarray([(conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z) for i in range(mol.GetNumAtoms())], dtype=np.float32)
    heavy = [atom.GetIdx() for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1]
    if not heavy:
        raise ValueError("ligand has no heavy atoms")
    numbers = np.asarray([mol.GetAtomWithIdx(index).GetAtomicNum() for index in heavy], dtype=np.int64)
    return coords, heavy, numbers


def write_coords(mol: Chem.Mol, coords: np.ndarray, path: Path) -> None:
    output = Chem.Mol(mol)
    conformer = output.GetConformer()
    for index, xyz in enumerate(coords):
        conformer.SetAtomPosition(index, tuple(float(value) for value in xyz))
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(path))
    writer.write(output)
    writer.close()
