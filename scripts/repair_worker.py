#!/usr/bin/env python3
"""Single-case worker; scientific CTMP implementation is in acrdock.ctmp."""
import json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from acrdock.ctmp.io import load_first_mol,ligand_arrays,read_receptor,write_coords
from acrdock.ctmp.torsion_projection import (TorsionProjectionConfig,build_torsion_rotors,
    build_bond_indices,build_angle_indices,project_torsion_manifold)

def main():
    r=json.loads(Path(sys.argv[1]).read_text());torch.set_num_threads(r['threads'])
    device=torch.device(r['device']);mol=load_first_mol(Path(r['raw_sdf']))
    coords,heavy,numbers=ligand_arrays(mol);px,pn=read_receptor(Path(r['receptor_pdb']))
    start=time.perf_counter()
    out,d=project_torsion_manifold(
        torch.as_tensor(coords,dtype=torch.float32,device=device),
        torch.as_tensor(heavy,dtype=torch.long,device=device),
        torch.as_tensor(numbers,dtype=torch.long,device=device),
        torch.as_tensor(px,dtype=torch.float32,device=device),
        torch.as_tensor(pn,dtype=torch.long,device=device),
        rotors=build_torsion_rotors(mol),bond_indices=build_bond_indices(mol).to(device),
        angle_indices=build_angle_indices(mol).to(device),steps=140,lr=0.04,
        config=TorsionProjectionConfig(),early_stop=False,min_steps=10,check_interval=5)
    d.pop('history',None);d['wall_time_seconds']=time.perf_counter()-start
    write_coords(mol,out.cpu().numpy(),Path(r['output_sdf']))
    print(json.dumps(d))

if __name__=='__main__':main()
