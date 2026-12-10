#!/usr/bin/env python3
"""Retrospective scoring, kept separate from the adoption command."""
import argparse,json,os,subprocess,sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from acrdock.checks import run_panel,DECISION_FIELDS,POSEX_FIELDS
from acrdock.gate import truthy
from acrdock.execution import run_command

def assigned(report,reference):
    values=[r['score'] for r in report.get('assigned_scores',[]) if Path(str(r.get('reference_ligand',''))).name==reference]
    return float(values[0]) if values else None

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--protocol',choices=['rnp','posex'],required=True)
    p.add_argument('--ost',default='ost');p.add_argument('--timeout',type=float,default=300)
    p.add_argument('--limit',type=int);a=p.parse_args()
    out=a.output.resolve();out.relative_to(ROOT);out.mkdir(parents=True,exist_ok=True)
    records=[]
    for row in pd.read_csv(a.manifest).head(a.limit).to_dict('records'):
        r={'case':row['case']};work=out/str(row['case']);work.mkdir(exist_ok=True)
        for state,column in [('raw','raw_sdf'),('candidate','candidate_sdf')]:
            sdf=ROOT/row[column];native=ROOT/row['native_sdf'];receptor=ROOT/row['receptor_pdb']
            # Native structures are used only in this retrospective stage.
            checks,full=run_panel(sdf,native,receptor)
            fields=POSEX_FIELDS if a.protocol=='posex' else DECISION_FIELDS
            physical=all(truthy(full.get(k)) for k in fields)
            if a.protocol=='posex':rmsd=float(full['rmsd'])
            else:
                model=ROOT/row['prediction_cif']
                if state=='candidate':
                    converted=work/'candidate_model_0.cif'
                    run_command([sys.executable,str(ROOT/'scripts/transfer_coordinates.py'),
                        '--original-cif',str(model),'--input-sdf',str(ROOT/row['raw_sdf']),
                        '--minimized-sdf',str(sdf),'--output-cif',str(converted),
                        '--ligand-chain',str(row['model_ligand_chain'])],120)
                    model=converted
                refs=sorted((ROOT/row['reference_ligand_dir']).glob('*.sdf'))
                if not refs:raise FileNotFoundError('full reference ligand set is missing')
                report=work/(state+'_ost.json')
                run_command([a.ost,'compare-ligand-structures','-m',str(model),'-rl',*map(str,refs),
                    '-r',str(ROOT/row['reference_receptor_cif']),'-o',str(report),'--lddt-pli','--rmsd','--lddt-pli-amc'],a.timeout)
                rmsd=assigned(json.loads(report.read_text())['rmsd'],str(row['truth_ligand_chain'])+'.sdf')
            r.update({state+'_rmsd':rmsd,state+'_physical':physical,
                      state+'_joint':bool(rmsd is not None and rmsd<2 and physical)})
        records.append(r)
    pd.DataFrame(records).to_csv(out/'paired.csv',index=False)
    print(f'Evaluated {len(records)} pairs under {a.protocol}.')

if __name__=='__main__':main()
