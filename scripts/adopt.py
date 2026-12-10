#!/usr/bin/env python3
"""Run reference-free checks; native structures cannot enter this command."""
import argparse,json,sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from acrdock.execution import run_command

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--repairs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--check-python',default=sys.executable);p.add_argument('--timeout',type=float,default=300)
    a=p.parse_args();out=a.output.resolve();out.relative_to(ROOT);out.parent.mkdir(parents=True,exist_ok=True)
    inputs=pd.read_csv(a.manifest)[['case','raw_sdf','receptor_pdb']]
    data=inputs.merge(pd.read_csv(a.repairs),on='case',validate='one_to_one')
    records=[]
    for r in data.to_dict('records'):
        # Only the three structure paths and inherited certificate reach the worker.
        job={k:r[k] for k in ['raw_sdf','receptor_pdb','candidate_sdf','certificate_passed']}
        result=json.loads(run_command([a.check_python,str(ROOT/'scripts/check_worker.py'),json.dumps(job)],a.timeout))
        result['case']=r['case'];records.append(result)
    pd.DataFrame(records).to_csv(out,index=False);print(f'Wrote {len(records)} adoption decisions.')

if __name__=='__main__':main()
