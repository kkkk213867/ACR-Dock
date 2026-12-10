#!/usr/bin/env python3
"""Generate CTMP candidates with one bounded subprocess and checkpoint per case."""
from __future__ import annotations
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from acrdock.execution import run_command

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cpu',help='cpu or an explicit cuda:N device')
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--timeout',type=float,default=300)
    p.add_argument('--limit',type=int)
    p.add_argument('--fail-after',type=int,help='fault injection: stop after this many committed cases')
    a=p.parse_args()
    if a.device!='cpu' and not __import__('re').fullmatch(r'cuda:\d+',a.device):
        p.error('select an explicit cuda:N device')
    if a.threads<1 or a.threads>max(1,(os.cpu_count() or 1)-30):
        p.error('thread count must leave at least 30 CPUs free on large hosts')
    output=a.output.resolve();output.relative_to(ROOT);output.mkdir(parents=True,exist_ok=True)
    table=pd.read_csv(a.manifest).head(a.limit); completed=[]
    env=os.environ.copy()
    for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
        env[k]=str(a.threads)
    if a.device=='cpu':env['CUDA_VISIBLE_DEVICES']=''
    for row in table.to_dict('records'):
        case=str(row['case'])
        if not __import__('re').fullmatch(r'[A-Za-z0-9_.-]+',case):raise ValueError('unsafe case identifier')
        raw=(ROOT/str(row['raw_sdf'])).resolve(); receptor=(ROOT/str(row['receptor_pdb'])).resolve()
        identity=hashlib.sha256(raw.read_bytes()+receptor.read_bytes()+b'CTMP-140-0.04-v1').hexdigest()
        folder=output/case;folder.mkdir(exist_ok=True); checkpoint=folder/'repair.json'
        if checkpoint.exists():
            r=json.loads(checkpoint.read_text())
            if r['input_id']!=identity:raise ValueError('checkpoint input mismatch')
            if (ROOT/r['candidate_sdf']).is_file():completed.append(r);continue
        request={'raw_sdf':str(raw),'receptor_pdb':str(receptor),
                 'output_sdf':str(folder/'candidate.sdf'),'device':a.device,'threads':a.threads}
        job=folder/'request.json';job.write_text(json.dumps(request))
        try:
            out=run_command([sys.executable,str(ROOT/'scripts/repair_worker.py'),str(job)],a.timeout,env)
            r=json.loads(out)
        finally:
            job.unlink(missing_ok=True)
        r.update(case=case,input_id=identity,candidate_sdf=str((folder/'candidate.sdf').relative_to(ROOT)).replace('\\','/'))
        tmp=checkpoint.with_suffix('.partial');tmp.write_text(json.dumps(r,indent=2));tmp.replace(checkpoint)
        completed.append(r)
        if a.fail_after and len(completed)>=a.fail_after:raise RuntimeError('requested fault after committed checkpoint')
    pd.DataFrame([{k:v for k,v in r.items() if not isinstance(v,(dict,list))} for r in completed]).to_csv(output/'repairs.csv',index=False)
    print(f'Completed {len(completed)} cases; successful checkpoints are reused on restart.')

if __name__=='__main__':main()
