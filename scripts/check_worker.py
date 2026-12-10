import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from acrdock.checks import run_panel,panel_pass
from acrdock.gate import adopt

if __name__=='__main__':
    r=json.loads(sys.argv[1]);raw=ROOT/r['raw_sdf'];candidate=ROOT/r['candidate_sdf'];receptor=ROOT/r['receptor_pdb']
    v0=panel_pass(run_panel(raw,raw,receptor)[0]);v1=panel_pass(run_panel(candidate,raw,receptor)[0])
    a=adopt(v0,v1,r['certificate_passed'])
    print(json.dumps({'raw_valid':v0,'candidate_valid':v1,'adopt':a,
        'output_sdf':r['candidate_sdf'] if a else r['raw_sdf']}))
