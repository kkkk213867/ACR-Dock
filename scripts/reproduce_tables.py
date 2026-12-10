#!/usr/bin/env python3
"""Rebuild paired outcomes, ablations, uncertainty and decision diagnostics."""
from __future__ import annotations
import argparse,json,math,sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from acrdock.gate import truthy

def b(s):return s.map(truthy)
def count(f,mask):
    raw=b(f.raw_joint);cand=b(f.ctmp_joint);out=raw.where(~mask,cand)
    return {'joint':int(out.sum()),'gains':int((~raw&out).sum()),'losses':int((raw&~out).sum()),'adopt':int(mask.sum())}
def ci(d,seed=481133):
    rng=np.random.default_rng(seed);d=np.asarray(d,dtype=float);vals=[]
    for _ in range(20):
        idx=rng.integers(0,len(d),size=(1000,len(d)))
        vals.extend(d[idx].mean(axis=tuple(range(1,d.ndim+1))).tolist())
    return (np.quantile(vals,[.025,.975])*100).tolist()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'outputs/tables');a=p.parse_args()
    out=a.output.resolve();out.relative_to(ROOT);out.mkdir(parents=True,exist_ok=True);src=ROOT/'data/results'
    core=[];abl=[];utility=[];risk=[];proxy=[]
    frames={n:pd.read_csv(src/f'{n}.csv') for n in ['t0','vina','rnp_agreement','rnp_confidence','posex_ctmp']}
    for name,f in frames.items():
        raw=b(f.raw_joint);cand=b(f.ctmp_joint);gate=b(f.adopt_ctmp)
        rv=b(f.get('raw_label_free_valid_frozen',f.raw_label_free_valid))
        cv=b(f.get('ctmp_label_free_valid_frozen',f.ctmp_label_free_valid))
        policies={'Raw':pd.Series(False,index=f.index),'Always CTMP':pd.Series(True,index=f.index),
                  'Raw-invalid':~rv,'Two-condition':~rv&cv,'ACR-Dock':gate}
        for policy,m in policies.items():abl.append({'cohort':name,'policy':policy,'n':len(f),**count(f,m)})
        final=count(f,gate);delta=raw.where(~gate,cand).astype(int)-raw.astype(int)
        g,l=final['gains'],final['losses'];pval=binomtest(g,g+l,.5).pvalue if g+l else 1.
        core.append({'cohort':name,'n':len(f),'raw':int(raw.sum()),'always_ctmp':int(cand.sum()),
                     **final,'delta_pp':100*delta.mean(),'ci_low_pp':ci(delta)[0],'ci_high_pp':ci(delta)[1],'mcnemar_p':pval})
        possible=int((~raw&cand).sum());utility.append({'cohort':name,'rescues':g,'adopted':int(gate.sum()),
            'rescued_percent':100*g/gate.sum() if gate.sum() else np.nan,'retained_gains':g,
            'available_gains':possible,'rejected_gains':possible-g,'gains_kept_percent':100*g/possible})
        m=int(gate.sum());risk.append({'cohort':name,'adopted':m,'joint_losses':l,'upper95_zero_loss':1-.05**(1/m) if m and l==0 else np.nan})
        for side,valid in [('raw',rv),('ctmp',cv)]:
            physical=b(f[side+'_physical']);proxy.append({'cohort':name,'side':side,
                'decision_pass_benchmark_fail':int((valid&~physical).sum()),'benchmark_fail':int((~physical).sum()),
                'decision_fail_benchmark_pass':int((~valid&physical).sum()),'benchmark_pass':int(physical.sum())})
    reps=[];arrays=[];adopted_cases=set();repeated_available=0
    for i in range(5):
        f=pd.read_csv(src/f'rnp_repeat_{i}.csv').sort_values('case');m=b(f.adopt_ctmp);raw=b(f.raw_joint);cand=b(f.ctmp_joint)
        adopted_cases.update(f.loc[m,'case']);repeated_available+=int((~raw&cand).sum())
        d=raw.where(~m,cand).astype(int)-raw.astype(int);arrays.append(d.to_numpy());reps.append({'repeat':i,'n':len(f),
            'raw':int(raw.sum()),'always_ctmp':int(cand.sum()),**count(f,m)})
    rep=pd.DataFrame(reps);matrix=np.asarray(arrays).T;interval=ci(matrix,20261130)
    summary={'distinct_complexes':152,'generation_repeats':5,'raw_count':int(rep.raw.sum()),
       'always_ctmp_count':int(rep.always_ctmp.sum()),'gate_count':int(rep.joint.sum()),
       'raw_mean_percent':float(rep.raw.mean()/152*100),'raw_std_percent':float(rep.raw.std(ddof=1)/152*100),
       'gate_mean_percent':float(rep.joint.mean()/152*100),'gate_std_percent':float(rep.joint.std(ddof=1)/152*100),
       'case_clustered_delta_ci_pp':interval,'joint_gains':int(rep.gains.sum()),'joint_losses':int(rep.losses.sum()),
       'ever_adopted_complexes':len(adopted_cases),'upper95_any_adopted_loss_per_complex':1-.05**(1/len(adopted_cases)),
       'available_gains':repeated_available,'rejected_gains':repeated_available-int(rep.gains.sum())}
    # Official relaxation and fixed-receptor re-scoring share the requested 614 cases.
    f=pd.read_csv(src/'posex_relaxation.csv');comp=[]
    for arm in ['raw','relax_official','relax_fixed']:
        for gated in ([False] if arm=='raw' else [False,True]):
            mask=b(f['adopt_'+arm]) if gated else pd.Series(arm!='raw',index=f.index)
            adopted=int(mask.sum()) if gated or arm=='raw' else int(b(f.relax_available).sum())
            r={'policy':arm+('_two_condition' if gated else ''),'n':len(f),'adopted':adopted}
            for metric in ['accuracy','physical','joint']:
                y=b(f['raw_'+metric]).where(~mask,b(f[arm+'_'+metric]));r[metric]=int(y.sum())
            raw=b(f.raw_joint);y=b(f.raw_joint).where(~mask,b(f[arm+'_joint']));r['gains']=int((~raw&y).sum());r['losses']=int((raw&~y).sum());comp.append(r)
    for name,data in [('core',core),('ablation',abl),('utility',utility),('risk',risk),('check_agreement',proxy),('posex_comparison',comp)]:
        pd.DataFrame(data).to_csv(out/f'{name}.csv',index=False)
    rep.to_csv(out/'repeated_generation.csv',index=False)
    (out/'repeated_generation_summary.json').write_text(json.dumps(summary,indent=2))
    topology_path=src/'rnp_topology.csv'
    if topology_path.is_file():
        topology=pd.read_csv(topology_path);strata=[]
        for kind,column,cuts,labels in [('heavy_atoms','n_heavy_atoms',[-1,25,40,np.inf],['<=25','26-40','>40']),
                                       ('rotatable_bonds','n_rotatable_bonds',[-1,3,7,np.inf],['<=3','4-7','>=8'])]:
            values={}
            for i in range(5):
                f=pd.read_csv(src/f'rnp_repeat_{i}.csv').merge(topology[topology.repeat==i],on='case',validate='one_to_one')
                m=b(f.adopt_ctmp);f['delta']=f.raw_joint.where(~m,f.ctmp_joint).astype(float)-f.raw_joint.astype(float)
                f['bin']=pd.cut(f[column],cuts,labels=labels)
                for label,g in f.groupby('bin',observed=True):values.setdefault(str(label),[]).append((len(g),g.delta.mean()))
            for label,v in values.items():
                d=np.asarray([x[1] for x in v]);strata.append({'stratifier':kind,'stratum':label,'cases_per_repeat':v[0][0],
                    'delta_mean_pp':100*d.mean(),'delta_std_pp':100*d.std(ddof=1)})
        pd.DataFrame(strata).to_csv(out/'complexity.csv',index=False)
    timing=pd.read_csv(src/'runtime.csv');timing.to_csv(out/'runtime.csv',index=False)
    timing.groupby('method').seconds.agg(['count','mean','median','std']).to_csv(out/'runtime_summary.csv')
    print(pd.DataFrame(core)[['cohort','n','raw','always_ctmp','joint','gains','losses']].to_string(index=False))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
