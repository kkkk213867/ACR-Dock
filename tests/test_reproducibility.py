import json,os,subprocess,sys,tempfile,time,unittest
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from acrdock.gate import adopt,truthy
from acrdock.execution import run_command

class ReproducibilityTests(unittest.TestCase):
    def test_gate_truth_table(self):
        for raw in [True,False]:
            for candidate in [True,False]:
                for cert in [True,False]:
                    self.assertEqual(adopt(raw,candidate,cert),(not raw) and candidate and cert)
        self.assertFalse(adopt(False,float('nan'),True))
        self.assertFalse(adopt(False,True,None))
    def test_case_level_archives(self):
        for cohort,counts in {'t0':(217,84,97,98),'vina':(183,145,162,164),
                              'rnp_agreement':(152,75,87,86),'rnp_confidence':(152,70,86,87)}.items():
            d=pd.read_csv(ROOT/'data/results'/f'{cohort}.csv');m=d.adopt_ctmp.map(truthy)
            y=d.raw_joint.where(~m,d.ctmp_joint)
            self.assertEqual((len(d),int(d.raw_joint.sum()),int(d.ctmp_joint.sum()),int(y.sum())),counts)
        d=pd.read_csv(ROOT/'data/results/posex_ctmp.csv');m=d.adopt_ctmp.map(truthy)
        self.assertEqual(int(d.raw_joint.where(~m,d.ctmp_joint).sum()),178)
    def test_timeout_can_stop_worker(self):
        start=time.monotonic()
        with self.assertRaises(subprocess.TimeoutExpired):
            run_command([sys.executable,'-c','import time; time.sleep(15)'],.2)
        self.assertLess(time.monotonic()-start,5)
    def test_repeated_cases_are_same_complexes(self):
        frames=[pd.read_csv(ROOT/'data/results'/f'rnp_repeat_{i}.csv') for i in range(5)]
        self.assertEqual(len(set(frames[0].case)),152)
        self.assertTrue(all(set(f.case)==set(frames[0].case) for f in frames))

if __name__=='__main__':unittest.main()
