# Reproduction paths

## 1. Statistical reproduction

Run `python scripts/reproduce_tables.py`. This recomputes paired gains and losses, unconditional and gated outcomes, condition-removal ablations, adopted-loss bounds, check disagreement, retained gains, five-repeat mean and sample standard deviation, and a 20,000-draw complex-clustered bootstrap. The archived complexity and timing tables are also exported. Recomputing statistical summaries does not rerun structure prediction.

## 2. Frozen-input repair

Download the optional structures, then run `scripts/repair.py` on a manifest. The included CTMP defaults use 140 Adam steps at learning rate 0.04, translation ≤1 Å, rotation ≤15°, eligible torsions within ±30°, atom displacement checked against 2 Å and no optional force-field polish. `src/acrdock/ctmp/torsion_projection.py` contains the exact frozen numerical implementation. The geometric certificate checks clearance, bond and angle preservation, centroid drift and atom displacement.

Run `scripts/adopt.py` after repair. Each invocation passes only raw/candidate/receptor paths and the inherited certificate to a separate check worker. The twenty reference-free decision checks are listed in `src/acrdock/checks.py`. The raw molecule is the comparison molecule for both pose states. A candidate is adopted only when the raw panel fails, the candidate panel passes and the certificate passes.

Use `--check-python` if PoseBusters is installed in a separate evaluation environment. CPU repair is the portable smoke configuration. GPU results can vary slightly across floating-point and software environments; version pins record the environment used by the archived runs rather than promising byte-identical coordinates across every platform.

## 3. Retrospective evaluation

`scripts/evaluate.py` accepts native structures only in a separate scoring stage. PoseX uses symmetry-aware PoseBusters RMSD and the ten-check physical core. T0/RnP additionally use the original predicted complex CIF, the supplied reference receptor and the full set of reference ligand files in the official OpenStructure assignment. The coordinate-transfer utility preserves chemical connectivity records when substituting repaired coordinates into a complex CIF.

The sample commands in the README score archived candidates. To score newly generated candidates, replace the `candidate_sdf` column in a copy of the cohort manifest with paths from `repairs.csv`. Run the native-free adoption command separately; never use retrospective success labels to choose replacements.

## 4. Upstream generation and comparator

The optional frozen inputs are the exact starting conditions of this study; rerunning an upstream generator can change the experiment. Scripts in `scripts/upstream/` preserve the topology-only reconstruction, feature extraction and selector implementation, and the adapter for official PoseX relaxation. Install `requirements-upstream.txt` for the feature/selector dependencies. Dataset roots are supplied by `ACR_RNP_ROOT`, `ACR_PREDICTION_ROOT` and `ACR_REFERENCE_ROOT`; OST is supplied by `ACR_OST` and `OST_COMPOUNDS_CHEMLIB`. These scripts expose command-line help and require upstream archives from their documented public sources.

The PoseX adapter uses the included `scripts/upstream/posex_relaxation_wrapper.py`, which calls the official numerical relaxation and dataset utilities from a separately installed PoseX checkout. Set `PYTHONPATH` to that checkout and install its official environment. No third-party source history or pretrained weights are copied into this repository. `--workers 1 --platform CPU:1` is the initial single-task configuration. The frozen relaxation used maximum iterations 0, leaving convergence handling to the official implementation. Archived results retain 40 unavailable outputs in the requested denominator.

The portable input table is `data/manifests/posex_relaxation_inputs.csv`. After downloading the structure assets, prepare the authoritative CIFs and run one comparator case with:

```bash
python scripts/upstream/download_posex_cif.py --manifest data/manifests/posex_relaxation_inputs.csv --outdir outputs/posex_cifs --summary outputs/posex_cifs/summary.json --workers 1
python scripts/upstream/run_posex_official_transactional.py --input-manifest data/manifests/posex_relaxation_inputs.csv --official-wrapper scripts/upstream/posex_relaxation_wrapper.py --cif-dir outputs/posex_cifs --outdir outputs/posex_relaxation --checkpoint-dir outputs/posex_checkpoints --output-generation-table outputs/posex_generation.csv --output-metrics outputs/posex_metrics.csv --expected-count 614 --workers 1 --platform CPU:1 --max-iteration 0 --limit 1
```

## Verification scope

The release checks recover the tabulated core counts and repeated-generation statistics and exercise timeout/stop behavior. The smoke run validates repair, checkpoint recovery and native-free decisions on a small manifest. It does not regenerate all upstream model predictions. Runtime measurements retain their original successful timing populations; CPU and GPU timings are not treated as a matched speedup experiment.
