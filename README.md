# ACR-Dock

Selective physical repair and pose adoption for protein–ligand docking.

ACR-Dock separates CTMP candidate generation from the decision to replace an input pose. The frozen rule adopts a candidate only when the raw pose fails the reference-free decision panel, the candidate passes that panel, and CTMP's geometric checks pass. Otherwise, the raw pose is retained. Native ligand coordinates are used for retrospective evaluation.

## Reproduce the reported statistics

The small, bundled case-level tables contain the scientific measurements needed to reconstruct the paired outcomes. This path needs neither a GPU nor model weights.

```bash
python -m venv .venv
# Activate the environment using your platform's usual command.
python -m pip install -r requirements-analysis.txt
python scripts/reproduce_tables.py
python -m unittest discover -s tests -v
```

The commands write CSV tables and a repeated-generation summary to `outputs/tables/`.

Python 3.10 or 3.11 is recommended for the pinned environments. A regional package mirror can be selected per command with `--index-url https://pypi.tuna.tsinghua.edu.cn/simple`.

| Input condition | Cases | Raw joint successes | Always CTMP | ACR-Dock |
|---|---:|---:|---:|---:|
| Topology-only reconstruction | 217 | 84 | 97 | 98 |
| Vina selection | 183 | 145 | 162 | 164 |
| RnP agreement selection | 152 | 75 | 87 | 86 |
| RnP confidence selection | 152 | 70 | 86 | 87 |
| RnP, five repeats | 152 × 5 | 353 | 422 | 421 |
| Matched PoseX inputs | 614 | 82 | 199 | 178 |

Joint success means RMSD below 2 Å and passing the cohort's specified physical checks. Cohorts retain their own evaluators. The two RnP selection views and five generation repeats share 152 complexes. On matched PoseX inputs, official joint receptor–ligand relaxation has 205 joint successes; its 40 missing outputs remain in the requested denominator of 614.

## Run repair and adoption

```bash
python -m pip install -r requirements-repair.txt
python scripts/download_structures.py
python scripts/repair.py --manifest data/manifests/smoke.csv --output outputs/smoke --device cpu --threads 1 --timeout 300
python scripts/adopt.py --manifest data/manifests/smoke.csv --repairs outputs/smoke/repairs.csv --output outputs/smoke/decisions.csv
```

For a complete cohort, replace `smoke.csv` with `t0.csv`, `vina.csv`, `rnp_agreement.csv`, `rnp_confidence.csv`, `rnp_repeat_0.csv` through `rnp_repeat_4.csv`, or `posex.csv`. Structure archives are optional release assets, keeping the Git repository small. They contain frozen inputs, archived repair candidates, reference structures and predicted complex CIFs. Add `--with-comparator` to download the archived PoseX relaxation outputs and complete reference-ligand sets needed for OST assignment.

Run one CPU case first. GPU execution requires an explicit `--device cuda:N`; it is never selected automatically. The runner uses one subprocess per case, finite timeouts and atomic checkpoints. Repeating the same command resumes completed cases. `--fail-after 1` deliberately interrupts after a committed checkpoint to exercise recovery. Output paths must stay inside this checkout. Larger hosts retain at least 30 CPUs; the default uses one thread.

## Recompute structural scores

```bash
python -m pip install -r requirements-evaluation.txt
python scripts/download_structures.py --with-comparator
python scripts/evaluate.py --manifest data/manifests/t0.csv --output outputs/t0_evaluation --protocol rnp --ost /path/to/ost --limit 1
python scripts/evaluate.py --manifest data/manifests/posex.csv --output outputs/posex_evaluation --protocol posex --limit 1
```

RnP/T0 use OpenStructure 2.8.0 and PoseBusters 0.6.5. Install OpenStructure separately and set `OST_COMPOUNDS_CHEMLIB` if required by its installation. The PoseX comparison uses a shared ten-check physical core. Vina benchmark labels were imported with the frozen inputs and are released as recorded; the `rnp` and `posex` evaluators should not be substituted for that prior protocol.

For upstream reconstruction, archived selector code and the official-relaxation adapter, see [reproduction details](docs/REPRODUCIBILITY.md). For result semantics and data lineage, see [data documentation](docs/DATA.md).

## Dependencies and attribution

CTMP's numerical repair implementation is included under `src/acrdock/ctmp/`, with package imports adapted for this standalone release. Its optimizer and default settings are preserved. ACR-Dock adds the replacement decision and paired analysis. Upstream resources:

- [CTMP](https://doi.org/10.1186/s13321-026-01327-x): bounded pose repair.
- [PoseBusters](https://doi.org/10.1039/D3SC04185A): chemical and physical checks.
- [Runs N' Poses](https://github.com/plinder-org/runs-n-poses): frozen prediction source and evaluation.
- [PoseX](https://github.com/CataAI/PoseX): comparator and benchmark inputs.
- [OpenStructure](https://doi.org/10.1038/s41592-025-02973-z): assigned ligand structure comparison.
- [AlphaFold 3](https://doi.org/10.1038/s41586-024-07487-w): relevant upstream predictions in the RnP archive.

Code is provided under the MIT license. Data and upstream model outputs retain their own terms; see [third-party notices](THIRD_PARTY_NOTICES.md). No model weights are redistributed here.
