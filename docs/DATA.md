# Data and outcome definitions

`data/results/` contains compact exports of the frozen per-case evaluation records. Paths, process information and internal experiment identifiers were removed. Case identifiers were remapped consistently within each scientific source. Public PDB and RnP target identifiers remain available for matching structures.

The raw and CTMP outcome columns preserve the archived scientific values. `raw_label_free_valid`, `ctmp_label_free_valid`, `certificate_passed` and `adopt_ctmp` record the decision conditions and full frozen decision. `raw_joint` and `ctmp_joint` are retrospective outcomes. The latter columns must never be passed to an adoption policy as evidence.

The PoseX CTMP file combines its shared-evaluator outcomes with its separately frozen adoption mask. Columns ending in `_frozen` preserve the original decision-panel statuses. This distinction reproduces 82/199/178 raw/unconditional/gated joint successes. Recomputing a new mask under a different evaluator is a different experiment.

RnP repeat files have 152 matched cases in each of five generation repeats. Their confidence interval resamples complexes with all five repeats together. They are not 760 independent complexes. The single-output views are evaluated separately, and their totals must not be pooled as independent datasets.

## Optional structure assets

`scripts/download_structures.py` retrieves compressed assets listed in `data/assets.json`. Manifests use only paths relative to the repository. Structures are stored by content identifier to avoid duplicating the same molecule or receptor across cohorts. The archives remove SDF title/property fields, PDB authorship/header records and nonessential CIF author/audit categories; atom coordinates, element identities, bonds and stereochemistry are retained. The CIF atom and chemical connectivity categories used by structural evaluation remain present.

The additional comparator asset contains 574 archived joint-relaxation outputs and their relaxed receptors. Missing outputs remain absent and stay in the requested 614-case denominator. Complete RnP reference ligand sets are included for the same OST ligand assignment used by the evaluation. Vina uses its imported benchmark labels; reference structures should not be inferred from model outputs.

The original RnP dataset is at https://doi.org/10.5281/zenodo.14794786 and https://github.com/plinder-org/runs-n-poses. The PoseX dataset is at https://huggingface.co/datasets/CataAI/PoseX. These sources, their model terms and their citation requirements continue to apply to the distributed subsets and transformations.
