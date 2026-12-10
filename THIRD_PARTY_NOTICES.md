# Third-party resources

The MIT license applies to this project's software. It does not replace upstream dataset or model-output terms.

- Runs N' Poses: https://doi.org/10.5281/zenodo.14794786 (dataset metadata identifies CC BY 4.0); software at https://github.com/plinder-org/runs-n-poses is Apache 2.0. The structure subsets retain the upstream source attribution. Modifications consist of topology-based reconstruction where specified, bounded ligand coordinate repair, and removal of non-scientific file metadata for packaging.
- Some upstream RnP outputs are subject to the AlphaFold 3 Output Terms of Use, including their non-commercial restrictions and citation requirement. The exact terms and legally binding notice distributed with the source archive are included under `licenses/`. See https://doi.org/10.1038/s41586-024-07487-w for the required AlphaFold 3 citation.
- PoseX: https://github.com/CataAI/PoseX (MIT software), https://huggingface.co/datasets/CataAI/PoseX (benchmark source). Official comparator code is installed separately.
- CTMP: https://doi.org/10.1186/s13321-026-01327-x supplies the frozen repair implementation included in `src/acrdock/ctmp/`; package imports were adapted for standalone use. ACR-Dock supplies the adoption procedure and paired analysis.
- PoseBusters: https://doi.org/10.1039/D3SC04185A. OpenStructure: https://doi.org/10.1038/s41592-025-02973-z. These dependencies retain their respective licenses.

Public structural identifiers describe experimental entries and are scientific provenance, rather than contributor identity. The package does not redistribute model parameters.
