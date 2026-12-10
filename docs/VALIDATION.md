# Release validation

The following checks were run against the standalone release:

| Check | Result |
|---|---|
| Rebuild T0, Vina, both RnP views and PoseX CTMP joint counts | Passed |
| Rebuild five-repeat counts, sample SD and clustered interval | Passed: 353 → 421; 46.45 ± 2.26% → 55.39 ± 2.20%; delta CI [5.53, 12.76] pp |
| Rebuild complexity strata from 760 topology records | Passed: bin sizes 62/71/19 and 24/68/60 |
| Rebuild archived runtime summaries | Passed: 614 CTMP and 574 returned PoseX timing records |
| Gate truth table and missing candidate/certificate checks | Passed |
| Finite worker timeout and process termination | Passed |
| Single-case CPU repair | Passed |
| Inject failure after committing a repair checkpoint | Passed |
| Resume without recomputing the completed case | Passed |
| Run native-free physical checks and adoption | Passed |
| Re-score a real T0 example with OST and PoseBusters | Passed: raw RMSD 1.28148 Å/physical fail; candidate 1.38049 Å/physical pass |
| Re-score the same example after removing file identity metadata | Passed: identical RMSD values and physical pass/fail labels |

The single-case repair/recovery/decision check used one CPU thread and no GPU. Its subprocess peak resident memory was approximately 570 MiB. The optional structure export also used a single compression worker. No concurrent model-generation workload was launched.

Runtime data describe different execution settings and successful timing populations; these checks do not turn them into a matched hardware speed comparison. Statistical reproduction uses archived per-case measurements. The full upstream prediction archives and model weights are obtained separately when regenerating predictions.
