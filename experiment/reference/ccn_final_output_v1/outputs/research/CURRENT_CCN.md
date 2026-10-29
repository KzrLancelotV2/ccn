# Working version of CCN

**User decision, 2026-10-24 (Asia/Tehran): adopt `final_output_calibration_v1` on top of `balanced_warmup_v1`.** Final-output calibration followed by output EM is now the primary prediction. The previous native and uncalibrated-output-EM readouts remain separately named ablations. This supersedes the earlier default of native predictions with optional output EM.

## Exact pipeline

1. Generate preliminary logits with the frozen-weight Balanced BN model, using its current class-balanced memory (predict before update).
2. Divide preliminary logits by the existing frozen source temperature: CIFAR10/ResNet20 **1.5973722999866835**; CIFAR100/ResNet20 **1.244961310251021**.
3. Estimate the current batch's class proportions with internal EM: 10 iterations, uniform source prior, one total uniform pseudo-observation. Do not average these proportions across batches.
4. Apply the original CCN class-mixture-referenced affine normalization correction with stored source class moments. Mix original and corrected statistics at **50% / 50%** and obtain final network logits z.
5. Calibrate the final logits with a separate frozen source temperature: u=z/T_out. CIFAR10/ResNet20 **T_out=1.5062674156994653**; CIFAR100/ResNet20 **T_out=1.1438572495108583**. These are separate from the warmup temperatures.
6. Estimate q=EM(softmax(u)) using the same 10-iteration, total-pseudocount-1 output estimator. The primary prediction is **argmax(u+log(q))**. Both EM stages are included in the working method. Source class prior is uniform; no labels enter inference.
7. After prediction, update warmup memory using its own preliminary argmax labels. Output EM does not feed back into normalization or memory updates. Reset memory between streams; backbone weights and affine parameters stay frozen.

Warmup remains pinned official `BalancedRobustBN2dV5`, initialized with source BN moments replicated across class slots. Momentum/gamma: 0.01/0 on CIFAR10, 0.05/0.1 on CIFAR100. Three network forwards per batch; the adopted output calibration adds no network forward. Other checkpoints require their own source calibration. **No selector is implemented.** Regularization, adaptive correction strength, learned or uncertainty-based weights and shift-support damping are excluded.

## Evidence and tradeoffs

64 matched local conditions completed and independently audited: ResNet20, 15 corruptions at severity 5, seed 101, shuffled and class-sorted, with clean controls separately. All target logits were reused. New source-fit and validation identities are disjoint from source-moment IDs and both previous warmup-temperature calibration splits. They were likely seen during backbone training. Both final temperatures were frozen before candidate test predictions.

| Dataset | Order | Previous native default | Previous output EM | Adopted calibrated output EM |
|---|---|---:|---:|---:|
| CIFAR-10-C | Shuffled | 75.36% | 74.67% | 73.98% |
| CIFAR-10-C | Class-sorted | 70.12% | 79.68% | 83.79% |
| CIFAR-100-C | Shuffled | 44.89% | 42.37% | 41.72% |
| CIFAR-100-C | Class-sorted | 51.74% | 74.09% | 76.74% |

Compared with the previous output-EM readout, every sorted corruption improves and every shuffled corruption worsens on both datasets. Shuffled losses are 0.69/0.65 pp; sorted gains are 4.11/2.65 pp. Relative to the previous native default, shuffled losses are larger: 1.38 pp on CIFAR10 and 3.17 pp on CIFAR100. Preserve both comparisons.

Matched CIFAR10 sorted TRIBE+outputEM is 83.04%, versus adopted CCN's 83.79% (+0.75 pp, 9/15 corruption wins). A full matched CIFAR100 TRIBE comparison was incomplete at adoption. TRIBE+outputEM is an added experimental control, not the published native method. This is a post-hoc, single-seed/severity development pilot, not a full benchmark or universal improvement claim.

## Version and execution

- Authoritative machine-readable pointer: `CURRENT_CCN.json`.
- Base pipeline: `balanced_warmup.py`; adopted postprocessing: `final_output_calibration.py::calibrate_output`.
- Development runner: `run_final_output_calibration.py`, which reuses cached target logits.
- Frozen configuration, source calibration and evidence: `results/final_output_calibration_v1/`; [full report](results/final_output_calibration_v1/REPORT.md).
- `balanced_warmup_v1` remains the previous native baseline and the unchanged internal pipeline. `calibrated_em_v1` remains the earlier Hybrid-warmup baseline. Historical remote CCN keeps its original identity.
- No new experiments are scheduled by this adoption. Remote CCN remains unscheduled. Completed pilots and prepared geometry work must not restart automatically.

## Preserved negative and alternative results

Stronger prior regularization and uncertainty weighting were explicitly discarded. Adaptive correction strength, shift-support damping and learned-layer/global weight alternatives were evaluated but not adopted. Preserve their raw outputs and reports. Final-output calibration is the newly adopted change; these earlier modifications are not included.
