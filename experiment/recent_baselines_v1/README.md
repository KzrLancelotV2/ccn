# Full recent-baseline campaigns

Authorized 2026-10-29: add official TENT+LATTA and G-FRET across the existing paper evaluation scopes. No audio or full ImageNet. Server only; no local GPU experiments.

Each method has 2,200 accuracy jobs: 2,148 main/clean, 16 intermediate-correlation, 24 domain-transition and 12 prior-transition jobs. Main three datasets use 15 corruptions, five severities, three ordering seeds and three regimes. VGG uses the existing smaller severity-five, two-regime scope. Four isolated timing cells follow all accuracy work.

Reuse 48 validated CIFAR10 pilot streams per method by raw path/hash after source-only interface parity. No pilot or existing baseline accuracy is rerun. Expected new accuracy jobs: 4,304; total covered including reuse: 4,400.

The two author algorithms remain unmodified. LATTA means the official TENT_LA_APX implementation, with tau1/alpha0.1/Adam0.001. G-FRET uses the official corruption runner's lambda100/filter100/quantile0.95/Adam0.0001. These fixed settings transfer across profiles without target tuning. Native predictions only; no additional output EM.

Source-only validation precedes all new target work for all eight method/profile pairs. Checks include arithmetic, finite losses and gradients, frozen non-normalization weights, actual BN updates, full/tail and homogeneous batches, reset replay, and exact pilot equality. G-FRET's VGG feature extractor retains both hidden classifier layers; its unchanged train-mode configuration enables existing dropout. RNG replay is tested rather than removing dropout. Any nonfinite author computation stops the run and preserves the failing condition.

Queue: `CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/bin/python -u -m recent_baselines_v1.queue`. Detached launch is managed through Python subprocess.Popen. It acquires its own campaign lock and existing shared NOTE GPU locks, and uses at most one worker per idle authorized GPU (0,1,3; excludes2). The endpoint currently exposes one L40. Status and raw evidence: `results/recent_baselines_v1`; logs: `logs/recent_baselines_v1`. Resume by the same entrypoint only after diagnosing any failure; it audits and skips completed outputs. `USER_HOLD.json` pauses further work by stopping the queue at its next check.

Final reporting audits all raw streams, verifies stream identities against the completed paper matrix, aggregates only matching complete panels, and calculates paired corruption-family intervals against native CCN. Ordering seeds are not independently trained models. Tiny clean validation remains an independent cohort. CCN's source statistics/calibration information differs from these adapters' requirements. The common-protocol experiments are not reproductions of the papers' original headline scores.

L40 timing must stay separate from earlier A100 timing results. No manuscript results are inserted until completion and audit. Preserve failed/negative outcomes.
