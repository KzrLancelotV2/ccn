# Official LATTA CIFAR-10 transfer pilot

User authorized one recent baseline pilot on CIFAR-10 on 2026-10-28. DART was initially considered, but no public official implementation was found in its paper or the author's public repositories. LATTA (WACV 2026) was selected before seeing pilot outcomes because official code is available.

- Upstream: https://github.com/thilinawee/latta, commit `1dcd28e51f893cb5062fa24e295cdce10c8fc71d`.
- Execute the unchanged `TENT_LA_APX` class, `TTAMethod` base, loss and registry. The loader isolates unused DomainNet imports and disables unused W&B logging; it does not reimplement the algorithm.
- Retain author tau=1, prior EMA alpha=0.1, epsilon=1e-12, zero warmup, Adam learning rate 0.001, one update per batch. The official readout is prior-adjusted logits computed before the parameter update.
- Transfer to our existing CIFAR-10 ResNet20, batch64, same input normalization and held-out IDs. Reset between independent streams, not class boundaries.
- All15 corruptions, severity5, one order seed101, shuffled/class-sorted/moderate; three clean streams reported separately. 48 total, no automatic expansion.
- Reuse exact saved native CCN/TENT/BatchBN/Source controls. The historical all-severity/three-seed paper means are not the comparison values for this pilot.
- Validate only on source-training images before target evaluation: tau-zero exact TENT logits/parameter trajectory, independent prior and readout formula, exact reset replay, frozen non-BN parameters, full64 and tail40 batches.
- Pin source and dependency hashes before inference. Save logits, predictions, IDs, labels, priors, losses and checksums; recompute every new metric from raw predictions in final reporting. Reaudit saved CCN raw outputs and use hash-pinned previously audited baseline export.

Run remotely from project root with `CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/bin/python -u -m latta_cifar10_v1.run`. The finite runner locks GPU0 using the project's shared lock and skips verified completions. Results: `results/latta_cifar10_v1`; log: `logs/latta_cifar10_v1/run.log`.

This is a transferred baseline in our protocol, not a numerical reproduction of LATTA's published CIFAR-100/partial-class experiment. No target hyperparameter selection, source retraining, local GPU job, other dataset, or full sweep is included. It does not establish performance for all 2025-2026 methods.
