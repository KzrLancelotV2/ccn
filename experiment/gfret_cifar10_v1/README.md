# Official G-FRET CIFAR-10 pilot

Author repository: https://github.com/youlj109/fret, commit `176fc01556f7212ea24ad19fcade1eb7606779ab`.

This pilot imports the complete, unmodified `FRET/adapt_algorithm.py` and calls its `GFRET`, `configure_model`, and `collect_params`. A thin model interface exposes the existing ResNet20's pooled features and its original classifier. All source weights and input normalization are retained. No re-training or output EM is added.

Use the official corruption runner defaults: Adam learning rate0.0001, lambda100 (the runner overrides the different class-constructor default), support filter100/class, entropy quantile0.95, label consistency enabled. Update only normalization affine parameters, as in the released runner. Returned logits are the ordinary classifier's original pre-update logits, not positive graph logits or prototype predictions.

Scope is fixed before target results: CIFAR10-C, all15 standard corruptions, severity5, seed101, B64, shuffled/class-sorted/moderate, plus three clean streams. Existing native CCN/TENT/BatchBN/Source controls use the identical source checkpoint and exact image IDs/order. No baseline reruns or target-dependent parameter selection.

**Protocol differences from the authors' evaluation:** existing ResNet20/32px instead of their ResNet18/224px; B64 instead of128; reset between independent corruption/order streams instead of continual cross-corruption adaptation. Within a stream, retain supports and BN affine updates across all batches and class boundaries. This is a transfer pilot in our common protocol, not a reproduction of published headline scores or an evaluation of all settings in the paper.

Validation uses only source-training images: exact source-wrapper logits, independent graph normalization formula, finite loss/gradient checks, exact fresh-source reset replay including memory, unchanged non-normalization weights, and actual BN affine updates. Full and tail batches and homogeneous source classes are included. Diagnostic loss wrappers delegate unchanged author functions and reject nonfinite values; they never replace losses or alter gradients.

Remote run: `CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/bin/python -u -m gfret_cifar10_v1.run`. The finite runner uses the existing shared GPU lock, skips hash-verified completed streams, preserves raw predictions/memory counts/losses, and stops on any failure. Output: `results/gfret_cifar10_v1`; log: `logs/gfret_cifar10_v1/run.log`. No local GPU, audio, Tiny or full-matrix expansion is authorized by this pilot.
