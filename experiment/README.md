# CCN vision and audio study on westlake-4gpu

Project root: /liuyunfan/kasra/ccn-vision-audio
Created directly on this server on 2026-10-24. No PC datasets, checkpoints or results
were uploaded. After the user authorized small code transfers, 23 existing source,
configuration and specification files (145548 bytes) were uploaded as an unchanged
reference under reference/local_study/. Every uploaded file was SHA256-verified.
Author repositories and public assets are downloaded here; existing server-side
clean CIFAR archives are reused only after checksum verification.

This is a fresh Linux setup. Historical Windows experiment outputs remain on the
PC and are not claimed as reproduced here. Full experiment runs have not started.

## Setup and status

    cd /liuyunfan/kasra/ccn-vision-audio
    python3 scripts/status.py
    tail -n 15 logs/environment.log
    tail -n 15 logs/assets_v3.log

The isolated environment is .venv (Python 3.13). Torch/vision/audio are pinned to
2.7.1/0.22.1/2.7.1 with CUDA 12.6. See manifests/environment.lock.txt after successful
installation. Author commits are recorded in manifests/sources.json. Large files
are in downloads/ and extracted datasets in data/. Per-asset JSON manifests record
URLs, hashes, errors, and actual readiness. A queued or downloading asset is NOT
ready. Downloads can resume:

    /root/miniconda3/bin/python scripts/prepare_assets.py --workers 4

Never start a duplicate downloader while one is active. Known publisher checksums
are mandatory before extraction. QUT did not expose a publisher checksum in the
source inspected: its ZIP structure is checked and the downloaded SHA256 recorded,
with checksum_verified=false. Do not describe this as publisher verification.

Run the CPU smoke suite after environment installation:

    .venv/bin/python scripts/smoke_test.py
    .venv/bin/python scripts/index_audio.py

The smoke suite includes a tiny CUDA allocation/kernel check. It is not an
accuracy result, a long-run audit, or validation of all audio ports.

## Selected datasets and backbones

- CIFAR-10-C / ResNet-20; ResNet-56 supplementary replication.
- CIFAR-100-C / ResNet-20.
- Full ImageNet-C / torchvision ResNet-50 IMAGENET1K_V2.
- Speech Commands V2, all 35 word classes / PANNs CNN14 with a new softmax head.
- UrbanSound8K, 10 classes and official 10 folds / the same CNN14 architecture.

CIFAR normalization exactly follows the saved local study. ImageNet V2 preprocessing
must use resize 232, center crop 224, and the weight preset's interpolation before
NormalizeInput. The model accepts float RGB [0,1] and normalizes internally, so
TRIBE image augmentation acts on raw pixels.

Audio source classifiers require task-specific fine-tuning from the AudioSet
checkpoint. The new heads are random initially. Inputs are mono 32 kHz waveforms;
define temporal crop/padding in the source-training configuration before training.
No AudioSet download is required.

The user confirmed clean ImageNet is absent. ImageNet-C does not supply independent
source-training calibration data. Clean ImageNet training/validation access remains
required via an approved ImageNet/Kaggle account or supplied authorized archive.
Do not substitute target validation images for source calibration.

## Methods

Core: Source, test-batch BN, original learned TTN, Hybrid-TTN, Balanced BatchNorm,
UnMix-TNS, TENT (Adam), EATA, full TRIBE, and CCN alpha=0.5.
Audio additionally includes the DHAuDS entropy plus temporal-consistency objective.

Pinned author code is under third_party/ for TENT, EATA, TRIBE/BalancedBN, UnMix,
PANNs and DHAuDS. Original TTN is pending a faithful implementation/source calibration;
no released code was located on the authors' project page. Fixed-mixing BN is NOT TTN.
Hybrid-TTN and CCN are implemented in src/normalization.py from the saved equations.
src/baselines.py wraps pinned author algorithms for CIFAR. New ImageNet hyperparameters
and audio adaptations are explicitly pending; do not silently reuse image-only
augmentation on waveforms or call unvalidated ports author-equivalent.

CCN uses 200 clean source-training examples/class for stored activation moments in
the existing CIFAR protocol; the first pass is uniform Hybrid-TTN, internal prior
estimation uses 10 EM iterations with one total pseudocount, then corrected BN
moments shrink by 0.5 toward source moments. Refined output EM is separate.
For nonuniform audio source priors, the new EM implementation divides by the source
prior; this is an explicit extension needing validation, not a historical result.

    .venv/bin/python scripts/calibrate_cifar.py --dataset cifar10 --architecture resnet20
    .venv/bin/python scripts/calibrate_cifar.py --dataset cifar100 --architecture resnet20

Calibration uses training data only and records indices. EATA uses 2000 source
examples from that pool and no parameter optimizer steps during Fisher calibration.
Fresh CPU/Linux results still require numerical comparison with the frozen study.

## Evaluation rules to preserve

- Clean, shuffled, moderately imbalanced, and class-sorted streams, separately reported.
- The moderate-imbalance definition and all new-dataset hyperparameters must be
  frozen before held-out evaluation. They are not implicitly defined by this setup.
- Preserve existing CIFAR development/test partitions (seed 20261023).
- Audio Speech Commands official train/validation/test lists; UrbanSound official
  recording-preserving ten-fold evaluation. Source training/calibration exclude the held-out fold.
- DHAuDS supplies corruption definitions and noise sources. Its original UrbanSound
  folds 1-7/8-10 split differs from our ten-fold protocol: no direct score comparison.
- Paired native and output-EM columns. Full CCN still has internal EM without output EM.
- Attribution: hybrid_em_none, ccn_em_none, hybrid_em_fixed, ccn_em_fixed with identical
  supplied internal priors, and identical output priors for the fixed pair.
- Same stream examples/order, checkpoints, reset boundaries and documented source budgets.
  Test labels score/construct streams only; they never enter adaptation or tuning.
- Report all losses as well as wins, audio macro-F1, latency and memory.
- Stream seeds are not independently trained model seeds.
- Existing GPUs were all busy at setup. Do not terminate or alter their jobs.
  Profile useful throughput before launching a new experiment queue.

## Remaining work

Finish asset download/validation, source calibration, audio source training,
original TTN, new-dataset baseline settings, audio port audits, and the frozen
experiment launcher. Setup is not evidence that the paper comparison matrix is complete.

The historical reference retains Windows-specific paths and invalidated v1 code
needed as an import dependency. It is for provenance/comparison, not a new launch
entry point. Use scripts/run_cifar.py for an explicit fresh condition.

A finite setup worker (scripts/finish_preparation.py) performs CPU-only CIFAR source
calibration, audio checkpoint smoke testing and official split indexing after their
dependencies are ready. It does not launch a training or benchmark sweep.
