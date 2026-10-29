# CCN: Class-Composition-Corrected Normalization

Research implementation accompanying **CCN: Class-Composition-Corrected Normalization for Test-Time Adaptation**, by **Kasra Ghorbani**.

[Read the current manuscript (PDF)](paper/CCN.pdf)

## Method
CCN constructs a clean feature reference for the estimated class mixture of each test batch. It estimates a channelwise affine change relative to that reference, applies the transformation to source BatchNorm statistics, and blends corrected and original statistics with a fixed weight of 0.5. Model weights stay frozen. Balanced BN, source temperature calibration and internal EM are existing estimator components; the proposed contribution is the class-mixture-referenced normalization correction. The main method returns native predictions. Output EM and final-output calibration are separate historical extensions.

## Evaluation
CIFAR-10-C and CIFAR-100-C use ResNet-20; Tiny ImageNet-C uses ResNet-18. Main comparisons cover 15 corruptions, five severities, three ordering seeds and shuffled, moderate-imbalance and class-sorted streams. The VGG16-BN extension uses CIFAR-10-C at severity five. Ordering seeds are not independent source-training replicas. See the paper for complete results, losses, attribution controls and limitations.

## Repository scope
This is a source/configuration snapshot of the research implementation. Datasets, model weights, raw predictions, presentations and large reports are excluded. The manuscript is included to provide a working paper link; no arXiv identifier or publication status is implied. Frozen historical variants remain clearly distinguished by their module names and protocols.

## Installation and data
Use Python 3.12 and a compatible NVIDIA driver. The original GPU stack was PyTorch 2.7.1 / torchvision 0.22.1 / CUDA 12.6.

```sh
python -m venv .venv
# Activate .venv using your shell's standard command.
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python prepare_assets.py --datasets cifar10 --dry-run
python prepare_assets.py --datasets cifar10 cifar100
python prepare_assets.py --datasets tiny
```
The helper downloads only selected clean/corrupted datasets and their ResNet checkpoints, verifies publisher checksums where provided, and never launches GPU experiments. Full ImageNet and audio are not selected. See `experiment/scripts/install_environment.sh` for additional method-specific dependencies; its original host-specific commands should not be executed blindly.

## Experiment entrypoints
Run from `experiment/`, after preparing dependencies, source calibration and required reference artifacts:

| Directory / script | Purpose |
|---|---|
| `scripts/run_ccn_adopted.py` | Adopted CCN and historical extensions; paper uses native readout |
| `cifar_focused_v1/` | CIFAR ablations and sensitivity diagnostics |
| `tiny_v1/` | Tiny ImageNet preparation and evaluation |
| `vgg_backbone_v1/` | VGG extension |
| `note_paper_v1/` | NOTE source training and evaluation |
| `recent_baselines_v1/` | Official TENT+LATTA and G-FRET comparisons |
| `transition_robustness_a100_v2/` and `prior_transition_v1/` | State-transition tests |

Read each module's README and protocol before running its preparation, validation and queue stages. Some frozen queues depend on earlier calibration artifacts, reuse ledgers and absolute paths from `/liuyunfan/kasra/ccn-vision-audio`. They are **not yet validated as a one-command fresh-machine reproduction**. Do not bypass missing-artifact/hash checks or overwrite historical outputs. Use a separate reproduction namespace, review GPU IDs/locks, and preserve settings when porting paths. Source preparation for NOTE includes separate IABN training; ordinary BN weights are not equivalent.

## Scientific qualifications
CIFAR informed method development; Tiny was evaluated after freezing the method. Baseline settings and source-information budgets differ. These are matched-study comparisons, not reproductions of every original paper's headline protocol. LATTA means TENT+LATTA. G-FRET retains its author's native readout. A100 and L40 timings must not be directly pooled.

## Third-party code and licensing
Author implementations and pinned commit references are retained in the experiment source and protocols. Applicable upstream license files are collected in `third_party_licenses/`; their original terms continue to apply. No blanket license is assigned to the original project code in this initial snapshot.

## Citation
The manuscript is currently an unpublished research draft. Cite its title and author; a permanent publication link will be added when available.
