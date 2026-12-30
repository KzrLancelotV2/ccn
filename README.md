# CCN: Class-Composition-Corrected Normalization

Research implementation accompanying **CCN: Class-Composition-Corrected Normalization for Test-Time Adaptation**, by **Kasra Ghorbani, Yunfan Liu and Ahmad Kalhor**.

[Read the preprint (PDF)](paper/CCN.pdf) · [Core implementation](outputs/research/core.py) · [Experimental settings](protocols/implementation_details.md)

## Method
CCN constructs a clean feature reference for the estimated class mixture of each test batch. It estimates a channelwise affine change relative to that reference, applies the transformation to source BatchNorm statistics, and blends corrected and original statistics with a fixed weight of 0.5. Model weights stay frozen. Balanced BN, source temperature calibration and internal EM are existing estimator components; the proposed contribution is the class-mixture-referenced normalization correction. The main method returns native predictions. Output EM and final-output calibration are separate historical extensions.

## Evaluation
CIFAR-10-C and CIFAR-100-C use ResNet-20; Tiny ImageNet-C uses ResNet-18. Main comparisons cover 15 corruptions, five severities, three ordering seeds and shuffled, moderate-imbalance and class-sorted streams. The VGG16-BN extension uses CIFAR-10-C at severity five. Ordering seeds are not independent source-training replicas. See the paper for complete results, losses, attribution controls and limitations.

## Verify the reported results

The following checks run on CPU using the included measurements. No image downloads, model training or GPU are required. Run them from the repository root in a Python 3.12 environment.

```sh
python -m pip install -r requirements-analysis.txt
python verify_package.py
python verify_results.py
python verify_tables.py
python audit_composition.py
```

- `verify_package.py` verifies the SHA-256 hashes of the preprint, evidence, table sources and diagnostic protocols.
- `verify_results.py` checks held-out error summaries, paired intervals and plotted values.
- `verify_tables.py` compares the tables against the underlying numerical results.
- `audit_composition.py` recomputes the composition diagnostic from saved moments and logits across 57,600 records. It writes a report to `generated/composition_audit.json`.

The measurements are in [evidence](evidence/) and the [paper tables and plot inputs](paper/evidence/). The [figure scripts](paper/scripts/) regenerate plots from these inputs. Run the checks before regenerating any files.

## Rerun the experiments

Source statistics and diagnostic measurements are included. Image datasets and pretrained classifier checkpoints are downloaded separately. The [main implementation](outputs/research/core.py) handles moment correction and EM estimation. The [preliminary predictor](outputs/research/balanced_warmup.py) estimates the batch composition before correction.

### Installation and data
Use Python 3.12 and a compatible NVIDIA driver. The original GPU stack was PyTorch 2.7.1 / torchvision 0.22.1 / CUDA 12.6.

```sh
python -m venv .venv
# Activate .venv using your shell's standard command.
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python prepare_assets.py --datasets cifar10 --dry-run
python prepare_assets.py --datasets cifar10 cifar100
python restore_layout.py
python experiment/composition_mechanism_20261111/run.py
```
On Linux, `restore_layout.py` checks the downloaded ResNet weights and links the CIFAR data into the expected directories. The last command runs the composition experiment on a GPU. Use `python prepare_assets.py --datasets tiny` separately for Tiny ImageNet. See `experiment/scripts/install_environment.sh` for additional method-specific dependencies; its original host-specific commands should not be executed blindly.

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

Read each module's README and protocol before running its preparation, validation and queue stages. Some frozen queues depend on earlier calibration artifacts, reuse ledgers and absolute paths from the original training environment. They are **not yet validated as a one-command fresh-machine reproduction**. Do not bypass missing-artifact/hash checks or overwrite historical outputs. Use a separate reproduction namespace, review GPU IDs/locks, and preserve settings when porting paths. Source preparation for NOTE includes separate IABN training; ordinary BN weights are not equivalent.

## Scientific qualifications
CIFAR informed method development; Tiny was evaluated after freezing the method. Baseline settings and source-information budgets differ. These are matched-study comparisons, not reproductions of every original paper's headline protocol. LATTA means TENT+LATTA. G-FRET retains its author's native readout. A100 and L40 timings must not be directly pooled.

## Third-party code and licensing
Author implementations and pinned commit references are retained in the experiment source and protocols. Applicable upstream license files are collected in `third_party_licenses/`; their original terms continue to apply. No blanket license is assigned to the original project code.

## Citation

Kasra Ghorbani, Yunfan Liu and Ahmad Kalhor (2026). *CCN: Class-Composition-Corrected Normalization for Test-Time Adaptation*. [Preprint](paper/CCN.pdf).
