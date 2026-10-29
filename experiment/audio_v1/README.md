# Audio study v1

## Current execution override: pilot first

On 2026-10-25 the user requested a small first pass. The full queue is held by `manifests/audio_v1/FULL_SWEEP_HOLD.json` and its parent PID120254 is suspended; do not resume automatically. `pilot_queue.py` (PID122597 at launch) waits for the existing Speech source fit, then prepares, validates and evaluates Speech before starting Urban fold1. It stops after both pilot datasets.

`pilot_scope.json` selects clean plus WHN/ENSC/PSH level2, shuffled/class-sorted, stream seed101, all11 methods:176 conditions. Source fits, source calibration settings and complete test streams stay unchanged. Only coverage is reduced. `pilot_benchmark.py` saves original condition paths and raw schemas; completed pilot conditions are reused by a future full sweep. Pilot validation is explicitly scoped and does not claim validation of missing QUT corruptions. `PILOT_COMPLETE.json` and `pilot_v1/REPORT.md` are distinct from full-study completion. Results are preliminary development evidence, not the final ten-fold/multi-seed benchmark.

Authorized 2026-10-25: source training and validated audio comparisons on westlake-4gpu GPU0. The local 3080 and the completed vision studies are not part of this queue. Existing dataset archives, extracted audio, pinned repositories and the AudioSet CNN14 checkpoint are reused.

## Execution

`CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m audio_v1.queue`

The queue has a single-process lock and executes eleven source fits (Speech Commands plus ten UrbanSound8K folds), source calibration/TTN post-training, all per-model method/corruption validation gates, then the benchmark. A missing pipeline release marker, failed source-quality check or failed method validation stops dispatch. It does not silently drop a baseline. Each complete source checkpoint and benchmark raw file has a hash and is reused on restart. Interrupted source epochs restart from the last completed epoch; completed epochs are retained.

Status: `manifests/audio_v1/queue.json`, per-model training/preparation/validation/benchmark manifests. Logs: `logs/audio_v1/`. Checkpoints: `checkpoints/audio_v1/`. Raw predictions and reports: `results/audio_v1/`. Source code is isolated here so frozen vision scientific hashes are unchanged.

## Sources and split safeguards

Speech Commands V2 uses 35 classes and the official validation/test lists. The source-training speakers are divided into supervised training, class-moment calibration, temperature fitting and temperature checking by a fixed hash. All four roles have disjoint speakers. There are 59,812 supervised training clips, 12,036 moment candidates, 6,835 temperature-fit candidates and 6,160 temperature-check candidates; official validation/test sizes are 9,981/11,005. Calibration caps at 128 clips per class for each role, retaining the exact selected identities through the split manifest and deterministic selection rule.

UrbanSound8K preserves all ten official test folds, with the cyclically next fold used for source model selection. The distributed metadata contains five original recording IDs spanning folds (152 clips in total). For each test fold, source/validation siblings of a test recording are excluded; source siblings of a validation recording are also excluded. These exclusions are recorded per fold. This is more conservative than using the official folds alone. Remaining source recordings are assigned indivisibly to the four source roles, with class coverage audited. This differs from DHAuDS's folds 1–7/8–10 split and must be disclosed.

One source training seed (1701), AdamW, backbone LR 1e-4 and head LR 1e-3, batch64, cosine schedule, at most40 epochs, patience8 after at least12 epochs. Full backbone fine-tuning; spectrogram/logmel frontend and unused AudioSet head frozen. Checkpoint selection uses clean source-validation cross entropy. The automatic minimum quality gate is validation accuracy at least10 percentage points above its majority baseline; it detects failed training, not paper readiness. Inspect final source accuracies before interpreting benchmark quality. The three benchmark seeds101/202/303 vary streams, not independently trained source weights.

## Shared inputs and ports

CNN14 uses 32kHz, FFT1024, hop320,64 mel bins,50–14000Hz, one-second speech/four-second Urban clips. Mono conversion, native16k/44.1k resampling, centered duration padding/cropping and subsequent32k resampling are shared by source training and evaluation. Evaluation's waveform and cached float32 logmel entry points are tested for equality. Hidden PANNs SpecAugment/dropout are enabled only for supervised source training; calling `train()` for an adapter cannot turn them on accidentally.

Main CCN: official Balanced BN warmup before its memory update; source-fitted scalar temperature; internal EM (10 iterations, total pseudocount1, empirical supervised-source class prior); class-mixture-referenced normalization correction with alpha0.5; native argmax. Then update Balanced BN from its own preliminary predictions. No selector, learned weight, output EM or final-output calibration belongs to main CCN.

Ten baselines: source, batch BN, TTN, Hybrid-TTN, Balanced BN, UnMix-TNS, TENT, EATA, TRIBE and an AMAuT-style online objective port. TENT/EATA/UnMix/Balanced BN use pinned author implementations. EATA Fisher calibration uses source moment identities. TTN is the documented independent paper-equation implementation, with source-only gradient-similarity priors and30 epochs of alpha post-training. Its image augmentation is replaced with audio augmentation.

TRIBE retains its released optimizer/objective, shared teacher/student parameters, separate normalization states, source anchor, confidence mask and pre-update readout. Only its strong augmentation is replaced by per-clip logmel temporal shift, gain, time masking and frequency masking. The released empty-confidence-selection behavior is retained; validation rejects any nonfinite predictions or model state.

The AMAuT-style port calls the pinned DHAuDS entropy, generalized entropy, `nucnm` surrogate and consistency functions directly. It uses two opposite random temporal shifts, implemented at logmel-frame resolution (not the original waveform shift), SGD1e-4/momentum0.9, fixed source-independent loss weights and one online update per batch. These changes from the authors' multi-epoch, disjoint adaptation/evaluation and corruption-specific tuning are explicit: this is an objective port, not an exact AMAuT reproduction. The author's function named `mse` computes mean Euclidean probability distance; `nucnm` is the published code's surrogate, not an SVD. We preserve those functions.

All transferred baseline settings are frozen in `protocol.json` before target evaluation. They are not claimed to be audio-optimal. Source information budgets, source calibration costs, augmentation changes and this limitation belong in the paper.

## Benchmark and attribution

Per dataset/fold: clean separately, plus seven speech or four Urban corruption types, two author difficulty levels, three orders (shuffled, class-sorted, moderate), three stream seeds, batch64. Moderate uses rotating favored classes with5:1 sampling weights without replacement; the overall examples are identical across orders. Every adapter resets from its source checkpoint per complete stream. No test labels enter inference; labels are used only to construct the explicit benchmark order and score predictions.

This gives1,485 speech and8,910 Urban native method-stream conditions (10,395 total), including clean. Shared output EM is saved as a separate postprocessing extension for every method, with no extra network runs and no feedback into adaptation state. CCN also saves Hybrid normalization with exactly the same internal prior and a source-normalization control, isolating the proposed correction. These attribution forwards are excluded from the adapter latency field, but included in its recorded peak memory; do not compare that peak as the standalone CCN cost.

DHAuDS transform class bodies and constants are loaded unchanged from the pinned source. Clean and corrupted audio are generated per held-out clip and cached once for all methods. Speech TST only speeds up; Urban permits either direction. Deviations from the published release: ten Urban test folds, online ordering, fixed four-second centered crop after Urban TST, float32 frontend cache rather than saving quantized PCM16 audio. Record this as a generated DHAuDS-style protocol, not identical downloadable benchmark files. The author's level1/2 SNR ranges overlap and are not strictly severity-ordered.

QUT audio archives were incomplete; `repair_qut.py` resumes byte ranges, validates ZIP CRCs, and records whole-file SHA256. All existing DEMAND, Speech Commands and UrbanSound8K assets are retained. No full ImageNet or Tiny GPU work is resumed.

Metrics: accuracy and macro-F1, clean separately; paired CCN-minus-baseline differences; descriptive clustered bootstrap intervals over corruption types for Speech and held-out folds for Urban. Fold training sets overlap, and intervals do not represent independent training-seed uncertainty. Latency in raw rows measures the adapter on cached logmels, excludes frontend/I/O and is not a controlled isolated end-to-end measurement.

## Gates

- Source roles contain every class; speaker/recording sets are disjoint, with all official test clips retained.
- Exact original-PANNs eval-graph parity and finite source backward pass at both input lengths.
- CPU adapter mechanics: finite predictions, reset reproducibility, expected pre-update readout, zero-weight source recovery.
- After training, each actual task checkpoint must pass alpha0 parity, two-batch CCN/Balanced warmup parity, finite state, resets, source/evaluation frontend parity and deterministic finite nonidentity corruption checks using source-only clips.
- Benchmark dispatch verifies the validated source hash and code hashes. Output EM never mutates native logits.
- Completion report audits every raw file hash and recomputes all metrics before aggregation.
