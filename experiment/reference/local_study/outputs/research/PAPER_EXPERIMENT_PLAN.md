# CCN paper experiment plan

Recorded 2026-10-24 from the user's decisions in this chat. The paper study will evaluate Class-Composition-Corrected Normalization (CCN) across vision and audio classification. This is the reference for dataset selection, method selection, and reporting priorities.

CCN's normalization estimator is the candidate contribution. EM class-prior estimation and output adjustment are established ingredients. The current evidence supports a normalization benefit over Hybrid-TTN, with important losses to other methods; it does not establish universal superiority or strong novelty.

## Scope and execution

The selected scope is five datasets: three vision datasets and two audio datasets. The user can obtain an A100, so the plan is not restricted to the local RTX 3080's capacity. A100 access and runtime have not yet been verified.

Saving this plan does not launch downloads or experiments, change the existing finite local queue, resume monitoring, or start writing the paper. Existing frozen configurations and results remain the record of the completed and running CIFAR study. New datasets, stream regimes, and method additions need separately versioned experiment configurations; do not overwrite the frozen study to incorporate them.

This plan supersedes earlier informal dataset and reporting suggestions. It does not retroactively change the protocol or stopping condition of the existing local comparison stage.

## Datasets and backbones

| Modality | Dataset | Main backbone | Evaluation role and scope |
|---|---|---|---|
| Vision | CIFAR-10-C | Existing pretrained ResNet-20 | Detailed attribution and baseline comparisons; retain the existing held-out protocol. |
| Vision | CIFAR-100-C | Existing pretrained ResNet-20 | More classes, harder class-prior estimation, and existing failure cases. |
| Vision | ImageNet-C | Pretrained ResNet-50 | Full benchmark target: all 15 standard corruption types and five severities, using the full standard validation identities rather than the previously suggested subset. |
| Audio | Speech Commands V2, 35 spoken-word classes | PANNs CNN14 with a task-specific single-label head | Official training, validation, and test lists; corrupted versions of held-out audio for adaptation evaluation. |
| Audio | UrbanSound8K, 10 sound classes | PANNs CNN14 with a task-specific single-label head | Official 10-fold evaluation, preserving recording groups; corrupt only each fold's held-out examples. |

Existing CIFAR-10-C/ResNet-56 results are supplementary backbone replication, not a fourth vision dataset. Tiny ImageNet-C was an earlier fallback and is not part of the selected scope. ESC-50, AudioMNIST, and additional audio datasets are not selected.

PANNs CNN14 contains BatchNorm. Fine-tune the audio source classifiers on the appropriate source training partition, then start all adaptation methods from the same checkpoint for a given dataset, fold, and training seed. Use a single-label softmax head for these tasks rather than the original AudioSet multilabel output. Clean source calibration images/audio must come from the training partition. Clean ImageNet source data are a prerequisite for CCN's ImageNet class-moment calibration.

The cross-modal claim is about BatchNorm-based classification models. Spectrogram-based CNN experiments do not establish compatibility with arbitrary audio transformers, speech transcription, or all normalization architectures.

## Audio corruptions and stream design

Use the published DHAuDS corruption definitions as the starting point: environmental/background noise, synthetic noise, pitch shifts, and time stretching at its two difficulty levels. Pin the implementation, source noise files, corruption parameters, and random seeds before evaluation. Apply task-appropriate categories; the published UrbanSound8K protocol excludes some environmental-noise categories that overlap with its target sound classes.

DHAuDS provides SpeechCommandsV2-C and UrbanSound8K-C, but its UrbanSound8K split uses folds 1-7 for training and 8-10 for testing. Our selected official 10-fold evaluation is a modified protocol. Generate the required corruptions per held-out fold and describe this difference explicitly; do not directly compare scores from incompatible splits. Likewise, adding our stream ordering and class-composition experiments is an extension of the published protocol.

Across both modalities, report clean and corrupted performance under:

- Shuffled streams.
- Moderately class-imbalanced streams.
- Strongly correlated/class-sorted streams.

The existing CIFAR study covers shuffled and class-sorted streams. Moderate imbalance is planned additional evaluation, not an existing result. Freeze its quantitative definition, temporal ordering, and random seeds in the new configuration. Distinguish a change in overall class proportions from temporal reordering of a fixed sample set.

All methods receive the same examples and stream order within a comparison. Target labels may construct and score the evaluation stream, but must never enter adaptation or test-time model selection. State clearly which methods retain history, when predictions occur relative to updates, and when state resets. Use matched validation and source-calibration budgets or disclose differences. Choose hyperparameters using source/validation data, not final test rankings.

## Main method set

| Method | Vision | Audio | Configuration or purpose |
|---|---|---|---|
| Source | Main | Main | Unadapted source checkpoint. |
| Test-batch BN | Main | Main | Standard normalization with current test-batch statistics. |
| Original TTN | Planned addition | Planned | Learned source/target statistics interpolation; distinct from Hybrid-TTN and fixed mixing. |
| Hybrid-TTN | Main | Planned port | Original method in the main comparison; matched-prior variant in attribution controls. |
| Balanced BatchNorm | Main | Planned port | Frozen-weight normalization component; use pre-update predictions matching TRIBE's prediction timing. |
| UnMix-TNS | Main | Planned port | Preserve the authors' method and document modality-specific implementation changes. |
| TENT | Main | Planned port | Authors' Adam configuration is the representative existing CIFAR result; SGD is supplementary. New-dataset settings must be documented separately. |
| EATA | Main | Planned port | Preserve its method, source/Fisher calibration, filtering, and native prediction timing. |
| Full TRIBE | Main | Planned port | Full adaptation algorithm, distinct from the Balanced BN component alone. |
| CCN | Main | Planned port | Selected estimator with shrinkage alpha = 0.5; retain the two-pass pipeline and document internal versus output prior estimation. |
| DHAuDS entropy plus temporal consistency adaptation | Not selected | Planned port | Audio-specific objective on the shared backbone; validate and label the port, including any change from published target-data access or optimization. |

The compact vision main table has nine method rows from the existing run set, plus original TTN when evaluated. The audio table uses the same core set plus the DHAuDS objective. A selected method is not a claim that its implementation or full evaluation is already complete. Verify the saved run/audit records before reporting completion.

Label Shift Adapter, DA-TTA, and RoTTA were discussed as possible additional competitors. They are not in the currently selected compact core matrix. CoNMix/CoNMix++ was examined as audio related work, not selected for a direct matched-backbone comparison. Record any later scope change explicitly rather than silently adding these methods or claiming they are already covered. The current list is a focused comparison set, not an exhaustive guarantee against reviewer requests.

For audio ports, validate BN dimensions, temporal padding, augmentations, input preprocessing, and method state. Replace image-only augmentation operations with a documented audio implementation where necessary; do not call a modified algorithm an unchanged author implementation. Use identical source checkpoints and source information budgets where applicable.

## Main results and EM output controls

Use paired native-output and output-EM columns instead of giving every output variant its own headline method row. Apply the same documented EM estimation and correction procedure to each eligible method's own outputs, without feeding the additional output correction back into its adaptation. These are our added controls, not claims about the original methods. Mark unavailable readouts pending until computed and validated.

CCN without output correction still uses EM internally to estimate class proportions. Label it as CCN with internal EM only, never as an EM-free method. The selected full CCN pipeline uses refined output EM. Common EM procedures can produce different estimated priors for different methods; only the explicit shared-prior attribution controls hold the actual prior values fixed.

Report shuffled, moderately imbalanced, and class-sorted performance separately. Any combined average must disclose its weighting and supplement the separate regimes. Do not substitute partial results for complete method means.

## Essential attribution table

Keep these four controlled configurations in the main attribution analysis. All share the same warm-up-derived internal EM prior. The fixed-output pair also shares the exact same output prior.

| Saved configuration | Meaning |
|---|---|
| hybrid_em_none | Hybrid-TTN, shared internal prior, no output adjustment. |
| ccn_em_none | CCN, identical internal prior, no output adjustment. |
| hybrid_em_fixed | Hybrid-TTN, shared internal prior and fixed shared output correction. |
| ccn_em_fixed | CCN, identical internal prior and fixed shared output correction. |

The primary difference is ccn_em_none minus hybrid_em_none. It isolates the normalization rule on these checkpoints. The fixed-output pair tests that difference while holding output correction fixed. Refined-output comparisons belong in the full-system results and do not hold the resulting output priors identical.

The existing CIFAR matched-prior study is a post-hoc follow-up and must be described as such. Do not present it as part of the original preregistered/frozen evaluation.

## Supplementary results

Retain the existing results and code, but do not automatically expand all these variants across new datasets:

- TENT with SGD.
- Balanced BN's post-update readout, alongside its pre-update result.
- Fixed mixing at 0.1 and 0.25; early-layer BN.
- Uniform-prior Hybrid-TTN.
- Remaining hard-prior versus EM and fixed versus refined output combinations from the full factorial.
- Batch-size sensitivity and existing CIFAR-10/ResNet-56 replication.
- Per-corruption breakdowns and detailed failure analyses.

Reporting priority is not a reason to delete results, choose a different winning variant per dataset, or stop an already authorized frozen run without an explicit change to execution scope.

## Metrics and interpretation

Report classification accuracy, clean-data performance, latency, peak memory, and appropriate uncertainty. Include macro-F1 for audio and class-sensitive summaries for imbalanced streams. Report the adaptation/inference compute and source-calibration cost so the accuracy/compute tradeoff can be assessed.

Existing three-seed CIFAR replication uses stream-order seeds, not three independently trained models. Existing paired confidence intervals resample corruption types and are conditional on the evaluated checkpoints/predictions. Report those limits; distinguish training-seed, stream-seed, and fold variation in new experiments.

Keep all material unfavorable findings visible, including Balanced BN's overall CIFAR-100 win and full TRIBE's class-sorted CIFAR-10/ResNet-20 win. Do not claim that CCN beats every method, dataset, or stream regime. Preserve invalidated gradient v1 outputs as audit history only and exclude them from scientific aggregates.

## Audio download budget

Planning estimate: approximately 18-20 GB of data and model downloads when generating corrupted versions locally. This comprises roughly 2.4 GB for Speech Commands V2, 6.0 GB for UrbanSound8K, 0.33 GB for the standard PANNs CNN14 checkpoint, 7.7 GB for QUT noise, and 1.3 GB for the selected 16 kHz DEMAND recordings. Software dependencies, extracted storage, experiment outputs, and vision assets are additional. Reuse data and weights across methods and folds; downloading AudioSet is not required for pretrained PANNs transfer.

## References and existing records

- [Corruption benchmark repository](https://github.com/hendrycks/robustness)
- [Google Speech Commands V2 35-label setup](https://github.com/google-research/google-research/blob/master/kws_streaming/experiments/kws_experiments_35_labels.md)
- [UrbanSound8K and official fold requirements](https://urbansounddataset.weebly.com/urbansound8k.html)
- [DHAuDS paper](https://arxiv.org/html/2511.18421v1) and [code](https://github.com/Andy-Shao/DHAuDS)
- [PANNs code](https://github.com/qiuqiangkong/audioset_tagging_cnn) and [pretrained model files](https://zenodo.org/records/3987831)
- [Original TTN](https://sites.google.com/view/ttn-test-time-normalization/home)
- [UrbanSound8K download](https://zenodo.org/records/1203745), [QUT noise](https://github.com/qutsaivt/QUT-NOISE), and [DEMAND noise](https://zenodo.org/records/1227121)
- [Existing method and implementation details](METHOD.md)
- [Existing comparison snapshot](COMPARISON_SNAPSHOT_2026-10-24.md), with its own timestamp and completion limits
- [Original frozen study](FROZEN_STUDY.json), [matched-prior configuration](matched_prior_config.json), and [native gradient-baseline configuration](gradient_baselines_v2_config.json)

