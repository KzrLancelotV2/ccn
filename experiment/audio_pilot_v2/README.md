# Speech Commands pilot, 2026-10-27

User authorized a one-dataset, few-method audio extension. This finite pilot
reuses the completed 35-class CNN14 source model (96.28% clean official source
validation accuracy), the disjoint-speaker calibration roles, moments,
temperature and empirical training prior. It does not restart either held
legacy audio queue or downloads. UrbanSound8K and the full audio sweep stay held.

Run `CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m audio_pilot_v2.run queue` from
the remote root. The scheduler acquires exclusive shared GPU locks for idle
devices 0/1/3, validates each device using source-only clips, prepares four
feature caches once, then distributes 48 independent method streams.

Native methods: CCN, Source, Batch BN, Balanced BN, TENT, TRIBE. CCN additionally
saves Hybrid using its exact preliminary prior and an unchanged source readout.
No output EM or target hyperparameter selection. Scope is all 11,005 official
Speech Commands V2 test clips, clean plus WHN/ENSC/PSH at author level2, shuffled
and class-sorted, seed101, batch64 including the 61-example tail. These three
generated DHAuDS-style transforms are a development panel, not an official full
corruption benchmark reproduction. Existing transferred adaptation settings and
audio-specific TRIBE augmentation remain explicit limitations.

The old alpha-zero validation failure is preserved. The source-only diagnostic
in `logs/audio_v1/numeric_diagnostic_20261027.log` found that disabling TF32
reduces the zero/source logit maximum error from 0.00715 to 0.0000153 on its
64-example source batch; BalancedBN similarly passes. Neither the original
2e-4 absolute/relative gate nor normalization equations are changed. Full
source-trained checks cover batches64/61/1, finite two-batch adaptation, exact
reset predictions/state, exact author BalancedBN warmup replay, source/frontend
parity and deterministic finite corruptions. FP32/TF32-disabled inference is
used for every method. Existing source fitting and calibration artifacts keep
their original hashes and precision provenance; this pilot does not retrain or
refit them in response to target outcomes.

`FROZEN.json` hashes code, source/calibration assets, splits and the diagnostic
before test inference. `progress.json`, `worker_gpu*.json` and stage logs record
progress. On failure, stop dispatch and preserve evidence; do not drop methods
or relax gates. Resume only with the same scientific/code fingerprint; a needed
repair must be versioned before any affected completed evidence can be reused.
`COMPLETE.json` is issued only after all48 raw output files and metrics audit.
Reporting includes accuracy, macro-F1, clean outcomes, all three corruption
families and matched-prior attribution. Worker wall times are not isolated
end-to-end timing. No monitoring automation is created.
