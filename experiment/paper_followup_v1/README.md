# Bounded paper follow-up, authorized 2026-10-26

This queue waits for `results/tiny_v1/CORRUPTION_COMPLETE.json`, verifies its aggregate hash/full raw audit, waits for the Tiny workers and scheduler to exit, and then acquires whichever of GPUs0/1/3 are idle. It never uses GPU2 or a local GPU. Start once with `python -m paper_followup_v1.queue`; its lock and surviving-worker checks prevent duplicate owners. No GPU child starts while the predecessor is incomplete.

The latest user correction replaces the unlaunched ResNet56 draft with MobileNetV2 x1.0, from the already pinned author repository. No ResNet56 experiment was launched. Any local `reuse/` files are obsolete draft exports; they are not uploaded, referenced or used. There are no compatible saved MobileNet baselines, so its five baselines must be evaluated under the same new checkpoint.

Finite execution order:
1. Tiny official-validation identity/label audit, source-parity replay, and90 native clean method/stream cells. Reuse all10000 audited source predictions. This is an **independent clean cohort**; the older unlabeled test-image pairing remains unresolved and all old clean_0 outcomes stay quarantined.
2. CPU analysis of all180 saved CIFAR severity-five native-core streams. No inference or new prior fitting for this analysis.
3. Fixed feature diagnostic: both CIFAR datasets, four corruptions, two orders, seed101, six specified batches, first/middle/last BN and every channel.96 batches total. Paired clean/corrupted/CCN features, classification and class scatter; saved-CCN parity required.
4. MobileNetV2 source moments, EATA Fisher and one source-only warmup temperature; then per-GPU numerical/state/reset/gradient-port gates. Keep warmup dropout disabled and update only Balanced BN memories, matching standalone BalancedPre. Original adopted AdaptiveBN equations are checked independently against the generic port.
5. CIFAR10-C/MobileNetV2:15 corruptions at severity5, shuffled/sorted, seeds101/202/303, B64, full9000 heldout identities.90 unique streams, four dispatch bundles each; current CCN/source/BalancedBN/shared-prior Hybrid in one bundle, TENT/EATA/TRIBE separately.540 method-stream comparisons plus90 matched-prior controls. No all-severity sweep, target tuning, audio, new alpha choice, or baseline search.
6. Raw-file/metric audit and report. Reuse exact matching completed outputs on restart. Preserve failures and do not bypass gates.

`python -m paper_followup_v1.asset` downloads only the approximately9MB checkpoint directly on the server and performs CPU-only checks. `python -m paper_followup_v1.tests` checks scheduling matrices, metrics, a toy BN/dropout update, and the CPU port equations. These do not launch research GPU work.

State is in `results/paper_followup_v1/{progress,queue_owner,FROZEN,FAILURE,COMPLETE}.json`, source preparation under `backbone/source/`, per-GPU gates under `backbone/`, logs in `logs/paper_followup_v1/`. Put `USER_HOLD.json` in the output folder to stop new dispatch. Final `REPORT.md`, `aggregate.json` and CSVs preserve the differing scopes. GPU checks remain pending until the predecessor completes.
