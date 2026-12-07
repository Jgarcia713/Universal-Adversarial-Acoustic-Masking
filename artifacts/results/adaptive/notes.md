# Adaptive mask recovery experiment

## Completed K sweep

The [completed run](adaptive-k-sweep-20261206-201731/run_manifest.json) used the
original CNN, historical gains, and a fixed budget of 7,200 updates and 227,500
example presentations per K. The same eight held-out masks were evaluated across
all K values. They were excluded from training and checkpoint selection.

| Original CNN condition | Accuracy on reserved masks |
| --- | ---: |
| Frozen | 50.01% |
| K=0 (carrier-only training) | 99.33% |
| K=1 | 99.55% |
| K=4 | 99.64% |
| K=8 | 99.45% |
| K=16 | 99.72% |

Carrier-only training recovered 49.32 percentage points on reserved masks. Adding
mask exposure improved accuracy by up to 0.39 percentage points over K=0, with no
monotonic increase across K. These are repeated measurements on the same 488
development recordings, using digital mixing, one training seed, and one sequence
of nested mask subsets. See the [accuracy summary](adaptive-k-sweep-20261206-201731/evaluation/summary.csv)
and [run environment](adaptive-k-sweep-20261206-201731/environment.json).

The run used Python 3.10.0, TensorFlow 2.20.0, Keras 3.12.1, and NumPy 2.1.3.
Use the repository's shared dependencies for new runs and the recorded run
environment when reproducing these historical results.

## Phase C

The main adaptive configuration is `configs/adaptive_attack.yaml`. It now defines a
fixed 100-epoch protocol; the former 100-update setting was not equivalent and is not
used by the production run.

The defense owner confirmed that all 32 raw candidate masks passed the effectiveness
screen at the historical residual gains. The production config records this explicit
eligibility policy as `defense_owner_confirmed_effectiveness`; it does not mark the bank
formally admitted. The candidate bank hash and every waveform hash remain validated.
`allow_unqualified: false` is preserved, and a separate `provisional_infrastructure_only`
policy remains available only through `configs/adaptive_smoke.yaml`.

The original provisional allocation files are preserved. The approved experiment uses
separate versioned files, `bank_split_manifest_v2.json` and `k_subsets_v2.json`.

## Phase D

Phase D reuses:

- `acoustic_masking.data.load_dataset`
- `acoustic_masking.data.load_carrier_splits`
- `acoustic_masking.audio.normalize_source`
- `acoustic_masking.audio.carrier_windows`
- `acoustic_masking.audio.phase_shift_batch`
- `acoustic_masking.audio.mix`
- `acoustic_masking.preprocessing.LogMel`
- `acoustic_masking.models.load_frozen`

The smoke pipeline validates and composes waveforms without training. The controlled
runner uses the same helpers for training and evaluation and never changes defensive
masks.

The selected clipping policy for new adaptive comparisons is `clip_mixtures: true`.
It applies the existing `[-1, 1]` waveform clip convention consistently to K=0, seen
masks, reserved masks, and the frozen reference. This intentionally differs from the
historical paired evaluation default of `clip_mixtures: false`.

The prepared dataset is now present at `artifacts/models/keystroke_dataset.npz`.
It contains 3250 float32 waveforms, 3250 int32 labels, and the 2275/487/488
train/validation/test split. The real-artifact smoke test may now load this authorized
dataset. Candidate and model provenance were also checked.

The real frozen-CNN smoke test produced:

- mixed shape `(4, 11025)`, dtype `float32`
- log-mel shape `(4, 64, 50, 1)`
- classifier output `(4, 26)`
- original labels `[7, 20, 4, 18]`
- mask `random_101`
- rain carrier
- clipping enabled
- playback scale `0.90`
- `model_trainable: false`
- probability sums differed from 1.0 by at most `1.1920928955078125e-07`

This session initially used TensorFlow 2.20.0 with Keras 3.12.1, while the saved
original CNN archive records Keras 3.13.2. Normal model loading exposed
an incompatible `quantization_config` deserialization keyword. `load_frozen` now uses
normal loading first and, only for this compatibility case, reconstructs the repository
`build_cnn()` and loads the `model.weights.h5` contents from the saved `.keras` archive
without changing the artifact.

## Phase E methodology

The completed run used 100 epochs over the fixed 2,275-recording training
partition, batch size 32, with the final partial batch retained. An epoch means one
complete traversal of the training recordings in a newly shuffled order; it is 72
optimizer updates and 2,275 example presentations. The fixed budget is therefore
7,200 updates and 227,500 presentations per K condition. Presentations include
repeated visits to the same recordings; the independent recording count remains 2,275.
The 100-epoch choice is within the defense owner's suggested 80–120 epoch range, not
the old preliminary 100-update value. The same counts,
optimizer, batch size, seed, and initialization are applied to every K.

Each condition starts from the original frozen CNN's saved weights and trains an
independent copy with Adam at learning rate 0.001. For every epoch, carrier identities
are sampled as evenly as possible across the configured carriers and then shuffled;
each K>0 condition cycles uniformly through its K training masks. Validation uses the
validation keystroke partition, the validation carrier partition, and only that K
condition's eligible masks (K=0 remains carrier-only). The checkpoint is the lowest
validation-loss model over the fixed 100 epochs; validation never uses the reserved
masks. The reserved-mask results are only evaluated after the checkpoint is selected.

The fixed-budget verifier derives updates using
`ceil(training_recordings / batch_size) * epoch_count` and derives presentations from
`training_recordings * epoch_count`. It records the actual values for each K and
rejects mismatches. The nominal keystroke test partition is development evaluation,
not an independent recording-session holdout.

Carrier source partitions are now explicitly separated: `train` for fitting, `val`
for checkpoint selection, and `test` for evaluation. Carrier RMS and residual settings
remain rain 0.005 / gain 1.0, fan 0.010 / gain 0.75, wind 0.010 / gain 1.0; playback
scale is 0.90. Candidate waveforms are raw residuals, and gain and playback scale are
applied exactly once. New comparisons share `clip_mixtures: true`; this differs from
the historical unclipped paired evaluation, so historical accuracies are not
automatically interchangeable.

Owner-confirmed effectiveness makes the candidate bank eligible for this experiment.
It does not establish formal loudness/diversity admission; that evidence remains
unverified and is recorded separately in the allocation manifest.

## Phase E controls

The fixed-budget infrastructure now has explicit accounting helpers:

- configured and actual update count
- configured batch size
- configured and actual example presentations
- starting model identity and SHA-256
- dataset partition identity
- allocation and K-subset provenance
- checkpoint path provenance
- no-overwrite run directories

The production budget is fixed at 100 epochs. Any future budget change requires team
approval and must be justified using permitted training/validation data before
reserved-mask evaluation.

Model initialization is explicitly recorded as `restore_original_saved_weights`.
Every condition must start from the same original CNN weights. The optimizer is Adam, batch size is 32, and mixtures use the shared
`clip_mixtures: true` policy.

Run manifests contain model, dataset, bank, allocation, K-subset, configuration,
environment, configured/actual budget, protected-source hashes, and artifact-path
provenance. Different K/seed runs require unique output directories and refuse overwrite.

## Eligibility and formal admission

The owner confirmation is a permitted effectiveness-screen eligibility basis for this
specific experiment. It is not independent verification of the formal loudness and
diversity admission criteria. The versioned allocation therefore keeps
`qualification_status: unverified_candidate`, records
`effectiveness_screen.status: confirmed_by_defense_owner`, and records
`formal_admission_status: not_independently_verified`. It does not contain fabricated
measurements or a generated `selection.json`. Its 24 training IDs and eight reserved IDs
are deterministic, balanced by initialization, and cover the 32 raw candidates; K
subsets are nested and the original provisional files remain unchanged.

If a workflow explicitly requires formal admission, the defense owner must supply the
existing mask-bank workflow's `selection.json` (or compatible versioned artifact) with
the expected candidate-bank hash, admitted mask IDs/gains, passing scales, rejected
similarity records, paired setup, per-carrier effectiveness results, and diversity and
admission decisions. `adaptive-qualification` validates that existing evidence and
does not create it. Formal-admission configs remain a separate strict policy.

Raw NPZ residual waveforms are used as raw residuals. The adaptive mixture applies the
configured per-carrier residual gain and playback scale once; it does not apply the
mask-bank admission scale a second time. Historical carrier RMS targets are rain
0.005, fan 0.010, and wind 0.010; historical residual gains are rain/wind 1.0 and fan
0.75, with playback scale 0.90.

New comparisons share `clip_mixtures: true`. Historical paired evaluation uses
`clip_mixtures: false`; results from the clipped and unclipped policies are not
automatically interchangeable.

## Final readiness status

Implemented:

- input, dataset, split, mask, allocation and model validation
- separate provisional and owner-confirmed versioned 24/8 allocation manifests
- Phase C configuration and allocation CLI
- shared K=0 and residual mixing
- K=0/K=1 numerical parity tests
- clipping/no-clipping tests
- canonical log-mel and frozen-CNN smoke test
- restored-CNN and 488-example historical prediction equivalence
- fixed-budget accounting
- data-separation and reserved-mask checks
- unique run-manifest and no-overwrite helpers
- synthetic clean, carrier-only, seen, reserved, per-mask/per-carrier, and paired
  frozen-reference reporting
- explicit unavailable K=0 seen-mask row and unique-recording/repeated-measure counts
- accuracy-versus-K plotting
- qualification artifact validation
- versioned owner-confirmed effectiveness allocation based on the unchanged provisional
  24/8 split

Still open:

- stronger-CNN replication
- formal qualification evidence for the 32 candidate masks (not required by the
  explicitly configured owner-confirmed eligibility policy; required for a formal
  admission workflow)

The formal qualification validator expects an existing `selection.json` generated in
the mask-bank workflow, or a compatible artifact, with:

- `candidate_bank_sha256`
- `bank_sha256`
- `passing_scales`
- `rejected_for_similarity`
- `bank_waveforms_with_scale_already_applied`
- `accuracy_tolerance_pp_per_carrier`
- `paired_setup.playback_scale`
- `paired_setup.carrier_config`

The validator checks candidate-bank hashes, admitted mask IDs, passing gains, and the
candidate-bank manifest. It does not create or infer admission evidence.

Supported infrastructure commands:

```powershell
python -m acoustic_masking adaptive-check --config configs/adaptive_attack.yaml
python -m acoustic_masking adaptive-allocate --config configs/adaptive_smoke.yaml --allow-unqualified --output-dir artifacts/results/adaptive/smoke_allocation
python -m acoustic_masking adaptive-freeze-allocation --config configs/adaptive_attack.yaml --provisional-allocation artifacts/results/adaptive/bank_split_manifest.json --provisional-subsets artifacts/results/adaptive/k_subsets.json
python -m acoustic_masking adaptive-smoke --config configs/adaptive_smoke.yaml
python -m acoustic_masking adaptive-qualification --selection <selection.json>
python -m acoustic_masking adaptive-run --config configs/adaptive_attack.yaml --run-name <unique-run-name>
python -m acoustic_masking adaptive-report --config configs/adaptive_attack.yaml --predictions <predictions.csv> --out <unique-output-directory>
```

The provisional allocation command requires a new `--output-dir` and refuses to
replace existing files. The shown smoke directory is separate from the approved
production allocation.

`adaptive-check` validates the versioned production allocation against the local
candidate-bank and candidate-manifest hashes. The formal qualification command still
fails if no admission artifact is supplied. `adaptive-report` requires completed
prediction records and the full reserved-mask population across every configured K;
it does not train models or generate measurements. The original nominal `test` split
is a historical development evaluation, not a pristine final holdout. The report
records unique keystroke recordings separately from repeated mask/carrier predictions.

### Allocation readiness flag

The v2 allocation deliberately remains immutable and reports
`experiment_ready: false`. Its stored `readiness_blockers` say the final fixed budget
had not been selected when that allocation snapshot was created. The current config
supplies the completed run's 100-epoch budget, while the allocation independently reports
`experiment_eligible: true` under `defense_owner_confirmed_effectiveness`. These fields
are not contradictory: eligibility is based on the owner's effectiveness-screen
confirmation; formal admission remains unverified. The runner validates that policy,
the exact gains/playback settings, allocation hashes and deterministic split, and does
not require `selection.json` under this policy. The false readiness field is not
rewritten or treated as formal-admission evidence.

### Expected run output and status

The production command creates a new directory at
`artifacts/results/adaptive/<run-name>/` (or
`<output-root>/<run-name>/` when `--output-root` is supplied):

```text
<run-name>/
  run_manifest.json
  config.yaml
  environment.json
  models/
    adaptive_k<K>_seed<seed>.weights.h5
    adaptive_k<K>_seed<seed>.json
  histories/
    adaptive_k<K>_seed<seed>.csv
    training_history.csv
  evaluation/
    evaluation_predictions.csv
    summary.csv
    accuracy_by_k_carrier.csv
    accuracy_by_k_mask.csv
    seen_unseen_accuracy.csv
    paired_frozen_comparison.csv
    report_metadata.json
    accuracy_vs_k.png
```

`run_manifest.json` status `complete` means all configured K conditions finished,
fixed-budget checks passed, protected input hashes were unchanged, and report files
were written. `running` means execution is in progress or was interrupted; it is
incomplete and must not be reported as a result. A caught error records `failed` plus
the error type/message; partial checkpoints/history may remain, but the run is not
complete. Run names are never reused or overwritten.

## Experiment runner

The `adaptive-run` command is implemented. It creates a unique run directory, snapshots
configuration and environment, starts a copy of the original CNN for each K, trains
for the fixed budget, selects checkpoints on validation loss, evaluates clean,
carrier-only, seen, and the same reserved masks against the frozen reference, and
writes prediction-level and summary outputs. It verifies source artifact hashes and
records actual updates/presentations and checkpoint hashes.

The completed sweep uses the explicit owner-confirmed effectiveness policy.
Stronger-CNN replication is a follow-up to the primary proof of concept.

## Verification for the owner-confirmed configuration

On 2026-12-06, the adaptive suite completed with 58 passed, 0 failed, and 0 skipped;
the complete repository suite completed with 72 passed, 0 failed, and 0 skipped.
Both used a unique writable directory under Windows `%TEMP%` via pytest
`--basetemp`. The adaptive suite emitted two Keras optimizer-state warnings during
frozen inference. The full suite emitted those same two warnings plus 17 NumPy/Keras
deprecation warnings. A direct restore verification confirmed 26 finite model weight
arrays and historical prediction equivalence on 488 examples (0 prediction mismatches,
maximum confidence difference `1.11e-16`). The optimizer warning concerns unused saved
optimizer slots, not the restored CNN weights; each adaptive model uses a fresh Adam
optimizer after copying the original CNN weights.

`adaptive-check` succeeded against the versioned production allocation: 32 total masks,
24 training-eligible, eight reserved, K cardinalities 0/1/4/8/16, matching bank and
manifest provenance, and matching raw waveform hashes. The 24/8 split is balanced
(12 zero-initialized and 12 random-initialized for training; four of each reserved),
disjoint, complete, deterministic, and its K subsets are nested.

`adaptive-smoke` succeeded on the authorized local artifacts: waveform tensor
`[4, 11025] float32`, features `[4, 64, 50, 1]`, classifier output `[4, 26]`,
unchanged labels `[7, 20, 4, 18]`, finite outputs, clipping enabled, playback scale
0.90, frozen original CNN, and maximum probability-sum deviation
`1.1920928955078125e-07`.

These checks preceded the completed sweep summarized above.
