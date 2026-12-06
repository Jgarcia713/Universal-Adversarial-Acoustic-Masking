# Phase C and Phase D Notes

## Phase C

The main adaptive configuration is `configs/adaptive_attack.yaml`. The 100-update budget
is preliminary and is not supported by existing experimental evidence. It is only a
bounded infrastructure setting.

The current candidate bank remains unqualified. The main configuration therefore keeps
`allow_unqualified: false`. `configs/adaptive_smoke.yaml` is the separate explicit
provisional smoke-test configuration.

The allocation and K-subset JSON files already generated in this directory must not be
replaced or qualified automatically.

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

The new pipeline function only validates and composes waveforms. It does not train an
adaptive classifier or change defensive masks.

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
original CNN was recorded as created with Keras 3.15.1. Normal model loading exposed
an incompatible `quantization_config` deserialization keyword. `load_frozen` now uses
normal loading first and, only for this compatibility case, reconstructs the repository
`build_cnn()` and loads the `model.weights.h5` contents from the saved `.keras` archive
without changing the artifact.

## Phase E readiness

Before fixed-budget adaptive training, the team must confirm:

- whether the 100-update budget is acceptable or provide an evidence-based update count
- whether the 24/8 allocation may be used only after mask qualification evidence exists
- model-copy and initialization policy for every K condition
- a fixed optimizer and batch-size policy
- a fixed checkpoint rule based only on the validation split
- exact update and example counts per run
- which subset seed and training-mask ordering each run uses
- separate training, validation, and fixed reserved evaluation examples
- whether seen-mask evaluation samples masks from the model's K subset only
- provenance and hashes for model, dataset, candidate bank, allocation, and environment
- per-run history and aggregate CSV/plot output locations
- automated tests that prove the fixed budget and reserved-mask exclusion

The prepared dataset and original CNN are now available. The candidate bank remains
unqualified and must not be promoted to the main experimental bank until the defense
owner supplies qualification/admission evidence.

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

The 100-update production value remains preliminary. It is not a final experimental
budget. A future selected budget must use permitted development data and must be frozen
before reserved-mask evaluation and checkpoint decisions.

Model initialization is explicitly recorded as `restore_original_saved_weights`.
Every condition must start from the same original CNN weights. The optimizer is Adam,
batch size is 32, and mixtures use the shared `clip_mixtures: true` policy.

Run manifests will contain model, dataset, bank, allocation, K-subset, configuration,
environment, and artifact-path provenance. Different K/seed runs require unique output
directories and must refuse overwrite.

## Qualification evidence still required

The defense owner must provide a versioned admission artifact, for example
`selection.json`, containing:

- qualified mask IDs
- per-mask residual and playback gain
- qualification/effectiveness policy
- per-carrier results
- diversity/admission decisions
- mask and source-bank hashes
- allocation or selection seed
- 24/8 or otherwise justified train/reserved split

Until that evidence exists, `allow_unqualified: false` must remain in the production
configuration and no full adaptive training run should be interpreted as a result for
an admitted mask bank.

## Final readiness status

Implemented:

- input, dataset, split, mask, allocation and model validation
- fixed 24/8 provisional allocation manifests
- Phase C configuration and allocation CLI
- shared K=0 and residual mixing
- K=0/K=1 numerical parity tests
- clipping/no-clipping tests
- canonical log-mel and frozen-CNN smoke test
- restored-CNN and 488-example historical prediction equivalence
- fixed-budget accounting
- data-separation and reserved-mask checks
- unique run-manifest and no-overwrite helpers
- synthetic clean, carrier-only, seen, unseen and per-mask/per-carrier aggregation
- accuracy-versus-K plotting
- qualification artifact validation

Not implemented or not executed:

- adaptive classifier fitting and K=0/1/4/8/16 training
- actual seen/unseen experimental evaluation
- a full accuracy-versus-K curve
- qualification evidence for the 32 candidate masks
- final experimental budget selection

The qualification validator expects an existing `selection.json` generated in the
mask-bank workflow, or a compatible artifact, with:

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
python -m acoustic_masking adaptive-allocate --config configs/adaptive_attack.yaml --allow-unqualified
python -m acoustic_masking adaptive-smoke --config configs/adaptive_smoke.yaml
python -m acoustic_masking adaptive-qualification --selection <selection.json>
python -m acoustic_masking adaptive-report --predictions <predictions.csv> --out <output-directory>
```

The qualification command currently correctly fails because no admission artifact
exists at `artifacts/masks/selection.json`. The adaptive-report command requires
completed real prediction records and does not generate measurements.
