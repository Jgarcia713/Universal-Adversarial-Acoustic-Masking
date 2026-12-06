"""Validation and bank-allocation helpers for the adaptive attacker experiment."""

from pathlib import Path
import json
import hashlib
import numpy as np
from .config import CLASSES, N_SAMPLES
from .config import read_config
from .data import load_dataset
from .reproducibility import sha256


def validate_dataset(path):
    data = load_dataset(path)
    waveforms = np.asarray(data["waveforms"], np.float32)
    labels = np.asarray(data["labels"], np.int32)
    if waveforms.ndim != 2 or waveforms.shape[1] != N_SAMPLES:
        raise ValueError("Dataset waveforms must have shape [N, 11025]")
    if not np.issubdtype(np.asarray(data["waveforms"]).dtype, np.dtype(np.float32)):
        raise ValueError("Dataset waveforms must use float32")
    if np.asarray(data["labels"]).dtype != np.int32:
        raise ValueError("Dataset labels must use int32")
    if labels.ndim != 1 or len(labels) != len(waveforms):
        raise ValueError("Dataset labels must have shape [N]")
    if not np.all(np.isfinite(waveforms)):
        raise ValueError("Dataset waveforms contain NaN or infinite values")
    if np.any(labels < 0) or np.any(labels >= len(CLASSES)):
        raise ValueError("Dataset contains an invalid letter label")
    splits = []
    for name in ("train_idx", "val_idx", "test_idx"):
        indices = np.asarray(data[name])
        if indices.ndim != 1:
            raise ValueError(f"{name} must be a one-dimensional index array")
        if np.any(indices < 0) or np.any(indices >= len(waveforms)):
            raise ValueError(f"{name} contains an out-of-range index")
        splits.append(set(indices.tolist()))
    if any(splits[i] & splits[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("Dataset partitions overlap")
    return data


def validate_candidate_bank(bank_path, manifest_path):
    bank_path = Path(bank_path)
    manifest_path = Path(manifest_path)
    with np.load(bank_path, allow_pickle=False) as bank:
        names = list(bank.files)
        waveforms = {
            name: np.asarray(bank[name]).copy()
            for name in names
        }

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    candidates = manifest.get("candidates")
    if not isinstance(candidates, dict):
        raise ValueError("Candidate manifest missing candidates mapping")
    if set(candidates) != set(waveforms):
        raise ValueError("Candidate manifest IDs do not match candidate-bank NPZ keys")

    for name, wave in waveforms.items():
        if wave.shape != (N_SAMPLES,):
            raise ValueError(f"Invalid mask shape for {name}: {wave.shape}")
        if wave.dtype != np.float32:
            raise ValueError(f"Invalid mask dtype for {name}: expected float32")
        if not np.isfinite(wave).all():
            raise ValueError(f"Invalid mask values for {name}: NaN or infinite")
        entry = candidates[name]
        if entry["initialization"] not in ("zero", "random"):
            raise ValueError(f"Unknown initialization for {name}")
        expected_waveform_hash = entry.get("waveform_sha256")
        if expected_waveform_hash:
            actual_waveform_hash = hashlib.sha256(wave.tobytes()).hexdigest()
            if actual_waveform_hash != expected_waveform_hash:
                raise ValueError(f"Waveform SHA-256 mismatch for {name}")

    expected_bank_hash = manifest.get("candidate_bank_sha256")
    actual_bank_hash = sha256(bank_path)
    if expected_bank_hash and actual_bank_hash != expected_bank_hash:
        raise ValueError("Candidate-bank SHA-256 does not match manifest")

    return waveforms, manifest


def validate_qualification_artifact(
    selection_path,
    candidate_bank_path,
    candidate_manifest_path,
):
    """Validate existing mask-bank admission evidence without modifying or qualifying masks."""
    selection_path = Path(selection_path)
    candidate_bank_path = Path(candidate_bank_path)
    candidate_manifest_path = Path(candidate_manifest_path)
    if not selection_path.is_file():
        raise FileNotFoundError(f"Missing qualification artifact: {selection_path}")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    waveforms, manifest = validate_candidate_bank(
        candidate_bank_path,
        candidate_manifest_path,
    )
    required = (
        "candidate_bank_sha256",
        "bank_sha256",
        "passing_scales",
        "rejected_for_similarity",
        "bank_waveforms_with_scale_already_applied",
        "accuracy_tolerance_pp_per_carrier",
        "paired_setup",
    )
    missing = [key for key in required if key not in selection]
    if missing:
        raise ValueError(
            f"Qualification artifact missing required fields: {', '.join(missing)}"
        )
    if selection["candidate_bank_sha256"] != sha256(candidate_bank_path):
        raise ValueError("Qualification candidate-bank hash mismatch")
    admitted = selection["bank_waveforms_with_scale_already_applied"]
    if not isinstance(admitted, dict) or not admitted:
        raise ValueError("Qualification artifact has no admitted mask IDs")
    unknown = set(admitted) - set(waveforms)
    if unknown:
        raise ValueError(
            f"Qualification artifact contains unknown mask IDs: {sorted(unknown)}"
        )
    for name in admitted:
        if name not in selection["passing_scales"]:
            raise ValueError(f"Admitted mask {name} has no passing gain")
    paired = selection["paired_setup"]
    if not isinstance(paired.get("carrier_config"), dict):
        raise ValueError("Qualification artifact has no paired carrier configuration")
    if "playback_scale" not in paired:
        raise ValueError("Qualification artifact has no playback scale")
    return {
        "selection_sha256": sha256(selection_path),
        "candidate_bank_sha256": sha256(candidate_bank_path),
        "candidate_manifest_sha256": sha256(candidate_manifest_path),
        "qualified_mask_ids": sorted(admitted),
        "qualified_mask_count": len(admitted),
        "passing_scales": selection["passing_scales"],
        "rejected_for_similarity": selection["rejected_for_similarity"],
        "accuracy_tolerance_pp_per_carrier": (
            selection["accuracy_tolerance_pp_per_carrier"]
        ),
        "paired_setup": paired,
    }


def allocate_mask_split(
    waveforms,
    manifest,
    seed=42,
    reserve_count=8,
    training_count=24,
    allow_unqualified=False,
):
    """Freeze a reproducible allocation and make missing qualification explicit."""
    if reserve_count != 8:
        raise ValueError("This allocation requires a fixed 8-mask reserved group")
    if training_count != 24:
        raise ValueError("This allocation requires exactly 24 training-eligible masks")
    if len(waveforms) < reserve_count + training_count:
        raise ValueError(
            "Insufficient eligible masks: need at least "
            f"{reserve_count + training_count}, found {len(waveforms)}"
        )
    if not allow_unqualified:
        raise ValueError(
            "Candidate masks are not qualified in the checked-out artifacts; "
            "set allow_unqualified=true only for a provisional smoke-test allocation"
        )

    candidates = manifest["candidates"]
    rng = np.random.default_rng(seed)
    training = []
    reserved = []
    for initialization in ("zero", "random"):
        names = sorted(
            name for name, entry in candidates.items()
            if entry["initialization"] == initialization
            and name in waveforms
        )
        names = rng.permutation(names).tolist()
        reserve_size = reserve_count // 2
        reserved.extend(names[:reserve_size])
        training.extend(names[reserve_size:])

    rng.shuffle(training)
    rng.shuffle(reserved)
    training = training[:24]
    if len(set(training)) != len(training) or len(set(reserved)) != len(reserved):
        raise ValueError("Mask allocation contains duplicate IDs")
    if set(training) & set(reserved):
        raise ValueError("Training and reserved masks overlap")
    if (set(training) | set(reserved)) != set(waveforms):
        raise ValueError("Mask allocation does not cover the eligible candidate inventory")

    return {
        "training_eligible": training,
        "reserved": reserved,
    }


def make_nested_k_subsets(training_ids, k_values=(0, 1, 4, 8, 16)):
    """Build nested subsets by keeping the first K training IDs in order."""
    result = {"0": []}
    for k in k_values:
        if k == 0:
            continue
        if k > len(training_ids):
            continue
        result[str(k)] = list(training_ids[:k])
    for left, right in zip(k_values, k_values[1:]):
        if left in result and right in result:
            if not set(result[str(left)]).issubset(result[str(right)]):
                raise ValueError("K subsets are not nested")
    return result


REQUIRED_ADAPTIVE_CONFIG_FIELDS = (
    "experiment_id",
    "starting_model",
    "dataset",
    "candidate_bank",
    "candidate_manifest",
    "allocation_manifest",
    "k_subsets_manifest",
    "k_values",
    "allocation_seed",
    "training_seed",
    "training_budget",
    "carriers",
    "carrier_config",
    "carrier_sampling",
    "keystroke_splits",
    "evaluation",
    "allow_unqualified",
    "output_dir",
)


def validate_adaptive_config(config_path):
    cfg = read_config(config_path)
    missing = [key for key in REQUIRED_ADAPTIVE_CONFIG_FIELDS if key not in cfg]
    if missing:
        raise ValueError(f"Missing adaptive configuration fields: {', '.join(missing)}")
    if cfg["k_values"] != [0, 1, 4, 8, 16]:
        raise ValueError("Adaptive configuration must use K values 0, 1, 4, 8, 16")

    budget = cfg["training_budget"]
    for key in (
        "model_initialization",
        "batch_size",
        "optimizer",
        "learning_rate",
        "update_count",
        "checkpoint",
    ):
        if key not in budget:
            raise ValueError(f"Missing training budget field: {key}")
    if int(budget["batch_size"]) <= 0:
        raise ValueError("Adaptive batch size must be positive")
    if int(budget["update_count"]) <= 0:
        raise ValueError("Adaptive update count must be positive")
    if budget["optimizer"].lower() != "adam":
        raise ValueError("Adaptive Phase C accepts only the repository's Adam policy")
    if float(budget["learning_rate"]) <= 0:
        raise ValueError("Adaptive learning rate must be positive")

    sampling = cfg["carrier_sampling"]
    if not isinstance(sampling.get("clip_mixtures"), bool):
        raise ValueError("carrier_sampling.clip_mixtures must be true or false")
    if set(cfg["carrier_config"]) != set(cfg["carriers"]):
        raise ValueError("carrier_config and carriers must name the same carriers")
    if set(cfg["keystroke_splits"].values()) - {"train", "val", "test"}:
        raise ValueError("Keystroke splits must use train, val, or test")
    return cfg


def load_adaptive_allocation(config_path):
    cfg = validate_adaptive_config(config_path)
    allocation_path = Path(cfg["allocation_manifest"])
    subsets_path = Path(cfg["k_subsets_manifest"])
    if not allocation_path.is_file():
        raise FileNotFoundError(f"Missing allocation manifest: {allocation_path}")
    if not subsets_path.is_file():
        raise FileNotFoundError(f"Missing K subset manifest: {subsets_path}")

    allocation = json.loads(allocation_path.read_text(encoding="utf-8"))
    subsets = json.loads(subsets_path.read_text(encoding="utf-8"))
    training = allocation["training_eligible_ids"]
    reserved = allocation["reserved_ids"]
    for key in ("training_eligible_ids", "reserved_ids"):
        if not isinstance(allocation[key], list) or len(allocation[key]) != len(set(allocation[key])):
            raise ValueError(f"{key} must be a duplicate-free list")
    candidate_path = Path(cfg["candidate_bank"])
    candidate_manifest_path = Path(cfg["candidate_manifest"])
    if not candidate_path.is_file():
        raise FileNotFoundError(f"Missing candidate bank: {candidate_path}")
    if not candidate_manifest_path.is_file():
        raise FileNotFoundError(f"Missing candidate manifest: {candidate_manifest_path}")
    waveforms, candidate_manifest = validate_candidate_bank(
        candidate_path,
        candidate_manifest_path,
    )
    inventory = set(waveforms)
    if set(training) - inventory or set(reserved) - inventory:
        raise ValueError("Allocation contains unknown mask IDs")
    if allocation["source_bank_sha256"] != sha256(candidate_path):
        raise ValueError("Allocation bank provenance does not match the candidate bank")
    if allocation["source_manifest_sha256"] != sha256(candidate_manifest_path):
        raise ValueError("Allocation manifest provenance does not match the candidate manifest")
    if set(candidate_manifest.get("candidates", {})) != set(waveforms):
        raise ValueError("Candidate manifest provenance mismatch")
    if set(training) & set(reserved):
        raise ValueError("Training and reserved mask allocations overlap")
    if allocation["allocation_seed"] != cfg["allocation_seed"]:
        raise ValueError("Allocation seed does not match adaptive configuration")
    if subsets["allocation_seed"] != cfg["allocation_seed"]:
        raise ValueError("K subset seed does not match adaptive configuration")
    if not cfg["allow_unqualified"] and allocation["allow_unqualified"]:
        raise ValueError(
            "Adaptive config disables unqualified candidates but allocation enables them"
        )

    subset_map = subsets["subsets"]
    if set(subset_map) != {"0", "1", "4", "8", "16"}:
        raise ValueError("K subset manifest has unexpected K values")
    for k, ids in subset_map.items():
        if len(ids) != int(k):
            raise ValueError(f"K={k} subset has incorrect cardinality")
        if set(ids) & set(reserved):
            raise ValueError("Reserved masks appear in a training subset")
        if set(ids) - set(training):
            raise ValueError("K subset contains unknown or non-training mask IDs")
    for left, right in (("0", "1"), ("1", "4"), ("4", "8"), ("8", "16")):
        if not set(subset_map[left]).issubset(subset_map[right]):
            raise ValueError("K subset manifest is not nested")
    for ids in subset_map.values():
        if set(ids) & set(reserved):
            raise ValueError("Reserved masks appear in a training subset")
        if len(ids) != len(set(ids)):
            raise ValueError("K subset manifest contains duplicate mask IDs")
    if allocation["experiment_ready"] and not allocation["allow_unqualified"]:
        raise ValueError("Contradictory allocation qualification metadata")
    if not allocation["allow_unqualified"] and allocation["qualification_status"] == "unqualified":
        raise ValueError("Allocation is not allowed for adaptive infrastructure use")
    return cfg, allocation, subsets


def prepare_adaptive_allocation(config_path, allow_unqualified=False):
    cfg = validate_adaptive_config(config_path)
    allocation_path = Path(cfg["allocation_manifest"])
    subsets_path = Path(cfg["k_subsets_manifest"])
    if allocation_path.exists() or subsets_path.exists():
        raise FileExistsError(
            "Refusing to replace existing adaptive allocation manifests"
        )
    for key in ("candidate_bank", "candidate_manifest"):
        if not Path(cfg[key]).is_file():
            raise FileNotFoundError(f"Missing required input: {cfg[key]}")
    if not allow_unqualified:
        raise ValueError(
            "The checked-out candidate bank is unqualified; "
            "explicit --allow-unqualified is required for provisional allocation"
        )
    output_dir = Path(cfg["output_dir"])
    split, subsets = create_bank_split(
        cfg["candidate_bank"],
        cfg["candidate_manifest"],
        output_dir,
        seed=int(cfg["allocation_seed"]),
        allow_unqualified=True,
    )
    return split, subsets


def create_bank_split(
    bank_path,
    manifest_path,
    output_dir,
    seed=42,
    allow_unqualified=False,
):
    waveforms, manifest = validate_candidate_bank(bank_path, manifest_path)
    allocation = allocate_mask_split(
        waveforms,
        manifest,
        seed=seed,
        allow_unqualified=allow_unqualified,
    )
    k_subsets = make_nested_k_subsets(allocation["training_eligible"])
    if set(k_subsets["16"]) & set(allocation["reserved"]):
        raise ValueError("Reserved masks appear in a training subset")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    candidates = manifest["candidates"]
    bank_split = {
        "schema_version": 1,
        "source_bank": str(bank_path),
        "source_bank_sha256": sha256(bank_path),
        "source_manifest": str(manifest_path),
        "source_manifest_sha256": sha256(manifest_path),
        "allocation_seed": seed,
        "qualification_status": "unverified_candidate",
        "qualification_status_detail": (
            "No selection.json or qualification manifest was found for the 32 candidates "
            "in this checkout. These masks are provisional for infrastructure/smoke testing "
            "and must not be reported as admitted masks."
        ),
        "experiment_ready": False,
        "allow_unqualified": bool(allow_unqualified),
        "training_eligible_ids": allocation["training_eligible"],
        "reserved_ids": allocation["reserved"],
        "mask_records": {
            name: {
                "initialization": candidates[name]["initialization"],
                "seed": candidates[name]["seed"],
                "waveform_sha256": None,
                "allocation": (
                    "reserved" if name in allocation["reserved"]
                    else "training"
                ),
            }
            for name in waveforms
        },
    }

    for name, record in bank_split["mask_records"].items():
        record["waveform_sha256"] = hashlib.sha256(
            waveforms[name].tobytes()
        ).hexdigest()

    (output_dir / "bank_split_manifest.json").write_text(
        json.dumps(bank_split, indent=2),
        encoding="utf-8",
    )
    (output_dir / "k_subsets.json").write_text(
        json.dumps({
            "schema_version": 1,
            "allocation_seed": seed,
            "subsets": k_subsets,
        }, indent=2),
        encoding="utf-8",
    )
    return bank_split, k_subsets


def mix_adaptive_batch(
    keystrokes,
    carrier_source,
    carrier_rms,
    starts,
    residual=None,
    phases=None,
    residual_gain=1.0,
    playback_scale=1.0,
    clip_mixtures=True,
):
    """Compose one controlled batch with existing carrier, phase, and mix helpers."""
    from .audio import carrier_windows, mix, normalize_source, phase_shift_batch

    keystrokes = np.asarray(keystrokes, np.float32)
    starts = np.asarray(starts, np.int64).reshape(-1)
    if keystrokes.ndim != 2 or keystrokes.shape[1] != N_SAMPLES:
        raise ValueError("Adaptive keystrokes must have shape [B, 11025]")
    if keystrokes.dtype != np.float32:
        raise ValueError("Adaptive keystrokes must use float32")
    if len(starts) != len(keystrokes):
        raise ValueError("One carrier window start is required per keystroke")
    normalized = normalize_source(carrier_source, float(carrier_rms))
    carrier = carrier_windows(normalized, starts)

    residual_batch = None
    if residual is not None:
        residual = np.asarray(residual, np.float32).reshape(-1)
        if residual.shape != (N_SAMPLES,):
            raise ValueError("Adaptive residual must have shape [11025]")
        if phases is None:
            raise ValueError("Residual mixing requires a phase per keystroke")
        phases = np.asarray(phases, np.int64).reshape(-1)
        if len(phases) != len(keystrokes):
            raise ValueError("One residual phase is required per keystroke")
        residual_batch = (
            phase_shift_batch(residual, phases)
            * float(residual_gain)
            * float(playback_scale)
        )
    return mix(keystrokes, carrier, residual_batch, clip=clip_mixtures)


def validate_adaptive_pipeline(config_path):
    """Validate authorized inputs and their compatibility without adaptive training."""
    cfg = validate_adaptive_config(config_path)
    from .data import load_carrier_splits

    for key in ("dataset", "candidate_bank", "candidate_manifest", "starting_model"):
        if not Path(cfg[key]).is_file():
            raise FileNotFoundError(f"Missing Phase D input: {cfg[key]}")
    dataset = validate_dataset(cfg["dataset"])
    waveforms, _ = validate_candidate_bank(
        cfg["candidate_bank"],
        cfg["candidate_manifest"],
    )
    carriers = load_carrier_splits(cfg["carriers"])
    carrier_splits = {}
    for name, source in carriers.items():
        carrier_splits[name] = {
            split: int(len(samples))
            for split, samples in source.items()
        }

    return {
        "config": cfg,
        "dataset": dataset,
        "candidate_waveforms": waveforms,
        "carrier_splits": carrier_splits,
    }


def verify_fixed_budget(
    config_path,
    actual_update_count,
    actual_example_presentations,
    actual_checkpoint,
    starting_model_sha256,
):
    cfg = validate_adaptive_config(config_path)
    budget = cfg["training_budget"]
    configured_updates = int(budget["update_count"])
    configured_batch = int(budget["batch_size"])
    if int(actual_update_count) != configured_updates:
        raise ValueError("Actual update count differs from configured update count")
    expected_examples = configured_updates * configured_batch
    if int(actual_example_presentations) != expected_examples:
        raise ValueError(
            "Actual example presentations differ from fixed-budget accounting "
            f"(expected {expected_examples}, got {actual_example_presentations})"
        )
    if not actual_checkpoint:
        raise ValueError("Checkpoint provenance is required")
    model_sha = sha256(cfg["starting_model"])
    if starting_model_sha256 != model_sha:
        raise ValueError("Starting model hash differs from the configuration model")
    return {
        "configured_update_count": configured_updates,
        "actual_update_count": int(actual_update_count),
        "configured_batch_size": configured_batch,
        "actual_example_presentations": int(actual_example_presentations),
        "expected_example_presentations": expected_examples,
        "starting_model_sha256": model_sha,
        "checkpoint": str(actual_checkpoint),
    }


def verify_phase_e_data_separation(config_path):
    cfg, allocation, subsets = load_adaptive_allocation(config_path)
    data = validate_dataset(cfg["dataset"])
    splits = {
        name: set(np.asarray(data[f"{name}_idx"], np.int64).tolist())
        for name in ("train", "val", "test")
    }
    if any(splits[a] & splits[b] for a, b in (
        ("train", "val"), ("train", "test"), ("val", "test")
    )):
        raise ValueError("Keystroke train/val/test partitions overlap")
    reserved = set(allocation["reserved_ids"])
    for ids in subsets["subsets"].values():
        if set(ids) & reserved:
            raise ValueError("Reserved masks appear in a fitting or K subset")
    for name, split in cfg["keystroke_splits"].items():
        if split not in ("train", "val", "test"):
            raise ValueError(f"Invalid keystroke split for {name}: {split}")
    if cfg["carrier_sampling"]["training_source_split"] not in ("train", "val", "test"):
        raise ValueError("Invalid carrier training source split")
    if cfg["carrier_sampling"]["validation_source_split"] not in ("train", "val", "test"):
        raise ValueError("Invalid carrier validation source split")
    if cfg["carrier_sampling"]["evaluation_source_split"] not in ("train", "val", "test"):
        raise ValueError("Invalid carrier evaluation source split")
    return {
        "dataset_partition_sizes": {name: len(ids) for name, ids in splits.items()},
        "reserved_mask_ids": sorted(reserved),
        "training_mask_count": len(allocation["training_eligible_ids"]),
        "carrier_sampling": cfg["carrier_sampling"],
        "keystroke_splits": cfg["keystroke_splits"],
    }


def verify_restored_classifier(path):
    from .models import build_cnn, verify_archived_cnn, load_frozen
    import json
    import tempfile
    import zipfile
    import numpy as np

    path = Path(path)
    with zipfile.ZipFile(path, "r") as archive:
        if "config.json" not in archive.namelist():
            raise ValueError("Archived model has no config.json")
        if "model.weights.h5" not in archive.namelist():
            raise ValueError("Archived model has no model.weights.h5")
        config = json.loads(archive.read("config.json"))
        if not verify_archived_cnn(config):
            raise ValueError("Archived model is not the repository original CNN")
        with tempfile.TemporaryDirectory() as folder:
            weights_path = Path(folder) / "model.weights.h5"
            weights_path.write_bytes(archive.read("model.weights.h5"))
            reference = build_cnn()
            reference.load_weights(str(weights_path))
            weights = [np.asarray(value) for value in reference.weights]
    model = load_frozen(path)
    restored_shapes = [tuple(value.shape) for value in model.weights]
    reference_shapes = [tuple(value.shape) for value in weights]
    if restored_shapes != reference_shapes:
        raise ValueError("Restored CNN weight shapes do not match the archive")
    if not all(np.isfinite(value).all() for value in weights):
        raise ValueError("Restored CNN weights contain non-finite values")
    if model.output_shape[-1] != 26:
        raise ValueError("Restored CNN does not output 26 classes")
    if model.trainable:
        raise ValueError("Restored CNN is not frozen")
    return {
        "model_sha256": sha256(path),
        "weight_count": len(weights),
        "weight_shapes": restored_shapes,
        "all_weights_finite": True,
        "input_shape": list(model.input_shape),
        "output_shape": list(model.output_shape),
        "trainable": model.trainable,
    }


def compare_restored_classifier_to_history(dataset_path, model_path, history_csv):
    import pandas as pd
    import tensorflow as tf
    from .models import load_frozen
    from .preprocessing import LogMel

    data = validate_dataset(dataset_path)
    indices = np.asarray(data["test_idx"], np.int64)
    waveforms = np.asarray(data["waveforms"][indices], np.float32)
    labels = np.asarray(data["labels"][indices], np.int32)
    model = load_frozen(model_path)
    features = LogMel()(tf.convert_to_tensor(waveforms, tf.float32))
    probabilities = np.asarray(model(features, training=False))
    predicted = probabilities.argmax(axis=1)
    history = pd.read_csv(history_csv)
    historical = history.loc[
        (history.model_id == "cnn")
        & history.dataset_index.isin(indices)
    ].copy()
    if len(historical) != len(indices):
        raise ValueError("Historical CNN predictions do not cover every test index")
    historical = historical.set_index("dataset_index").loc[indices]
    mismatches = int(np.sum(predicted != historical.true_label.to_numpy()))
    prediction_mismatches = int(np.sum(
        predicted != historical.predicted_label.to_numpy()
    ))
    confidence_difference = float(np.max(np.abs(
        probabilities[np.arange(len(indices)), predicted]
        - historical.confidence.to_numpy()
    )))
    if mismatches:
        raise ValueError("Restored CNN disagrees with historical test labels")
    return {
        "dataset_sha256": sha256(dataset_path),
        "model_sha256": sha256(model_path),
        "test_examples": len(indices),
        "ground_truth_mismatches": mismatches,
        "historical_prediction_mismatches": prediction_mismatches,
        "max_confidence_difference": confidence_difference,
    }


def create_phase_e_run_manifest(config_path, run_name, run_output=None, metadata=None):
    from .reproducibility import save_environment
    cfg = validate_adaptive_config(config_path)
    root = Path(cfg["output_dir"]) if run_output is None else Path(run_output)
    destination = root / run_name
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing run directory: {destination}")
    destination.mkdir(parents=True, exist_ok=False)
    allocation = json.loads(Path(cfg["allocation_manifest"]).read_text(encoding="utf-8"))
    manifest = {
        "run_name": run_name,
        "experiment_id": cfg["experiment_id"],
        "qualification_status": allocation["qualification_status"],
        "experiment_ready": allocation["experiment_ready"],
        "starting_model": {
            "path": cfg["starting_model"],
            "sha256": sha256(cfg["starting_model"]),
        },
        "dataset": {
            "path": cfg["dataset"],
            "sha256": sha256(cfg["dataset"]),
        },
        "candidate_bank": {
            "path": cfg["candidate_bank"],
            "sha256": sha256(cfg["candidate_bank"]),
        },
        "allocation_manifest_sha256": sha256(cfg["allocation_manifest"]),
        "k_subsets_manifest_sha256": sha256(cfg["k_subsets_manifest"]),
        "config": cfg,
        "metadata": metadata or {},
        "artifact_paths": {
            "model": str(destination / "models"),
            "history": str(destination / "histories"),
            "evaluation": str(destination / "evaluation"),
        },
    }
    (destination / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    (destination / "config.yaml").write_text(
        Path(config_path).read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    save_environment(destination / "environment.json")
    return destination, manifest


def aggregate_adaptive_predictions(predictions):
    """Aggregate existing per-example prediction records without estimating measurements."""
    import pandas as pd

    required = {
        "K",
        "carrier",
        "condition",
        "true_label",
        "predicted_label",
        "correct",
    }
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(
            f"Adaptive prediction records missing columns: {sorted(missing)}"
        )
    frame = predictions.copy()
    frame["correct"] = frame["correct"].astype(bool)
    frame["K"] = frame["K"].astype(int)

    sample_counts = (
        frame.groupby(["K", "carrier", "condition"], dropna=False)
        .agg(n_examples=("correct", "size"), n_correct=("correct", "sum"))
        .reset_index()
    )
    sample_counts["accuracy"] = (
        sample_counts["n_correct"] / sample_counts["n_examples"]
    )

    by_carrier = sample_counts.rename(columns={"accuracy": "accuracy"})
    by_mask_columns = [
        column
        for column in ("K", "mask_id", "condition", "carrier", "correct")
        if column in frame.columns
    ]
    if "mask_id" in frame.columns:
        by_mask = (
            frame.groupby(["K", "carrier", "condition", "mask_id"], dropna=False)
            .agg(n_examples=("correct", "size"), n_correct=("correct", "sum"))
            .reset_index()
        )
        by_mask["accuracy"] = by_mask["n_correct"] / by_mask["n_examples"]
    else:
        by_mask = pd.DataFrame(
            columns=["K", "carrier", "condition", "mask_id",
                     "n_examples", "n_correct", "accuracy"]
        )

    summary = (
        frame.groupby(["K", "condition"], dropna=False)
        .agg(n_examples=("correct", "size"), n_correct=("correct", "sum"))
        .reset_index()
    )
    summary["accuracy"] = summary["n_examples"].where(
        summary["n_examples"] > 0,
        0,
    ).mul(0)
    summary["accuracy"] = summary["n_correct"] / summary["n_examples"]

    if "seen_mask" in frame.columns or "seen_or_unseen" in frame.columns:
        condition_column = (
            "seen_or_unseen"
            if "seen_or_unseen" in frame.columns
            else "seen_mask"
        )
        seen_unseen = (
            frame.groupby(["K", condition_column], dropna=False)
            .agg(n_examples=("correct", "size"), n_correct=("correct", "sum"))
            .reset_index()
        )
        seen_unseen["accuracy"] = (
            seen_unseen["n_correct"] / seen_unseen["n_examples"]
        )
    else:
        seen_unseen = pd.DataFrame(
            columns=["K", "seen_or_unseen", "n_examples", "n_correct", "accuracy"]
        )
    return summary, by_carrier, by_mask, seen_unseen


def save_adaptive_report(predictions, output_dir):
    import pandas as pd
    from pathlib import Path

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    summary, by_carrier, by_mask, seen_unseen = aggregate_adaptive_predictions(
        predictions
    )
    predictions.to_csv(output_dir / "evaluation_predictions.csv", index=False)
    summary.to_csv(output_dir / "summary.csv", index=False)
    by_carrier.to_csv(output_dir / "accuracy_by_k_carrier.csv", index=False)
    by_mask.to_csv(output_dir / "accuracy_by_k_mask.csv", index=False)
    seen_unseen.to_csv(output_dir / "seen_unseen_accuracy.csv", index=False)
    return {
        "summary": output_dir / "summary.csv",
        "accuracy_by_k_carrier": output_dir / "accuracy_by_k_carrier.csv",
        "accuracy_by_k_mask": output_dir / "accuracy_by_k_mask.csv",
        "seen_unseen_accuracy": output_dir / "seen_unseen_accuracy.csv",
    }


def run_adaptive_pipeline_smoke(config_path):
    """Run a bounded frozen-original-CNN waveform-to-feature-to-output smoke test."""
    import tensorflow as tf
    from .models import load_frozen
    from .preprocessing import LogMel
    from .data import load_carrier_splits

    cfg = validate_adaptive_config(config_path)
    for key in ("dataset", "candidate_bank", "candidate_manifest", "starting_model"):
        if not Path(cfg[key]).is_file():
            raise FileNotFoundError(f"Missing Phase D input: {cfg[key]}")
    data = validate_dataset(cfg["dataset"])
    waveforms = np.asarray(data["waveforms"], np.float32)
    labels = np.asarray(data["labels"], np.int32)
    evaluation_indices = np.asarray(
        data[f'{cfg["keystroke_splits"]["evaluation"]}_idx'],
        np.int32,
    )
    count = min(4, len(evaluation_indices))
    indices = evaluation_indices[:count]
    x = waveforms[indices].copy()
    y = labels[indices].copy()

    bank, _ = validate_candidate_bank(
        cfg["candidate_bank"],
        cfg["candidate_manifest"],
    )
    mask_name = sorted(bank)[0]
    mask = bank[mask_name]

    carrier_name = "rain"
    carrier_splits = load_carrier_splits(cfg["carriers"])
    carrier_source = carrier_splits[carrier_name][
        cfg["carrier_sampling"]["evaluation_source_split"]
    ]
    starts = np.linspace(
        0,
        len(carrier_source) - N_SAMPLES,
        count,
        dtype=np.int64,
    )
    phases = np.arange(count, dtype=np.int64) * (N_SAMPLES // count)
    settings = cfg["carrier_config"][carrier_name]
    mixed = mix_adaptive_batch(
        x,
        carrier_source,
        settings["carrier_rms"],
        starts,
        residual=mask,
        phases=phases,
        residual_gain=settings["residual_gain"],
        playback_scale=cfg["carrier_sampling"]["playback_scale"],
        clip_mixtures=cfg["carrier_sampling"]["clip_mixtures"],
    )
    mixed = np.asarray(mixed, np.float32)

    log_mel = LogMel()
    features = np.asarray(log_mel(tf.convert_to_tensor(mixed, tf.float32)))
    model = load_frozen(cfg["starting_model"])
    probabilities = np.asarray(model(features, training=False))

    if mixed.shape != (count, N_SAMPLES):
        raise ValueError(f"Unexpected mixed waveform shape: {mixed.shape}")
    if mixed.dtype != np.float32:
        raise ValueError("Mixed waveforms must use float32")
    if features.shape != (count, 64, 50, 1):
        raise ValueError(f"Unexpected feature shape: {features.shape}")
    if probabilities.shape != (count, 26):
        raise ValueError(f"Unexpected classifier output shape: {probabilities.shape}")
    if not np.isfinite(mixed).all():
        raise ValueError("Mixed waveforms contain non-finite values")
    if not np.isfinite(features).all():
        raise ValueError("Log-mel features contain non-finite values")
    if not np.isfinite(probabilities).all():
        raise ValueError("Classifier probabilities contain non-finite values")
    if model.trainable:
        raise ValueError("Original CNN must remain frozen in the adaptive smoke test")

    return {
        "batch_count": count,
        "mixed_shape": mixed.shape,
        "mixed_dtype": str(mixed.dtype),
        "feature_shape": features.shape,
        "classifier_output_shape": probabilities.shape,
        "label_count": len(y),
        "original_labels": y.tolist(),
        "mask_id": mask_name,
        "carrier": carrier_name,
        "carrier_starts": starts.tolist(),
        "phase_offsets": phases.tolist(),
        "clip_mixtures": cfg["carrier_sampling"]["clip_mixtures"],
        "playback_scale": cfg["carrier_sampling"]["playback_scale"],
        "model_trainable": model.trainable,
        "probability_sum_tolerance": float(
            np.max(np.abs(probabilities.sum(axis=1) - 1.0))
        ),
    }
