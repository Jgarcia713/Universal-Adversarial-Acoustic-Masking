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
    "candidate_eligibility_policy",
    "training_seed",
    "validation_seed",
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
    eligibility_policy = cfg["candidate_eligibility_policy"]
    if eligibility_policy not in {
        "provisional_infrastructure_only",
        "defense_owner_confirmed_effectiveness",
        "formal_admission",
    }:
        raise ValueError("Unknown candidate eligibility policy")
    if eligibility_policy == "formal_admission" and not cfg.get(
        "qualification_artifact"
    ):
        raise ValueError(
            "formal_admission policy requires qualification_artifact"
        )
    if eligibility_policy == "formal_admission" and cfg["allow_unqualified"]:
        raise ValueError("formal_admission policy cannot allow unqualified masks")

    budget = cfg["training_budget"]
    for key in (
        "model_initialization",
        "budget_unit",
        "fixed_total_training_examples",
        "batch_size",
        "optimizer",
        "learning_rate",
        "checkpoint",
    ):
        if key not in budget:
            raise ValueError(f"Missing training budget field: {key}")
    if int(budget["batch_size"]) <= 0:
        raise ValueError("Adaptive batch size must be positive")
    if budget["optimizer"].lower() != "adam":
        raise ValueError("Adaptive Phase C accepts only the repository's Adam policy")
    if float(budget["learning_rate"]) <= 0:
        raise ValueError("Adaptive learning rate must be positive")
    if budget["budget_unit"] == "optimizer_updates":
        if "update_count" not in budget or int(budget["update_count"]) <= 0:
            raise ValueError("Adaptive update count must be positive")
    elif budget["budget_unit"] == "epochs":
        if "epoch_count" not in budget or int(budget["epoch_count"]) <= 0:
            raise ValueError("Adaptive epoch count must be positive")
        if budget.get("drop_remainder") is not False:
            raise ValueError("Epoch budgets must retain each final partial batch")
        if budget["checkpoint"] != "best_val_loss":
            raise ValueError("Epoch training must select the best validation-loss checkpoint")
    else:
        raise ValueError("Adaptive budget_unit must be optimizer_updates or epochs")
    if not isinstance(budget["fixed_total_training_examples"], bool):
        raise ValueError("fixed_total_training_examples must be true or false")

    sampling = cfg["carrier_sampling"]
    if not isinstance(sampling.get("clip_mixtures"), bool):
        raise ValueError("carrier_sampling.clip_mixtures must be true or false")
    if sampling.get("distribution", "uniform") != "uniform":
        raise ValueError("Adaptive comparisons require uniform carrier sampling")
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
    if len(training) != 24 or len(reserved) != 8:
        raise ValueError("Allocation must contain 24 training and 8 reserved masks")
    if set(training) | set(reserved) != inventory:
        raise ValueError("Allocation does not cover the complete candidate inventory")
    records = allocation.get("mask_records")
    if not isinstance(records, dict) or set(records) != inventory:
        raise ValueError("Allocation must record provenance for every candidate mask")
    for name, record in records.items():
        actual_hash = hashlib.sha256(waveforms[name].tobytes()).hexdigest()
        if record.get("waveform_sha256") != actual_hash:
            raise ValueError(f"Allocation waveform hash mismatch for {name}")
    if set(training) & set(reserved):
        raise ValueError("Training and reserved mask allocations overlap")
    if allocation["allocation_seed"] != cfg["allocation_seed"]:
        raise ValueError("Allocation seed does not match adaptive configuration")
    if subsets["allocation_seed"] != cfg["allocation_seed"]:
        raise ValueError("K subset seed does not match adaptive configuration")
    if allocation.get("allocation_id") is not None:
        if subsets.get("allocation_id") != allocation["allocation_id"]:
            raise ValueError("K subsets refer to a different allocation ID")
        if subsets.get("source_allocation_sha256") != sha256(allocation_path):
            raise ValueError("K subset provenance does not match allocation manifest")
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
    eligibility_policy = cfg["candidate_eligibility_policy"]
    if eligibility_policy == "defense_owner_confirmed_effectiveness":
        confirmation = allocation.get("effectiveness_screen", {})
        if allocation.get("eligibility_policy") != eligibility_policy:
            raise ValueError("Allocation does not use the configured eligibility policy")
        if allocation.get("experiment_eligible") is not True:
            raise ValueError("Allocation is not eligible under owner-confirmed screening")
        if confirmation.get("status") != "confirmed_by_defense_owner":
            raise ValueError("Defense-owner effectiveness confirmation is missing")
        if allocation.get("formal_admission_status") != "not_independently_verified":
            raise ValueError("Formal-admission status must remain explicitly unverified")
        expected_gains = {
            name: float(settings["residual_gain"])
            for name, settings in cfg["carrier_config"].items()
        }
        if confirmation.get("residual_gains") != expected_gains:
            raise ValueError("Effectiveness confirmation gains differ from config")
        if float(confirmation.get("playback_scale", -1.0)) != float(
            cfg["carrier_sampling"]["playback_scale"]
        ):
            raise ValueError("Effectiveness confirmation playback scale differs from config")
        expected = allocate_mask_split(
            waveforms,
            candidate_manifest,
            seed=int(cfg["allocation_seed"]),
            allow_unqualified=True,
        )
        if training != expected["training_eligible"] or reserved != expected["reserved"]:
            raise ValueError("Approved allocation is not deterministic for its seed")
        initialization = {
            name: candidate_manifest["candidates"][name]["initialization"]
            for name in inventory
        }
        for ids, expected_counts, group_name in (
            (training, {"zero": 12, "random": 12}, "training"),
            (reserved, {"zero": 4, "random": 4}, "reserved"),
        ):
            actual_counts = {
                kind: sum(initialization[name] == kind for name in ids)
                for kind in ("zero", "random")
            }
            if actual_counts != expected_counts:
                raise ValueError(f"{group_name} allocation is not initialization-balanced")
        if allocation.get("qualification_status") != "unverified_candidate":
            raise ValueError("Owner confirmation must not imply formal qualification")
    elif eligibility_policy == "formal_admission":
        if allocation.get("eligibility_policy") != "formal_admission":
            raise ValueError("Allocation does not require formal admission")
        if allocation.get("qualification_status") != "formally_admitted":
            raise ValueError("Allocation is not marked formally admitted")
        if allocation.get("formal_admission_status") != "verified":
            raise ValueError("Formal-admission evidence is not verified")
        qualification = validate_qualification_artifact(
            cfg["qualification_artifact"],
            cfg["candidate_bank"],
            cfg["candidate_manifest"],
        )
        if not set(training + reserved).issubset(qualification["qualified_mask_ids"]):
            raise ValueError("Allocation contains masks absent from formal admission")
    elif eligibility_policy == "provisional_infrastructure_only":
        if not cfg["allow_unqualified"] or not allocation["allow_unqualified"]:
            raise ValueError(
                "Provisional infrastructure policy requires explicit unqualified override"
            )
    if allocation["experiment_ready"] and allocation.get(
        "qualification_status"
    ) == "unverified_candidate" and eligibility_policy == "formal_admission":
        raise ValueError("Unverified candidates cannot be marked experiment-ready")
    return cfg, allocation, subsets


def prepare_adaptive_allocation(
    config_path,
    allow_unqualified=False,
    output_dir=None,
):
    cfg = validate_adaptive_config(config_path)
    if output_dir is None:
        allocation_path = Path(cfg["allocation_manifest"])
        subsets_path = Path(cfg["k_subsets_manifest"])
        output_dir = allocation_path.parent
    else:
        output_dir = Path(output_dir)
        allocation_path = output_dir / "bank_split_manifest.json"
        subsets_path = output_dir / "k_subsets.json"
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
    if cfg["candidate_eligibility_policy"] != "provisional_infrastructure_only":
        raise ValueError(
            "adaptive-allocate is only for the separate provisional smoke policy"
        )
    if allocation_path.name != "bank_split_manifest.json" or subsets_path.name != "k_subsets.json":
        raise ValueError(
            "Provisional allocation paths must be bank_split_manifest.json and "
            "k_subsets.json inside a separate output directory"
        )
    split, subsets = create_bank_split(
        cfg["candidate_bank"],
        cfg["candidate_manifest"],
        output_dir,
        seed=int(cfg["allocation_seed"]),
        allow_unqualified=True,
    )
    return split, subsets


def freeze_effectiveness_approved_allocation(
    config_path,
    provisional_allocation_path,
    provisional_subsets_path,
):
    """Create a versioned allocation from the owner-approved effectiveness screen."""
    cfg = validate_adaptive_config(config_path)
    if cfg["candidate_eligibility_policy"] != "defense_owner_confirmed_effectiveness":
        raise ValueError(
            "The configured policy is not defense-owner-confirmed effectiveness"
        )
    bank_path = Path(cfg["candidate_bank"])
    candidate_manifest_path = Path(cfg["candidate_manifest"])
    target_allocation_path = Path(cfg["allocation_manifest"])
    target_subsets_path = Path(cfg["k_subsets_manifest"])
    source_allocation_path = Path(provisional_allocation_path)
    source_subsets_path = Path(provisional_subsets_path)
    if target_allocation_path.exists() or target_subsets_path.exists():
        raise FileExistsError(
            "Refusing to replace existing versioned adaptive allocation manifests"
        )
    waveforms, manifest = validate_candidate_bank(
        bank_path,
        candidate_manifest_path,
    )
    provisional = json.loads(source_allocation_path.read_text(encoding="utf-8"))
    provisional_subsets = json.loads(source_subsets_path.read_text(encoding="utf-8"))
    if provisional.get("source_bank_sha256") != sha256(bank_path):
        raise ValueError("Provisional allocation refers to a different candidate bank")
    if provisional.get("source_manifest_sha256") != sha256(candidate_manifest_path):
        raise ValueError("Provisional allocation refers to a different candidate manifest")
    if provisional.get("allocation_seed") != int(cfg["allocation_seed"]):
        raise ValueError("Provisional allocation seed differs from the configuration")
    training = provisional.get("training_eligible_ids")
    reserved = provisional.get("reserved_ids")
    if not isinstance(training, list) or not isinstance(reserved, list):
        raise ValueError("Provisional allocation is missing mask ID lists")
    inventory = set(waveforms)
    if (
        len(training) != 24
        or len(reserved) != 8
        or len(set(training)) != 24
        or len(set(reserved)) != 8
        or set(training) & set(reserved)
        or set(training) | set(reserved) != inventory
    ):
        raise ValueError("Provisional allocation is not a complete 24/8 partition")
    expected = allocate_mask_split(
        waveforms,
        manifest,
        seed=int(cfg["allocation_seed"]),
        allow_unqualified=True,
    )
    if training != expected["training_eligible"] or reserved != expected["reserved"]:
        raise ValueError("Provisional allocation does not match the deterministic split")
    expected_subsets = make_nested_k_subsets(training)
    if (
        provisional_subsets.get("allocation_seed") != int(cfg["allocation_seed"])
        or provisional_subsets.get("subsets") != expected_subsets
    ):
        raise ValueError("Provisional K subsets are not the expected nested subsets")

    initialization = {
        name: manifest["candidates"][name]["initialization"]
        for name in inventory
    }
    if (
        sum(initialization[name] == "zero" for name in training) != 12
        or sum(initialization[name] == "random" for name in training) != 12
        or sum(initialization[name] == "zero" for name in reserved) != 4
        or sum(initialization[name] == "random" for name in reserved) != 4
    ):
        raise ValueError("The 24/8 split is not balanced by initialization")

    records = {}
    for name in sorted(inventory):
        old_record = provisional.get("mask_records", {}).get(name, {})
        waveform_hash = hashlib.sha256(waveforms[name].tobytes()).hexdigest()
        if old_record.get("waveform_sha256") != waveform_hash:
            raise ValueError(f"Provisional waveform hash mismatch for {name}")
        records[name] = {
            "initialization": initialization[name],
            "seed": manifest["candidates"][name]["seed"],
            "waveform_sha256": waveform_hash,
            "allocation": "reserved" if name in reserved else "training",
        }

    target_allocation_path.parent.mkdir(parents=True, exist_ok=True)
    target_subsets_path.parent.mkdir(parents=True, exist_ok=True)
    allocation = {
        "schema_version": 2,
        "allocation_id": "adaptive-k-recovery-effectiveness-confirmed-v2",
        "source_bank": str(bank_path),
        "source_bank_sha256": sha256(bank_path),
        "source_manifest": str(candidate_manifest_path),
        "source_manifest_sha256": sha256(candidate_manifest_path),
        "source_provisional_allocation_sha256": sha256(source_allocation_path),
        "source_provisional_subsets_sha256": sha256(source_subsets_path),
        "allocation_seed": int(cfg["allocation_seed"]),
        "eligibility_policy": cfg["candidate_eligibility_policy"],
        "effectiveness_screen": {
            "status": "confirmed_by_defense_owner",
            "confirmation_date": "2026-12-06",
            "confirmation": (
                "The defense owner confirmed all 32 candidate masks passed the "
                "effectiveness screen at historical carrier residual gains."
            ),
            "residual_gains": {
                name: float(settings["residual_gain"])
                for name, settings in cfg["carrier_config"].items()
            },
            "playback_scale": float(
                cfg["carrier_sampling"]["playback_scale"]
            ),
            "candidate_waveforms_are_raw_residuals": True,
            "additional_admission_scale_applied": False,
        },
        "qualification_status": "unverified_candidate",
        "formal_admission_status": "not_independently_verified",
        "formal_admission_artifact": None,
        "formal_loudness_and_diversity_criteria_verified": False,
        "experiment_eligible": True,
        "experiment_ready": False,
        "readiness_blockers": [
            "Final fixed training budget has not been selected",
        ],
        "allow_unqualified": False,
        "training_eligible_ids": training,
        "reserved_ids": reserved,
        "mask_records": records,
    }
    allocation_content = json.dumps(allocation, indent=2)
    target_allocation_path.write_text(
        allocation_content,
        encoding="utf-8",
    )
    subset_manifest = {
        "schema_version": 2,
        "allocation_id": allocation["allocation_id"],
        "allocation_seed": int(cfg["allocation_seed"]),
        "source_allocation_sha256": sha256(target_allocation_path),
        "subsets": expected_subsets,
    }
    target_subsets_path.write_text(
        json.dumps(subset_manifest, indent=2),
        encoding="utf-8",
    )
    return allocation, subset_manifest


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
    carrier_source_is_normalized=False,
):
    """Compose one controlled batch with existing carrier, phase, and mix helpers."""
    from .audio import (
        carrier_windows,
        mix,
        normalize_source,
        phase_shift_batch,
        phase_shift_waveforms_batch,
    )

    keystrokes = np.asarray(keystrokes)
    starts = np.asarray(starts, np.int64).reshape(-1)
    if keystrokes.ndim != 2 or keystrokes.shape[1] != N_SAMPLES:
        raise ValueError("Adaptive keystrokes must have shape [B, 11025]")
    if keystrokes.dtype != np.float32:
        raise ValueError("Adaptive keystrokes must use float32")
    if len(starts) != len(keystrokes):
        raise ValueError("One carrier window start is required per keystroke")
    if carrier_source_is_normalized:
        normalized = np.asarray(carrier_source, np.float32).reshape(-1)
        if (
            len(normalized) < N_SAMPLES
            or not np.isfinite(normalized).all()
            or float(carrier_rms) < 0
        ):
            raise ValueError("Invalid prepared carrier source")
    else:
        normalized = normalize_source(carrier_source, float(carrier_rms))
    carrier = carrier_windows(normalized, starts)

    residual_batch = None
    if residual is not None:
        residual = np.asarray(residual, np.float32)
        if residual.ndim not in (1, 2) or residual.shape[-1] != N_SAMPLES:
            raise ValueError("Adaptive residual must have shape [11025] or [B, 11025]")
        if residual.ndim == 2 and residual.shape[0] != len(keystrokes):
            raise ValueError("Adaptive residual batch must match keystrokes")
        if not np.isfinite(residual).all():
            raise ValueError("Adaptive residual contains non-finite values")
        if phases is None:
            raise ValueError("Residual mixing requires a phase per keystroke")
        phases = np.asarray(phases, np.int64).reshape(-1)
        if len(phases) != len(keystrokes):
            raise ValueError("One residual phase is required per keystroke")
        if residual.ndim == 1:
            shifted = phase_shift_batch(residual, phases)
        else:
            shifted = phase_shift_waveforms_batch(residual, phases)
        gains = np.asarray(residual_gain, np.float32)
        if gains.ndim == 0:
            gains = float(gains)
        elif gains.shape == (len(keystrokes),):
            gains = gains[:, None]
        else:
            raise ValueError("Residual gains must be scalar or one value per example")
        if not np.isfinite(gains).all() or not np.isfinite(playback_scale):
            raise ValueError("Adaptive residual scales must be finite")
        residual_batch = shifted * gains * float(playback_scale)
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


def _configured_budget_counts(cfg):
    budget = cfg["training_budget"]
    batch_size = int(budget["batch_size"])
    if budget["budget_unit"] == "optimizer_updates":
        updates = int(budget["update_count"])
        return {
            "budget_unit": "optimizer_updates",
            "epoch_count": None,
            "steps_per_epoch": None,
            "configured_update_count": updates,
            "configured_batch_size": batch_size,
            "expected_example_presentations": updates * batch_size,
        }
    data = validate_dataset(cfg["dataset"])
    training_split = cfg["keystroke_splits"]["training"]
    training_count = len(data[f"{training_split}_idx"])
    steps_per_epoch = (
        training_count + batch_size - 1
    ) // batch_size
    epoch_count = int(budget["epoch_count"])
    return {
        "budget_unit": "epochs",
        "epoch_count": epoch_count,
        "steps_per_epoch": steps_per_epoch,
        "training_examples_per_epoch": training_count,
        "configured_update_count": epoch_count * steps_per_epoch,
        "configured_batch_size": batch_size,
        "expected_example_presentations": epoch_count * training_count,
    }


def verify_fixed_budget(
    config_path,
    actual_update_count,
    actual_example_presentations,
    actual_checkpoint,
    starting_model_sha256,
):
    cfg = validate_adaptive_config(config_path)
    plan = _configured_budget_counts(cfg)
    configured_updates = plan["configured_update_count"]
    configured_batch = plan["configured_batch_size"]
    if int(actual_update_count) != configured_updates:
        raise ValueError("Actual update count differs from configured update count")
    expected_examples = plan["expected_example_presentations"]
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
        **plan,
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
    cfg, allocation, _ = load_adaptive_allocation(config_path)
    if not run_name or Path(run_name).name != run_name or run_name in (".", ".."):
        raise ValueError("Run name must be a non-empty directory name")
    root = Path(cfg["output_dir"]) if run_output is None else Path(run_output)
    destination = root / run_name
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing run directory: {destination}")
    budget = cfg["training_budget"]
    budget_counts = _configured_budget_counts(cfg)
    destination.mkdir(parents=True, exist_ok=False)
    manifest = {
        "run_name": run_name,
        "experiment_id": cfg["experiment_id"],
        "qualification_status": allocation["qualification_status"],
        "formal_admission_status": allocation.get("formal_admission_status"),
        "eligibility_policy": allocation.get("eligibility_policy"),
        "experiment_eligible": allocation.get("experiment_eligible"),
        "allocation_experiment_ready": allocation["experiment_ready"],
        "experiment_ready": allocation["experiment_ready"],
        "run_policy_ready": bool(
            allocation.get("experiment_eligible")
            and not budget.get("preliminary", False)
        ),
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
        "candidate_manifest": {
            "path": cfg["candidate_manifest"],
            "sha256": sha256(cfg["candidate_manifest"]),
        },
        "allocation_manifest_sha256": sha256(cfg["allocation_manifest"]),
        "k_subsets_manifest_sha256": sha256(cfg["k_subsets_manifest"]),
        "allocation_id": allocation.get("allocation_id"),
        "allocation_seed": allocation["allocation_seed"],
        "training_eligible_mask_ids": allocation["training_eligible_ids"],
        "reserved_mask_ids": allocation["reserved_ids"],
        "configured_budget": {
            **budget_counts,
            "preliminary": bool(budget.get("preliminary", False)),
        },
        "dataset_partition_identity": {
            "training": cfg["keystroke_splits"]["training"],
            "validation": cfg["keystroke_splits"]["validation"],
            "evaluation": cfg["keystroke_splits"]["evaluation"],
            "evaluation_role": cfg["evaluation"].get(
                "dataset_split_role",
                "historical_development_evaluation",
            ),
        },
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


def _draw_adaptive_schedule(count, carrier_names, carrier_sources, mask_ids, seed):
    rng = np.random.default_rng(seed)
    carrier_choices = np.resize(np.asarray(carrier_names, dtype=object), count).copy()
    rng.shuffle(carrier_choices)
    starts = np.empty(count, dtype=np.int64)
    for carrier_name in carrier_names:
        positions = np.flatnonzero(carrier_choices == carrier_name)
        source_length = len(carrier_sources[carrier_name])
        starts[positions] = rng.integers(
            0, source_length - N_SAMPLES + 1, size=len(positions)
        )
    phases = rng.integers(0, N_SAMPLES, size=count)
    masks = None
    if mask_ids:
        masks = np.resize(np.asarray(mask_ids, dtype=object), count).copy()
        np.random.default_rng(seed + 1).shuffle(masks)
    return carrier_choices, starts, phases, masks


def _mix_adaptive_examples(
    waveforms,
    carrier_choices,
    starts,
    phases,
    mask_ids,
    bank,
    carrier_sources,
    cfg,
):
    from .audio import mix

    waveforms = np.asarray(waveforms, dtype=np.float32)
    mixed = np.empty_like(waveforms)
    carrier_config = cfg["carrier_config"]
    sampling = cfg["carrier_sampling"]
    for carrier_name in cfg["carriers"]:
        positions = np.flatnonzero(carrier_choices == carrier_name)
        if not len(positions):
            continue
        residuals = None
        if mask_ids is not None:
            residuals = np.stack([bank[str(mask_ids[i])] for i in positions])
        mixed[positions] = mix_adaptive_batch(
            waveforms[positions],
            carrier_sources[carrier_name],
            float(carrier_config[carrier_name]["carrier_rms"]),
            starts[positions],
            residual=residuals,
            phases=phases[positions] if residuals is not None else None,
            residual_gain=float(carrier_config[carrier_name]["residual_gain"]),
            playback_scale=float(sampling["playback_scale"]),
            clip_mixtures=bool(sampling["clip_mixtures"]),
            carrier_source_is_normalized=True,
        )
    return mixed


def _prepare_adaptive_validation(
    cfg,
    data,
    subsets,
    bank,
    carrier_splits,
    log_mel,
    tf,
    k,
):
    from .audio import normalize_source

    split = cfg["carrier_sampling"]["validation_source_split"]
    names = list(cfg["carriers"])
    normalized = {
        name: normalize_source(
            carrier_splits[name][split],
            float(cfg["carrier_config"][name]["carrier_rms"]),
        )
        for name in names
    }
    indices = np.asarray(data[f'{cfg["keystroke_splits"]["validation"]}_idx'], np.int64)
    waveforms = np.asarray(data["waveforms"][indices], np.float32)
    labels = np.asarray(data["labels"][indices], np.int32)
    features = []
    feature_labels = []
    masks = subsets[str(k)]
    seed = int(cfg["validation_seed"])
    for carrier_index, carrier_name in enumerate(names):
        rng = np.random.default_rng(seed + carrier_index)
        starts = rng.integers(
            0, len(normalized[carrier_name]) - N_SAMPLES + 1,
            size=len(indices),
        )
        phases = rng.integers(0, N_SAMPLES, size=len(indices))
        carrier_choices = np.full(len(indices), carrier_name, dtype=object)
        mask_schedule = None
        if masks:
            mask_schedule = np.resize(np.asarray(masks, dtype=object), len(indices))
            np.random.default_rng(seed + carrier_index + 1).shuffle(mask_schedule)
        mixtures = _mix_adaptive_examples(
            waveforms,
            carrier_choices,
            starts,
            phases,
            mask_schedule,
            bank,
            normalized,
            cfg,
        )
        features.append(np.asarray(log_mel(tf.convert_to_tensor(mixtures, tf.float32))))
        feature_labels.append(labels)
    return np.concatenate(features, axis=0), np.concatenate(feature_labels, axis=0)


def _train_adaptive_condition(
    cfg,
    data,
    allocation,
    subsets,
    bank,
    carrier_splits,
    log_mel,
    run_dir,
    k,
    initial_weights,
):
    import pandas as pd
    import tensorflow as tf
    from .audio import normalize_source
    from .models import build_cnn
    from .reproducibility import set_seed

    budget = cfg["training_budget"]
    seed = int(cfg["training_seed"])
    set_seed(seed)
    model = build_cnn()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=float(budget["learning_rate"])
        ),
        loss="sparse_categorical_crossentropy",
    )
    model.set_weights([np.asarray(weight).copy() for weight in initial_weights])
    train_split = cfg["keystroke_splits"]["training"]
    train_indices = np.asarray(data[f"{train_split}_idx"], np.int64)
    train_waveforms = np.asarray(data["waveforms"], np.float32)
    train_labels = np.asarray(data["labels"], np.int32)
    source_split = cfg["carrier_sampling"]["training_source_split"]
    carrier_sources = {
        name: normalize_source(
            carrier_splits[name][source_split],
            float(cfg["carrier_config"][name]["carrier_rms"]),
        )
        for name in cfg["carriers"]
    }
    train_mask_ids = list(subsets[str(k)])
    validation_features, validation_labels = _prepare_adaptive_validation(
        cfg, data, subsets, bank, carrier_splits, log_mel, tf, k
    )
    batch_size = int(budget["batch_size"])
    epoch_count = int(budget["epoch_count"])
    history = []
    best_loss = float("inf")
    best_epoch = None
    best_weights = None
    actual_updates = 0
    actual_presentations = 0
    checkpoint_path = (
        run_dir / "models" / f"adaptive_k{k}_seed{seed}.weights.h5"
    )

    for epoch in range(epoch_count):
        order_rng = np.random.default_rng(
            np.random.SeedSequence([seed, epoch, 0])
        )
        order = order_rng.permutation(train_indices)
        carriers, starts, phases, masks = _draw_adaptive_schedule(
            len(order),
            list(cfg["carriers"]),
            carrier_sources,
            train_mask_ids,
            seed + epoch * 2 + 1,
        )
        weighted_loss = 0.0
        for offset in range(0, len(order), batch_size):
            end = min(offset + batch_size, len(order))
            batch_indices = order[offset:end]
            mixtures = _mix_adaptive_examples(
                train_waveforms[batch_indices],
                carriers[offset:end],
                starts[offset:end],
                phases[offset:end],
                None if masks is None else masks[offset:end],
                bank,
                carrier_sources,
                cfg,
            )
            features = log_mel(tf.convert_to_tensor(mixtures, tf.float32))
            result = model.train_on_batch(
                features,
                train_labels[batch_indices],
            )
            loss = float(np.asarray(result).reshape(-1)[0])
            if not np.isfinite(loss):
                raise ValueError(f"Non-finite training loss at K={k}, epoch={epoch + 1}")
            weighted_loss += loss * len(batch_indices)
            actual_updates += 1
            actual_presentations += len(batch_indices)

        validation_losses = []
        for offset in range(0, len(validation_labels), batch_size):
            end = min(offset + batch_size, len(validation_labels))
            probabilities = model(
                validation_features[offset:end],
                training=False,
            )
            losses = tf.keras.losses.sparse_categorical_crossentropy(
                validation_labels[offset:end],
                probabilities,
            )
            validation_losses.extend(np.asarray(losses).reshape(-1).tolist())
        validation_loss = float(np.mean(validation_losses))
        if not np.isfinite(validation_loss):
            raise ValueError(f"Non-finite validation loss at K={k}, epoch={epoch + 1}")
        epoch_row = {
            "K": k,
            "training_seed": seed,
            "epoch": epoch + 1,
            "training_loss": weighted_loss / len(order),
            "validation_loss": validation_loss,
            "updates_so_far": actual_updates,
            "example_presentations_so_far": actual_presentations,
            "training_examples": len(order),
            "batch_size": batch_size,
            "training_mask_ids": json.dumps(train_mask_ids),
            "checkpoint_policy": "best_val_loss",
        }
        history.append(epoch_row)
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch + 1
            best_weights = [
                np.asarray(weight).copy()
                for weight in model.get_weights()
            ]
            model.save_weights(str(checkpoint_path))
        pd.DataFrame(history).to_csv(
            run_dir / "histories" / f"adaptive_k{k}_seed{seed}.csv",
            index=False,
        )
    if best_weights is None or best_epoch is None:
        raise RuntimeError(f"No valid checkpoint was selected for K={k}")
    model.set_weights(best_weights)
    from .reproducibility import sha256
    checkpoint_hash = sha256(checkpoint_path)
    provenance = {
        "K": k,
        "model_id": f"adaptive_k{k}_seed{seed}",
        "starting_model_sha256": sha256(cfg["starting_model"]),
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_policy": "best_val_loss",
        "checkpoint_epoch": best_epoch,
        "checkpoint_validation_loss": best_loss,
        "validation_split": cfg["keystroke_splits"]["validation"],
        "training_mask_ids": train_mask_ids,
        "reserved_mask_ids_excluded": allocation["reserved_ids"],
        "configured_budget": _configured_budget_counts(cfg),
        "actual_update_count": actual_updates,
        "actual_example_presentations": actual_presentations,
    }
    (run_dir / "models" / f"adaptive_k{k}_seed{seed}.json").write_text(
        json.dumps(provenance, indent=2),
        encoding="utf-8",
    )
    return model, history, provenance


def _evaluate_adaptive_models(
    cfg,
    data,
    allocation,
    subsets,
    bank,
    carrier_splits,
    log_mel,
    models,
):
    import pandas as pd
    from .evaluation import clean_predictions, collect_predictions

    indices = np.asarray(
        data[f'{cfg["keystroke_splits"]["evaluation"]}_idx'], np.int64
    )
    waveforms = np.asarray(data["waveforms"], np.float32)
    labels = np.asarray(data["labels"], np.int32)
    names = list(cfg["carriers"])
    frames = []
    sampling = cfg["carrier_sampling"]
    evaluation_seed = int(cfg["evaluation"]["seed"])
    for k in cfg["k_values"]:
        subset_id = f"k-{k}"
        evaluation_masks = list(subsets[str(k)]) + list(allocation["reserved_ids"])
        for model_id, model in models[k].items():
            clean = clean_predictions(
                model,
                log_mel,
                waveforms,
                labels,
                indices,
                model_id,
                batch_size=int(cfg["training_budget"]["batch_size"]),
            )
            clean["K"] = k
            clean["subset_id"] = subset_id
            clean["carrier"] = "none"
            clean["condition"] = "clean"
            clean["mask_id"] = None
            clean["seen_or_unseen"] = None
            clean["repeat"] = 0
            clean["carrier_start"] = np.nan
            clean["residual_phase"] = np.nan
            clean["sample_id"] = clean["dataset_index"]
            frames.append(clean)

            for carrier_index, carrier_name in enumerate(names):
                carrier_config = cfg["carrier_config"][carrier_name]
                gain = (
                    float(carrier_config["residual_gain"])
                    * float(sampling["playback_scale"])
                )
                residuals = {
                    mask_id: np.asarray(bank[mask_id], np.float32) * gain
                    for mask_id in evaluation_masks
                }
                source_split = sampling["evaluation_source_split"]
                result = collect_predictions(
                    model,
                    log_mel,
                    [
                        (waveforms[indices[start:start + 64]],
                         labels[indices[start:start + 64]])
                        for start in range(0, len(indices), 64)
                    ],
                    carrier_splits[carrier_name][source_split],
                    float(carrier_config["carrier_rms"]),
                    residuals,
                    evaluation_seed + carrier_index,
                    carrier_name,
                    repeat=0,
                    clip_mixtures=bool(sampling["clip_mixtures"]),
                )
                result["dataset_index"] = indices[
                    result["sample_id"].to_numpy(dtype=np.int64)
                ]
                result["K"] = k
                result["model_id"] = model_id
                result["subset_id"] = subset_id
                result["mask_id"] = result["condition"].where(
                    result["condition"] != "carrier_only"
                )
                result["seen_or_unseen"] = result["mask_id"].map(
                    lambda mask_id: (
                        "seen" if pd.notna(mask_id) and mask_id in subsets[str(k)]
                        else "unseen" if pd.notna(mask_id)
                        else None
                    )
                )
                result["condition"] = result["condition"].map(
                    lambda condition: (
                        "carrier_only" if condition == "carrier_only"
                        else "seen_masks"
                        if condition in subsets[str(k)]
                        else "reserved_unseen_masks"
                    )
                )
                frames.append(result)
    return pd.concat(frames, ignore_index=True)


def _execute_adaptive_experiment(config_path, run_dir, manifest):
    import pandas as pd
    from .data import load_carrier_splits
    from .figures import plot_accuracy_vs_k
    from .models import load_frozen
    from .preprocessing import LogMel
    from .reproducibility import sha256

    cfg, allocation, subset_manifest = load_adaptive_allocation(config_path)
    subsets = subset_manifest["subsets"]
    if not allocation.get("experiment_eligible"):
        raise ValueError("Mask allocation is not eligible for this experiment")
    if cfg["allow_unqualified"]:
        raise ValueError("Production adaptive runs cannot allow unqualified masks")
    budget = cfg["training_budget"]
    if budget.get("preliminary", False):
        raise ValueError("Preliminary budgets cannot be used for a reported run")
    if budget.get("budget_unit") != "epochs":
        raise ValueError("The controlled experiment runner requires a fixed epoch budget")
    if cfg["keystroke_splits"] != {
        "training": "train", "validation": "val", "evaluation": "test"
    }:
        raise ValueError("Experiment requires the fixed train/val/test partitions")
    required_carrier_splits = {
        "training_source_split": "train",
        "validation_source_split": "val",
        "evaluation_source_split": "test",
    }
    if any(
        cfg["carrier_sampling"].get(key) != value
        for key, value in required_carrier_splits.items()
    ):
        raise ValueError("Experiment requires disjoint train/val/test carrier sources")
    separation = verify_phase_e_data_separation(config_path)
    data = validate_dataset(cfg["dataset"])
    bank, _ = validate_candidate_bank(
        cfg["candidate_bank"], cfg["candidate_manifest"]
    )
    carrier_splits = load_carrier_splits(cfg["carriers"])
    for name in cfg["carriers"]:
        for split in (
            cfg["carrier_sampling"]["training_source_split"],
            cfg["carrier_sampling"]["validation_source_split"],
            cfg["carrier_sampling"]["evaluation_source_split"],
        ):
            if len(carrier_splits[name][split]) < N_SAMPLES:
                raise ValueError(f"Carrier {name}/{split} is shorter than one window")
    protected_paths = [
        cfg["starting_model"],
        cfg["dataset"],
        cfg["candidate_bank"],
        cfg["candidate_manifest"],
        cfg["allocation_manifest"],
        cfg["k_subsets_manifest"],
        *cfg["carriers"].values(),
    ]
    protected_hashes = {str(path): sha256(path) for path in protected_paths}
    original_model = load_frozen(cfg["starting_model"])
    starting_weights = [
        np.asarray(weight).copy() for weight in original_model.get_weights()
    ]
    log_mel = LogMel()
    histories = []
    models = {}
    checkpoints = []
    for k in cfg["k_values"]:
        model, history, provenance = _train_adaptive_condition(
            cfg,
            data,
            allocation,
            subsets,
            bank,
            carrier_splits,
            log_mel,
            run_dir,
            int(k),
            starting_weights,
        )
        histories.extend(history)
        models[int(k)] = {
            "frozen_original": original_model,
            provenance["model_id"]: model,
        }
        checkpoints.append(provenance)
    history_path = run_dir / "histories" / "training_history.csv"
    pd.DataFrame(histories).to_csv(history_path, index=False)
    predictions = _evaluate_adaptive_models(
        cfg,
        data,
        allocation,
        subsets,
        bank,
        carrier_splits,
        log_mel,
        models,
    )
    evaluation_dir = run_dir / "evaluation"
    report_files = save_adaptive_report(
        predictions,
        evaluation_dir,
        reserved_mask_ids=allocation["reserved_ids"],
        expected_k_values=cfg["k_values"],
        nominal_dataset_split=cfg["keystroke_splits"]["evaluation"],
    )
    plot_path = evaluation_dir / "accuracy_vs_k.png"
    plot_accuracy_vs_k(report_files["seen_unseen_accuracy"], plot_path)
    if protected_hashes != {str(path): sha256(path) for path in protected_paths}:
        raise RuntimeError("A protected source artifact changed during the run")
    actual_counts = {}
    for checkpoint in checkpoints:
        verified = verify_fixed_budget(
            config_path,
            actual_update_count=checkpoint["actual_update_count"],
            actual_example_presentations=checkpoint["actual_example_presentations"],
            actual_checkpoint=checkpoint["checkpoint_path"],
            starting_model_sha256=checkpoint["starting_model_sha256"],
        )
        actual_counts[str(checkpoint["K"])] = verified
    manifest.update({
        "status": "complete",
        "data_separation": separation,
        "checkpoint_provenance": checkpoints,
        "actual_budget_by_k": actual_counts,
        "protected_source_hashes": protected_hashes,
        "artifact_paths": {
            "model": str(run_dir / "models"),
            "history": str(history_path),
            "evaluation": str(evaluation_dir),
            "predictions": str(evaluation_dir / "evaluation_predictions.csv"),
            "accuracy_vs_k_plot": str(plot_path),
        },
        "synthetic_or_research_data": "authorized_prepared_project_data",
    })
    (run_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    return run_dir, manifest


def run_adaptive_experiment(config_path, run_name, run_output=None):
    """Train and evaluate the configured fixed-budget K sweep."""
    cfg, allocation, _ = load_adaptive_allocation(config_path)
    if not allocation.get("experiment_eligible"):
        raise ValueError("Mask allocation is not eligible for this experiment")
    if cfg["training_budget"].get("preliminary", False):
        raise ValueError("Preliminary budgets cannot be used for a reported run")
    run_dir, manifest = create_phase_e_run_manifest(
        config_path,
        run_name,
        run_output=run_output,
        metadata={"status": "running"},
    )
    manifest["status"] = "running"
    (run_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    (run_dir / "models").mkdir()
    (run_dir / "histories").mkdir()
    try:
        return _execute_adaptive_experiment(config_path, run_dir, manifest)
    except Exception as error:
        manifest.update({
            "status": "failed",
            "failure": {
                "type": type(error).__name__,
                "message": str(error),
            },
        })
        (run_dir / "run_manifest.json").write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8",
        )
        raise


def verify_reserved_evaluation_population(
    predictions,
    reserved_mask_ids,
    expected_k_values=(0, 1, 4, 8, 16),
):
    """Require the same complete reserved-mask set for every K evaluation."""
    required = {"K", "carrier", "mask_id"}
    if not required.issubset(predictions.columns):
        raise ValueError("Reserved-mask predictions require K, carrier, and mask_id")
    frame = predictions
    if "seen_or_unseen" in frame.columns:
        frame = frame[frame["seen_or_unseen"].astype(str).str.lower().isin(
            ("unseen", "reserved", "reserved_unseen_masks")
        )]
    else:
        frame = frame[frame["condition"].astype(str).str.lower().isin(
            ("unseen", "reserved", "reserved_unseen_masks")
        )]
    expected = set(reserved_mask_ids)
    if not expected:
        raise ValueError("Expected reserved-mask inventory cannot be empty")
    if frame.empty:
        raise ValueError("No reserved-mask evaluation records were supplied")
    group_columns = ["K", "carrier"]
    if "model_id" in frame.columns:
        group_columns.append("model_id")
    for optional in ("repeat", "subset_id"):
        if optional in frame.columns:
            group_columns.append(optional)
    observed_k = set(frame["K"].astype(int))
    if observed_k != set(expected_k_values):
        raise ValueError("Reserved-mask predictions do not cover every configured K")
    for key, group in frame.groupby(group_columns, dropna=False):
        actual = set(group["mask_id"].dropna().astype(str))
        if actual != expected:
            raise ValueError(
                f"Reserved mask population differs for {key}: "
                f"expected {sorted(expected)}, got {sorted(actual)}"
            )
    return {
        "reserved_mask_ids": sorted(expected),
        "k_values": sorted(observed_k),
        "groups_checked": int(frame.groupby(group_columns, dropna=False).ngroups),
    }


def paired_adaptive_comparison(predictions, reference_model_id="frozen_original"):
    """Create paired frozen-reference comparisons from completed prediction rows."""
    import pandas as pd

    if "model_id" not in predictions.columns:
        return pd.DataFrame(columns=[
            "K", "carrier", "condition", "n_pairs", "n_unique_recordings",
            "adaptive_accuracy", "frozen_accuracy", "accuracy_difference",
            "both_correct", "adaptive_only_correct", "frozen_only_correct",
            "both_wrong",
        ])
    sample_key = next(
        (key for key in ("dataset_index", "sample_id") if key in predictions.columns),
        None,
    )
    if sample_key is None:
        raise ValueError(
            "Paired comparison requires dataset_index or sample_id identity"
        )
    keys = ["K", "carrier", "condition", sample_key]
    for optional in (
        "repeat",
        "subset_id",
        "mask_id",
        "seen_or_unseen",
        "carrier_start",
        "carrier_window_start",
        "residual_phase",
    ):
        if optional in predictions.columns:
            keys.append(optional)
    frame = predictions.copy()
    if frame.duplicated(["model_id", *keys]).any():
        raise ValueError("Duplicate model predictions exist for a paired input")
    reference = frame[frame["model_id"] == reference_model_id]
    if reference.empty:
        raise ValueError(
            f"Missing frozen reference model rows: {reference_model_id}"
        )
    metrics = ["correct", "true_label"]
    comparisons = []
    for model_id in sorted(set(frame["model_id"]) - {reference_model_id}):
        adaptive = frame[frame["model_id"] == model_id]
        reference_condition = reference[
            reference["K"].isin(adaptive["K"].unique())
        ]
        paired = adaptive[[*keys, *metrics]].merge(
            reference_condition[[*keys, *metrics]].rename(columns={
                "correct": "frozen_correct",
                "true_label": "frozen_true_label",
            }),
            on=keys,
            how="outer",
            validate="one_to_one",
            indicator=True,
        )
        if not (paired["_merge"] == "both").all():
            unmatched = paired.loc[paired["_merge"] != "both", keys].head(1)
            raise ValueError(
                f"Adaptive model {model_id} and frozen reference do not cover "
                f"the same paired inputs; unmatched key: "
                f"{unmatched.to_dict(orient='records')}"
            )
        paired = paired.drop(columns="_merge")
        if not (paired["true_label"] == paired["frozen_true_label"]).all():
            raise ValueError("Paired models have different ground-truth labels")
        paired["adaptive_correct"] = paired["correct"].astype(bool)
        paired["frozen_correct"] = paired["frozen_correct"].astype(bool)
        group_keys = ["K", "carrier", "condition"]
        for optional in ("subset_id", "mask_id", "seen_or_unseen", "repeat"):
            if optional in paired.columns:
                group_keys.append(optional)
        for group_key, group in paired.groupby(group_keys, dropna=False):
            key_values = group_key if isinstance(group_key, tuple) else (group_key,)
            row = dict(zip(group_keys, key_values))
            adaptive_correct = group["adaptive_correct"]
            frozen_correct = group["frozen_correct"]
            row.update({
                "model_id": model_id,
                "n_pairs": int(len(group)),
                "n_unique_recordings": int(group[sample_key].nunique()),
                "adaptive_accuracy": float(adaptive_correct.mean()),
                "frozen_accuracy": float(frozen_correct.mean()),
                "accuracy_difference": float(
                    adaptive_correct.mean() - frozen_correct.mean()
                ),
                "both_correct": int((adaptive_correct & frozen_correct).sum()),
                "adaptive_only_correct": int(
                    (adaptive_correct & ~frozen_correct).sum()
                ),
                "frozen_only_correct": int(
                    (~adaptive_correct & frozen_correct).sum()
                ),
                "both_wrong": int((~adaptive_correct & ~frozen_correct).sum()),
                "repeated_measure_caveat": (
                    "Repeated predictions over the same keystroke recordings are "
                    "not independent observations."
                ),
            })
            comparisons.append(row)
    return pd.DataFrame(comparisons)


def aggregate_adaptive_predictions(predictions):
    """Aggregate prediction records; repeated presentations are not independent N."""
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
    model_group = ["model_id"] if "model_id" in frame.columns else []
    recording_key = next(
        (key for key in ("dataset_index", "sample_id") if key in frame.columns),
        None,
    )

    def summarize(group_columns):
        grouped = frame.groupby(group_columns, dropna=False)
        result = grouped.agg(
            n_examples=("correct", "size"),
            n_correct=("correct", "sum"),
        ).reset_index()
        result["accuracy"] = result["n_correct"] / result["n_examples"]
        if recording_key:
            unique = grouped[recording_key].nunique().reset_index(
                name="n_unique_recordings"
            )
            result = result.merge(unique, on=group_columns, validate="one_to_one")
        else:
            result["n_unique_recordings"] = float("nan")
        result["repeated_measure_caveat"] = (
            "Rows may repeat the same keystroke recordings across masks or runs; "
            "n_examples is not an independent sample count."
            if recording_key else
            "Recording identity is missing; n_unique_recordings is unavailable."
        )
        return result

    summary = summarize([*model_group, "K", "condition"])
    by_carrier = summarize([*model_group, "K", "carrier", "condition"])
    if "mask_id" in frame.columns:
        by_mask = summarize([
            *model_group, "K", "carrier", "condition", "mask_id"
        ])
    else:
        by_mask = pd.DataFrame(columns=[
            *model_group, "K", "carrier", "condition", "mask_id",
            "n_examples", "n_correct", "accuracy", "n_unique_recordings",
            "repeated_measure_caveat",
        ])

    condition_column = (
        "seen_or_unseen"
        if "seen_or_unseen" in frame.columns
        else "seen_mask" if "seen_mask" in frame.columns else None
    )
    if condition_column:
        seen_unseen = summarize([
            *model_group, "K", "carrier", condition_column
        ])
        if condition_column == "seen_mask":
            seen_unseen[condition_column] = seen_unseen[condition_column].map(
                {True: "seen", False: "unseen"}
            )
        seen_unseen = seen_unseen.rename(
            columns={condition_column: "seen_or_unseen"}
        )
    else:
        seen_unseen = pd.DataFrame(columns=[
            *model_group, "K", "carrier", "seen_or_unseen", "n_examples",
            "n_correct", "accuracy", "n_unique_recordings",
            "repeated_measure_caveat",
        ])
    unavailable = []
    for model_id in (frame["model_id"].unique() if model_group else [None]):
        model_frame = (
            frame[frame["model_id"] == model_id] if model_group else frame
        )
        for carrier in model_frame["carrier"].unique():
            if str(carrier).lower() in {"none", "clean"}:
                continue
            has_seen = (
                condition_column is not None
                and not model_frame[
                    (model_frame["K"] == 0)
                    & (model_frame["carrier"] == carrier)
                    & (
                        model_frame[condition_column].astype(str).str.lower()
                        .isin(("seen", "seen_mask"))
                    )
                ].empty
            )
            if has_seen:
                continue
            row = {
                "K": 0,
                "carrier": carrier,
                "seen_or_unseen": "seen",
                "n_examples": 0,
                "n_correct": 0,
                "accuracy": float("nan"),
                "n_unique_recordings": 0,
                "available": False,
                "repeated_measure_caveat": (
                    "Unavailable: K=0 has no training-seen masks."
                ),
            }
            if model_group:
                row["model_id"] = model_id
            unavailable.append(row)
    if unavailable:
        seen_unseen["available"] = True
        seen_unseen = pd.concat(
            [seen_unseen, pd.DataFrame(unavailable)],
            ignore_index=True,
        )
    elif "available" not in seen_unseen.columns:
        seen_unseen["available"] = True
    return summary, by_carrier, by_mask, seen_unseen


def save_adaptive_report(
    predictions,
    output_dir,
    reserved_mask_ids=None,
    expected_k_values=(0, 1, 4, 8, 16),
    nominal_dataset_split="test",
):
    import json
    from pathlib import Path

    output_dir = Path(output_dir)
    if reserved_mask_ids is not None:
        verify_reserved_evaluation_population(
            predictions,
            reserved_mask_ids,
            expected_k_values=expected_k_values,
        )
    summary, by_carrier, by_mask, seen_unseen = aggregate_adaptive_predictions(
        predictions
    )
    paired = paired_adaptive_comparison(predictions)
    output_dir.mkdir(parents=True, exist_ok=False)
    predictions.to_csv(output_dir / "evaluation_predictions.csv", index=False)
    summary.to_csv(output_dir / "summary.csv", index=False)
    by_carrier.to_csv(output_dir / "accuracy_by_k_carrier.csv", index=False)
    by_mask.to_csv(output_dir / "accuracy_by_k_mask.csv", index=False)
    seen_unseen.to_csv(output_dir / "seen_unseen_accuracy.csv", index=False)
    paired.to_csv(output_dir / "paired_frozen_comparison.csv", index=False)
    (output_dir / "report_metadata.json").write_text(
        json.dumps({
            "nominal_dataset_split": nominal_dataset_split,
            "split_role": "historical_development_evaluation",
            "independent_observation_unit": "unique_prepared_keystroke_recording",
            "repeated_measure_caveat": (
                "Repeated carrier, mask, and model predictions over the same "
                "recordings are not independent observations."
            ),
            "reserved_mask_ids": (
                sorted(reserved_mask_ids)
                if reserved_mask_ids is not None else None
            ),
        }, indent=2),
        encoding="utf-8",
    )
    return {
        "predictions": output_dir / "evaluation_predictions.csv",
        "summary": output_dir / "summary.csv",
        "accuracy_by_k_carrier": output_dir / "accuracy_by_k_carrier.csv",
        "accuracy_by_k_mask": output_dir / "accuracy_by_k_mask.csv",
        "seen_unseen_accuracy": output_dir / "seen_unseen_accuracy.csv",
        "paired_frozen_comparison": output_dir / "paired_frozen_comparison.csv",
        "metadata": output_dir / "report_metadata.json",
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
