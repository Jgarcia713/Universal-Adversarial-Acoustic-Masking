import json
import hashlib
import numpy as np
import pytest
def _candidate_data(count=32):
    waveforms = {}
    manifest_candidates = {}
    for i in range(count):
        initialization = "zero" if i < count // 2 else "random"
        name = f"{initialization}_{101 + i}"
        waveforms[name] = (
            np.linspace(-0.001, 0.001, 11025, dtype=np.float32) * (i + 1)
        ).astype(np.float32)
        manifest_candidates[name] = {
            "initialization": initialization,
            "seed": 101 + i,
        }
    return waveforms, {"candidates": manifest_candidates}


def _write_candidate_artifacts(tmp_path, waveforms, manifest):
    bank = tmp_path / "candidate_bank.npz"
    np.savez(bank, **waveforms)
    candidates = {
        name: dict(entry)
        for name, entry in manifest["candidates"].items()
        if name in waveforms
    }
    for name, entry in candidates.items():
        entry["waveform_sha256"] = hashlib.sha256(
            waveforms[name].tobytes()
        ).hexdigest()
    manifest_path = tmp_path / "candidate_bank_manifest.json"
    manifest_path.write_text(json.dumps({
        "candidate_bank_sha256": hashlib.sha256(bank.read_bytes()).hexdigest(),
        "candidates": candidates,
    }), encoding="utf-8")
    return bank, manifest_path


def _write_synthetic_adaptive_artifacts(tmp_path):
    import yaml

    waveforms, manifest = _candidate_data()
    bank, manifest_path = _write_candidate_artifacts(tmp_path, waveforms, manifest)
    allocation = {
        "allocation_seed": 42,
        "source_bank": str(bank),
        "source_bank_sha256": hashlib.sha256(bank.read_bytes()).hexdigest(),
        "source_manifest": str(manifest_path),
        "source_manifest_sha256": hashlib.sha256(
            manifest_path.read_bytes()
        ).hexdigest(),
        "qualification_status": "unverified_candidate",
        "experiment_ready": False,
        "allow_unqualified": True,
        "training_eligible_ids": [
            name for name in sorted(waveforms) if name.startswith("zero_")
        ][:12] + [
            name for name in sorted(waveforms) if name.startswith("random_")
        ][:12],
        "reserved_ids": [
            name for name in sorted(waveforms) if name.startswith("zero_")
        ][12:] + [
            name for name in sorted(waveforms) if name.startswith("random_")
        ][12:],
    }
    training_ids = allocation["training_eligible_ids"]
    reserved_ids = allocation["reserved_ids"]
    allocation["mask_records"] = {
        name: {
            "initialization": manifest["candidates"][name]["initialization"],
            "seed": manifest["candidates"][name]["seed"],
            "waveform_sha256": hashlib.sha256(waveforms[name].tobytes()).hexdigest(),
            "allocation": "reserved" if name in reserved_ids else "training",
        }
        for name in waveforms
    }
    allocation_path = tmp_path / "bank_split_manifest.json"
    allocation_path.write_text(json.dumps(allocation), encoding="utf-8")
    training = allocation["training_eligible_ids"]
    subset_map = {
        "0": [],
        "1": training[:1],
        "4": training[:4],
        "8": training[:8],
        "16": training[:16],
    }
    subsets_path = tmp_path / "k_subsets.json"
    subsets_path.write_text(json.dumps({
        "allocation_seed": 42,
        "subsets": subset_map,
    }), encoding="utf-8")
    config = {
        "experiment_id": "synthetic_adaptive",
        "starting_model": "synthetic.keras",
        "dataset": "synthetic.npz",
        "candidate_bank": str(bank),
        "candidate_manifest": str(manifest_path),
        "allocation_manifest": str(allocation_path),
        "k_subsets_manifest": str(subsets_path),
        "k_values": [0, 1, 4, 8, 16],
        "allocation_seed": 42,
        "candidate_eligibility_policy": "provisional_infrastructure_only",
        "training_seed": 42,
        "validation_seed": 20261117,
        "training_budget": {
            "model_initialization": "restore_original_saved_weights",
            "budget_unit": "optimizer_updates",
            "fixed_total_training_examples": True,
            "batch_size": 32,
            "optimizer": "adam",
            "learning_rate": 0.001,
            "update_count": 100,
            "checkpoint": "val_loss",
        },
        "carriers": {
            "rain": "rain.wav",
        },
        "carrier_config": {
            "rain": {"carrier_rms": 0.005, "residual_gain": 1.0},
        },
        "carrier_sampling": {
            "clip_mixtures": True,
            "playback_scale": 0.90,
        },
        "keystroke_splits": {
            "training": "train",
            "validation": "val",
            "evaluation": "test",
        },
        "evaluation": {"repeats": 1},
        "allow_unqualified": True,
        "output_dir": str(tmp_path / "output"),
    }
    config_path = tmp_path / "adaptive_attack.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return config_path, allocation_path, subsets_path


def test_mask_waveform_validation(tmp_path):
    from acoustic_masking.adaptive import validate_candidate_bank

    waveforms, manifest = _candidate_data()
    bank, manifest_path = _write_candidate_artifacts(tmp_path, waveforms, manifest)

    validated, parsed = validate_candidate_bank(bank, manifest_path)
    assert set(validated) == set(waveforms)
    assert all(wave.shape == (11025,) for wave in validated.values())
    assert all(wave.dtype == np.float32 for wave in validated.values())
    assert all(np.all(np.isfinite(wave)) for wave in validated.values())
    random_wave = next(wave for name, wave in validated.items() if name.startswith("random_"))
    assert np.max(validated["zero_101"]) != np.max(random_wave)


@pytest.mark.parametrize("bad_shape", [(11024,), (2, 11025), (11025, 1)])
def test_mask_rejects_invalid_shape(tmp_path, bad_shape):
    from acoustic_masking.adaptive import validate_candidate_bank

    waveforms, manifest = _candidate_data(count=32)
    bad_name = next(iter(waveforms))
    waveforms[bad_name] = np.zeros(bad_shape, dtype=np.float32)
    bank, manifest_path = _write_candidate_artifacts(tmp_path, waveforms, manifest)
    with pytest.raises(ValueError, match="Invalid mask shape"):
        validate_candidate_bank(bank, manifest_path)


@pytest.mark.parametrize("bad_dtype", [np.float64, np.int32])
def test_mask_rejects_invalid_dtype(tmp_path, bad_dtype):
    from acoustic_masking.adaptive import validate_candidate_bank

    waveforms, manifest = _candidate_data(count=32)
    bad_name = next(iter(waveforms))
    waveforms[bad_name] = np.zeros((11025,), dtype=bad_dtype)
    bank, manifest_path = _write_candidate_artifacts(tmp_path, waveforms, manifest)
    with pytest.raises(ValueError, match="Invalid mask dtype"):
        validate_candidate_bank(bank, manifest_path)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_mask_rejects_non_finite_values(tmp_path, bad_value):
    from acoustic_masking.adaptive import validate_candidate_bank

    waveforms, manifest = _candidate_data(count=32)
    bad_name = next(iter(waveforms))
    waveforms[bad_name] = np.zeros((11025,), dtype=np.float32)
    waveforms[bad_name][0] = bad_value
    bank, manifest_path = _write_candidate_artifacts(tmp_path, waveforms, manifest)
    with pytest.raises(ValueError, match="Invalid mask values"):
        validate_candidate_bank(bank, manifest_path)


def test_mask_rejects_manifest_npz_id_mismatches(tmp_path):
    from acoustic_masking.adaptive import validate_candidate_bank

    waveforms, manifest = _candidate_data(count=32)
    bank, manifest_path = _write_candidate_artifacts(tmp_path, waveforms, manifest)

    bank_extra = tmp_path / "extra.npz"
    extra = dict(waveforms)
    extra["npz_only"] = np.ones((11025,), dtype=np.float32)
    np.savez(bank_extra, **extra)
    extra_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    extra_manifest["candidate_bank_sha256"] = hashlib.sha256(
        bank_extra.read_bytes()
    ).hexdigest()
    extra_manifest_path = tmp_path / "extra_manifest.json"
    extra_manifest_path.write_text(json.dumps(extra_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest IDs do not match"):
        validate_candidate_bank(bank_extra, extra_manifest_path)

    manifest_only = tmp_path / "manifest_only.npz"
    np.savez(manifest_only, **dict(list(waveforms.items())[:-1]))
    partial_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    partial_manifest["candidate_bank_sha256"] = hashlib.sha256(
        manifest_only.read_bytes()
    ).hexdigest()
    partial_manifest_path = tmp_path / "partial_manifest.json"
    partial_manifest_path.write_text(json.dumps(partial_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest IDs do not match"):
        validate_candidate_bank(manifest_only, partial_manifest_path)


def test_mask_rejects_bank_and_waveform_hash_mismatches(tmp_path):
    from acoustic_masking.adaptive import validate_candidate_bank

    waveforms, manifest = _candidate_data(count=32)
    bank, manifest_path = _write_candidate_artifacts(tmp_path, waveforms, manifest)

    parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
    parsed["candidate_bank_sha256"] = "0" * 64
    bad_bank_hash = tmp_path / "bad_bank_hash.json"
    bad_bank_hash.write_text(json.dumps(parsed), encoding="utf-8")
    with pytest.raises(ValueError, match="bank SHA-256"):
        validate_candidate_bank(bank, bad_bank_hash)

    bad_name = next(iter(waveforms))
    parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
    parsed["candidates"][bad_name]["waveform_sha256"] = "f" * 64
    bad_wave_hash = tmp_path / "bad_wave_hash.json"
    bad_wave_hash.write_text(json.dumps(parsed), encoding="utf-8")
    with pytest.raises(ValueError, match=f"Waveform SHA-256 mismatch for {bad_name}"):
        validate_candidate_bank(bank, bad_wave_hash)


def test_candidate_artifacts_load_waveforms_exactly():
    from acoustic_masking.adaptive import validate_candidate_bank

    waveforms, manifest = validate_candidate_bank(
        "artifacts/masks/candidate_bank.npz",
        "artifacts/masks/candidate_bank_manifest.json",
    )
    with __import__("numpy").load(
        "artifacts/masks/candidate_bank.npz",
        allow_pickle=False,
    ) as bank:
        for name, wave in waveforms.items():
            assert np.array_equal(wave, bank[name])
            assert wave.shape == (11025,)
            assert wave.dtype == np.float32
    assert len(waveforms) == 32
    assert set(waveforms) == set(manifest["candidates"])


def test_allocation_is_deterministic_disjoint_and_nested(tmp_path):
    from acoustic_masking.adaptive import allocate_mask_split, make_nested_k_subsets

    waveforms, manifest = _candidate_data()
    first = allocate_mask_split(
        waveforms, manifest, seed=42, reserve_count=8, allow_unqualified=True
    )
    second = allocate_mask_split(
        waveforms, manifest, seed=42, reserve_count=8, allow_unqualified=True
    )
    assert first == second
    assert len(first["training_eligible"]) == 24
    assert len(first["reserved"]) == 8
    assert set(first["training_eligible"]).isdisjoint(first["reserved"])
    assert len(set(first["training_eligible"])) == 24
    assert len(set(first["reserved"])) == 8
    assert set(first["training_eligible"]) | set(first["reserved"]) == set(waveforms)

    modes = {name: manifest["candidates"][name]["initialization"] for name in waveforms}
    assert sum(modes[name] == "zero" for name in first["training_eligible"]) == 12
    assert sum(modes[name] == "random" for name in first["training_eligible"]) == 12
    assert sum(modes[name] == "zero" for name in first["reserved"]) == 4
    assert sum(modes[name] == "random" for name in first["reserved"]) == 4

    subset = make_nested_k_subsets(first["training_eligible"])
    assert subset["0"] == []
    for k in (1, 4, 8, 16):
        assert len(subset[str(k)]) == k
        assert len(set(subset[str(k)])) == k
        assert set(subset[str(k)]).issubset(first["training_eligible"])
        assert set(subset[str(k)]).isdisjoint(first["reserved"])
    assert set(subset["1"]).issubset(subset["4"])
    assert set(subset["4"]).issubset(subset["8"])
    assert set(subset["8"]).issubset(subset["16"])
    assert set(subset["16"]).isdisjoint(first["reserved"])


def test_unqualified_allocation_requires_explicit_allow():
    from acoustic_masking.adaptive import allocate_mask_split

    waveforms, manifest = _candidate_data()
    with pytest.raises(ValueError, match="not qualified"):
        allocate_mask_split(waveforms, manifest)


def test_insufficient_mask_inventory_is_rejected():
    from acoustic_masking.adaptive import allocate_mask_split

    waveforms, manifest = _candidate_data(count=16)
    with pytest.raises(ValueError, match="Insufficient eligible masks"):
        allocate_mask_split(
            waveforms,
            manifest,
            seed=42,
            reserve_count=8,
            allow_unqualified=True,
        )


def test_dataset_validation_accepts_valid_synthetic_data(tmp_path):
    from acoustic_masking.adaptive import validate_dataset

    path = tmp_path / "dataset.npz"
    waveforms = np.zeros((26, 11025), dtype=np.float32)
    labels = np.arange(26, dtype=np.int32)
    np.savez(
        path,
        waveforms=waveforms,
        labels=labels,
        train_idx=np.arange(18, dtype=np.int32),
        val_idx=np.arange(18, 22, dtype=np.int32),
        test_idx=np.arange(22, 26, dtype=np.int32),
    )
    data = validate_dataset(path)
    assert data["waveforms"].dtype == np.float32
    assert data["labels"].tolist() == list(range(26))
    assert set(data["train_idx"]).isdisjoint(data["val_idx"])
    assert set(data["train_idx"]).isdisjoint(data["test_idx"])
    assert set(data["val_idx"]).isdisjoint(data["test_idx"])


@pytest.mark.parametrize(
    ("waveforms", "labels", "train_idx", "val_idx", "test_idx", "message"),
    [
        (np.zeros((26, 11024), np.float32), np.arange(26), np.arange(18),
         np.arange(18, 22), np.arange(22, 26), "shape"),
        (np.zeros((26, 11025), np.float64), np.arange(26), np.arange(18),
         np.arange(18, 22), np.arange(22, 26), "float32"),
        (np.zeros((26, 11025), np.float32), np.arange(27), np.arange(18),
         np.arange(18, 22), np.arange(22, 26), "shape mismatch"),
        (np.zeros((26, 11025), np.float32), np.arange(26), np.array([0, 1, 1]),
         np.arange(18, 22), np.arange(22, 26), "Split coverage mismatch"),
        (np.zeros((26, 11025), np.float32), np.arange(26), np.arange(18),
         np.arange(18, 22), np.array([22, 23, 24, 26]), "out-of-range"),
    ],
)
def test_dataset_validation_rejects_invalid_data(
    tmp_path, waveforms, labels, train_idx, val_idx, test_idx, message
):
    from acoustic_masking.adaptive import validate_dataset

    path = tmp_path / "invalid_dataset.npz"
    np.savez(
        path,
        waveforms=waveforms,
        labels=np.asarray(labels, np.int32),
        train_idx=np.asarray(train_idx, np.int32),
        val_idx=np.asarray(val_idx, np.int32),
        test_idx=np.asarray(test_idx, np.int32),
    )
    with pytest.raises(ValueError, match=message):
        validate_dataset(path)


def test_dataset_validation_rejects_label_range_and_non_finite(tmp_path):
    from acoustic_masking.adaptive import validate_dataset

    valid_indices = {
        "train_idx": np.arange(18, dtype=np.int32),
        "val_idx": np.arange(18, 22, dtype=np.int32),
        "test_idx": np.arange(22, 26, dtype=np.int32),
    }
    bad_label_path = tmp_path / "bad_label.npz"
    np.savez(
        bad_label_path,
        waveforms=np.zeros((26, 11025), dtype=np.float32),
        labels=np.array([26] * 26, dtype=np.int32),
        **valid_indices,
    )
    with pytest.raises(ValueError, match="Unexpected class label"):
        validate_dataset(bad_label_path)

    non_finite_path = tmp_path / "non_finite.npz"
    waveforms = np.zeros((26, 11025), dtype=np.float32)
    waveforms[0, 0] = np.nan
    np.savez(
        non_finite_path,
        waveforms=waveforms,
        labels=np.arange(26, dtype=np.int32),
        **valid_indices,
    )
    with pytest.raises(ValueError, match="NaN or infinite"):
        validate_dataset(non_finite_path)


def test_unqualified_metadata_and_generated_manifests(tmp_path):
    from acoustic_masking.adaptive import create_bank_split

    waveforms, manifest = _candidate_data(count=32)
    bank, manifest_path = _write_candidate_artifacts(tmp_path, waveforms, manifest)
    output = tmp_path / "adaptive"

    split, subsets = create_bank_split(
        bank,
        manifest_path,
        output,
        seed=42,
        allow_unqualified=True,
    )
    loaded_split = json.loads(
        (output / "bank_split_manifest.json").read_text(encoding="utf-8")
    )
    loaded_subsets = json.loads(
        (output / "k_subsets.json").read_text(encoding="utf-8")
    )
    assert loaded_split["qualification_status"] == "unverified_candidate"
    assert loaded_split["experiment_ready"] is False
    assert loaded_split["allow_unqualified"] is True
    assert loaded_split["allocation_seed"] == 42
    assert len(loaded_split["training_eligible_ids"]) == 24
    assert len(loaded_split["reserved_ids"]) == 8
    assert set(loaded_split["training_eligible_ids"]).isdisjoint(
        loaded_split["reserved_ids"]
    )
    assert loaded_split["source_bank_sha256"] == hashlib.sha256(
        bank.read_bytes()
    ).hexdigest()
    assert loaded_subsets["allocation_seed"] == 42
    assert set(loaded_subsets["subsets"]) == {"0", "1", "4", "8", "16"}
    assert split["source_bank"] == str(bank)
    assert subsets["16"] == loaded_subsets["subsets"]["16"]


def test_phase_c_config_validation(tmp_path):
    from acoustic_masking.adaptive import validate_adaptive_config

    config_path, _, _ = _write_synthetic_adaptive_artifacts(tmp_path)
    cfg = validate_adaptive_config(config_path)
    assert cfg["k_values"] == [0, 1, 4, 8, 16]
    assert cfg["training_budget"]["update_count"] == 100
    assert cfg["validation_seed"] == 20261117
    assert cfg["carrier_sampling"]["clip_mixtures"] is True


def test_phase_c_load_rejects_unqualified_config_mismatch(tmp_path):
    from acoustic_masking.adaptive import load_adaptive_allocation

    config_path, _, _ = _write_synthetic_adaptive_artifacts(tmp_path)
    import yaml
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    cfg["allow_unqualified"] = False
    config_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="disables unqualified"):
        load_adaptive_allocation(config_path)


def test_phase_c_load_accepts_explicit_unqualified_config(tmp_path):
    import yaml
    from acoustic_masking.adaptive import load_adaptive_allocation

    config_path, _, _ = _write_synthetic_adaptive_artifacts(tmp_path)
    loaded_cfg, allocation, subsets = load_adaptive_allocation(config_path)
    assert loaded_cfg["allow_unqualified"] is True
    assert allocation["experiment_ready"] is False
    assert set(subsets["subsets"]) == {"0", "1", "4", "8", "16"}


def test_phase_c_prepare_refuses_existing_manifests(tmp_path):
    from acoustic_masking.adaptive import prepare_adaptive_allocation

    config_path, _, _ = _write_synthetic_adaptive_artifacts(tmp_path)
    import yaml
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    cfg["allow_unqualified"] = True
    config_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    before = {
        path: path.read_bytes()
        for path in (
            tmp_path / "bank_split_manifest.json",
            tmp_path / "k_subsets.json",
        )
    }
    with pytest.raises(FileExistsError, match="Refusing to replace"):
        prepare_adaptive_allocation(
            config_path,
            allow_unqualified=True,
        )
    for path, content in before.items():
        assert path.read_bytes() == content


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("k_values", [0, 1, 2]),
        ("training_budget.batch_size", 0),
        ("carrier_sampling.clip_mixtures", "true"),
    ],
)
def test_phase_c_config_rejects_invalid_settings(tmp_path, field, bad_value):
    import yaml
    from acoustic_masking.adaptive import validate_adaptive_config

    config_path, _, _ = _write_synthetic_adaptive_artifacts(tmp_path)
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if "." in field:
        section, key = field.split(".")
        cfg[section][key] = bad_value
    else:
        cfg[field] = bad_value
    cfg_path = tmp_path / "bad_adaptive.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError):
        validate_adaptive_config(cfg_path)


def test_phase_c_loader_rejects_reserved_in_subset(tmp_path):
    import yaml
    from acoustic_masking.adaptive import load_adaptive_allocation

    config_path, allocation_path, subsets_path = _write_synthetic_adaptive_artifacts(tmp_path)
    allocation = json.loads(allocation_path.read_text(encoding="utf-8"))
    subsets = json.loads(subsets_path.read_text(encoding="utf-8"))
    subsets["subsets"]["16"][0] = allocation["reserved_ids"][0]
    subsets_path.write_text(json.dumps(subsets), encoding="utf-8")
    with pytest.raises(ValueError, match="[Rr]eserved masks"):
        load_adaptive_allocation(config_path)


def test_phase_c_loader_rejects_unknown_and_bad_cardinality(tmp_path):
    from acoustic_masking.adaptive import load_adaptive_allocation

    config_path, allocation_path, subsets_path = _write_synthetic_adaptive_artifacts(tmp_path)
    allocation = json.loads(allocation_path.read_text(encoding="utf-8"))
    allocation["training_eligible_ids"][0] = "unknown_mask"
    allocation_path.write_text(json.dumps(allocation), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown mask"):
        load_adaptive_allocation(config_path)

    _, allocation_path, subsets_path = _write_synthetic_adaptive_artifacts(tmp_path)
    subsets = json.loads(subsets_path.read_text(encoding="utf-8"))
    subsets["subsets"]["4"] = subsets["subsets"]["4"][:-1]
    subsets_path.write_text(json.dumps(subsets), encoding="utf-8")
    with pytest.raises(ValueError, match="incorrect cardinality"):
        load_adaptive_allocation(config_path)


def test_phase_c_loader_rejects_nonnested_and_seed_mismatch(tmp_path):
    from acoustic_masking.adaptive import load_adaptive_allocation

    config_path, allocation_path, subsets_path = _write_synthetic_adaptive_artifacts(tmp_path)
    allocation = json.loads(allocation_path.read_text(encoding="utf-8"))
    subsets = json.loads(subsets_path.read_text(encoding="utf-8"))
    training = allocation["training_eligible_ids"]
    subsets["subsets"]["1"] = [training[4]]
    assert training[4] in training
    assert training[4] not in subsets["subsets"]["4"]
    subsets_path.write_text(json.dumps(subsets), encoding="utf-8")
    with pytest.raises(ValueError, match="[Nn]ested|[Ss]ubset"):
        load_adaptive_allocation(config_path)

    _, allocation_path, subsets_path = _write_synthetic_adaptive_artifacts(tmp_path)
    allocation = json.loads(allocation_path.read_text(encoding="utf-8"))
    allocation["allocation_seed"] = 99
    allocation_path.write_text(json.dumps(allocation), encoding="utf-8")
    with pytest.raises(ValueError, match="Allocation seed"):
        load_adaptive_allocation(config_path)


def test_phase_c_loader_rejects_stale_hash_and_provenance(tmp_path):
    from acoustic_masking.adaptive import load_adaptive_allocation

    config_path, allocation_path, _ = _write_synthetic_adaptive_artifacts(tmp_path)
    allocation = json.loads(allocation_path.read_text(encoding="utf-8"))
    allocation["source_bank_sha256"] = "0" * 64
    allocation_path.write_text(json.dumps(allocation), encoding="utf-8")
    with pytest.raises(ValueError, match="bank provenance"):
        load_adaptive_allocation(config_path)


@pytest.mark.parametrize("update_count", [0, -1, None])
def test_phase_c_rejects_invalid_update_counts(tmp_path, update_count):
    import yaml
    from acoustic_masking.adaptive import validate_adaptive_config

    config_path, _, _ = _write_synthetic_adaptive_artifacts(tmp_path)
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    cfg["training_budget"]["update_count"] = update_count
    config_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises((ValueError, TypeError)):
        validate_adaptive_config(config_path)


def test_phase_c_rejects_missing_config_field(tmp_path):
    import yaml
    from acoustic_masking.adaptive import validate_adaptive_config

    config_path, _, _ = _write_synthetic_adaptive_artifacts(tmp_path)
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    del cfg["candidate_bank"]
    config_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing adaptive configuration"):
        validate_adaptive_config(config_path)


def test_phase_c_rejects_direct_dataset_partition_overlap(tmp_path):
    from acoustic_masking.adaptive import validate_dataset

    path = tmp_path / "overlap.npz"
    np.savez(
        path,
        waveforms=np.zeros((26, 11025), dtype=np.float32),
        labels=np.arange(26, dtype=np.int32),
        train_idx=np.arange(18, dtype=np.int32),
        val_idx=np.arange(18, dtype=np.int32),
        test_idx=np.arange(18, 26, dtype=np.int32),
    )
    with pytest.raises(ValueError, match="[Oo]verlap"):
        validate_dataset(path)


def test_phase_d_k0_matches_existing_mix_reference():
    from acoustic_masking.adaptive import mix_adaptive_batch
    from acoustic_masking.audio import carrier_windows, mix, normalize_source

    rng = np.random.default_rng(123)
    x = rng.normal(0, 0.01, size=(3, 11025)).astype(np.float32)
    source = rng.normal(0, 0.004, size=11025 * 8).astype(np.float32)
    starts = np.array([0, 100, 200], dtype=np.int64)
    normalized = normalize_source(source, 0.005)
    reference = mix(
        x,
        carrier_windows(normalized, starts),
        residual=None,
        clip=True,
    )
    actual = mix_adaptive_batch(
        x,
        source,
        0.005,
        starts,
        residual=None,
        clip_mixtures=True,
    )
    assert actual.dtype == np.float32
    assert actual.shape == (3, 11025)
    assert np.all(np.isfinite(actual))
    assert np.array_equal(actual, reference)


def test_phase_d_k1_matches_existing_phase_reference():
    from acoustic_masking.adaptive import mix_adaptive_batch
    from acoustic_masking.audio import (
        carrier_windows,
        mix,
        normalize_source,
        phase_shift_batch,
    )

    rng = np.random.default_rng(321)
    x = rng.normal(0, 0.01, size=(4, 11025)).astype(np.float32)
    source = rng.normal(0, 0.004, size=11025 * 8).astype(np.float32)
    residual = rng.normal(0, 0.001, size=11025).astype(np.float32)
    starts = np.array([0, 100, 200, 300], dtype=np.int64)
    phases = np.array([0, 100, 200, 300], dtype=np.int64)
    normalized = normalize_source(source, 0.010)
    shifted = phase_shift_batch(residual, phases) * 0.75 * 0.90
    reference = mix(
        x,
        carrier_windows(normalized, starts),
        shifted,
        clip=True,
    )
    actual = mix_adaptive_batch(
        x,
        source,
        0.010,
        starts,
        residual=residual,
        phases=phases,
        residual_gain=0.75,
        playback_scale=0.90,
        clip_mixtures=True,
    )
    assert actual.dtype == np.float32
    assert np.array_equal(actual, reference)


def test_phase_d_batches_distinct_masks_with_per_example_gains():
    from acoustic_masking.adaptive import mix_adaptive_batch
    from acoustic_masking.audio import (
        carrier_windows,
        mix,
        normalize_source,
        phase_shift_waveforms_batch,
    )

    rng = np.random.default_rng(98)
    keystrokes = np.zeros((2, 11025), dtype=np.float32)
    source = normalize_source(
        rng.normal(0, 0.01, size=11025 * 4).astype(np.float32),
        0.005,
    )
    residuals = np.zeros((2, 11025), dtype=np.float32)
    residuals[0, 0] = 0.1
    residuals[1, 10] = -0.2
    phases = np.array([1, 7], dtype=np.int64)
    gains = np.array([0.75, 1.25], dtype=np.float32)
    starts = np.array([0, 100], dtype=np.int64)
    expected = mix(
        keystrokes,
        carrier_windows(source, starts),
        phase_shift_waveforms_batch(residuals, phases) * gains[:, None],
        clip=False,
    )
    actual = mix_adaptive_batch(
        keystrokes,
        source,
        0.005,
        starts,
        residual=residuals,
        phases=phases,
        residual_gain=gains,
        clip_mixtures=False,
        carrier_source_is_normalized=True,
    )
    assert np.array_equal(actual, expected)


def test_phase_d_clipping_policy_clips_values_outside_range():
    from acoustic_masking.adaptive import mix_adaptive_batch

    keystrokes = np.full((2, 11025), 1.0, dtype=np.float32)
    carrier = np.ones((11025 * 2,), dtype=np.float32) * 0.2
    clipped = mix_adaptive_batch(
        keystrokes,
        carrier,
        0.005,
        np.array([0, 100], dtype=np.int64),
        clip_mixtures=True,
    )
    assert clipped.dtype == np.float32
    assert np.max(clipped) <= 1.0
    assert np.min(clipped) >= -1.0
    assert np.all(clipped == 1.0)


def test_phase_d_disabling_clipping_preserves_reference_values():
    from acoustic_masking.adaptive import mix_adaptive_batch
    from acoustic_masking.audio import carrier_windows, mix, normalize_source

    keystrokes = np.full((2, 11025), 1.0, dtype=np.float32)
    carrier_source = np.ones((11025 * 2,), dtype=np.float32) * 0.2
    starts = np.array([0, 100], dtype=np.int64)
    normalized = normalize_source(carrier_source, 0.005)
    reference = mix(
        keystrokes,
        carrier_windows(normalized, starts),
        residual=None,
        clip=False,
    )
    actual = mix_adaptive_batch(
        keystrokes,
        carrier_source,
        0.005,
        starts,
        clip_mixtures=False,
    )
    assert np.any(actual > 1.0)
    assert np.array_equal(actual, reference)


def test_phase_d_real_pipeline_validation_and_smoke(tmp_path):
    from acoustic_masking.adaptive import (
        validate_adaptive_pipeline,
        run_adaptive_pipeline_smoke,
    )

    import yaml

    smoke_path = tmp_path / "smoke.yaml"
    cfg = yaml.safe_load(open("configs/adaptive_smoke.yaml", "r", encoding="utf-8"))
    smoke_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    result = validate_adaptive_pipeline(smoke_path)
    assert result["dataset"]["waveforms"].dtype == np.float32
    assert len(result["candidate_waveforms"]) == 32
    assert set(result["carrier_splits"]) == {"rain", "fan", "wind"}

    smoke = run_adaptive_pipeline_smoke(smoke_path)
    assert smoke["mixed_shape"] == (4, 11025)
    assert smoke["mixed_dtype"] == "float32"
    assert smoke["feature_shape"] == (4, 64, 50, 1)
    assert smoke["classifier_output_shape"] == (4, 26)
    assert len(smoke["original_labels"]) == 4
    assert smoke["model_trainable"] is False
    assert smoke["probability_sum_tolerance"] < 1e-5


def test_phase_d_synthetic_tensor_contract_with_local_labels():
    pytest.importorskip("tensorflow")
    import tensorflow as tf
    from acoustic_masking.models import build_cnn
    from acoustic_masking.preprocessing import LogMel
    from acoustic_masking.adaptive import mix_adaptive_batch

    rng = np.random.default_rng(777)
    keystrokes = rng.normal(0, 0.01, size=(4, 11025)).astype(np.float32)
    carrier = rng.normal(0, 0.004, size=11025 * 2).astype(np.float32)
    residual = rng.normal(0, 0.001, size=11025).astype(np.float32)
    labels = np.arange(4, dtype=np.int32)
    mixed = mix_adaptive_batch(
        keystrokes,
        carrier,
        0.005,
        np.array([0, 100, 200, 300], dtype=np.int64),
        residual=residual,
        phases=np.array([0, 10, 20, 30], dtype=np.int64),
        residual_gain=1.0,
        playback_scale=0.90,
        clip_mixtures=True,
    )
    features = LogMel()(tf.convert_to_tensor(mixed, tf.float32))
    model = build_cnn()
    model.trainable = False
    output = model(features, training=False).numpy()
    assert mixed.shape == (4, 11025) and mixed.dtype == np.float32
    assert features.shape == (4, 64, 50, 1)
    assert output.shape == (4, 26)
    assert labels.tolist() == [0, 1, 2, 3]
    assert np.isfinite(mixed).all()
    assert np.isfinite(features.numpy()).all()
    assert np.isfinite(output).all()


def test_phase_e_classifier_weights_and_history_equivalence():
    from acoustic_masking.adaptive import (
        verify_restored_classifier,
        compare_restored_classifier_to_history,
    )

    weights = verify_restored_classifier(
        "artifacts/models/keystroke_cnn.keras"
    )
    assert weights["weight_count"] == 26
    assert weights["all_weights_finite"] is True
    assert weights["input_shape"] == [None, 64, 50, 1]
    assert weights["output_shape"] == [None, 26]
    assert weights["trainable"] is False

    history = compare_restored_classifier_to_history(
        "artifacts/models/keystroke_dataset.npz",
        "artifacts/models/keystroke_cnn.keras",
        "artifacts/results/stronger_model/clean/clean_predictions.csv",
    )
    assert history["test_examples"] == 488
    assert history["ground_truth_mismatches"] == 0
    assert history["historical_prediction_mismatches"] == 0
    # Float32 inference can differ slightly across CPU kernels and Keras versions.
    assert history["max_confidence_difference"] <= 1e-6


def test_phase_e_fixed_budget_accounting():
    from acoustic_masking.adaptive import verify_fixed_budget
    import hashlib

    model = "artifacts/models/keystroke_cnn.keras"
    result = verify_fixed_budget(
        "configs/adaptive_attack.yaml",
        actual_update_count=7200,
        actual_example_presentations=227500,
        actual_checkpoint="artifacts/results/adaptive/test/checkpoint.keras",
        starting_model_sha256=hashlib.sha256(
            open(model, "rb").read()
        ).hexdigest(),
    )
    assert result["budget_unit"] == "epochs"
    assert result["epoch_count"] == 100
    assert result["training_examples_per_epoch"] == 2275
    assert result["steps_per_epoch"] == 72
    assert result["configured_update_count"] == 7200
    assert result["actual_update_count"] == 7200
    assert result["configured_batch_size"] == 32
    assert result["expected_example_presentations"] == 227500
    assert result["actual_example_presentations"] == 227500

    with pytest.raises(ValueError, match="differs from configured"):
        verify_fixed_budget(
            "configs/adaptive_attack.yaml",
            actual_update_count=7199,
            actual_example_presentations=227468,
            actual_checkpoint="checkpoint.keras",
            starting_model_sha256=result["starting_model_sha256"],
        )

    with pytest.raises(ValueError, match="differ from fixed-budget"):
        verify_fixed_budget(
            "configs/adaptive_attack.yaml",
            actual_update_count=7200,
            actual_example_presentations=227499,
            actual_checkpoint="checkpoint.keras",
            starting_model_sha256=result["starting_model_sha256"],
        )


def test_phase_e_synthetic_fixed_budget_runner(tmp_path, monkeypatch):
    from pathlib import Path

    import acoustic_masking.adaptive as adaptive
    import acoustic_masking.data as data_module
    import acoustic_masking.models as model_module
    import json
    import yaml

    config_path, allocation_path, subsets_path = (
        _write_synthetic_adaptive_artifacts(tmp_path)
    )
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    waveforms = np.zeros((8, 11025), dtype=np.float32)
    waveforms[:, 300:800] = 0.02
    labels = np.arange(8, dtype=np.int32)
    dataset_path = tmp_path / "synthetic_dataset.npz"
    np.savez(
        dataset_path,
        waveforms=waveforms,
        labels=labels,
        train_idx=np.array([0, 1, 2, 3], dtype=np.int32),
        val_idx=np.array([4, 5], dtype=np.int32),
        test_idx=np.array([6, 7], dtype=np.int32),
    )
    model_path = tmp_path / "original.keras"
    model_path.write_bytes(b"synthetic frozen model")
    carrier_path = tmp_path / "rain.wav"
    carrier_path.write_bytes(b"synthetic carrier identity")
    config.update({
        "starting_model": str(model_path),
        "dataset": str(dataset_path),
        "candidate_eligibility_policy": "defense_owner_confirmed_effectiveness",
        "training_budget": {
            "model_initialization": "restore_original_saved_weights",
            "budget_unit": "epochs",
            "epoch_count": 1,
            "fixed_total_training_examples": True,
            "preliminary": False,
            "drop_remainder": False,
            "batch_size": 3,
            "optimizer": "adam",
            "learning_rate": 0.001,
            "checkpoint": "best_val_loss",
        },
        "carriers": {"rain": str(carrier_path)},
        "carrier_config": {
            "rain": {"carrier_rms": 0.005, "residual_gain": 1.0},
        },
        "carrier_sampling": {
            "distribution": "uniform",
            "training_source_split": "train",
            "validation_source_split": "val",
            "evaluation_source_split": "test",
            "playback_scale": 0.90,
            "clip_mixtures": True,
        },
        "evaluation": {
            "seed": 12,
            "nominal_dataset_split": "test",
            "dataset_split_role": "historical_development_evaluation",
        },
        "allow_unqualified": False,
        "output_dir": str(tmp_path / "runs"),
        "keystroke_splits": {
            "training": "train",
            "validation": "val",
            "evaluation": "test",
        },
    })
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    allocation = json.loads(allocation_path.read_text(encoding="utf-8"))
    training = allocation["training_eligible_ids"]
    reserved = allocation["reserved_ids"]
    allocation.update({
        "eligibility_policy": "defense_owner_confirmed_effectiveness",
        "experiment_eligible": True,
        "formal_admission_status": "not_independently_verified",
        "effectiveness_screen": {
            "status": "confirmed_by_defense_owner",
            "residual_gains": {"rain": 1.0},
            "playback_scale": 0.90,
        },
    })
    subsets = {
        "allocation_seed": 42,
        "subsets": {
            "0": [],
            "1": training[:1],
            "4": training[:4],
            "8": training[:8],
            "16": training[:16],
        },
    }

    def fake_load_allocation(_):
        return config, allocation, subsets

    class FakeModel:
        def __init__(self):
            self.weights = [np.array([0.0], dtype=np.float32)]

        def compile(self, **kwargs):
            self.compile_options = kwargs

        def set_weights(self, weights):
            self.weights = [np.asarray(weight).copy() for weight in weights]

        def get_weights(self):
            return self.weights

        def train_on_batch(self, features, batch_labels):
            return 1.0

        def save_weights(self, path):
            Path(path).write_bytes(b"synthetic checkpoint")

        def __call__(self, features, training=False):
            import tensorflow as tf

            return tf.ones((int(features.shape[0]), 26), dtype=tf.float32) / 26.0

    monkeypatch.setattr(adaptive, "load_adaptive_allocation", fake_load_allocation)
    monkeypatch.setattr(
        adaptive,
        "verify_phase_e_data_separation",
        lambda _: {"dataset_partition_sizes": {"train": 4, "val": 2, "test": 2}},
    )
    monkeypatch.setattr(model_module, "load_frozen", lambda _: FakeModel())
    monkeypatch.setattr(model_module, "build_cnn", FakeModel)
    source = np.sin(np.linspace(0, 25, 11025 * 4)).astype(np.float32)
    carrier_partitions = {
        "rain": {name: source.copy() for name in ("train", "val", "test")}
    }
    monkeypatch.setattr(
        data_module,
        "load_carrier_splits",
        lambda _: carrier_partitions,
    )

    run_dir, run_manifest = adaptive.run_adaptive_experiment(
        config_path,
        "synthetic-run",
    )

    assert run_manifest["status"] == "complete"
    assert set(run_manifest["actual_budget_by_k"]) == {"0", "1", "4", "8", "16"}
    assert all(
        item["actual_update_count"] == 2
        and item["actual_example_presentations"] == 4
        for item in run_manifest["actual_budget_by_k"].values()
    )
    assert (run_dir / "histories" / "training_history.csv").is_file()
    assert (run_dir / "evaluation" / "evaluation_predictions.csv").is_file()
    assert (run_dir / "evaluation" / "paired_frozen_comparison.csv").is_file()
    assert (run_dir / "evaluation" / "accuracy_vs_k.png").is_file()
    predictions = __import__("pandas").read_csv(
        run_dir / "evaluation" / "evaluation_predictions.csv"
    )
    reserved_predictions = predictions[
        predictions["seen_or_unseen"] == "unseen"
    ]
    assert set(reserved_predictions["mask_id"]) == set(reserved)
    assert predictions[
        (predictions["K"] == 0) & (predictions["condition"] == "seen_masks")
    ].empty


def test_phase_e_data_separation():
    from acoustic_masking.adaptive import verify_phase_e_data_separation

    result = verify_phase_e_data_separation("configs/adaptive_smoke.yaml")
    assert result["dataset_partition_sizes"] == {
        "train": 2275,
        "val": 487,
        "test": 488,
    }
    assert len(result["reserved_mask_ids"]) == 8
    assert result["training_mask_count"] == 24


def test_phase_e_run_manifest_refuses_overwrite(tmp_path):
    from acoustic_masking.adaptive import create_phase_e_run_manifest

    config_path, _, _ = _write_synthetic_adaptive_artifacts(tmp_path)
    cfg = json.loads(json.dumps(
        __import__("yaml").safe_load(config_path.read_text(encoding="utf-8"))
    ))
    # Use the real dataset and model for provenance, but keep output in tmp_path.
    cfg["dataset"] = "artifacts/models/keystroke_dataset.npz"
    cfg["starting_model"] = "artifacts/models/keystroke_cnn.keras"
    cfg["allocation_manifest"] = str(tmp_path / "bank_split_manifest.json")
    cfg["k_subsets_manifest"] = str(tmp_path / "k_subsets.json")
    cfg["output_dir"] = str(tmp_path / "runs")
    config_path.write_text(
        __import__("yaml").safe_dump(cfg),
        encoding="utf-8",
    )
    destination, manifest = create_phase_e_run_manifest(
        config_path,
        "k1_seed42",
        metadata={"K": 1, "training_seed": 42},
    )
    assert (destination / "run_manifest.json").is_file()
    assert (destination / "config.yaml").is_file()
    assert (destination / "environment.json").is_file()
    assert manifest["dataset"]["sha256"].startswith("ca37915")
    assert manifest["starting_model"]["sha256"].startswith("42e7cfc")
    before = (destination / "run_manifest.json").read_text(encoding="utf-8")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        create_phase_e_run_manifest(config_path, "k1_seed42")
    assert (destination / "run_manifest.json").read_text(encoding="utf-8") == before


def test_adaptive_reporting_handles_k0_seen_mask_unavailable(tmp_path):
    from acoustic_masking.adaptive import save_adaptive_report

    predictions = __import__("pandas").DataFrame([
        {"K": 0, "carrier": "rain", "condition": "carrier_only",
         "true_label": 0, "predicted_label": 0, "correct": True,
         "seen_or_unseen": "carrier_only"},
        {"K": 1, "carrier": "rain", "condition": "seen",
         "true_label": 0, "predicted_label": 0, "correct": True,
         "seen_or_unseen": "seen", "mask_id": "zero_101"},
        {"K": 1, "carrier": "rain", "condition": "reserved",
         "true_label": 1, "predicted_label": 0, "correct": False,
         "seen_or_unseen": "unseen", "mask_id": "zero_1106"},
    ])
    output = tmp_path / "report"
    paths = save_adaptive_report(predictions, output)
    seen = __import__("pandas").read_csv(paths["seen_unseen_accuracy"])
    k0_seen = seen[
        (seen.K == 0) & (seen.seen_or_unseen == "seen")
    ]
    assert len(k0_seen) == 1
    assert k0_seen.iloc[0].n_examples == 0
    assert np.isnan(k0_seen.iloc[0].accuracy)
    assert not k0_seen.iloc[0].available
    assert set(__import__("pandas").read_csv(paths["accuracy_by_k_mask"]).columns) >= {
        "K", "carrier", "condition", "mask_id",
        "n_examples", "n_correct", "accuracy",
    }
    assert set([
        "K", "condition", "n_examples", "n_correct", "accuracy"
    ]).issubset(__import__("pandas").read_csv(paths["summary"]).columns)


def test_adaptive_reporting_plot(tmp_path):
    from acoustic_masking.figures import plot_accuracy_vs_k

    csv_path = tmp_path / "seen_unseen.csv"
    __import__("pandas").DataFrame([
        {"K": 0, "seen_or_unseen": "carrier_only",
         "n_examples": 488, "n_correct": 400, "accuracy": 400 / 488},
        {"K": 1, "seen_or_unseen": "seen",
         "n_examples": 488, "n_correct": 300, "accuracy": 300 / 488},
        {"K": 1, "seen_or_unseen": "unseen",
         "n_examples": 488, "n_correct": 250, "accuracy": 250 / 488},
    ]).to_csv(csv_path, index=False)
    figure = tmp_path / "accuracy_vs_k.png"
    plot_accuracy_vs_k(csv_path, figure)
    assert figure.is_file() and figure.stat().st_size > 0


def test_qualification_artifact_validation(tmp_path):
    from acoustic_masking.adaptive import validate_qualification_artifact

    waveforms, manifest = _candidate_data(count=32)
    bank, manifest_path = _write_candidate_artifacts(tmp_path, waveforms, manifest)
    admitted = {
        name: 1.0
        for name in list(waveforms)[:24]
    }
    selection = {
        "candidate_bank_sha256": hashlib.sha256(bank.read_bytes()).hexdigest(),
        "bank_sha256": "a" * 64,
        "passing_scales": admitted,
        "rejected_for_similarity": {},
        "bank_waveforms_with_scale_already_applied": admitted,
        "accuracy_tolerance_pp_per_carrier": 2.0,
        "paired_setup": {
            "playback_scale": 0.90,
            "carrier_config": {
                "rain": {"carrier_rms": 0.005, "residual_gain": 1.0},
            },
        },
    }
    selection_path = tmp_path / "selection.json"
    selection_path.write_text(json.dumps(selection), encoding="utf-8")
    result = validate_qualification_artifact(
        selection_path,
        bank,
        manifest_path,
    )
    assert result["qualified_mask_count"] == 24
    assert set(result["qualified_mask_ids"]).issubset(waveforms)

    selection["candidate_bank_sha256"] = "0" * 64
    selection_path.write_text(json.dumps(selection), encoding="utf-8")
    with pytest.raises(ValueError, match="candidate-bank hash mismatch"):
        validate_qualification_artifact(selection_path, bank, manifest_path)


def test_freeze_owner_confirmed_allocation_without_replacing_provisional(tmp_path):
    import yaml
    from acoustic_masking.adaptive import (
        create_bank_split,
        freeze_effectiveness_approved_allocation,
        load_adaptive_allocation,
    )

    config_path, _, _ = _write_synthetic_adaptive_artifacts(tmp_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    bank_path = config["candidate_bank"]
    candidate_manifest_path = config["candidate_manifest"]
    provisional_dir = tmp_path / "provisional"
    create_bank_split(
        bank_path,
        candidate_manifest_path,
        provisional_dir,
        seed=42,
        allow_unqualified=True,
    )
    provisional_allocation_path = provisional_dir / "bank_split_manifest.json"
    provisional_subsets_path = provisional_dir / "k_subsets.json"
    original_allocation = provisional_allocation_path.read_bytes()
    original_subsets = provisional_subsets_path.read_bytes()

    config["candidate_eligibility_policy"] = (
        "defense_owner_confirmed_effectiveness"
    )
    config["allow_unqualified"] = False
    config["allocation_manifest"] = str(tmp_path / "approved_v2.json")
    config["k_subsets_manifest"] = str(tmp_path / "subsets_v2.json")
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    allocation, subsets = freeze_effectiveness_approved_allocation(
        config_path,
        provisional_allocation_path,
        provisional_subsets_path,
    )
    assert provisional_allocation_path.read_bytes() == original_allocation
    assert provisional_subsets_path.read_bytes() == original_subsets
    assert allocation["schema_version"] == 2
    assert allocation["qualification_status"] == "unverified_candidate"
    assert allocation["formal_admission_status"] == "not_independently_verified"
    assert allocation["formal_loudness_and_diversity_criteria_verified"] is False
    assert allocation["experiment_eligible"] is True
    assert allocation["experiment_ready"] is False
    assert allocation["effectiveness_screen"]["status"] == (
        "confirmed_by_defense_owner"
    )
    assert allocation["effectiveness_screen"]["additional_admission_scale_applied"] is False
    assert len(allocation["training_eligible_ids"]) == 24
    assert len(allocation["reserved_ids"]) == 8
    assert len(subsets["subsets"]["16"]) == 16
    loaded_config, loaded_allocation, loaded_subsets = load_adaptive_allocation(
        config_path
    )
    assert loaded_config["allow_unqualified"] is False
    assert loaded_allocation["allocation_id"] == allocation["allocation_id"]
    assert loaded_subsets["subsets"] == subsets["subsets"]
    with pytest.raises(FileExistsError, match="Refusing to replace"):
        freeze_effectiveness_approved_allocation(
            config_path,
            provisional_allocation_path,
            provisional_subsets_path,
        )


def test_formal_admission_policy_still_requires_selection_artifact(tmp_path):
    from pathlib import Path
    import yaml
    from acoustic_masking.adaptive import load_adaptive_allocation

    config_path, _, _ = _write_synthetic_adaptive_artifacts(tmp_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["candidate_eligibility_policy"] = "formal_admission"
    config["allow_unqualified"] = False
    config["qualification_artifact"] = str(tmp_path / "missing-selection.json")
    allocation_path = Path(config["allocation_manifest"])
    allocation = json.loads(allocation_path.read_text(encoding="utf-8"))
    allocation["eligibility_policy"] = "formal_admission"
    allocation["qualification_status"] = "formally_admitted"
    allocation["formal_admission_status"] = "verified"
    allocation["allow_unqualified"] = False
    allocation_path.write_text(json.dumps(allocation), encoding="utf-8")
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="Missing qualification artifact"):
        load_adaptive_allocation(config_path)


def test_provisional_allocator_uses_separate_no_overwrite_directory(tmp_path):
    from acoustic_masking.adaptive import prepare_adaptive_allocation

    config_path, allocation_path, subsets_path = (
        _write_synthetic_adaptive_artifacts(tmp_path)
    )
    original_allocation = allocation_path.read_bytes()
    original_subsets = subsets_path.read_bytes()
    output_dir = tmp_path / "separate-smoke-allocation"
    allocation, subsets = prepare_adaptive_allocation(
        config_path,
        allow_unqualified=True,
        output_dir=output_dir,
    )
    assert len(allocation["training_eligible_ids"]) == 24
    assert len(subsets["16"]) == 16
    assert allocation_path.read_bytes() == original_allocation
    assert subsets_path.read_bytes() == original_subsets
    with pytest.raises(FileExistsError, match="Refusing to replace"):
        prepare_adaptive_allocation(
            config_path,
            allow_unqualified=True,
            output_dir=output_dir,
        )


def test_reserved_population_and_frozen_pairing_are_consistent():
    import pandas as pd
    from acoustic_masking.adaptive import (
        paired_adaptive_comparison,
        verify_reserved_evaluation_population,
    )

    reserved_ids = [f"reserved_{index}" for index in range(8)]
    rows = []
    for k in (0, 1, 4, 8, 16):
        for mask_id in reserved_ids:
            for model_id, correct in (
                ("frozen_original", True),
                ("adaptive", False),
            ):
                rows.append({
                    "K": k,
                    "carrier": "rain",
                    "condition": "reserved_unseen_masks",
                    "seen_or_unseen": "unseen",
                    "mask_id": mask_id,
                    "sample_id": int(mask_id.split("_")[1]),
                    "repeat": 0,
                    "model_id": model_id,
                    "true_label": 0,
                    "predicted_label": 0 if correct else 1,
                    "correct": correct,
                })
    predictions = pd.DataFrame(rows)
    result = verify_reserved_evaluation_population(
        predictions,
        reserved_ids,
    )
    assert result["k_values"] == [0, 1, 4, 8, 16]
    paired = paired_adaptive_comparison(predictions)
    assert len(paired) == 5 * 8
    assert set(paired["n_pairs"]) == {1}
    assert set(paired["accuracy_difference"]) == {-1.0}
    incomplete = predictions.drop(
        predictions.index[
            (predictions.K == 16)
            & (predictions.mask_id == reserved_ids[0])
            & (predictions.model_id == "adaptive")
        ][0]
    )
    with pytest.raises(ValueError, match="do not cover the same paired inputs"):
        paired_adaptive_comparison(incomplete)

    invalid = predictions.copy()
    invalid.loc[
        (invalid.K == 16) & (invalid.mask_id == reserved_ids[0]),
        "mask_id",
    ] = "not_reserved"
    with pytest.raises(ValueError, match="Reserved mask population differs"):
        verify_reserved_evaluation_population(invalid, reserved_ids)
