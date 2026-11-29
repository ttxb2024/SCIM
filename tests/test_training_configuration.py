from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest
import torch
import yaml

from scim.datasets import PairDataset, VariableAnchorGroupBatchSampler
from scim.dti_training import train_warm_restarts
from scim.training import _accumulation_window, _scheduler, train
from test_dti_restarts import fixture


ROOT = Path(__file__).resolve().parents[1]


def test_all_twenty_bindingdb_configs_use_fixed_restarts():
    settings = {
        "warm_start": (1.25e-4, 1., 0., "cosine", "fixed_restart_warm_v1"),
        "drug_cold_start": (3e-4, 1., .3, "linear", "fixed_restart_dti_v1"),
        "protein_cold_start": (1.25e-4, 0., 1., "linear", "fixed_restart_dti_v1"),
        "blind_start": (7.5e-5, 1., .3, "linear", "fixed_restart_dti_v1"),
    }
    for setting, (lr, align, rank, schedule, protocol) in settings.items():
        recipes = []
        for fold in range(5):
            config = yaml.safe_load((ROOT / f"configs/train/bindingdb/{setting}/fold{fold}.yaml").read_text())
            assert config["training_protocol"] == protocol
            assert config["restarts"] == {"seeds": [1, 2, 3], "tie_break": "smaller_seed"}
            assert config["selection"] == {"split": "validation", "head": "interaction", "metric": "auroc_plus_aupr"}
            assert config["paths"]["valid_csv"].endswith("/valid.csv")
            assert config["optimization"]["learning_rate"] == lr
            assert config["optimization"]["schedule"] == schedule
            assert config["objective"]["alignment_weight"] == align
            assert config["objective"]["ranking_weight"] == rank
            assert config["model"]["residue_access"]["budget"] == .1
            assert not any(Path(path).is_absolute() for path in config["paths"].values() if isinstance(path, str))
            recipes.append({key: config[key] for key in ("model", "objective", "optimization", "runtime", "restarts")})
        assert all(recipe == recipes[0] for recipe in recipes)


def test_screening_config_uses_validation_only_and_complete_groups():
    config = yaml.safe_load((ROOT / "configs/train/virtual_screening.yaml").read_text())
    assert config["selection"] == {"split": "validation", "head": "interaction", "metric": "mean_auroc", "tie_break_metric": "mean_aupr"}
    assert config["paths"]["valid_csv"] == "data/virtual_screening/validation/dekois.csv"
    assert config["optimization"]["group_complete_anchors"]
    assert config["optimization"]["sam_rho"] == .03
    assert config["optimization"]["accumulation_policy"] == "reference_fixed_epoch"
    assert "diagnostics" not in config
    assert config["model"]["residue_access"]["budget"] == .1


def test_variable_group_sampler_covers_complete_groups(tmp_path):
    rows = [dict(pair_id=f"{group}-{index}", anchor_pair_id=f"g{group}", protein_sequence=f"p{group}", ligand_smiles=f"l{group}-{index}", label=int(index == 0))
            for group, size in enumerate((2, 4, 6, 3)) for index in range(size)]
    path = tmp_path / "pairs.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    data = PairDataset(path)
    sampler = VariableAnchorGroupBatchSampler(data, batch_size=8, seed=2)
    for epoch in (1, 2):
        sampler.set_epoch(epoch)
        seen = []
        for batch in sampler:
            assert len(batch) <= 8
            anchors = {rows[index]["anchor_pair_id"] for index in batch}
            for anchor in anchors:
                expected = {index for index, row in enumerate(rows) if row["anchor_pair_id"] == anchor}
                assert expected <= set(batch)
            seen.extend(batch)
        assert sorted(seen) == list(range(len(rows)))


def test_cosine_schedule_and_grouped_tail_boundary():
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))], lr=1.5e-5)
    config = dict(max_epochs=14, schedule_horizon_epochs=12, warmup_epochs=2,
                  learning_rate=1.5e-5, end_learning_rate=3e-6)
    schedule = _scheduler(optimizer, 14 * 10, config).lr_lambdas[0]
    assert schedule(20) == 1.
    assert abs(schedule(120) * 1.5e-5 - 3e-6) < 1e-15
    for count in (4, 5, 6):
        positions = [step for step in range(1, count + 1) if _accumulation_window(step, 5, 4)[1]]
        assert positions == ([4] if count == 4 else [4, 5])


def warm_fixture(tmp_path):
    config = fixture(tmp_path)
    config["training_protocol"] = "fixed_restart_warm_v1"
    config["optimization"]["schedule"] = "cosine"
    config["objective"]["ranking_weight"] = 0.
    config["runtime"]["preserve_reference_random_stream"] = False
    return config


def test_warm_wrapper_keeps_native_single_seed_parameters(tmp_path):
    config = warm_fixture(tmp_path)
    path = tmp_path / "warm.yaml"
    path.write_text(yaml.safe_dump(config))
    train(path)
    selected = json.loads((tmp_path / "runs/selection.json").read_text())
    assert selected["restart_seeds"] == [1, 2, 3]
    assert selected["seed"] == min(selected["restart_results"], key=lambda item: (-item["score"], item["seed"]))["seed"]
    assert not (tmp_path / "not_read.csv").exists()
    baseline = deepcopy(config)
    baseline.pop("training_protocol")
    baseline.pop("restarts")
    baseline["seed"] = 1
    baseline["paths"]["output_dir"] = "single"
    path.write_text(yaml.safe_dump(baseline))
    train(path)
    expected = torch.load(tmp_path / "single/last.pt", weights_only=False)
    actual = torch.load(tmp_path / "runs/seed1/last.pt", weights_only=False)
    assert actual["history"] == expected["history"]
    assert all(torch.equal(tensor, expected["state_dict"][name]) for name, tensor in actual["state_dict"].items())
    with pytest.raises(FileExistsError):
        train_warm_restarts(config, tmp_path)
    config["runtime"]["resume"] = True
    before = hashlib.sha256((tmp_path / "runs/best.pt").read_bytes()).hexdigest()
    train_warm_restarts(config, tmp_path)
    assert before == hashlib.sha256((tmp_path / "runs/best.pt").read_bytes()).hexdigest()


def test_warm_validation_and_schedule_guards(tmp_path):
    config = warm_fixture(tmp_path)
    config["optimization"]["schedule"] = "linear"
    with pytest.raises(ValueError, match="cosine"):
        train_warm_restarts(config, tmp_path)
    config["optimization"]["schedule"] = "cosine"
    config["paths"]["valid_csv"] = config["paths"]["test_csv"]
    with pytest.raises(ValueError, match="validation table"):
        train_warm_restarts(config, tmp_path)
