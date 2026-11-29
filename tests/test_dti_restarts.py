from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest
import torch
import torch.nn.functional as F
import yaml

from scim.checkpoint import load_checkpoint
from scim.dti_training import _loss, _linear_scheduler, _training_positives, train_restarts
from scim.feature_store import TokenFeatureStore
from scim.model.scim import SCIM
from scim.objectives import build_alignment_valid_mask, pairwise_ranking_loss
from scim.training import train
from test_scim import tiny_config


ROOT = Path(__file__).resolve().parents[1]


def fixture(tmp_path):
    torch.set_num_threads(2)
    torch.manual_seed(17)
    (tmp_path / "pyproject.toml").write_text("[project]\nname='fixture'\n")
    cache = tmp_path / "features"
    cache.mkdir()
    proteins = ["AAAA", "CCCC", "DDDD"]
    ligands = ["CC", "CO", "CN", "CCC"]
    for side, texts, length, dim in (("protein", proteins, 6, 24), ("ligand", ligands, 3, 12)):
        torch.save(dict(output_dim=dim, token_embeddings=[torch.randn(length, dim) for _ in texts],
            attention_masks=[torch.ones(length) for _ in texts], special_tokens_masks=[torch.zeros(length) for _ in texts]),
            cache / f"{side}_scim_tokens.pt")
        pd.DataFrame({f"{side}_key": [TokenFeatureStore.key(t) for t in texts],
            "feature_row": range(len(texts))}).to_csv(cache / f"{side}_scim_tokens_index.csv", index=False)
    rows = [dict(pair_id=f"p{i}_{j}", protein_id=f"p{i}", ligand_id=f"d{j}",
        protein_sequence=p, ligand_smiles=d, label=int(j % 2 == 0))
        for i, p in enumerate(proteins) for j, d in enumerate(ligands)]
    pd.DataFrame(rows[:7]).to_csv(tmp_path / "train.csv", index=False)
    pd.DataFrame(rows[7:11]).to_csv(tmp_path / "valid.csv", index=False)
    run = asdict(tiny_config())
    run["model"]["dropout"] = .1
    run["objective"].update(alignment_weight=1., ranking_weight=.3, ranking_mode="pairwise")
    run.update(training_protocol="fixed_restart_dti_v1", restarts=dict(seeds=[1, 2, 3], tie_break="smaller_seed"),
        virtual_screening=False, paths=dict(train_csv="train.csv", valid_csv="valid.csv", test_csv="not_read.csv",
            feature_dirs=["features"], output_dir="runs"),
        optimization=dict(learning_rate=.001, weight_decay=.05, batch_size=3, validation_batch_size=4,
            gradient_accumulation_steps=2, max_epochs=2, patience=20, warmup_ratio=.06,
            end_learning_rate=1e-6, schedule="linear", grad_scaler_initial_scale=4096., normalize_partial_accumulation=True),
        selection=dict(split="validation", head="interaction", metric="auroc_plus_aupr"),
        runtime=dict(device="cpu", num_workers=0, torch_num_threads=2, preserve_reference_random_stream=True))
    return run




def test_loss_matches_explicit_reference_and_protein_not_pair_groups():
    torch.manual_seed(29)
    cfg = tiny_config()
    cfg.objective.ranking_weight = .3
    model = SCIM(cfg).eval()
    output = model(torch.randn(4, 8, 24), torch.ones(4, 8, dtype=torch.long),
                   torch.randn(4, 4, 12), torch.ones(4, 4, dtype=torch.long))
    batch = dict(labels=torch.tensor([1, 0, 1, 0]), protein_ids=["b", "b", "a", "a"])
    valid = torch.ones(4, 4, dtype=torch.bool)
    actual = _loss(model, output, batch, valid.clone())
    scores = output.interaction_logits.float()[:, 1] - output.interaction_logits.float()[:, 0]
    groups = [F.softplus(.1 - scores[p] + scores[n]) for p, n in ((2, 3), (0, 1))]
    torch.testing.assert_close(actual.ranking, torch.stack(groups).mean(), rtol=0, atol=0)
    torch.testing.assert_close(actual.total, actual.interaction + actual.alignment + .3 * actual.ranking, rtol=0, atol=0)
    assert pairwise_ranking_loss(scores, batch["labels"], ["1", "2", "3", "4"], .1) == 0
    cfg.objective.alignment_weight = 0.
    without = _loss(model, output, batch, valid)
    torch.testing.assert_close(without.total, without.interaction + .3 * without.ranking)


def test_positive_exclusion_uses_only_supplied_training_labels():
    index = _training_positives([dict(protein_sequence="A", ligand_smiles="C", label=1),
        dict(protein_sequence="B", ligand_smiles="N", label=0)])
    assert index == {"A": {"C"}}
    valid = build_alignment_valid_mask(["A", "B"], ["N", "C"], ["A", "B"], ["N", "C"], index, torch.device("cpu"))
    assert not valid[0, 1]
    with pytest.raises(ValueError, match="Conflicting"):
        _training_positives([dict(protein_sequence="A", ligand_smiles="C", label=y) for y in (0, 1)])


def test_linear_schedule_matches_reference_update_rule():
    parameter = torch.nn.Parameter(torch.ones(1))
    optimizer = torch.optim.AdamW([parameter], lr=3e-4)
    schedule = _linear_scheduler(optimizer, 100, dict(max_epochs=100, learning_rate=3e-4,
        warmup_ratio=.06, end_learning_rate=1e-6))
    scale = schedule.lr_lambdas[0]
    for step in (0, 1, 599):
        assert scale(step) == max(step, 1) / 600
    assert scale(600) == 1.
    assert abs(scale(10000) * 3e-4 - 1e-6) < 1e-15
    assert scale(5300) > (scale(10000) + scale(600)) / 2 - 1e-15


def test_three_restart_smoke_tail_and_native_checkpoint(tmp_path):
    run = fixture(tmp_path)
    config_path = tmp_path / "run.yaml"
    config_path.write_text(yaml.safe_dump(run))
    train(config_path)
    selected = json.loads((tmp_path / "runs/selection.json").read_text())
    assert selected["restart_seeds"] == [1, 2, 3]
    assert selected["selection_data"] == "original_validation"
    expected = min(selected["restart_results"], key=lambda r: (-r["score"], r["seed"]))
    assert selected["seed"] == expected["seed"]
    for seed in (1, 2, 3):
        history = pd.read_csv(tmp_path / f"runs/seed{seed}/history.csv")
        assert history.train_rows.tolist() == [7, 7]
        assert history.updates.tolist() == [2, 4]
        assert set(json.loads((tmp_path / f"runs/seed{seed}/TRAINING_IDENTITY.json").read_text())) >= {"train_sha256", "valid_sha256"}
    payload = torch.load(tmp_path / "runs/best.pt", weights_only=False)
    assert set(payload) == {"format_version", "inference_config", "state_dict"}
    load_checkpoint(tmp_path / "runs/best.pt")
    assert not (tmp_path / "not_read.csv").exists()
    with pytest.raises(FileExistsError):
        train_restarts(run, tmp_path)
    run["runtime"]["resume"] = True
    before = hashlib.sha256((tmp_path / "runs/best.pt").read_bytes()).hexdigest()
    train_restarts(run, tmp_path)
    assert hashlib.sha256((tmp_path / "runs/best.pt").read_bytes()).hexdigest() == before


def test_interrupted_resume_matches_uninterrupted_cpu_updates(tmp_path, monkeypatch):
    import scim.dti_training as module
    run = fixture(tmp_path)
    run["paths"]["output_dir"] = "reference"
    train_restarts(run, tmp_path)
    run["paths"]["output_dir"] = "resumed"
    save = module._save

    def interrupt(path, value):
        save(path, value)
        if path.name == "last.pt" and value["epoch"] == 1:
            raise RuntimeError("simulated interruption")

    monkeypatch.setattr(module, "_save", interrupt)
    with pytest.raises(RuntimeError, match="simulated"):
        train_restarts(run, tmp_path)
    monkeypatch.setattr(module, "_save", save)
    run["runtime"]["resume"] = True
    train_restarts(run, tmp_path)
    for seed in (1, 2, 3):
        expected = torch.load(tmp_path / f"reference/seed{seed}/last.pt", weights_only=False)
        actual = torch.load(tmp_path / f"resumed/seed{seed}/last.pt", weights_only=False)
        assert expected["history"] == actual["history"]
        for name in expected["state_dict"]:
            torch.testing.assert_close(expected["state_dict"][name], actual["state_dict"][name], rtol=0, atol=0)


def test_validation_path_and_selection_guards(tmp_path):
    run = fixture(tmp_path)
    run["selection"]["split"] = "test"
    with pytest.raises(ValueError, match="original-validation"):
        train_restarts(run, tmp_path)
    run["selection"]["split"] = "validation"
    run["paths"]["valid_csv"] = run["paths"]["test_csv"]
    with pytest.raises(ValueError, match="original validation"):
        train_restarts(run, tmp_path)
