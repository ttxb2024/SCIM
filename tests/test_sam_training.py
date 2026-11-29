from copy import deepcopy
import itertools
import json

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

from scim import SCIM
from scim.feature_store import TokenFeatureStore
from scim.metrics import bedroc, tie_averaged_bedroc
from scim.objectives import compute_loss
from scim.optimizers import SAMAdamW
from scim.training import _scheduler, _accumulation_window, train
from scim.initialization import initialize_training_model
from scim.datasets import load_positive_index
from scim.checkpoint import load_checkpoint
from scim.screening import evaluate_screening_frame
from test_scim import tiny_config


def test_group_mean_soft_classification_and_ranking():
    config = tiny_config()
    config.objective.classification_reduction = "group_mean"
    config.objective.classification_label_smoothing = .05
    config.objective.ranking_mode = "listwise"
    config.objective.ranking_temperature = .05
    config.objective.ranking_label_smoothing = .1
    model = SCIM(config).eval()
    output = model(torch.randn(5, 8, 24), torch.ones(5, 8, dtype=torch.long),
                   torch.randn(5, 4, 12), torch.ones(5, 4, dtype=torch.long))
    labels = torch.tensor([1, 0, 1, 0, 0])
    actual = compute_loss(model, output, labels, ranking_group_ids=["a", "a", "b", "b", "b"])
    ce = F.cross_entropy(output.interaction_logits.float(), labels, label_smoothing=.05, reduction="none")
    torch.testing.assert_close(actual.interaction, (ce[:2].mean()+ce[2:].mean())/2)
    scores = output.interaction_logits.float()[:, 1] - output.interaction_logits.float()[:, 0]
    expected = []
    for indices in ([0, 1], [2, 3, 4]):
        logp = F.log_softmax(scores[indices]/.05, dim=0)
        expected.append(-.9*logp[0]-.1*logp[1:].mean())
    torch.testing.assert_close(actual.ranking, torch.stack(expected).mean())


def test_sam_matches_explicit_two_pass_adamw():
    torch.manual_seed(9)
    model = torch.nn.Linear(3, 1)
    reference = deepcopy(model)
    optimizer = SAMAdamW(model.parameters(), rho=.03, lr=1e-3, weight_decay=.05)
    expected_optimizer = torch.optim.AdamW(reference.parameters(), lr=1e-3, weight_decay=.05)
    inputs = [torch.randn(4, 3), torch.randn(2, 3)]
    for module in (model, reference):
        for x in inputs:
            (module(x).square().mean()/2).backward()
        torch.nn.utils.clip_grad_norm_(module.parameters(), 1.)
    params = list(reference.parameters())
    norm = torch.stack([p.grad.float().norm() for p in params]).norm()
    deltas = [p.grad.detach().clone() * (.03/(norm+1e-12)) for p in params]
    with torch.no_grad():
        for p, delta in zip(params, deltas):
            p.add_(delta)
    expected_optimizer.zero_grad(set_to_none=True)
    for x in inputs:
        (reference(x).square().mean()/2).backward()
    with torch.no_grad():
        for p, delta in zip(params, deltas):
            p.sub_(delta)
    torch.nn.utils.clip_grad_norm_(params, 1.)
    expected_optimizer.step()
    def replay():
        for x in inputs:
            (model(x).square().mean()*2048/2).backward()
    optimizer.replay_backward = replay
    optimizer.replay_scale = 2048
    optimizer.step()
    for actual, expected in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(actual, expected)




def test_tie_average_is_exact():
    scores = np.zeros(4)
    values = [bedroc(np.array([int(i in positive) for i in range(4)]), scores)
              for positive in itertools.combinations(range(4), 2)]
    assert abs(tie_averaged_bedroc(np.array([1, 1, 0, 0]), scores)-np.mean(values)) < 1e-12
    labels = np.array([1, 0, 1, 0])
    assert abs(tie_averaged_bedroc(labels, np.array([4., 3., 2., 1.]))-
               bedroc(labels, np.array([4., 3., 2., 1.]))) < 1e-12




def test_reference_initialization_is_reproducible():
    torch.manual_seed(2)
    first = initialize_training_model(tiny_config(), preserve_reference_random_stream=True)
    first_rng = torch.get_rng_state()
    torch.manual_seed(2)
    second = initialize_training_model(tiny_config(), preserve_reference_random_stream=True)
    assert torch.equal(first_rng, torch.get_rng_state())
    assert all(torch.equal(value, second.state_dict()[key]) for key, value in first.state_dict().items())
    assert all(parameter.requires_grad for parameter in first.parameters())


def test_positive_index_accepts_nested_and_flat_formats(tmp_path):
    pairs = {"AAAA": ["CC"]}
    path = tmp_path / "positives.json"
    for payload in (pairs, {"seq_to_positive_smiles": pairs}):
        path.write_text(json.dumps(payload))
        assert load_positive_index(path) == pairs


def test_training_smoke_full_epochs_with_sam(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[project]\nname='fixture'\n")
    cache = tmp_path / "features"
    cache.mkdir()
    for side, texts, dim in (("protein", ["AAAA", "CCCC", "DDDD"], 24),
                             ("ligand", ["CC", "CCC", "CO", "CN", "CCO", "CCN"], 12)):
        length = 5 if side == "protein" else 3
        torch.save({"output_dim": dim,
                    "token_embeddings": [torch.randn(length, dim) for _ in texts],
                    "attention_masks": [torch.ones(length) for _ in texts],
                    "special_tokens_masks": [torch.zeros(length) for _ in texts]},
                   cache / f"{side}_scim_tokens.pt")
        pd.DataFrame({f"{side}_key": [TokenFeatureStore.key(x) for x in texts],
                      "feature_row": range(len(texts))}).to_csv(cache / f"{side}_scim_tokens_index.csv", index=False)
    rows = []
    for i, sequence in enumerate(["AAAA", "CCCC", "DDDD"]):
        for j, smiles in enumerate(["CC", "CCC", "CO", "CN", "CCO", "CCN"][i*2:i*2+2]):
            rows.append({"pair_id": f"p{i}_{j}", "protein_id": f"t{i}", "target_id": f"t{i}",
                         "ligand_id": smiles, "protein_sequence": sequence, "ligand_smiles": smiles,
                         "anchor_pair_id": f"a{i}", "label": 1-j})
    pd.DataFrame(rows).to_csv(tmp_path / "pairs.csv", index=False)
    validation = [dict(row, protein_sequence=["CCCC", "DDDD", "AAAA"][index // 2], protein_id=f"v{index // 2}", target_id=f"v{index // 2}") for index, row in enumerate(rows)]
    pd.DataFrame(validation).to_csv(tmp_path / "validation.csv", index=False)
    (tmp_path / "positive.json").write_text(json.dumps({"seq_to_positive_smiles": {}}))
    from dataclasses import asdict
    config = asdict(tiny_config())
    config["objective"].update(classification_reduction="group_mean", classification_label_smoothing=.05,
                                ranking_mode="listwise", ranking_weight=1., ranking_temperature=.05,
                                ranking_label_smoothing=.1, alignment_normalization="valid_pairs")
    config.update(seed=2, virtual_screening=True,
        paths={"train_csv": "pairs.csv", "valid_csv": "validation.csv", "feature_dirs": ["features"],
               "positive_index": "positive.json", "output_dir": "run"},
        optimization={"learning_rate": 1e-3, "weight_decay": .05, "batch_size": 4,
            "validation_batch_size": 4, "group_complete_anchors": True, "gradient_accumulation_steps": 3,
            "max_epochs": 2, "patience": 3, "sam_rho": .03, "grad_scaler_initial_scale": 2048,
            "reset_scaler_each_epoch": True, "normalize_partial_accumulation": True,
            "audit_parameter_updates": True},
        selection={"head": "interaction", "metric": "mean_auroc", "tie_break_metric": "mean_aupr"},
        runtime={"device": "cpu", "num_workers": 0})
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(config))
    train(path)
    history = pd.read_csv(tmp_path / "run/history.csv")
    assert history.train_rows.tolist() == [6, 6]
    assert history.global_update.tolist() == [1, 2]
    checkpoint = torch.load(tmp_path / "run/best.pt", weights_only=False)
    assert set(checkpoint["inference_config"]["objective"]) == {"interaction_pool_temperature", "alignment_pool_temperature"}
    restored, _ = load_checkpoint(tmp_path / "run/best.pt")
    metrics, predictions = evaluate_screening_frame(restored, pd.DataFrame(rows),
        TokenFeatureStore(cache), torch.device("cpu"), batch_size=4)
    assert len(predictions) == 6
    assert predictions.source_row.tolist() == list(range(6))
    assert metrics["valid_targets"] == 3
