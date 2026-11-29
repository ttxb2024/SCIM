"""Validation-selected fixed-restart DTI training."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml

from .checkpoint import inference_payload, load_checkpoint
from .config import SCIMConfig
from .datasets import PairDataset, FeatureCollator
from .feature_store import TokenFeatureStore
from .initialization import initialize_training_model
from .objectives import LossOutput, alignment_loss, build_alignment_valid_mask, pairwise_ranking_loss


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def _save(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def _rng_state() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def _restore_rng(value: dict) -> None:
    random.setstate(value["python"])
    np.random.set_state(value["numpy"])
    torch.set_rng_state(value["torch"])
    if value["cuda"]:
        torch.cuda.set_rng_state_all(value["cuda"])


def _training_positives(records: list[dict]) -> dict[str, set[str]]:
    labels: dict[tuple[str, str], int] = {}
    positives: dict[str, set[str]] = {}
    for row in records:
        sequence, smiles = str(row["protein_sequence"]), str(row["ligand_smiles"])
        label = int(row["label"])
        if label not in (0, 1):
            raise ValueError("DTI training requires binary observed labels")
        key = (sequence, smiles)
        if key in labels and labels[key] != label:
            raise ValueError("Conflicting labels for an observed training pair")
        labels[key] = label
        if label:
            positives.setdefault(sequence, set()).add(smiles)
        if float(row.get("sample_weight", 1.0)) != 1.0:
            raise ValueError("This DTI protocol uses unweighted observed training rows")
    return positives


def _loss(model, output, batch: dict, valid: torch.Tensor) -> LossOutput:
    cfg = model.config.objective
    logits = output.interaction_logits.float()
    interaction = F.cross_entropy(logits, batch["labels"], reduction="none").mean()
    alignment = alignment_loss(model, output, batch["labels"], valid)
    ranking = pairwise_ranking_loss(
        logits[:, 1] - logits[:, 0], batch["labels"], batch["protein_ids"],
        cfg.ranking_margin, sort_groups=True,
    )
    total = (cfg.interaction_weight * interaction + cfg.alignment_weight * alignment
             + cfg.ranking_weight * ranking)
    return LossOutput(total, interaction, alignment, ranking)


def _linear_scheduler(optimizer, updates: int, optimization: dict):
    horizon = int(optimization["max_epochs"]) * updates
    warmup = max(1, int(horizon * float(optimization.get("warmup_ratio", .06))))
    end_ratio = float(optimization.get("end_learning_rate", 1e-6)) / float(optimization["learning_rate"])

    def factor(step):
        if step < warmup:
            return max(step, 1) / warmup
        progress = min(1., max(0., (step - warmup) / max(1, horizon - warmup)))
        return end_ratio + (1. - end_ratio) * (1. - progress)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def _optimizer(model, optimization: dict):
    decay, no_decay = [], []
    terms = ("bias", "layer_norm", "layernorm", ".norm", "norm.")
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            raise ValueError("The task model must not contain manually frozen parameters")
        (no_decay if any(term in name.lower() for term in terms) else decay).append(parameter)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": float(optimization["weight_decay"])},
         {"params": no_decay, "weight_decay": 0.}],
        lr=float(optimization["learning_rate"]), betas=(.9, .999), eps=1e-8,
    )


def _train_seed(run: dict, root: Path, seed: int, destination: Path) -> dict:
    from .training import _accumulation_window, _move, evaluate

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    runtime, optimization, paths = run.get("runtime", {}), run["optimization"], run["paths"]
    torch.set_num_threads(int(runtime.get("torch_num_threads", 2)))
    device = torch.device(runtime.get("device", "cuda:0"))
    config = SCIMConfig.from_mapping(run)
    store = TokenFeatureStore(root / paths["feature_dirs"][0])
    if (store.protein_dim, store.ligand_dim) != (config.model.protein_feature_dim, config.model.ligand_feature_dim):
        raise ValueError("Cached encoder dimensions do not match the SCIM configuration")
    train_path, valid_path = root / paths["train_csv"], root / paths["valid_csv"]
    if valid_path.resolve() == train_path.resolve():
        raise ValueError("Training and validation must use different input tables")
    if paths.get("test_csv") and valid_path.resolve() == (root / paths["test_csv"]).resolve():
        raise ValueError("Use the original validation table for this training protocol")
    data = {"train": PairDataset(train_path, store), "valid": PairDataset(valid_path, store)}
    positives = _training_positives(data["train"].records)
    collator = FeatureCollator(store)
    workers = int(runtime.get("num_workers", 2))
    options = dict(num_workers=workers, pin_memory=device.type == "cuda", collate_fn=collator)
    if workers:
        options.update(persistent_workers=bool(runtime.get("persistent_workers", True)),
                       prefetch_factor=int(runtime.get("prefetch_factor", 2)))
    train_loader = DataLoader(data["train"], batch_size=int(optimization["batch_size"]), shuffle=True, **options)
    valid_loader = DataLoader(data["valid"], batch_size=int(optimization.get("validation_batch_size", 64)), shuffle=False, **options)
    if not workers:
        for index, loader in enumerate((train_loader, valid_loader)):
            loader.generator = torch.Generator().manual_seed(seed + 700001 + index)
    model = initialize_training_model(
        config, preserve_reference_random_stream=bool(runtime.get("preserve_reference_random_stream", True))
    ).to(device)
    optimizer = _optimizer(model, optimization)
    accumulation = int(optimization.get("gradient_accumulation_steps", 2))
    scheduler = _linear_scheduler(optimizer, math.ceil(len(train_loader) / accumulation), optimization)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda",
        init_scale=float(optimization.get("grad_scaler_initial_scale", 4096.)))
    destination.mkdir(parents=True, exist_ok=True)
    identity = dict(seed=seed, model=asdict(config.model), objective=asdict(config.objective),
        optimization=optimization, runtime={k: runtime.get(k) for k in
        ("preserve_reference_random_stream", "num_workers", "persistent_workers", "prefetch_factor")},
        train_sha256=_sha(train_path), valid_sha256=_sha(valid_path), selection_data="original_validation")
    best, best_epoch, stale, updates, start = -math.inf, 0, 0, 0, 1
    history = []
    last_path = destination / "last.pt"
    if last_path.exists():
        if not runtime.get("resume", False):
            raise FileExistsError("Use a fresh output directory, or set runtime.resume: true")
        saved = torch.load(last_path, map_location="cpu", weights_only=False)
        if saved["identity"] != identity:
            raise ValueError("Cannot resume changed data, model or training settings")
        complete_path = destination / "COMPLETE.json"
        if complete_path.exists():
            complete = json.loads(complete_path.read_text())
            if complete["checkpoint_sha256"] != _sha(destination / "best.pt"):
                raise ValueError("Completed restart checkpoint was changed")
            return json.loads((destination / "selection.json").read_text())
        model.load_state_dict(saved["state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        history, best, best_epoch, stale, updates = (
            saved["history"], saved["best"], saved["best_epoch"], saved["stale"], saved["updates"])
        start = saved["epoch"] + 1
        _restore_rng(saved["rng"])
        # Recreated workers must not consume a second base-seed draw from the sampler stream.
        if workers and runtime.get("persistent_workers", True):
            for index, loader in enumerate((train_loader, valid_loader)):
                loader.generator = torch.Generator().manual_seed(seed + 700001 + index)
        del saved
    elif (destination / "best.pt").exists():
        raise FileExistsError("An existing best checkpoint has no matching resumable state")
    _atomic_json(destination / "TRAINING_IDENTITY.json", identity)

    def batch_loss(cpu):
        batch = _move(cpu, device)
        mask = build_alignment_valid_mask(batch["protein_duplicate_keys"], batch["ligand_duplicate_keys"],
            batch["protein_sequences"], batch["ligand_smiles"], positives, device)
        with torch.amp.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            output = model(batch["protein_features"], batch["protein_mask"], batch["ligand_features"], batch["ligand_mask"])
        return _loss(model, output, batch, mask)

    epochs, patience = int(optimization["max_epochs"]), int(optimization["patience"])
    for epoch in range(start, epochs + 1):
        if stale >= patience:
            break
        model.train()
        optimizer.zero_grad(set_to_none=True)
        totals = np.zeros(4)
        rows, overflow = 0, 0
        for step, cpu in enumerate(train_loader, start=1):
            loss = batch_loss(cpu)
            if not torch.isfinite(loss.total):
                raise FloatingPointError("Nonfinite DTI training loss")
            size, should_step = _accumulation_window(step, len(train_loader), accumulation)
            scaler.scale(loss.total / size).backward()
            if should_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= previous_scale:
                    updates += 1
                    scheduler.step()
                else:
                    overflow += 1
                optimizer.zero_grad(set_to_none=True)
            rows += int(cpu["labels"].numel())
            totals += [float(x.detach()) for x in (loss.total, loss.interaction, loss.alignment, loss.ranking)]
        if rows != len(data["train"]):
            raise RuntimeError("A DTI epoch did not traverse every training row")
        metrics, predictions = evaluate(model, valid_loader, device, virtual_screening=False)
        measured = metrics["interaction"]
        score = float(measured["auroc"] + measured["aupr"])
        if not math.isfinite(score):
            raise FloatingPointError("Nonfinite validation metric")
        if score > best:
            best, best_epoch, stale = score, epoch, 0
            _save(destination / "best.pt", inference_payload(model))
            predictions.to_csv(destination / "validation_predictions.csv.gz", index=False)
            _atomic_json(destination / "selection.json", dict(seed=seed, epoch=epoch, score=score,
                auroc=measured["auroc"], aupr=measured["aupr"], head="interaction",
                metric="auroc_plus_aupr", selection_data="original_validation"))
        else:
            stale += 1
        average = totals / len(train_loader)
        row = dict(epoch=epoch, train_loss=average[0], train_ce=average[1], train_alignment=average[2],
            train_ranking=average[3], train_rows=rows, updates=updates, overflow_updates=overflow,
            validation_auroc=measured["auroc"], validation_aupr=measured["aupr"], validation_score=score,
            best_score=best, best_epoch=best_epoch, learning_rate=optimizer.param_groups[0]["lr"])
        history.append(row)
        pd.DataFrame(history).to_csv(destination / "history.csv", index=False)
        _save(last_path, dict(epoch=epoch, state_dict={n: p.detach().cpu() for n, p in model.state_dict().items()},
            optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
            rng=_rng_state(), history=history, best=best, best_epoch=best_epoch,
            stale=stale, updates=updates, identity=identity))
        print(json.dumps(dict(seed=seed, **row)), flush=True)
    restored, _ = load_checkpoint(destination / "best.pt")
    restored.to(device).eval()
    metrics, predictions = evaluate(restored, valid_loader, device, virtual_screening=False)
    difference = metrics["interaction"]["auroc"] + metrics["interaction"]["aupr"] - best
    if abs(difference) > 1e-6:
        raise AssertionError("Native checkpoint reload changed validation selection")
    _atomic_json(destination / "COMPLETE.json", dict(epochs=len(history), selected_epoch=best_epoch,
        checkpoint_sha256=_sha(destination / "best.pt"), reload_difference=difference))
    return json.loads((destination / "selection.json").read_text())


def train_restarts(run: dict, root: Path) -> None:
    selection = run["selection"]
    if (selection.get("split", "validation") != "validation" or selection.get("head", "interaction") != "interaction"
            or selection.get("metric") != "auroc_plus_aupr" or run.get("virtual_screening", False)):
        raise ValueError("Fixed DTI restarts require original-validation interaction AUROC+AUPR")
    seeds = run.get("restarts", {}).get("seeds", [1, 2, 3])
    if seeds != [1, 2, 3] or run.get("restarts", {}).get("tie_break", "smaller_seed") != "smaller_seed":
        raise ValueError("Use the same fixed restart seeds 1/2/3 and smaller-seed tie rule")
    if run["optimization"].get("schedule") != "linear":
        raise ValueError("This DTI recipe uses a linear warmup/decay schedule")
    if run["optimization"].get("sam_rho", 0) or not run["optimization"].get("normalize_partial_accumulation", True):
        raise ValueError("This DTI recipe uses ordinary AdamW and actual-size final accumulation")
    if len(run["paths"]["feature_dirs"]) != 1:
        raise ValueError("This DTI recipe uses one matched protein/ligand feature cache")
    config = SCIMConfig.from_mapping(run)
    if config.objective.ranking_mode != "pairwise" or config.objective.alignment_loss != "sigmoid":
        raise ValueError("This DTI recipe uses pairwise protein ranking and sigmoid alignment")
    if config.objective.classification_reduction != "sample_mean" or config.objective.classification_label_smoothing:
        raise ValueError("This DTI recipe uses unweighted, unsmoothed sample-mean classification")
    output = root / run["paths"]["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    if (output / "last.pt").exists():
        raise FileExistsError("The output directory belongs to the previous single-run trainer")
    selections = [_train_seed(run, root, int(seed), output / f"seed{seed}") for seed in seeds]
    winner = min(selections, key=lambda item: (-item["score"], item["seed"]))
    source = output / f"seed{winner['seed']}"
    temporary = output / "best.pt.tmp"
    shutil.copy2(source / "best.pt", temporary)
    os.replace(temporary, output / "best.pt")
    shutil.copy2(source / "validation_predictions.csv.gz", output / "validation_predictions.csv.gz")
    _atomic_json(output / "selection.json", dict(**winner, restart_seeds=seeds,
        checkpoint_sha256=_sha(output / "best.pt"), restart_results=selections))
    (output / "run_config.resolved.yaml").write_text(yaml.safe_dump(run, sort_keys=False))


def train_warm_restarts(run: dict, root: Path) -> None:
    """Run the standard cosine trainer independently for each fixed seed."""
    from copy import deepcopy
    from .training import _train_single

    selection = run["selection"]
    if (selection.get("split") != "validation" or selection.get("head") != "interaction"
            or selection.get("metric") != "auroc_plus_aupr" or run.get("virtual_screening", False)):
        raise ValueError("Warm restarts require validation interaction AUROC+AUPR")
    seeds = run.get("restarts", {}).get("seeds")
    if seeds != [1, 2, 3] or run["restarts"].get("tie_break") != "smaller_seed":
        raise ValueError("Use fixed seeds 1/2/3 and the smaller-seed tie rule")
    if run["optimization"].get("schedule") != "cosine" or run["optimization"].get("sam_rho", 0):
        raise ValueError("Warm restarts retain the standard cosine AdamW trainer")
    paths = run["paths"]
    train_path, valid_path = root / paths["train_csv"], root / paths["valid_csv"]
    if train_path.resolve() == valid_path.resolve():
        raise ValueError("Training and validation must use different input tables")
    if paths.get("test_csv") and valid_path.resolve() == (root / paths["test_csv"]).resolve():
        raise ValueError("Use the validation table for checkpoint selection")
    output = root / paths["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    if (output / "last.pt").exists():
        raise FileExistsError("The output directory belongs to a single-run trainer")
    identity_run = deepcopy(run)
    identity_run.get("runtime", {}).pop("resume", None)
    identity = {"configuration": identity_run, "train_sha256": _sha(train_path), "valid_sha256": _sha(valid_path)}
    selections = []
    for seed in seeds:
        seed_run = deepcopy(run)
        seed_run.pop("training_protocol")
        seed_run.pop("restarts")
        seed_run["seed"] = seed
        destination = output / f"seed{seed}"
        seed_run["paths"]["output_dir"] = str(destination)
        complete_path = destination / "COMPLETE.json"
        if complete_path.exists():
            if not run.get("runtime", {}).get("resume", False):
                raise FileExistsError("Use a fresh output directory, or set runtime.resume: true")
            completed = json.loads(complete_path.read_text())
            if completed["identity"] != identity or completed["checkpoint_sha256"] != _sha(destination / "best.pt"):
                raise ValueError("Completed warm restart inputs or checkpoint changed")
        else:
            _train_single(seed_run, root)
            _atomic_json(complete_path, {"identity": identity, "checkpoint_sha256": _sha(destination / "best.pt")})
        selected = json.loads((destination / "selection.json").read_text())
        selected["seed"] = seed
        selections.append(selected)
    winner = min(selections, key=lambda item: (-item["score"], item["seed"]))
    source = output / f"seed{winner['seed']}"
    temporary = output / "best.pt.tmp"
    shutil.copyfile(source / "best.pt", temporary)
    os.replace(temporary, output / "best.pt")
    shutil.copyfile(source / "validation_predictions.csv", output / "validation_predictions.csv")
    _atomic_json(output / "selection.json", dict(**winner, restart_seeds=seeds, restart_results=selections,
        checkpoint_sha256=_sha(output / "best.pt")))
    (output / "run_config.resolved.yaml").write_text(yaml.safe_dump(run, sort_keys=False))
