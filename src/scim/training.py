from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from .checkpoint import inference_payload
from .config import SCIMConfig
from .datasets import FeatureCollator, PairDataset, VariableAnchorGroupBatchSampler, load_positive_index
from .feature_store import CompositeTokenFeatureStore, TokenFeatureStore
from .metrics import binary_metrics, targetwise_metrics
from .model.scim import SCIM, SCIMOutput
from .objectives import build_alignment_valid_mask, compute_loss
from .optimizers import SAMAdamW
from .initialization import initialize_training_model


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _project_root(config_path: Path) -> Path:
    for parent in (config_path.parent, *config_path.parents):
        if (parent / "pyproject.toml").exists():
            return parent
    raise FileNotFoundError("could not locate the SCIM project root")


def load_run_config(path: str | Path) -> tuple[dict[str, Any], Path]:
    config_path = Path(path).resolve()
    raw = yaml.safe_load(config_path.read_text()) or {}
    return raw, _project_root(config_path)


def _resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _move(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def paired_scores(model: SCIM, output: SCIMOutput) -> dict[str, torch.Tensor]:
    return {
        "interaction": model.interaction_scores(output),
        "alignment": model.alignment_scores(output),
    }


@torch.no_grad()
def evaluate(
    model: SCIM,
    loader: DataLoader,
    device: torch.device,
    *,
    virtual_screening: bool,
) -> tuple[dict[str, Any], pd.DataFrame]:
    model.eval()
    labels: list[int] = []
    target_ids: list[str] = []
    ligand_ids: list[str] = []
    pair_ids: list[str] = []
    scores: dict[str, list[float]] = {"interaction": [], "alignment": []}
    access_total = 0.0
    sample_count = 0
    for batch in loader:
        batch = _move(batch, device)
        with torch.amp.autocast(
            device.type, dtype=torch.float16, enabled=device.type == "cuda"
        ):
            output = model(
                batch["protein_features"],
                batch["protein_mask"],
                batch["ligand_features"],
                batch["ligand_mask"],
            )
        batch_scores = paired_scores(model, output)
        labels.extend(batch["labels"].cpu().tolist())
        target_ids.extend(batch["target_ids"])
        ligand_ids.extend(batch["ligand_ids"])
        pair_ids.extend(batch["pair_ids"])
        for head in scores:
            scores[head].extend(batch_scores[head].float().cpu().tolist())
        batch_size = int(batch["labels"].numel())
        access_total += float(output.access_state["active_ratio"].cpu()) * batch_size
        sample_count += batch_size

    predictions = pd.DataFrame(
        {
            "pair_id": pair_ids,
            "target_id": target_ids,
            "ligand_id": ligand_ids,
            "label": labels,
            "interaction_score": scores["interaction"],
            "alignment_score": scores["alignment"],
        }
    )
    metrics: dict[str, Any] = {
        "residue_access_ratio": access_total / max(sample_count, 1)
    }
    for head, values in scores.items():
        if virtual_screening:
            aggregate, _ = targetwise_metrics(labels, values, target_ids, ligand_ids)
            metrics[head] = aggregate
        else:
            seen: set[str] = set()
            unique_labels: list[int] = []
            unique_scores: list[float] = []
            for pair_id, label, score in zip(pair_ids, labels, values, strict=True):
                if pair_id in seen:
                    continue
                seen.add(pair_id)
                unique_labels.append(label)
                unique_scores.append(score)
            metrics[head] = binary_metrics(unique_labels, unique_scores)
    return metrics, predictions


def _selection_score(metrics: dict[str, Any], selection: dict[str, Any]) -> float:
    head = selection.get("head", "interaction")
    metric = selection["metric"]
    values = metrics[head]
    if metric == "auroc_plus_aupr":
        return float(values["auroc"] + values["aupr"])
    if metric == "mean_auroc":
        return float(values["mean_auroc"])
    if metric == "mean_bedroc":
        return float(values["mean_bedroc"])
    raise ValueError(f"unsupported selection metric: {metric}")


def _scheduler(
    optimizer: torch.optim.Optimizer,
    total_updates: int,
    config: dict[str, Any],
) -> torch.optim.lr_scheduler.LambdaLR:
    if "schedule_horizon_epochs" in config:
        horizon = float(config["schedule_horizon_epochs"])
        total_updates = round(total_updates * horizon / int(config["max_epochs"]))
        warmup = max(1, int(total_updates * float(config["warmup_epochs"]) / horizon))
    else:
        warmup = max(1, int(total_updates * float(config.get("warmup_ratio", 0.06))))
    base_lr = float(config["learning_rate"])
    end_ratio = float(config.get("end_learning_rate", 1e-6)) / base_lr
    decay_fraction = float(config.get("fast_decay_fraction", 1.0))
    decay_end = max(warmup + 1, int(total_updates * decay_fraction))

    def scale(step: int) -> float:
        if step < warmup:
            return max(step, 1) / warmup
        if step >= decay_end:
            return end_ratio
        progress = (step - warmup) / max(decay_end - warmup, 1)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return end_ratio + (1.0 - end_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def _accumulation_window(step: int, batch_limit: int, accumulation: int) -> tuple[int, bool]:
    start = ((step-1)//accumulation)*accumulation+1
    size = min(accumulation, batch_limit-start+1)
    if size <= 0:
        raise RuntimeError("Reference accumulation window exceeds its valid batch range")
    return size, step-start+1 == size


def train(config_path: str | Path) -> None:
    run, root = load_run_config(config_path)
    if run.get("training_protocol") == "fixed_restart_warm_v1":
        from .dti_training import train_warm_restarts

        train_warm_restarts(run, root)
        return
    if run.get("training_protocol") == "fixed_restart_dti_v1":
        from .dti_training import train_restarts

        train_restarts(run, root)
        return
    _train_single(run, root)


def _train_single(run: dict[str, Any], root: Path) -> None:
    paths = run["paths"]
    optimization = run["optimization"]
    selection = run["selection"]
    runtime = run.get("runtime", {})
    seed = int(run.get("seed", 1))
    seed_everything(seed)
    if "torch_num_threads" in runtime:
        torch.set_num_threads(int(runtime["torch_num_threads"]))
    if "torch_num_interop_threads" in runtime:
        torch.set_num_interop_threads(int(runtime["torch_num_interop_threads"]))

    feature_roots = [_resolve(root, path) for path in paths["feature_dirs"]]
    store: TokenFeatureStore | CompositeTokenFeatureStore
    if len(feature_roots) == 1:
        store = TokenFeatureStore(feature_roots[0])
    else:
        store = CompositeTokenFeatureStore(feature_roots)

    config = SCIMConfig.from_mapping(run)
    if config.model.protein_feature_dim != store.protein_dim:
        raise ValueError("protein encoder dimension does not match cached features")
    if config.model.ligand_feature_dim != store.ligand_dim:
        raise ValueError("ligand encoder dimension does not match cached features")

    device = torch.device(runtime.get("device", "cuda:0"))
    model = initialize_training_model(config, preserve_reference_random_stream=bool(
        runtime.get("preserve_reference_random_stream", False))).to(device)
    train_csv = _resolve(root, paths["train_csv"])
    valid_csv = _resolve(root, paths["valid_csv"])
    output_dir = _resolve(root, paths["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    train_data = PairDataset(train_csv, store)
    valid_data = PairDataset(valid_csv, store)
    collator = FeatureCollator(store)
    loader_options = {
        "num_workers": int(runtime.get("num_workers", 4)),
        "pin_memory": device.type == "cuda",
        "collate_fn": collator,
    }
    if loader_options["num_workers"]:
        loader_options["persistent_workers"] = bool(runtime.get("persistent_workers", False))
        loader_options["prefetch_factor"] = int(runtime.get("prefetch_factor", 2))
    if optimization.get("group_complete_anchors", False):
        sampler = VariableAnchorGroupBatchSampler(
            train_data,
            batch_size=int(optimization["batch_size"]),
            seed=seed,
        )
        train_loader = DataLoader(train_data, batch_sampler=sampler, **loader_options)
    else:
        sampler = None
        train_loader = DataLoader(
            train_data,
            batch_size=int(optimization["batch_size"]),
            shuffle=True,
            **loader_options,
        )
    valid_loader = DataLoader(
        valid_data,
        batch_size=int(optimization.get("validation_batch_size", 128)),
        shuffle=False,
        **loader_options,
    )

    no_decay_terms = ("bias", "layer_norm", "layernorm", ".norm", "norm.")
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        target = no_decay if any(term in name.lower() for term in no_decay_terms) else decay
        target.append(parameter)
    sam_rho = float(optimization.get("sam_rho", 0.0))
    optimizer_type = SAMAdamW if sam_rho else torch.optim.AdamW
    optimizer_options = {"rho": sam_rho} if sam_rho else {}
    optimizer = optimizer_type(
        [
            {"params": decay, "weight_decay": float(optimization["weight_decay"])},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=float(optimization["learning_rate"]),
        **optimizer_options,
    )
    accumulation = int(optimization.get("gradient_accumulation_steps", 1))
    epochs = int(optimization["max_epochs"])
    reference_batches = len(train_loader)
    accumulation_policy = optimization.get("accumulation_policy", "per_epoch")
    if accumulation_policy not in {"per_epoch", "reference_fixed_epoch"}:
        raise ValueError("Unknown accumulation policy")
    updates_per_epoch = math.ceil(len(train_loader) / accumulation)
    scheduler = _scheduler(optimizer, epochs * updates_per_epoch, optimization)
    def make_scaler():
        return torch.amp.GradScaler(device.type, enabled=device.type == "cuda",
            init_scale=float(optimization.get("grad_scaler_initial_scale", 65536.0)),
            growth_interval=int(optimization.get("grad_scaler_growth_interval", 2000)))
    scaler = make_scaler()

    positive_index = None
    if paths.get("positive_index"):
        positive_index = load_positive_index(_resolve(root, paths["positive_index"]))
    best_key = (-math.inf, -math.inf)
    stale = 0
    history: list[dict[str, Any]] = []
    global_update = 0
    start_epoch = 1
    last_path = output_dir / "last.pt"
    if runtime.get("resume", False):
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["state_dict"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history = state["history"]
        best_key = tuple(state["best_key"])
        stale = state["stale"]
        global_update = state["global_update"]
        start_epoch = state["epoch"] + 1
    elif last_path.exists():
        raise FileExistsError("Use an empty output directory, or enable runtime.resume")

    def batch_loss(cpu_batch):
        batch = _move(cpu_batch, device)
        valid_pairs = build_alignment_valid_mask(
            batch["protein_duplicate_keys"], batch["ligand_duplicate_keys"],
            batch["protein_sequences"], batch["ligand_smiles"], positive_index, device)
        with torch.amp.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            output = model(batch["protein_features"], batch["protein_mask"],
                           batch["ligand_features"], batch["ligand_mask"])
            return compute_loss(model, output, batch["labels"],
                sample_weights=batch.get("sample_weights"), protein_ids=batch["protein_ids"],
                ranking_group_ids=batch["anchor_ids"], valid_pair_mask=valid_pairs)

    replay_batches = []
    for epoch in range(start_epoch, epochs + 1):
        if optimization.get("reset_scaler_each_epoch", False):
            scaler = make_scaler()
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        rows_seen = 0
        successful_updates = 0
        overflow_updates = 0
        if accumulation_policy == "per_epoch":
            replay_batches.clear()
        epoch_batches = len(train_loader)
        window_batches = reference_batches if accumulation_policy == "reference_fixed_epoch" else epoch_batches
        last_update_microbatch = 0
        previous_parameters = None
        if optimization.get("audit_parameter_updates", False):
            if any(not parameter.requires_grad for parameter in model.parameters()):
                raise RuntimeError("Frozen parameter in full-parameter training")
            previous_parameters = {name: value.detach().cpu().clone()
                                   for name, value in model.named_parameters()}
        for step, batch in enumerate(train_loader, start=1):
            rows_seen += int(batch["labels"].numel())
            if sam_rho:
                replay_batches.append(batch)
            group_size, should_step = _accumulation_window(step, window_batches, accumulation)
            loss = batch_loss(batch)
            denominator = group_size if optimization.get("normalize_partial_accumulation", False) else accumulation
            scaled = loss.total / denominator
            scaler.scale(scaled).backward()
            if should_step:
                last_update_microbatch = step
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if sam_rho:
                    replay_scale = float(optimization.get("grad_scaler_initial_scale", 2048.0))
                    def replay():
                        for cpu_batch in replay_batches:
                            (batch_loss(cpu_batch).total * (replay_scale / len(replay_batches))).backward()
                    optimizer.replay_backward = replay
                    optimizer.replay_scale = replay_scale
                previous_scale = float(scaler.get_scale())
                scaler.step(optimizer)
                scaler.update()
                stepped = float(scaler.get_scale()) >= previous_scale
                if stepped:
                    successful_updates += 1
                    global_update += 1
                else:
                    overflow_updates += 1
                optimizer.zero_grad(set_to_none=True)
                if stepped:
                    scheduler.step()
                if stepped or accumulation_policy != "reference_fixed_epoch":
                    replay_batches.clear()
            running_loss += float(loss.total.detach().cpu())

        if rows_seen != len(train_data):
            raise RuntimeError("Training epoch did not traverse the complete training table")
        if previous_parameters is not None:
            changes = {}
            for name, parameter in model.named_parameters():
                region = name.split(".")[0]
                delta = parameter.detach().cpu().float() - previous_parameters[name].float()
                changes[region] = changes.get(region, 0.0) + float(delta.square().sum())
            for region in ("scim_backbone", "ligand_input_projection", "interaction_head"):
                if changes.get(region, 0.0) <= 0:
                    raise RuntimeError(f"No actual parameter update: {region}")
            with (output_dir / "parameter_update_audit.jsonl").open("a") as handle:
                handle.write(json.dumps({"epoch": epoch, "rows": rows_seen,
                    "frozen_parameters": [], "delta_squared_by_module": changes}) + "\n")

        metrics, predictions = evaluate(
            model,
            valid_loader,
            device,
            virtual_screening=bool(run.get("virtual_screening", False)),
        )
        score = _selection_score(metrics, selection)
        tie_metric = selection.get("tie_break_metric")
        secondary = float(metrics[selection.get("head", "interaction")][tie_metric]) if tie_metric else -math.inf
        key = (score, secondary)
        row = {
            "epoch": epoch,
            "train_loss": running_loss / max(len(train_loader), 1),
            "validation_score": score,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "global_update": global_update,
            "successful_updates": successful_updates,
            "overflow_updates": overflow_updates,
            "train_rows": rows_seen,
            "accumulation_policy": accumulation_policy,
            "epoch_microbatches": epoch_batches,
            "unstepped_tail_microbatches": epoch_batches-last_update_microbatch,
            "sam_replay_carry_microbatches": len(replay_batches),
            "dekois_auroc": metrics["interaction"].get("mean_auroc"),
            "dekois_aupr": metrics["interaction"].get("mean_aupr"),
            "metrics": metrics,
        }
        history.append(row)
        (output_dir / "history.json").write_text(json.dumps(history, indent=2))
        pd.DataFrame([{k: v for k, v in entry.items() if k != "metrics"}
                      for entry in history]).to_csv(output_dir / "history.csv", index=False)
        if key > best_key:
            best_key = key
            stale = 0
            torch.save(inference_payload(model), output_dir / "best.pt")
            predictions.to_csv(output_dir / "validation_predictions.csv", index=False)
            (output_dir / "selection.json").write_text(json.dumps({
                "epoch": epoch, "head": selection.get("head", "interaction"),
                "metric": selection["metric"], "score": score,
                "tie_break_metric": tie_metric, "tie_break_score": secondary if tie_metric else None,
                }, indent=2))
        else:
            stale += 1
        torch.save({"epoch": epoch, "state_dict": model.state_dict(),
                    "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "history": history, "best_key": best_key,
                    "stale": stale, "global_update": global_update}, last_path)
        if stale >= int(optimization["patience"]):
            break

    resolved = dict(run)
    resolved["model"] = asdict(config.model)
    resolved["objective"] = asdict(config.objective)
    resolved["data_checksums"] = {
        "train": _sha256(train_csv),
        "validation": _sha256(valid_csv),
    }
    (output_dir / "run_config.resolved.yaml").write_text(
        yaml.safe_dump(resolved, sort_keys=False)
    )
