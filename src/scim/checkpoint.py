from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .config import SCIMConfig
from .model.scim import SCIM


FORMAT_VERSION = "scim-inference-v1"


def load_checkpoint(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> tuple[SCIM, dict[str, Any]]:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    if payload.get("format_version") != FORMAT_VERSION:
        raise ValueError(
            f"unsupported checkpoint format: {payload.get('format_version')!r}"
        )
    config = SCIMConfig.from_mapping(payload["inference_config"])
    model = SCIM(config)
    model.load_state_dict(payload["state_dict"], strict=True)
    return model, payload["inference_config"]


def inference_payload(model: SCIM) -> dict[str, Any]:
    """Return only information required to reconstruct an inference model."""
    from dataclasses import asdict

    return {
        "format_version": FORMAT_VERSION,
        "inference_config": {
            "model": asdict(model.config.model),
            "objective": {
                "interaction_pool_temperature": model.config.objective.interaction_pool_temperature,
                "alignment_pool_temperature": model.config.objective.alignment_pool_temperature,
            },
        },
        "state_dict": {
            name: value.detach().cpu() for name, value in model.state_dict().items()
        },
    }
