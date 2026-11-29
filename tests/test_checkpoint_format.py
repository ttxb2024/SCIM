from pathlib import Path

import torch

from scim import SCIM, SCIMConfig
from scim.checkpoint import inference_payload, load_checkpoint


def test_inference_checkpoint_contains_only_required_fields(tmp_path: Path):
    model = SCIM(SCIMConfig())
    payload = inference_payload(model)
    assert set(payload) == {"format_version", "inference_config", "state_dict"}
    path = tmp_path / "model.pt"
    torch.save(payload, path)
    restored, _ = load_checkpoint(path)
    assert set(restored.state_dict()) == set(model.state_dict())
