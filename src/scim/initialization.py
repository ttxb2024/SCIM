from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model.backbone import SCIMBackbone
from .model.layers import InteractionPredictionHead, Projection
from .model.scim import SCIM


def initialize_training_model(config, *, preserve_reference_random_stream: bool = False):
    """Preserve reference seed draws without retaining inactive parameter trees."""
    if not preserve_reference_random_stream:
        return SCIM(config)
    cfg = config.model
    with torch.random.fork_rng(devices=[]):
        model = SCIM(config)
    backbone = SCIMBackbone(cfg)
    ligand_input = Projection(cfg.ligand_feature_dim, cfg.ligand_intermediate_dim, cfg.dropout)
    ligand_interaction = Projection(cfg.ligand_intermediate_dim, cfg.hidden_dim, cfg.dropout)
    protein_alignment = Projection(cfg.hidden_dim, cfg.hidden_dim, cfg.dropout)
    # This discarded initializer accounts for a reference-only projection.
    Projection(cfg.protein_feature_dim, cfg.hidden_dim, cfg.dropout)
    ligand_alignment = Projection(cfg.ligand_intermediate_dim, cfg.hidden_dim, cfg.dropout)
    interaction_head = InteractionPredictionHead(cfg.hidden_dim, cfg.dropout)
    model.ligand_input_projection = ligand_input
    model.ligand_interaction_projection = ligand_interaction
    model.scim_backbone = backbone
    model.protein_alignment_projection = protein_alignment
    model.ligand_alignment_projection = ligand_alignment
    model.interaction_head = interaction_head
    # Preserve post-construction RNG state; these modules never enter SCIM.
    nn.Sequential(nn.Linear(cfg.hidden_dim*2, 512), nn.PReLU(), nn.Dropout(cfg.dropout),
                  nn.Linear(512, 512), nn.PReLU(), nn.Dropout(cfg.dropout),
                  nn.Linear(512, 256), nn.PReLU(), nn.Dropout(cfg.dropout), nn.Linear(256, 2))

    def reference_dropout_draw(module, inputs, output):
        if module.training and cfg.dropout > 0:
            F.dropout(output.new_zeros(output.shape), p=cfg.dropout, training=True)

    model.ligand_alignment_projection.register_forward_hook(reference_dropout_draw)
    return model
