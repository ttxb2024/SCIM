import torch

from scim import SCIM, SCIMConfig


def tiny_config() -> SCIMConfig:
    config = SCIMConfig()
    model = config.model
    model.protein_feature_dim = 24
    model.ligand_feature_dim = 12
    model.ligand_intermediate_dim = 16
    model.hidden_dim = 16
    model.num_probe_tokens = 4
    model.num_blocks = 2
    model.num_attention_heads = 4
    model.ffn_dim = 32
    model.protein_update_frequency = 2
    model.dropout = 0.0
    model.global_protein_summary_dim = 6
    model.residue_access.budget = 0.2
    model.coupled_attention.head_relation_dim = 4
    model.coupled_attention.message_code_dim = 8
    return config


def test_forward_shapes_and_exact_budget():
    model = SCIM(tiny_config()).eval()
    protein = torch.randn(2, 11, 24)
    protein_mask = torch.tensor([[1] * 9 + [0] * 2, [1] * 11])
    ligand = torch.randn(2, 7, 12)
    ligand_mask = torch.tensor([[1] * 6 + [0], [1] * 7])
    output = model(protein, protein_mask, ligand, ligand_mask)

    assert output.interaction_logits.shape == (2, 2)
    assert output.interaction_probe_states.shape == (2, 4, 16)
    assert output.alignment_probe_embeddings.shape == (2, 4, 16)
    assert output.alignment_ligand_embedding.shape == (2, 16)
    assert output.access_state["active_count_per_sample"].tolist() == [2, 3]


def test_coupled_message_does_not_use_value_projection():
    model = SCIM(tiny_config()).train()
    protein = torch.randn(2, 11, 24, requires_grad=True)
    protein_mask = torch.ones(2, 11, dtype=torch.long)
    ligand = torch.randn(2, 7, 12)
    ligand_mask = torch.ones(2, 7, dtype=torch.long)
    output = model(protein, protein_mask, ligand, ligand_mask)
    output.interaction_logits.square().mean().backward()

    for module in model.scim_backbone._coupled_attention_modules:
        assert module.key.weight.grad is not None
        assert module.query.weight.grad is not None
        assert module.value.weight.grad is None
