"""Automated Chapter 4 correctness checks; no plotting or GPT-2-sized allocations."""

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from gpt import (
    GELU,
    FeedForward,
    GPTModel,
    LayerNorm,
    TransformerBlock,
    generate_text_simple,
    GPT_CONFIG_124M,
)

@pytest.fixture
def cfg():
    return GPT_CONFIG_124M


def test_layernorm_matches_pytorch():
    torch.manual_seed(123)
    x = torch.randn(2, 4, 8)
    custom = LayerNorm(8)
    reference = nn.LayerNorm(8)
    with torch.no_grad():
        custom.scale.copy_(reference.weight)
        custom.shift.copy_(reference.bias)
    torch.testing.assert_close(custom(x), reference(x), atol=1e-6, rtol=1e-5)


def test_gelu_matches_tanh_reference():
    x = torch.linspace(-4, 4, 101)
    torch.testing.assert_close(
        GELU()(x), F.gelu(x, approximate="tanh"), atol=1e-6, rtol=1e-5
    )


def test_feedforward_preserves_shape_and_gradients(cfg):
    module = FeedForward(cfg)
    x = torch.randn(2, 5, cfg["emb_dim"], requires_grad=True)
    y = module(x)
    assert y.shape == x.shape
    y.square().mean().backward()
    assert x.grad is not None
    assert all(p.grad is not None for p in module.parameters())


def test_transformer_block_preserves_shape(cfg):
    block = TransformerBlock(cfg)
    x = torch.randn(2, 5, cfg["emb_dim"])
    assert block(x).shape == x.shape


def test_gpt_outputs_vocabulary_logits(cfg):
    model = GPTModel(cfg)
    tokens = torch.randint(cfg["vocab_size"], (2, 5))
    assert model(tokens).shape == (2, 5, cfg["vocab_size"])


def test_gpt_all_parameters_receive_gradients(cfg):
    model = GPTModel(cfg)
    tokens = torch.randint(cfg["vocab_size"], (2, 5))
    model(tokens).square().mean().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_gpt_cannot_see_future_tokens(cfg):
    torch.manual_seed(123)
    model = GPTModel(cfg).eval()
    a = torch.tensor([[1, 2, 3, 4, 5]])
    b = torch.tensor([[1, 2, 3, 60, 61]])
    with torch.no_grad():
        logits_a = model(a)
        logits_b = model(b)
    torch.testing.assert_close(logits_a[:, :3], logits_b[:, :3], atol=1e-6, rtol=1e-5)


def test_gpt_rejects_context_overflow(cfg):
    model = GPTModel(cfg)
    with pytest.raises(ValueError, match="Sequence length"):
        model(torch.zeros((1, cfg["context_length"] + 1), dtype=torch.long))


def test_greedy_generation_appends_tokens(cfg):
    model = GPTModel(cfg).eval()
    prefix = torch.tensor([[1, 2, 3]])
    output = generate_text_simple(
        model, prefix, max_new_tokens=4, context_size=cfg["context_length"]
    )
    assert output.shape == (1, 7)
    torch.testing.assert_close(output[:, :3], prefix)


def test_greedy_generation_crops_context(cfg):
    model = GPTModel(cfg).eval()
    prefix = torch.randint(cfg["vocab_size"], (1, cfg["context_length"] + 3))
    output = generate_text_simple(
        model, prefix, max_new_tokens=1, context_size=cfg["context_length"]
    )
    assert output.shape == (1, cfg["context_length"] + 4)


def test_greedy_generation_rejects_empty_input(cfg):
    model = GPTModel(cfg)
    with pytest.raises(ValueError, match="nonempty_sequence"):
        generate_text_simple(
            model, torch.empty((1, 0), dtype=torch.long), 1, cfg["context_length"]
        )