"""Automated Chapter 4 correctness checks; no plotting or GPT-2-sized allocations."""

import numpy as np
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
    assign,
    generate,
    generate_text_simple,
    load_weights_into_gpt,
    GPT_CONFIG_124M,
)

@pytest.fixture
def cfg():
    return dict(GPT_CONFIG_124M, vocab_size=64, context_length=8, emb_dim=16, n_heads=2, n_layers=2)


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


def test_generate_greedy_matches_generate_text_simple(cfg):
    torch.manual_seed(42)
    model = GPTModel(cfg).eval()
    prefix = torch.tensor([[1, 2, 3]])
    expected = generate_text_simple(
        model, prefix, max_new_tokens=5, context_size=cfg["context_length"]
    )
    actual = generate(
        model,
        prefix,
        max_new_tokens=5,
        context_size=cfg["context_length"],
        temperature=0.0,
    )
    torch.testing.assert_close(actual, expected)


def test_generate_temperature_and_top_k_sampling(cfg):
    torch.manual_seed(42)
    model = GPTModel(cfg).eval()
    prefix = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        logits = model(prefix)[:, -1, :]
        top_vals, _ = torch.topk(logits, 3)
        allowed_mask = logits >= top_vals[:, -1]

    torch.manual_seed(7)
    out = generate(
        model,
        prefix,
        max_new_tokens=1,
        context_size=cfg["context_length"],
        temperature=1.5,
        top_k=3,
    )
    assert out.shape == (1, 4)
    assert allowed_mask[0, out[0, -1]].item() is True


def test_generate_stops_at_eos_id():
    class ConstantLogitModel(nn.Module):
        def __init__(self, eos_token: int):
            super().__init__()
            self.eos_token = eos_token

        def forward(self, idx):
            logits = torch.full((idx.shape[0], idx.shape[1], 10), -10.0)
            logits[:, :, self.eos_token] = 10.0
            return logits

    model = ConstantLogitModel(eos_token=0)
    out = generate(
        model,
        torch.tensor([[1, 2]]),
        max_new_tokens=5,
        context_size=8,
        temperature=0.0,
        eos_id=0,
    )
    assert out.tolist() == [[1, 2]]


def test_assign_checks_shape():
    left = torch.zeros((2, 3), dtype=torch.float32)
    right = np.ones((2, 3), dtype=np.float32)
    param = assign(left, right)
    assert isinstance(param, nn.Parameter)
    torch.testing.assert_close(param.data, torch.ones((2, 3)))

    with pytest.raises(ValueError, match="Shape mismatch"):
        assign(left, np.ones((3, 2), dtype=np.float32))


def test_load_weights_into_gpt():
    small_cfg = {
        "vocab_size": 32,
        "context_length": 8,
        "emb_dim": 16,
        "n_heads": 4,
        "n_layers": 2,
        "drop_rate": 0.0,
        "qkv_bias": True,
    }
    rng = np.random.default_rng(123)
    emb = small_cfg["emb_dim"]
    params = {
        "wpe": rng.standard_normal((small_cfg["context_length"], emb), dtype=np.float32),
        "wte": rng.standard_normal((small_cfg["vocab_size"], emb), dtype=np.float32),
        "g": rng.standard_normal((emb,), dtype=np.float32),
        "b": rng.standard_normal((emb,), dtype=np.float32),
        "blocks": [
            {
                "attn": {
                    "c_attn": {
                        "w": rng.standard_normal((emb, 3 * emb), dtype=np.float32),
                        "b": rng.standard_normal((3 * emb,), dtype=np.float32),
                    },
                    "c_proj": {
                        "w": rng.standard_normal((emb, emb), dtype=np.float32),
                        "b": rng.standard_normal((emb,), dtype=np.float32),
                    },
                },
                "mlp": {
                    "c_fc": {
                        "w": rng.standard_normal((emb, 4 * emb), dtype=np.float32),
                        "b": rng.standard_normal((4 * emb,), dtype=np.float32),
                    },
                    "c_proj": {
                        "w": rng.standard_normal((4 * emb, emb), dtype=np.float32),
                        "b": rng.standard_normal((emb,), dtype=np.float32),
                    },
                },
                "ln_1": {
                    "g": rng.standard_normal((emb,), dtype=np.float32),
                    "b": rng.standard_normal((emb,), dtype=np.float32),
                },
                "ln_2": {
                    "g": rng.standard_normal((emb,), dtype=np.float32),
                    "b": rng.standard_normal((emb,), dtype=np.float32),
                },
            }
            for _ in range(small_cfg["n_layers"])
        ],
    }

    model = GPTModel(small_cfg).eval()
    load_weights_into_gpt(model, params)

    torch.testing.assert_close(model.pos_emb.weight.data, torch.from_numpy(params["wpe"]))
    torch.testing.assert_close(model.tok_emb.weight.data, torch.from_numpy(params["wte"]))
    torch.testing.assert_close(model.out_head.weight.data, torch.from_numpy(params["wte"]))
    with torch.no_grad():
        logits = model(torch.tensor([[1, 2, 3, 4]]))
    assert logits.shape == (1, 4, small_cfg["vocab_size"])

def test_batched_top_k_and_staggered_eos():
    def logits(idx):
        scores = torch.zeros(2, 1, 5)
        scores[0, 0, 0 if idx.size(1) == 1 else 3] = 9
        scores[1, 0, 2 if idx.size(1) < 3 else 0] = 4
        return scores

    tokens = generate(logits, torch.tensor([[1], [1]]), 5, 8, top_k=1, eos_id=0)
    assert tokens.tolist() == [[1, 0, 0], [1, 2, 2]]
