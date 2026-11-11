"""Behavioral tests for chapter 3 attention implementations."""

import pytest
import torch

from attention import CausalAttention, MultiHeadAttention, SelfAttention


def build_multihead() -> MultiHeadAttention:
    return MultiHeadAttention(
        d_in=32,
        d_out=32,
        context_length=16,
        dropout=0.0,
        num_heads=4,
    )


@pytest.mark.parametrize(
    "factory",
    [
        lambda: SelfAttention(32, 32),
        lambda: CausalAttention(32, 32, context_length=16),
        build_multihead,
    ],
)
def test_attention_output_shape_and_gradient(factory) -> None:
    torch.manual_seed(42)
    module = factory()
    x = torch.randn(2, 5, 32)
    output = module(x)

    assert output.shape == x.shape
    assert torch.isfinite(output).all()

    output.square().mean().backward()
    assert module.W_query.weight.grad is not None
    assert module.W_key.weight.grad is not None
    assert module.W_value.weight.grad is not None


@pytest.mark.parametrize(
    "factory",
    [
        lambda: CausalAttention(32, 32, context_length=16),
        build_multihead,
    ],
)
def test_future_tokens_cannot_change_previous_outputs(factory) -> None:
    torch.manual_seed(42)
    module = factory()
    module.eval()  # Inference mode disables dropout if configured.

    original = torch.randn(2, 5, 32)
    altered = original.clone()
    altered[:, 3:, :] = torch.randn_like(altered[:, 3:, :])

    with torch.no_grad():
        before = module(original)
        after = module(altered)

    # Positions 0, 1, 2 must be unaffected by changes at positions 3, 4.
    assert torch.allclose(before[:, :3], after[:, :3], atol=1e-6)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: CausalAttention(32, 32, context_length=4),
        lambda: MultiHeadAttention(32, 32, 4, 0.0, 4),
    ],
)
def test_context_limit(factory) -> None:
    with pytest.raises(ValueError, match="context_length"):
        factory()(torch.randn(2, 5, 32))


def test_multihead_has_expected_head_dimensions() -> None:
    model = build_multihead()
    assert model.num_heads == 4
    assert model.head_dim == 8
    assert model.d_out == 32
    assert model.out_proj.weight.shape == (32, 32)


def test_invalid_number_of_heads() -> None:
    with pytest.raises(ValueError, match="divisible"):
        MultiHeadAttention(32, 32, 16, 0.0, num_heads=3)


def test_mask_is_a_non_trainable_buffer() -> None:
    model = build_multihead()
    assert "mask" in dict(model.named_buffers())
    assert "mask" not in dict(model.named_parameters())
    assert model.mask[0, 1].item() is True
    assert model.mask[1, 0].item() is False
