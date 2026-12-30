# Modified for LLM Systems Lab. See THIRD_PARTY_NOTICES.md for sources and changes.
# Copyright 2023-2026 Sebastian Raschka (Apache-2.0, see LICENSE).
"""Chapter 3 attention modules, adapted from Raschka's LLMs-from-scratch.

Upstream: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch03/01_main-chapter-code/ch03.ipynb
Adaptations: consistent batched inputs, boolean masks, explicit validation and docs.
"""

import math

import torch
from torch import Tensor, nn


class SelfAttention(nn.Module):
    """Trainable non-causal scaled dot-product attention (chapter 3.4).

    Only use this version for explanation: GPT requires causal masking.
    """

    def __init__(self, d_in: int, d_out: int, qkv_bias: bool = False) -> None:
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

    def forward(self, x: Tensor) -> Tensor:
        # x: (batch, tokens, d_in). Linear layers transform the last dimension.
        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)

        # (batch, tokens, d_out) @ (batch, d_out, tokens)
        # -> (batch, tokens, tokens)
        scores = queries @ keys.transpose(-2, -1)
        weights = torch.softmax(scores / math.sqrt(keys.size(-1)), dim=-1)
        return weights @ values


class CausalAttention(nn.Module):
    """Single-head scaled dot-product attention with a causal mask (3.5)."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        context_length: int,
        dropout: float = 0.0,
        qkv_bias: bool = False,
    ) -> None:
        super().__init__()
        if context_length < 1:
            raise ValueError("context_length must be positive")
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.triu(
                torch.ones(context_length, context_length, dtype=torch.bool),
                diagonal=1,
            ),
        )

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3:
            raise ValueError("Expected shape (batch_size, num_tokens, d_in)")
        num_tokens = x.size(1)
        if num_tokens > self.mask.size(0):
            raise ValueError("Input sequence exceeds context_length")

        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)
        scores = queries @ keys.transpose(-2, -1)

        # True above diagonal forbids reading future positions.
        scores = scores.masked_fill(
            self.mask[:num_tokens, :num_tokens], -torch.inf
        )
        weights = torch.softmax(scores / math.sqrt(keys.size(-1)), dim=-1)
        weights = self.dropout(weights)
        return weights @ values


class MultiHeadAttention(nn.Module):
    """Parallel causal attention heads followed by an output projection (3.6).

    d_out is the total combined dimension of all attention heads.
    Each head gets d_out // num_heads dimensions.
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        context_length: int,
        dropout: float,
        num_heads: int,
        qkv_bias: bool = False,
    ) -> None:
        super().__init__()
        if num_heads < 1 or d_out < 1 or d_out % num_heads != 0:
            raise ValueError("d_out must be positive and divisible by num_heads")
        if context_length < 1:
            raise ValueError("context_length must be positive")

        self.num_heads = num_heads
        self.d_out = d_out
        self.head_dim = d_out // num_heads
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.triu(
                torch.ones(context_length, context_length, dtype=torch.bool),
                diagonal=1,
            ),
        )

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3:
            raise ValueError("Expected shape (batch_size, num_tokens, d_in)")
        batch_size, num_tokens, _ = x.shape
        if num_tokens > self.mask.size(0):
            raise ValueError("Input sequence exceeds context_length")

        # (B, T, d_in) -> (B, T, d_out)
        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)

        # (B, T, d_out) -> (B, T, H, head_dim) -> (B, H, T, head_dim)
        queries = queries.view(
            batch_size, num_tokens, self.num_heads, self.head_dim
        ).transpose(1, 2)
        keys = keys.view(
            batch_size, num_tokens, self.num_heads, self.head_dim
        ).transpose(1, 2)
        values = values.view(
            batch_size, num_tokens, self.num_heads, self.head_dim
        ).transpose(1, 2)

        # Scores: (B, H, T, T)
        scores = queries @ keys.transpose(-2, -1)
        scores = scores.masked_fill(
            self.mask[:num_tokens, :num_tokens], -torch.inf
        )
        weights = torch.softmax(scores / math.sqrt(self.head_dim), dim=-1)
        weights = self.dropout(weights)

        # One context vector per token per head: (B, H, T, head_dim)
        contexts = weights @ values
        # Combine heads: (B, H, T, head_dim) -> (B, T, d_out)
        contexts = contexts.transpose(1, 2).contiguous().view(
            batch_size, num_tokens, self.d_out
        )
        return self.out_proj(contexts)
