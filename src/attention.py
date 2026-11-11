
import math

import torch
from torch import nn


class SelfAttention(nn.Module):
    def __init__(self, d_in, d_out, qkv_bias=False):
        super().__init__()

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

    def forward(self, x):
        # x: (batch_size, num_tokens, d_in)

        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)

        # Compare queries against all keys
        scores = queries @ keys.transpose(-2, -1)

        # Scale and normalize
        weights = torch.softmax(
            scores / math.sqrt(keys.size(-1)),
            dim=-1,
        )

        # Weighted combination of value vectors
        context_vectors = weights @ values

        return context_vectors

class CausalAttention(nn.Module):
    def __init__(
        self,
        d_in,
        d_out,
        context_length,
        dropout=0.0,
        qkv_bias=False,
    ):
        super().__init__()

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

        self.dropout = nn.Dropout(dropout)

        # True means "this position is forbidden"
        mask = torch.triu(
            torch.ones(
                context_length,
                context_length,
                dtype=torch.bool,
            ),
            diagonal=1,
        )
        self.register_buffer("mask", mask)

    def forward(self, x):
        # x: (batch_size, num_tokens, d_in)
        num_tokens = x.size(1)

        if num_tokens > self.mask.size(0):
            raise ValueError("Sequence exceeds context_length")

        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)

        scores = queries @ keys.transpose(-2, -1)

        # Hide future tokens
        scores = scores.masked_fill(
            self.mask[:num_tokens, :num_tokens],
            -torch.inf,
        )

        weights = torch.softmax(
            scores / math.sqrt(keys.size(-1)),
            dim=-1,
        )

        weights = self.dropout(weights)

        return weights @ values

class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        d_in,
        d_out,
        context_length,
        dropout,
        num_heads,
        qkv_bias=False,
    ):
        super().__init__()

        if num_heads < 1 or d_out % num_heads != 0:
            raise ValueError(
                "d_out must be divisible by num_heads"
            )

        self.num_heads = num_heads
        self.d_out = d_out
        self.head_dim = d_out // num_heads

        # Trainable query, key, and value projections
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

        # Combines the outputs of all attention heads
        self.out_proj = nn.Linear(d_out, d_out)

        self.dropout = nn.Dropout(dropout)

        self.register_buffer(
            "mask",
            torch.triu(
                torch.ones(
                    context_length,
                    context_length,
                    dtype=torch.bool,
                ),
                diagonal=1,
            ),
        )

    def forward(self, x):
        batch_size, num_tokens, _ = x.shape

        if num_tokens > self.mask.size(0):
            raise ValueError("Sequence exceeds context_length")

        # 1. Compute Q, K, and V
        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)

        # 2. Split the projections into attention heads
        # (B, T, d_out) -> (B, T, H, head_dim)
        queries = queries.view(
            batch_size, num_tokens,
            self.num_heads, self.head_dim,
        )
        keys = keys.view(
            batch_size, num_tokens,
            self.num_heads, self.head_dim,
        )
        values = values.view(
            batch_size, num_tokens,
            self.num_heads, self.head_dim,
        )

        # (B, T, H, head_dim) -> (B, H, T, head_dim)
        queries = queries.transpose(1, 2)
        keys = keys.transpose(1, 2)
        values = values.transpose(1, 2)

        # 3. Compute scaled attention scores
        scores = queries @ keys.transpose(-2, -1)
        scores = scores / math.sqrt(self.head_dim)

        # 4. Apply causal masking
        scores = scores.masked_fill(
            self.mask[:num_tokens, :num_tokens],
            -torch.inf,
        )

        # 5. Normalize and apply dropout
        weights = torch.softmax(scores, dim=-1)
        weights = self.dropout(weights)

        # 6. Weighted sum of value vectors
        context = weights @ values

        # 7. Recombine attention heads
        context = context.transpose(1, 2)
        context = context.contiguous().view(
            batch_size, num_tokens, self.d_out
        )

        # 8. Apply final learned projection
        return self.out_proj(context)
