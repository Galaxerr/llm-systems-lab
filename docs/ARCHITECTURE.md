# Architecture through Chapter 3

This document describes implemented components only; full GPT model and training are planned, not yet present.

## Data flow

```text
                           src/dataset.py
text ──GPT-2 BPE────► integer token IDs ──sliding window──► (inputs, targets)
                          │                                       │
                          │                         inputs:  (B, T)
                          │                         targets: (B, T), shifted +1
                          │                                       │
                          └───────────────────────────────────────┘
                                                                  │
                             experiments/02_attention_pipeline.py       ▼
                              token embeddings + position embeddings
                                                   (B, T, D)
                                                       │
                                src/attention.py
                                       Q, K, V projections
                                                       │
                          scaled dot products + causal mask + softmax
                                                       │
                                         attention-weighted values
                                                       │
                                        concatenate heads + out_proj
                                                       │
                                                   (B, T, D)
```

`B` is batch size, `T` is sequence length, `D` is embedding dimension, `H` is number of heads, and `d_head = D / H`.

## Ownership boundaries

- `src/dataset.py`: reusable dataset class and GPT-2 tokenizer integration. No file loading or runnable demonstration at import time.
- `src/attention.py`: reusable PyTorch attention modules. They take tensors and return tensors; they do not read files, print metrics, or depend on the example text.
- Token and positional `nn.Embedding` layers are constructed in the experiment, reflecting the current Chapter 2 stage rather than a new source module.
- `experiments/`: executable teaching demos and future controlled benchmarks. Experiments import production modules, not the other way around.
- `tests/`: fast, synthetic checks for shapes, gradients, causal invariance, and shifted targets.
- `docs/`: explanations and the source ledger. No executable experiment code.

## Tensor shapes for the initial configuration

| Stage | Shape |
| --- | --- |
| Token IDs | `(8, 4)` |
| Shifted target IDs | `(8, 4)` |
| Sum of token + position embeddings | `(8, 4, 256)` |
| Q, K, V linear projections | `(8, 4, 256)` |
| Split into 8 heads | `(8, 8, 4, 32)` |
| Attention scores | `(8, 8, 4, 4)` |
| Concatenated head outputs | `(8, 4, 256)` |
| Output projection | `(8, 4, 256)` |

## Attention mathematics

For each attention head, with trainable Q/K/V projections:

```text
Q = X @ W_Q
K = X @ W_K
V = X @ W_V
S = (Q @ K.transpose(-2, -1)) / sqrt(d_head)
S[future_positions] = -infinity
A = softmax(S, dim=-1)
Z = dropout(A) @ V
```

For multi-head attention, independently projected head results `Z_1 ... Z_H` are concatenated and passed through a final trainable linear projection.

## Deliberate omissions

- A complete GPT architecture, final vocabulary logits, a loss function, an optimizer, and a training loop have **not** been implemented.
- No text generation, model checkpoints, pretrained weights, training metrics, real benchmarks, or CI workflow are included.
- There is no claim of a novel attention architecture. Components are chapter-aligned implementations adapted from the credited reference.
