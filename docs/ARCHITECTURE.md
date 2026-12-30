# Architecture through Chapter 7

This document describes implemented components through Chapter 7 (attention, GPT model, pretraining, sampling, OpenAI GPT-2 weight loading, classification finetuning, and instruction finetuning).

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
                                                                  ▼
                              src/gpt.py GPTModel embeddings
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
                                                       │
                              src/gpt.py TransformerBlock × 12
                              pre-norm attention + feed-forward residuals
                                                       │
                                      final LayerNorm + output head
                                                       │
                                      vocabulary logits (B, T, V)
                                                       │
                                  greedy autoregressive generation
```

`B` is batch size, `T` is sequence length, `D` is embedding dimension, `H` is number of heads, and `d_head = D / H`.

## Ownership boundaries

- `src/dataset.py`: reusable dataset class and GPT-2 tokenizer integration. No file loading or runnable demonstration at import time.
- `src/attention.py`: reusable PyTorch attention modules. They take tensors and return tensors; they do not read files, print metrics, or depend on the example text.
- `src/gpt.py`: reusable Chapter 4 decoder-only GPT components (normalization, GELU, feed-forward layers, transformer blocks, `GPTModel`, `generate_text_simple`) plus Chapter 5 `generate` (temperature/top-k/EOS decoding), `assign`, and `load_weights_into_gpt`. It does not tokenize text or instantiate a model at import time.
- `src/training.py`: Chapter 5 loss evaluation (`calc_loss_batch`, `calc_loss_loader`, `evaluate_model`), training loop (`train_model_simple`), sample printing (`generate_and_print_sample`), and loss curve plotting (`plot_losses`).
- `src/gpt_download.py`: OpenAI GPT-2 checkpoint downloader and TensorFlow checkpoint parser (`download_and_load_gpt2`, `download_file`, `load_gpt2_params_from_tf_ckpt`).
- `src/classification.py`: Chapter 6 classification dataset (`SpamDataset`), SMS Spam data preparation (`download_and_unzip_spam_data`, `create_balanced_dataset`, `random_split`), classification loss/accuracy (`calc_loss_batch`, `calc_loss_loader`, `calc_accuracy_loader`, `evaluate_model`), finetuning loop (`train_classifier_simple`), plotting (`plot_values`), and inference (`classify_review`).
- `src/instruction.py`: Chapter 7 instruction dataset (`InstructionDataset`), custom padding/masking collate (`custom_collate_fn`), prompt formatting (`format_input`), and JSON download helper (`download_and_load_file`).
- `GPTModel` owns the token and positional `nn.Embedding` layers; the earlier pipeline experiment constructs equivalent layers directly to demonstrate the Chapter 2 stage.
- `experiments/`: executable teaching demos and controlled model-size checks. Experiments import production modules, not the other way around.
- `tests/`: fast, synthetic checks for shapes, gradients, causal invariance, shifted targets, context validation, and generation.
- `docs/`: explanations. No executable experiment code.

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
| GPT vocabulary logits (124M-style config) | `(8, 4, 50257)` |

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

## GPT block and generation

The Chapter 4 model uses GPT-2-style configuration defaults:

| Setting | Value |
| --- | ---: |
| Vocabulary size | 50,257 |
| Context length | 1,024 |
| Embedding dimension | 768 |
| Transformer blocks | 12 |
| Attention heads | 12 |
| Dropout | 0.1 |

Each transformer block applies layer normalization before causal multi-head attention
and before a two-layer feed-forward network with a fourfold hidden expansion. Both
sub-layers use residual connections. A final layer normalization and untied linear
output head produce one vocabulary logit vector per input token.

`generate_text_simple` performs greedy autoregressive decoding: it crops the running
sequence to the requested context size, evaluates only the final position, selects
the highest-logit token, and appends it. The caller should put the model in evaluation
mode so dropout is disabled. The model and generation helper are untrained, so output
is not expected to be meaningful.

## Deliberate omissions

- No real benchmarks or CI workflow are included.
- `experiments/04_model_sizes.py` counts GPT-2-family parameters on the meta device; it does not allocate or train those models. Counts are for the current untied output head and exclude activations, optimizer state, and runtime overhead.
- There is no claim of a novel attention architecture. Components are chapter-aligned implementations adapted from the credited reference.
