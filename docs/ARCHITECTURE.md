# GPT architecture and experiment lifecycle

The modules follow Chapters 2–7 of [Raschka's companion code](https://github.com/rasbt/LLMs-from-scratch). The scripts own data paths, seeds, device selection and experiment configuration. Importing the modules does not download data, train a model or start a service.

## Text and representations

`dataset.GPTDatasetV1` encodes text with the supplied tokenizer. The loader uses GPT-2 BPE through tiktoken. At offset `i`, the input is `ids[i:i+T]` and the target is `ids[i+1:i+T+1]`. A complete window needs at least `T+1` tokens. Stride controls overlap. Chapter 5 splits the text before constructing windows so no target crosses the split.

| Stage | Shape | Implementation |
| --- | --- | --- |
| IDs and next-token targets | B × T | `dataset.py` |
| Token plus learned position embeddings | B × T × D | `gpt.GPTModel` |
| Projected queries, keys and values | B × H × T × (D/H) | `attention.MultiHeadAttention` |
| Scores and attention probabilities | B × H × T × T | Causal mask and softmax |
| Combined and projected heads | B × T × D | Attention output projection |
| Feed-forward hidden layer | B × T × 4D | Linear, GELU, linear |
| Vocabulary logits | B × T × V | Final LayerNorm and untied output head |

B denotes batch size, T sequence length, D embedding width, H head count and V vocabulary size. The introductory pipeline uses B=8, T=4, D=256 and H=8. The GPT-2 small configuration uses D=768, H=12, 12 blocks, V=50,257 and a 1,024-token context.

## Decoder and generation

Each head computes `Q @ K.transpose(-2, -1) / sqrt(D/H)`. A registered triangular mask sets future scores to negative infinity. Softmax normalizes each row before dropout and multiplication by V (the value tensor). Head outputs are concatenated and projected. Each pre-normalized block has two residual updates.

```text
x = x + dropout(attention(norm1(x)))
x = x + dropout(feed_forward(norm2(x)))
```

`generate_text_simple` crops to the context window and appends the argmax of the last position. `generate` supports per-row top-k filtering, temperature sampling and EOS stopping. Finished rows receive EOS padding while other rows continue. The final all-EOS column is omitted. Both paths recompute the whole window. Use evaluation mode to disable dropout.

## Training and transfer

- **Chapter 5.** `training.py` flattens token positions for cross-entropy, updates parameters with AdamW and evaluates held-out windows without gradients. The story walkthrough uses a 256-token context, stride 256 and batches of two. It saves a state dictionary and a model-plus-optimizer checkpoint. Restoring requires the same architecture. The test compares another optimizer update on the original and restored models.
- **Pretrained loading.** `gpt_download.py` tries OpenAI, Hugging Face and Backblaze in order. TensorFlow reads the checkpoint. `gpt.load_weights_into_gpt` splits combined Q/K/V tensors, transposes projection weights and imports embeddings, MLPs and normalization parameters. GPT-2 uses Q/K/V biases and 1,024 positions. Token and output weights start with the same values but have separate storage. Parameter counts therefore exceed the usual tied-weight model labels.
- **Chapter 6.** `classification.py` balances SMS labels, shuffles with seed 123 and splits 70/10/20. Token sequences are truncated or padded to the training maximum. The script replaces the output projection with two logits, trains the head, last block and final normalization, and classifies from the last position. Inference uses the same fixed length. Baseline and final accuracy use the full test split.
- **Chapter 7.** `instruction.py` combines the instruction, optional input and reference response. The collator shifts targets one token, preserves one EOS target, replaces trailing padding with `-100` and truncates to the model context. Cross-entropy ignores those padding positions. Prompt tokens contribute to loss. The ordered split reserves 85% for training, 10% for testing and the remainder for validation. The script trains all parameters, generates continuations and writes responses and a state dictionary.
- **Evaluation.** The Ollama script sends the prompt, reference and generated response to the local chat endpoint. Empty responses score zero. Invalid or out-of-range scores are excluded and the valid count is printed. No valid scores raises an error. A judge score alone cannot establish task correctness.

See the [run instructions and measured limits](../README.md) for environments and evidence.
