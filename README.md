# LLM Systems Lab

**Building a small GPT-style language model from first principles, with an emphasis on correctness, explainability, and reproducible experiments.**

## Why I'm building this

I use language models as engineering tools, but I don't want the architectures behind them to remain a black box. This project is my way of understanding what happens between raw text and a generated token: how text becomes numerical representations, how attention moves information between positions, and how those operations eventually become a trainable autoregressive model.

I'm following *Build a Large Language Model (From Scratch)* by Sebastian Raschka as a learning foundation, then developing a separately organized Python project around the implementations. The aim is to demonstrate not only that I can write PyTorch modules, but also that I can verify their behavior, explain design decisions, and eventually measure their performance under reproducible conditions.

This is an educational and ML-systems engineering project, **not** an attempt to claim a frontier-scale model or a novel transformer architecture. The model has **not** been pretrained at this stage.

## Current scope

| Component | Status | Location |
| --- | --- | --- |
| GPT-2 tokenization through `tiktoken` | Implemented (uses an existing tokenizer) | `src/dataset.py` |
| Sliding-window input/next-token targets | Implemented | `src/dataset.py` |
| Token and positional embeddings | Demonstrated in the pipeline and implemented in `GPTModel` | `experiments/02_attention_pipeline.py`, `src/gpt.py` |
| Basic, untrained dot-product attention | Demonstration | `experiments/01_attention_basics.py` |
| Trainable self-attention | Implemented | `src/attention.py` |
| Causal self-attention | Implemented | `src/attention.py` |
| Multi-head causal attention | Implemented | `src/attention.py` |
| Layer normalization, GELU, and feed-forward network | Implemented | `src/gpt.py` |
| Pre-norm residual transformer blocks | Implemented | `src/gpt.py` |
| GPT model and vocabulary logits | Implemented (untrained) | `src/gpt.py` |
| Greedy autoregressive generation | Implemented (untrained) | `src/gpt.py` |
| Automated unit and invariant tests | Included; run locally | `tests/` |
| Pretraining, sampling, and OpenAI weight loading | Implemented | `src/training.py`, `src/gpt.py`, `src/gpt_download.py`, `experiments/05_pretraining.py` |
| Classification finetuning (spam detection) | Implemented | `src/classification.py`, `experiments/06_class_finetune.py` |
| Instruction finetuning and Ollama evaluation | Implemented | `src/instruction.py`, `experiments/07_instruction_finetuning.py`, `experiments/07_ollama_evaluate.py` |
| GPT-2 family parameter-size accounting | Demonstrated without weight allocation | `experiments/04_model_sizes.py` |
| Attention performance benchmarks and original investigations | Planned | — |
| CI pipeline | Planned | — |

**Important:** These status labels describe the code in this scaffold. When integrating it into an existing repository, update the table to reflect only what has actually been merged and verified.

## Repository structure

```text
llm-systems-lab/
├── data/
│   └── the_verdict.txt         # Sample text used by the pipeline
├── docs/
│   └── ARCHITECTURE.md          # Data flow and module boundaries
├── experiments/
│   ├── 01_attention_basics.py   # Chapter 3.3: attention math
│   ├── 02_attention_pipeline.py # Chapter 2 + Chapter 3 end-to-end demo
│   ├── 03_gpt_generation.py     # Chapter 4: untrained greedy generation
│   ├── 04_model_sizes.py        # Chapter 4: GPT-2 parameter accounting
│   ├── 05_pretraining.py        # Chapter 5: pretraining, sampling, and weight loading
│   ├── 06_class_finetune.py     # Chapter 6: spam classification finetuning
│   ├── 07_instruction_finetuning.py # Chapter 7: instruction finetuning
│   └── 07_ollama_evaluate.py    # Chapter 7: Ollama response scoring
├── src/
│   ├── dataset.py              # GPTDatasetV1, create_dataloader_v1
│   ├── attention.py            # Self, causal, and multi-head attention
│   ├── classification.py       # SpamDataset, classification training, and inference
│   ├── gpt.py                  # GPT model, decoding, and weight assignment
│   ├── gpt_download.py         # OpenAI GPT-2 checkpoint download and TF parsing
│   ├── instruction.py          # InstructionDataset, custom_collate_fn, format_input
│   └── training.py             # Loss evaluation, training loop, and plotting
├── tests/                      # Unit and behavioral checks
├── .gitignore
├── LICENSE                     # Apache License 2.0
├── THIRD_PARTY_NOTICES.md      # Upstream acknowledgments
└── pyproject.toml              # Install and local development tooling
```

`src/` contains reusable modules for data preparation, Chapter 3 attention, and the Chapter 4 GPT model. They are installed as importable Python modules (`from dataset import ...`, `from attention import ...`, `from gpt import ...`). Token and positional embeddings are owned by `GPTModel`; there is no separate `embeddings.py` abstraction. Runnable demonstrations belong in `experiments/`, tests in `tests/`, and explanations in `docs/`.

## Quickstart

Requires Python 3.14 or newer. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

On Windows, activate the environment using `.venv\Scripts\activate` instead.

The repository includes the sample text at `data/the_verdict.txt`. Pass that path
explicitly to the pipeline experiment:

Explore basic attention without trainable parameters:

```bash
python experiments/01_attention_basics.py
```

Run tokenization, embeddings, and multi-head causal attention together:

```bash
python experiments/02_attention_pipeline.py --data data/the_verdict.txt
```

Generate a short continuation from the untrained Chapter 4 model:

```bash
python experiments/03_gpt_generation.py --prompt 'Every effort moves you'
```

The output is deterministic for the experiment's fixed seed but is not expected to
be meaningful because the model has random, untrained weights.

Count GPT-2-family parameters without allocating their weights:

```bash
python experiments/04_model_sizes.py
```

Run the Chapter 5 pretraining, sampling, and weight-loading walkthrough (requires `tensorflow` and `tqdm` for section 5.5):

```bash
cd experiments && python 05_pretraining.py
```

Run the Chapter 6 classification finetuning walkthrough (requires `pandas` and `tensorflow`/`tqdm` for full mode, or `--test_mode` for a tiny synthetic check):

```bash
cd experiments && python 06_class_finetune.py --test_mode
```

Run the Chapter 7 instruction finetuning walkthrough (requires `tqdm` and `tensorflow` for full mode, or `--test_mode` for a tiny synthetic check):

```bash
cd experiments && python 07_instruction_finetuning.py --test_mode
```

The default pipeline experiment uses 8 sequences of 4 tokens with 256-dimensional embeddings and 8 attention heads. It should report:

```text
Token ID batch:      (8, 4)
Next-token targets:  (8, 4)
Input embeddings:    (8, 4, 256)
Attention output:    (8, 4, 256)
```

Run tests locally (no CI configured yet):

```bash
python -m pytest -q
```

The tests use synthetic text-token IDs and tensors, so they do not need the sample
text or pretrained model weights.

## How the current system works

```text
Text file
  → GPT-2 BPE tokenizer (tiktoken)
  → sliding windows of token IDs and one-token-shifted targets
  → token embeddings + learned positional embeddings
  → query/key/value projections
  → scaled dot-product attention + causal mask
  → multi-head contextualized token representations
  → pre-norm transformer blocks with feed-forward residuals
  → vocabulary logits
  → optional greedy autoregressive decoding
```

The model's final tensor contains vocabulary logits for each input position. Chapter 5 adds cross-entropy loss evaluation, the `train_model_simple` pretraining loop, temperature and top-k sampling via `generate`, PyTorch checkpoint save/load, and OpenAI GPT-2 weight loading via `gpt_download.py` and `load_weights_into_gpt`.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for details and tensor shapes.

## Measured CPU results

Ryzen 5 5500U, 14 GiB RAM, two PyTorch CPU threads, seed 123. Smoke runs used Python 3.14.5, PyTorch 2.16.0+cpu, tiktoken 0.13.0 and pandas 3.1.2. Timings cover standalone processes with cached datasets and tokenizer. Memory is process peak RSS from GNU time. These small models started from random weights.

| Run | Before | After | Elapsed | Peak RSS |
| --- | --- | --- | --- | --- |
| Ch5 story, train / validation cross-entropy | 10.9664 / 11.0048 | 10.9440 / 10.9877 | 16.00 s | 757 MiB |
| Ch6 SMS, test accuracy | 50.33% | 51.33% | 11.57 s | 467 MiB |
| Ch7 instructions, train / validation cross-entropy | 10.9125 / 10.9562 | 10.9012 / 10.9551 | 7.28 s | 821 MiB |

All three used one block, width 12, two heads and AdamW with weight decay 0.1. Each test checks a workflow. None establishes useful language quality.

- **Ch5** used 1,211,112 parameters, context 256, dropout 0.1, batch 2 and learning rate 0.0004. One epoch processed 4,608 training tokens with 512 validation targets. For “Every effort moves you”, greedy output began `RV398selection Affairs` before training and `RVyzFelCRIP` afterward.
- **Ch6** trained 1,898 parameters with context 120, batch 8 and learning rate 0.00005 for five epochs. The balanced split contained 1,045 training, 149 validation and 300 test examples. Final validation accuracy was 53.02%. Both the prize offer and the dinner invitation were classified as spam.
- **Ch7** used 1,209,480 parameters, context 120, batch 8 and learning rate 0.00005. Each split used ten records. Dropping the partial training batch left one update per epoch, two updates total. Training loss samples shuffled batches. The first 32-token response began `.' Trogussia eastern injuries` and remained identical after training.
- **Local judge** Granite 4 3B (`granite4:3b`, model ID `845dbda0ea48`, temperature 0) returned ten valid scores averaging **77.50/100** in 32.24 s. The incoherent sample makes that score unreliable as a quality measure.

**Pretrained GPT-2 small, separate inference check.** Python 3.12.3 and TensorFlow 2.22.1 loaded the 124M checkpoint into 163,037,184 parameters with an untied output head. Sampling 25 tokens with top-k 50 and temperature 1.5 produced “Every effort moves you toward finding an ideal new way to practice something!” The process took 21.08 s and peaked at 2,108 MiB RSS, excluding the 14-minute weight download. No optimizer steps were performed.

The Python 3.12.3 quickstart reproduced all three smoke runs’ final metrics in a clean Git export.

## Planned engineering direction

Once a small model can train and generate text, the next goal is to **compare the correctness and performance of causal-attention implementations on constrained hardware**. Potential investigations include manual versus optimized PyTorch attention, sequence-length scaling, memory use, and KV-cache trade-offs. These are future experiments, not measured results or current project achievements.

Measurements will be published only with reproducible settings, hardware details, correctness checks, and limitations. No performance claims are made at this stage.

## Sources, attribution, and licensing

The primary learning resource is:

- **Sebastian Raschka**, *Build a Large Language Model (From Scratch)*, Manning, ISBN 978-1633437166. [Book](https://www.manning.com/books/build-a-large-language-model-from-scratch) · [Official code](https://github.com/rasbt/LLMs-from-scratch) · [Citation metadata](https://github.com/rasbt/LLMs-from-scratch/blob/main/CITATION.cff).

The code in this repository is adapted and reorganized from these specific official materials:

- **Chapter 2**, [Working with Text Data notebook](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/01_main-chapter-code/ch02.ipynb) and [DataLoader summary notebook](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/01_main-chapter-code/dataloader.ipynb): GPT-2 BPE use, sliding-window next-token datasets, embeddings.
- **Chapter 3**, [Coding Attention Mechanisms notebook](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch03/01_main-chapter-code/ch03.ipynb) and [Multi-head attention summary notebook](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch03/01_main-chapter-code/multihead-attention.ipynb): simplified attention, self-attention, causal masking, multi-head attention.
- **Chapter 5**, [Pretraining on Unlabeled Data notebook](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/01_main-chapter-code/ch05.ipynb) and [gpt_download.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/01_main-chapter-code/gpt_download.py): cross-entropy loss evaluation, pretraining loop, temperature/top-k decoding, and OpenAI GPT-2 weight loading.
- **Chapter 6**, [Finetuning for Text Classification notebook](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch06/01_main-chapter-code/ch06.ipynb) and [gpt_class_finetune.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch06/01_main-chapter-code/gpt_class_finetune.py): `SpamDataset`, classification head finetuning, accuracy/loss evaluation, and `classify_review`.
- **Chapter 7**, [Finetuning to Follow Instructions notebook](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch07/01_main-chapter-code/ch07.ipynb), [gpt_instruction_finetuning.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch07/01_main-chapter-code/gpt_instruction_finetuning.py), and [ollama_evaluate.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch07/01_main-chapter-code/ollama_evaluate.py): `InstructionDataset`, `custom_collate_fn`, `format_input`, instruction finetuning, and Ollama scoring.

Additional software and source context:

- [PyTorch](https://pytorch.org/docs/stable/index.html): tensor operations, neural-network layers, autograd, and dataset utilities.
- [OpenAI `tiktoken`](https://github.com/openai/tiktoken): the existing GPT-2 BPE tokenizer used here; this project does not implement that tokenizer from scratch.
- **Edith Wharton**, *The Verdict*: the sample literary text used by the book and included at `data/the_verdict.txt`.

Raschka's official code repository is licensed under the [Apache License 2.0](https://github.com/rasbt/LLMs-from-scratch/blob/main/LICENSE.txt). This repository includes an Apache 2.0 license copy in [LICENSE](LICENSE) and attribution to upstream material in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The source modules are **adaptations**, not presented as independently invented algorithms. Any later independent experiments and modifications should be clearly distinguished from the tutorial baseline.
