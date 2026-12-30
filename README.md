# LLM Systems Lab

**llm-systems-lab · v1.0.0**

How does a sequence of token IDs become a trained decoder, a spam classifier or an instruction-following model? This repository traces those steps in PyTorch and tests the invariants that make each step work.

The architecture and teaching sequence follow Chapters 2–7 of Sebastian Raschka’s [*Build a Large Language Model (From Scratch)*](https://github.com/rasbt/LLMs-from-scratch). Local work includes modularization, input checks, batched generation fixes, CPU experiments, tests and measurements. Tokenization uses tiktoken’s GPT-2 BPE.

## Quickstart

From the repository root on Linux x86-64, use [uv](https://docs.astral.sh/uv/). Python 3.12, 3.13 and 3.14 passed the CPU tests. Use 3.12 for pretrained loading. The Linux lock selects CPU PyTorch. The repository defaults to Python 3.14 unless you specify a version.

```bash
uv sync --locked --python 3.12
source .venv/bin/activate
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MPLBACKEND=Agg
python -m pytest -q
python experiments/01_attention_basics.py
python experiments/02_attention_pipeline.py
python experiments/03_gpt_generation.py
python experiments/04_model_sizes.py
```

The default development install includes pytest, pandas and tqdm. Use `uv sync --locked --python 3.12 --no-dev` for core modules only. Optional extras are `classification`, `experiments` (progress bars) and `pretrained` (TensorFlow checkpoint reader). The tests run offline after installation. The tokenizer downloads its GPT-2 vocabulary on first use. Demo 03 uses random weights. Demo 04 counts parameters on the meta device.

## Code map

| Path | Role |
| --- | --- |
| `src/dataset.py`, `data/the_verdict.txt` | Chapter 2 corpus, GPT-2 encoding and shifted token windows |
| `src/attention.py`, `src/gpt.py` | Chapters 3–4 attention, embeddings, decoder blocks, generation and weight mapping |
| `src/training.py`, `src/gpt_download.py` | Chapter 5 language-model loss, optimization, sampling support and checkpoint import |
| `src/classification.py`, `src/instruction.py` | Chapters 6–7 task data, classification and instruction collation |
| `experiments/`, `tests/`, `.github/workflows/` | Runnable scripts, offline behavior tests and CPU CI |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Tensor shapes, module boundaries and training lifecycle |

The decoder adds token and positional embeddings, applies pre-normalized causal attention and feed-forward residual blocks, then projects normalized activations to vocabulary logits. Language modeling predicts the next token. Classification replaces the head. Instruction tuning retains the language-model objective and ignores trailing padding.

## Reproduce the CPU runs

Use the activated environment above. Each subshell isolates generated files. Rerunning replaces local outputs. The SMS and instruction experiments download real datasets even in test mode.

```bash
mkdir -p experiments/results/{05,06,07}
(cd experiments/results/05 && python ../../05_pretraining.py --test_mode)
(cd experiments/results/06 && python ../../06_class_finetune.py --test_mode)
(cd experiments/results/07 && python ../../07_instruction_finetuning.py --test_mode)
```

Chapter 5 saves loss and sampling plots, `model.pth` and `model_and_optimizer.pth`. Chapter 6 downloads UCI SMS Spam Collection and writes local CSV splits and plots. Chapter 7 downloads the companion instruction JSON and writes a loss plot, weights and `instruction-data-with-response-standalone.json`. Keep these artifacts private and load only trusted checkpoints.

For optional scoring, start Ollama on localhost port 11434 and install a local judge with `ollama pull granite4:3b` if missing. The following command uses that model instead of the script default `llama3`.

```bash
(cd experiments/results/07 && python ../../07_ollama_evaluate.py --file_path instruction-data-with-response-standalone.json --model granite4:3b)
```

### Pretrained GPT-2 and full workflows

```bash
uv sync --locked --python 3.12 --extra pretrained
(cd experiments/results/05 && python ../../05_pretraining.py --pretrained-only)
```

The pretrained check downloads roughly 500 MB of GPT-2 small weights in addition to the TensorFlow install. Python 3.14 attempted a local h5py build requiring HDF5 on the test host. The full scripts use separate working-directory caches.

For full runs, omit `--test_mode` from the three training commands after installing the pretrained extra. Chapter 5 trains a randomly initialized small GPT for ten epochs and then loads a separate GPT-2 small checkpoint. Chapter 6 adapts GPT-2 small for five epochs. Chapter 7 fine-tunes GPT-2 medium for two epochs and generates up to 256 tokens per test item. Expect multi-GB downloads and substantially higher memory and runtime. Full runs were not qualified on this CPU. Use separate output directories to retain smoke results.

## Measured CPU results

Ryzen 5 5500U, 14 GiB RAM, two PyTorch CPU threads, seed 123. Smoke runs used Python 3.14.5, PyTorch 2.16.0+cpu, tiktoken 0.13.0 and pandas 3.1.2. Timings cover standalone processes with cached datasets and tokenizer. Memory is process peak RSS from GNU time. These small models started from random weights.

| Run | Before | After | Elapsed | Peak RSS |
| --- | --- | --- | --- | --- |
| Ch5 story, train / validation cross-entropy | 10.9664 / 11.0048 | 10.9440 / 10.9877 | 16.00 s | 757 MiB |
| Ch6 SMS, test accuracy | 50.33% | 51.33% | 11.57 s | 467 MiB |
| Ch7 instructions, train / validation cross-entropy | 10.9125 / 10.9562 | 10.9012 / 10.9551 | 7.28 s | 821 MiB |

All three used one block, width 12, two heads and AdamW with weight decay 0.1. These runs check execution and give no evidence of useful language quality.

- **Ch5** used 1,211,112 parameters, context 256, dropout 0.1, batch 2 and learning rate 0.0004. One epoch processed 4,608 training tokens with 512 validation targets. For “Every effort moves you”, greedy output began `RV398selection Affairs` before training and `RVyzFelCRIP` afterward.
- **Ch6** trained 1,898 parameters with context 120, batch 8 and learning rate 0.00005 for five epochs. The balanced split contained 1,045 training, 149 validation and 300 test examples. Final validation accuracy was 53.02%. Both the prize offer and the dinner invitation were classified as spam.
- **Ch7** used 1,209,480 parameters, context 120, batch 8 and learning rate 0.00005. Each split used ten records. Dropping the partial training batch left one update per epoch, two updates total. Training loss samples shuffled batches. The first 32-token response began `.' Trogussia eastern injuries` and remained identical after training.
- **Local judge** Granite 4 3B (`granite4:3b`, model ID `845dbda0ea48`, temperature 0) returned ten valid scores averaging **77.50/100** in 32.24 s. The incoherent sample makes that score unreliable as a quality measure.

**Pretrained GPT-2 small, separate inference check.** Python 3.12.3 and TensorFlow 2.22.1 loaded the 124M checkpoint into 163,037,184 parameters with an untied output head. Sampling 25 tokens with top-k 50 and temperature 1.5 produced “Every effort moves you toward finding an ideal new way to practice something!” The process took 21.08 s and peaked at 2,108 MiB RSS, excluding the 14-minute weight download. No optimizer steps were performed.

The Python 3.12.3 quickstart reproduced all three smoke runs’ final metrics in a clean Git export.

## Future systems work

Compare manual attention with PyTorch scaled dot-product attention (SDPA) at increasing sequence lengths. Track peak memory, latency and tokens per second on constrained hardware. Then measure KV caching and precision changes against the same baseline.

## Attribution and license

Code is distributed under [Apache 2.0](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for chapter sources, adaptations and dataset terms. The repository includes Edith Wharton’s *The Verdict*. Pretrained weights and downloaded datasets are excluded.
