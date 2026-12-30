# Third-party notices and attribution

## Sebastian Raschka — *Build a Large Language Model (From Scratch)*

Copyright 2023–2026 Sebastian Raschka.

Original repository: https://github.com/rasbt/LLMs-from-scratch
License: Apache License, Version 2.0: https://github.com/rasbt/LLMs-from-scratch/blob/main/LICENSE.txt
Book citation: https://github.com/rasbt/LLMs-from-scratch/blob/main/CITATION.cff

This project reorganizes and adapts the educational implementations from:

- `ch02/01_main-chapter-code/ch02.ipynb`
- `ch02/01_main-chapter-code/dataloader.ipynb`
- `ch03/01_main-chapter-code/ch03.ipynb`
- `ch03/01_main-chapter-code/multihead-attention.ipynb`
- `ch05/01_main-chapter-code/ch05.ipynb`
- `ch05/01_main-chapter-code/gpt_download.py`
- `ch06/01_main-chapter-code/ch06.ipynb`
- `ch06/01_main-chapter-code/gpt_class_finetune.py`
- `ch07/01_main-chapter-code/ch07.ipynb`
- `ch07/01_main-chapter-code/gpt_instruction_finetuning.py`
- `ch07/01_main-chapter-code/ollama_evaluate.py`

Changes include restructuring the code into importable modules, supporting batched attention in introductory examples, explicit input validation, a separate embeddings module, runnable experiment scripts, and new local tests/documentation. The architecture and original tutorial approach are credited to the book and its authorship; these changes are not a claim of algorithmic invention.

The full Apache License 2.0 text is included in `LICENSE`. Preserve the relevant upstream notices when redistributing adapted code, and mark future modifications clearly.

## Other dependencies and data

- **PyTorch**: https://pytorch.org/ — https://github.com/pytorch/pytorch
- **tiktoken** (GPT-2 tokenizer implementation): https://github.com/openai/tiktoken
- **Edith Wharton, *The Verdict***: literary example used in the companion code. The text is not redistributed in this scaffold. Verify the provenance and redistribution rights of any copy added to this repository.

Third-party dependencies are not vendored into this scaffold. Their own licenses remain applicable.
