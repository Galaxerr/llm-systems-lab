# Third-party notices and attribution

## Sebastian Raschka — *Build a Large Language Model (From Scratch)*

Copyright 2023–2026 Sebastian Raschka.

Original repository: https://github.com/rasbt/LLMs-from-scratch
License: Apache License, Version 2.0: https://github.com/rasbt/LLMs-from-scratch/blob/main/LICENSE.txt
Book citation: https://github.com/rasbt/LLMs-from-scratch/blob/main/CITATION.cff

This project reorganizes and adapts the educational implementations from:

- [ch02/01_main-chapter-code/ch02.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/01_main-chapter-code/ch02.ipynb)
- [ch02/01_main-chapter-code/dataloader.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/01_main-chapter-code/dataloader.ipynb)
- [ch03/01_main-chapter-code/ch03.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch03/01_main-chapter-code/ch03.ipynb)
- [ch03/01_main-chapter-code/multihead-attention.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch03/01_main-chapter-code/multihead-attention.ipynb)
- [Chapter 4 GPT implementation](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/01_main-chapter-code/ch04.ipynb)
- [ch05/01_main-chapter-code/ch05.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/01_main-chapter-code/ch05.ipynb)
- [ch05/01_main-chapter-code/gpt_download.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/01_main-chapter-code/gpt_download.py)
- [ch06/01_main-chapter-code/ch06.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch06/01_main-chapter-code/ch06.ipynb)
- [ch06/01_main-chapter-code/gpt_class_finetune.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch06/01_main-chapter-code/gpt_class_finetune.py)
- [ch07/01_main-chapter-code/ch07.ipynb](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch07/01_main-chapter-code/ch07.ipynb)
- [ch07/01_main-chapter-code/gpt_instruction_finetuning.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch07/01_main-chapter-code/gpt_instruction_finetuning.py)
- [ch07/01_main-chapter-code/ollama_evaluate.py](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch07/01_main-chapter-code/ollama_evaluate.py)

Changes include restructuring the code into importable modules, supporting batched attention in introductory examples, explicit input validation, embedding demonstrations, runnable experiment scripts, and new local tests/documentation. The architecture and original tutorial approach are credited to the book and its authorship; these changes are not a claim of algorithmic invention.

The full Apache License 2.0 text is included in `LICENSE`. Preserve the relevant upstream notices when redistributing adapted code, and mark future modifications clearly.

## Data and weights

- Edith Wharton, *The Verdict* (1908). The included `data/the_verdict.txt` matches [Raschka's sample](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/01_main-chapter-code/the-verdict.txt), Git blob `6b651c7cdfa3ebb7d7e9bfbd1420f6d220d47bc8`. [Project Gutenberg](https://www.gutenberg.org/ebooks/4533) lists the collection as public domain in the US. Check local rules outside the US.
- Almeida, T. & Hidalgo, J. (2011). [SMS Spam Collection](https://doi.org/10.24432/C5CC84). UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The experiment balances, relabels and splits the downloaded data locally.
- [Chapter 7 instruction data](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch07/01_main-chapter-code/instruction-data.json) and [OpenAI GPT-2 checkpoints](https://github.com/openai/gpt-2) are downloaded separately. No instruction records, SMS messages, generated response files or weights are bundled. Review source terms before redistributing them.
- Third-party libraries and Ollama models retain their respective licenses.
