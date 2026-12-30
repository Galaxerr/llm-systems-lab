# Modified for LLM Systems Lab. See THIRD_PARTY_NOTICES.md for sources and changes.
# Copyright 2023-2026 Sebastian Raschka (Apache-2.0, see LICENSE).
"""Chapter 4 greedy generation with random, UNTRAINED GPT weights.

    python experiments/03_gpt_generation.py
    python experiments/03_gpt_generation.py --prompt 'Every effort moves you'
"""

import argparse

import tiktoken
import torch

from gpt import GPTModel, generate_text_simple, GPT_CONFIG_124M


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default="Hello, I am")
    parser.add_argument("--new-tokens", type=int, default=6)
    parser.add_argument(
        "--full-size",
        action="store_true",
        help="Use the much larger 124M-style architecture",
    )
    args = parser.parse_args()

    cfg = GPT_CONFIG_124M if args.full_size else dict(
        GPT_CONFIG_124M, emb_dim=64, n_layers=2, n_heads=4, context_length=256
    )
    tokenizer = tiktoken.get_encoding("gpt2")
    token_ids = tokenizer.encode(args.prompt)
    if not token_ids:
        parser.error("Prompt must contain at least one token")

    torch.manual_seed(123)
    model = GPTModel(cfg)
    model.eval()  # Important: disable dropout during inference.

    idx = torch.tensor(token_ids, dtype=torch.long).unsqueeze(0)
    output_ids = generate_text_simple(
        model, idx, max_new_tokens=args.new_tokens, context_size=cfg["context_length"]
    )
    print("Token IDs:", output_ids.squeeze(0).tolist())
    print("Generated text:", tokenizer.decode(output_ids.squeeze(0).tolist()))
    print("Note: untrained model weights; output is not expected to be meaningful.")


if __name__ == "__main__":
    main()
