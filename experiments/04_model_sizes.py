# Modified for LLM Systems Lab. See THIRD_PARTY_NOTICES.md for sources and changes.
# Copyright 2023-2026 Sebastian Raschka (Apache-2.0, see LICENSE).
"""Count GPT-2 architecture parameters without allocating real model weights.

PyTorch's meta device creates only tensor metadata. This avoids allocating
hundreds of megabytes or gigabytes for GPT-2 Medium/Large/XL.
"""

import torch

from gpt import GPTModel, GPT_CONFIG_124M

GPT2_ARCHITECTURES = {
    "gpt2-small": (768, 12, 12),
    "gpt2-medium": (1024, 24, 16),
    "gpt2-large": (1280, 36, 20),
    "gpt2-xl": (1600, 48, 25),
}

def get_config(base_config: dict, model_name: str = "gpt2-small") -> dict:
    """Return a copy configured with a GPT-2 family architecture."""
    try:
        emb_dim, n_layers, n_heads = GPT2_ARCHITECTURES[model_name]
    except KeyError as exc:
        raise ValueError(f"Unknown GPT-2 architecture: {model_name}") from exc
    return {
        **base_config,
        "emb_dim": emb_dim,
        "n_layers": n_layers,
        "n_heads": n_heads,
    }

def main():
    for model_name in GPT2_ARCHITECTURES:
        cfg = get_config(GPT_CONFIG_124M, model_name)
        with torch.device("meta"):
            model = GPTModel(cfg)
        total = sum(p.numel() for p in model.parameters())
        head = sum(p.numel() for p in model.out_head.parameters())
        print(f"\n{model_name}:")
        print(f"  Actual parameters (untied): {total:,}")
        print(f"  Hypothetical parameters if head were tied: {total - head:,}")
        print(f"  Float32 parameter storage only: {total * 4 / 1024**2:,.1f} MiB")
        print("  Excludes activations, optimizer state, and runtime overhead")


if __name__ == "__main__":
    main()
