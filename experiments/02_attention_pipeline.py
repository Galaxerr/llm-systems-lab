# Modified for LLM Systems Lab. See THIRD_PARTY_NOTICES.md for sources and changes.
# Copyright 2023-2026 Sebastian Raschka (Apache-2.0, see LICENSE).
"""Chapter 2 + 3: run a forward pass from text through multi-head attention.

This is not training and does not generate text. No parameters are optimized.
Run: python experiments/02_attention_pipeline.py --data data/the_verdict.txt
"""

import argparse
from pathlib import Path

import torch

from dataset import create_dataloader_v1
from attention import MultiHeadAttention


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data/the_verdict.txt",
        help="Path to local text file, relative to the current directory",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--sequence-length", type=int, default=4)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--embedding-dim", type=int, default=256)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--context-length", type=int, default=1024)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.data.is_file():
        raise SystemExit(
            f"Cannot find dataset at {args.data}. "
            "Place your local 'the_verdict.txt' in data/ or pass --data."
        )
    if args.sequence_length > args.context_length:
        raise SystemExit("--sequence-length cannot exceed --context-length")

    torch.manual_seed(123)
    raw_text = args.data.read_text(encoding="utf-8")

    dataloader = create_dataloader_v1(
        raw_text,
        batch_size=args.batch_size,
        max_length=args.sequence_length,
        stride=args.stride,
        shuffle=False,
    )
    try:
        token_ids, target_ids = next(iter(dataloader))
    except StopIteration as exc:
        raise SystemExit(
            "Not enough sliding windows for a complete batch. "
            "Reduce --batch-size or use a longer text."
        ) from exc

    # Keep the Chapter 2 embedding exercise here rather than introducing
    # an embeddings.py module: this demo instantiates the two PyTorch layers.
    token_embedding_layer = torch.nn.Embedding(50257, args.embedding_dim)
    pos_embedding_layer = torch.nn.Embedding(
        args.context_length, args.embedding_dim
    )
    attention = MultiHeadAttention(
        d_in=args.embedding_dim,
        d_out=args.embedding_dim,
        context_length=args.context_length,
        dropout=0.0,
        num_heads=args.num_heads,
    )
    attention.eval()

    with torch.no_grad():
        token_embeddings = token_embedding_layer(token_ids)
        position_ids = torch.arange(token_ids.shape[1], device=token_ids.device)
        position_embeddings = pos_embedding_layer(position_ids)
        # Broadcasting: (B, T, D) + (T, D) -> (B, T, D).
        input_embeddings = token_embeddings + position_embeddings
        attention_output = attention(input_embeddings)

    assert input_embeddings.shape == attention_output.shape
    assert torch.isfinite(attention_output).all()
    assert torch.equal(token_ids[:, 1:], target_ids[:, :-1])

    print("Token ID batch:     ", tuple(token_ids.shape))
    print("Next-token targets: ", tuple(target_ids.shape))
    print("Input embeddings:   ", tuple(input_embeddings.shape))
    print("Attention output:   ", tuple(attention_output.shape))
    print("Forward pass completed; weights remain randomly initialized.")


if __name__ == "__main__":
    main()
