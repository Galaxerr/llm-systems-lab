# Modified for LLM Systems Lab. See THIRD_PARTY_NOTICES.md for sources and changes.
# Copyright 2023-2026 Sebastian Raschka (Apache-2.0, see LICENSE).
"""Chapter 3.3: demonstrate attention without learned parameters.

Run from the project root: python experiments/01_attention_basics.py
Based on https://github.com/rasbt/LLMs-from-scratch/blob/main/ch03/01_main-chapter-code/ch03.ipynb
"""

import torch


def main() -> None:
    # Three tokens, each represented by two numeric features.
    inputs = torch.tensor(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
        ]
    )

    # A dot product for each pair of tokens: shape (3, 3).
    scores = inputs @ inputs.T

    # Every row sums to 1 across the keys it attends to.
    weights = torch.softmax(scores, dim=-1)

    # Weighted sum of input vectors: shape (3, 2).
    context_vectors = weights @ inputs

    print("Input embeddings:\n", inputs)
    print("Pairwise dot-product scores:\n", scores)
    print("Attention weights:\n", weights)
    print("Context vectors:\n", context_vectors)

    assert scores.shape == (3, 3)
    assert context_vectors.shape == (3, 2)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(3))

    print("\nBasic attention demonstration passed.")


if __name__ == "__main__":
    main()
