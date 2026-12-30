# Modified for LLM Systems Lab. See THIRD_PARTY_NOTICES.md for sources and changes.
# Copyright 2023-2026 Sebastian Raschka (Apache-2.0, see LICENSE).
"""Chapter 2 next-token datasets, adapted from Raschka's LLMs-from-scratch.

Upstream: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch02/01_main-chapter-code/dataloader.ipynb
Changes: validation, annotations, and isolation of tokenization from model code.
"""

from typing import Protocol

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset


class Tokenizer(Protocol):
    """Minimal interface needed by GPTDatasetV1."""

    def encode(self, text: str, *, allowed_special: set[str]) -> list[int]: ...


class GPTDatasetV1(Dataset):
    """Build overlapping input/target windows for next-token prediction.

    For input IDs [10, 11, 12, 13], target IDs are [11, 12, 13, 14].
    The final target is read from the next token in the original corpus.
    """

    def __init__(
        self,
        txt: str,
        tokenizer: Tokenizer,
        max_length: int,
        stride: int,
    ) -> None:
        if max_length < 1:
            raise ValueError("max_length must be positive")
        if stride < 1:
            raise ValueError("stride must be positive")

        token_ids = tokenizer.encode(
            txt,
            allowed_special={"<|endoftext|>"},
        )
        if len(token_ids) <= max_length:
            raise ValueError(
                "Not enough tokens: need at least max_length + 1 token IDs"
            )

        self.input_ids: list[Tensor] = []
        self.target_ids: list[Tensor] = []

        for start in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[start : start + max_length]
            target_chunk = token_ids[start + 1 : start + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk, dtype=torch.long))
            self.target_ids.append(torch.tensor(target_chunk, dtype=torch.long))

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        return self.input_ids[index], self.target_ids[index]


def create_dataloader_v1(
    txt: str,
    batch_size: int,
    max_length: int,
    stride: int,
    shuffle: bool = True,
    drop_last: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    """Use the existing GPT-2 BPE tokenizer and batch overlapping windows."""
    import tiktoken

    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    tokenizer = tiktoken.get_encoding("gpt2")
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
    )

def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text, allowed_special={'<|endoftext|>'})
    encoded_tensor = torch.tensor(encoded).unsqueeze(0) # add batch dimension
    return encoded_tensor


def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0) # remove batch dimension
    return tokenizer.decode(flat.tolist())