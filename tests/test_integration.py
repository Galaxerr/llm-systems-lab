"""Exercise the dataset → embedding → attention path without external downloads."""

import torch
from torch.utils.data import DataLoader

from dataset import GPTDatasetV1
from attention import MultiHeadAttention


class CharacterIdTokenizer:
    def encode(self, text: str, *, allowed_special: set[str]) -> list[int]:
        return [ord(char) % 32 for char in text]


def test_synthetic_end_to_end_forward_pass() -> None:
    dataset = GPTDatasetV1(
        "abcdefghijklmnopqrstuvwxyz", CharacterIdTokenizer(), max_length=4, stride=4
    )
    token_ids, targets = next(iter(DataLoader(dataset, batch_size=2)))

    torch.manual_seed(7)
    token_embeddings = torch.nn.Embedding(32, 16)
    position_embeddings = torch.nn.Embedding(8, 16)
    position_ids = torch.arange(token_ids.shape[1])
    input_embeddings = token_embeddings(token_ids) + position_embeddings(position_ids)
    attention = MultiHeadAttention(16, 16, context_length=8, dropout=0.0, num_heads=4)

    result = attention(input_embeddings)

    assert token_ids.shape == targets.shape == (2, 4)
    assert result.shape == (2, 4, 16)
    assert torch.equal(token_ids[:, 1:], targets[:, :-1])
    assert torch.isfinite(result).all()


def test_token_position_embedding_broadcast() -> None:
    torch.manual_seed(123)
    tokens = torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4]])
    token_embedding_layer = torch.nn.Embedding(100, 16)
    pos_embedding_layer = torch.nn.Embedding(8, 16)
    positions = torch.arange(tokens.shape[1])

    output = token_embedding_layer(tokens) + pos_embedding_layer(positions)

    assert output.shape == (2, 4, 16)
    assert torch.equal(output[0], output[1])
