"""Dataset tests without network, downloaded tokenizer vocabulary or story data."""

import pytest
import torch

from dataset import GPTDatasetV1


class DummyTokenizer:
    def encode(self, text: str, *, allowed_special: set[str]) -> list[int]:
        assert "<|endoftext|>" in allowed_special
        return list(range(len(text)))


def test_sliding_window_targets_are_shifted_by_one() -> None:
    # Sixteen dummy tokens, window of four, sliding by four.
    dataset = GPTDatasetV1("abcdefghijklmnop", DummyTokenizer(), 4, 4)

    assert len(dataset) == 3
    inputs, targets = dataset[0]
    assert inputs.tolist() == [0, 1, 2, 3]
    assert targets.tolist() == [1, 2, 3, 4]
    assert inputs.dtype == torch.long
    assert torch.equal(inputs[1:], targets[:-1])

    later_inputs, later_targets = dataset[1]
    assert later_inputs.tolist() == [4, 5, 6, 7]
    assert later_targets.tolist() == [5, 6, 7, 8]


def test_overlap_when_stride_is_smaller_than_window() -> None:
    dataset = GPTDatasetV1("abcdefghijklmnop", DummyTokenizer(), 4, 2)
    assert len(dataset) == 6
    assert dataset[0][0].tolist() == [0, 1, 2, 3]
    assert dataset[1][0].tolist() == [2, 3, 4, 5]


@pytest.mark.parametrize("max_length,stride", [(0, 1), (4, 0), (-1, 2)])
def test_invalid_window_parameters(max_length: int, stride: int) -> None:
    with pytest.raises(ValueError):
        GPTDatasetV1("abcdefghijklmnop", DummyTokenizer(), max_length, stride)


def test_reject_short_corpus() -> None:
    with pytest.raises(ValueError, match="Not enough tokens"):
        GPTDatasetV1("abcd", DummyTokenizer(), max_length=4, stride=1)


def test_chapter5_validation_split_fits_training_context():
    import runpy
    from pathlib import Path

    chapter = runpy.run_path(str(Path(__file__).resolve().parents[1] / "experiments/05_pretraining.py"))
    # GPT-2 BPE count for the final 10% of the bundled story, measured offline.
    assert 0 < chapter["TRAIN_CONTEXT"] < 534
