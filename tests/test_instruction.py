import torch

from instruction import InstructionDataset, custom_collate_fn, format_input


class DummyTokenizer:
    def encode(self, text: str) -> list[int]:
        return [ord(c) % 100 for c in text]


def test_format_input_with_and_without_input():
    with_input = {
        "instruction": "Convert to uppercase.",
        "input": "hello",
        "output": "HELLO",
    }
    without_input = {
        "instruction": "Say hi.",
        "input": "",
        "output": "Hi!",
    }

    formatted_with = format_input(with_input)
    assert "### Instruction:\nConvert to uppercase." in formatted_with
    assert "\n\n### Input:\nhello" in formatted_with

    formatted_without = format_input(without_input)
    assert "### Instruction:\nSay hi." in formatted_without
    assert "### Input:" not in formatted_without


def test_instruction_dataset_and_collate_fn():
    entries = [
        {"instruction": "A", "input": "", "output": "1"},
        {"instruction": "BB", "input": "CC", "output": "222"},
    ]
    dataset = InstructionDataset(entries, DummyTokenizer())
    assert len(dataset) == 2

    batch = [dataset[0], dataset[1]]
    inputs, targets = custom_collate_fn(batch, pad_token_id=50256, ignore_index=-100)
    assert inputs.shape == targets.shape
    assert inputs.shape[0] == 2
    assert (targets[0] == -100).sum() >= 1

    trunc_in, trunc_tgt = custom_collate_fn(
        batch, pad_token_id=50256, ignore_index=-100, allowed_max_length=10
    )
    assert trunc_in.shape == (2, 10)
    assert trunc_tgt.shape == (2, 10)
