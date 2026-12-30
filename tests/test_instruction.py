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


def test_only_padding_after_first_eos_is_ignored():
    inputs, targets = custom_collate_fn([[1, 2], [3, 4, 5, 6]], pad_token_id=9)
    assert inputs.tolist() == [[1, 2, 9, 9], [3, 4, 5, 6]]
    assert targets.tolist() == [[2, 9, -100, -100], [4, 5, 6, 9]]


def test_ollama_rejects_invalid_scores(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    import runpy
    import pytest

    script = Path(__file__).resolve().parents[1] / "experiments/07_ollama_evaluate.py"
    main = runpy.run_path(str(script))["main"]
    entries = [{"instruction": "say hi", "input": "", "output": "hi", "model_response": "hello"}] * 3
    path = tmp_path / "responses.json"
    path.write_text(json.dumps(entries))
    replies = iter(["bad", "-1", "101"])
    monkeypatch.setitem(main.__globals__, "query_model", lambda *args: next(replies))
    with pytest.raises(ValueError, match="No valid"):
        main(path)
