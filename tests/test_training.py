import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from gpt import GPTModel
from training import (
    calc_loss_batch,
    calc_loss_loader,
    evaluate_model,
    generate_and_print_sample,
    plot_losses,
    train_model_simple,
)


@pytest.fixture
def model():
    config = {
        "vocab_size": 32,
        "context_length": 8,
        "emb_dim": 16,
        "n_heads": 4,
        "n_layers": 2,
        "drop_rate": 0.0,
        "qkv_bias": False,
    }

    torch.manual_seed(123)
    model = GPTModel(config)
    model.eval()

    return model


@pytest.fixture
def data_loader():
    inputs = torch.tensor([
        [1, 2, 3, 4],
        [5, 6, 7, 8],
        [9, 10, 11, 12],
        [13, 14, 15, 16],
    ])

    targets = inputs + 1

    return DataLoader(
        TensorDataset(inputs, targets),
        batch_size=2,
        shuffle=False
    )


def test_calc_loss_batch(model, data_loader):
    inputs, targets = next(iter(data_loader))

    loss = calc_loss_batch(inputs, targets, model, "cpu")

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert loss.item() >= 0


def test_calc_loss_batch_matches_cross_entropy(model, data_loader):
    inputs, targets = next(iter(data_loader))

    with torch.no_grad():
        logits = model(inputs)

        expected_loss = torch.nn.functional.cross_entropy(
            logits.flatten(0, 1),
            targets.flatten()
        )

        actual_loss = calc_loss_batch(
            inputs, targets, model, "cpu"
        )

    torch.testing.assert_close(actual_loss, expected_loss)


def test_calc_loss_batch_supports_backpropagation(model, data_loader):
    inputs, targets = next(iter(data_loader))

    loss = calc_loss_batch(inputs, targets, model, "cpu")
    loss.backward()

    assert model.tok_emb.weight.grad is not None
    assert torch.isfinite(model.tok_emb.weight.grad).all()


def test_calc_loss_loader(model, data_loader):
    with torch.no_grad():
        expected_losses = [
            calc_loss_batch(inputs, targets, model, "cpu").item()
            for inputs, targets in data_loader
        ]

        actual_loss = calc_loss_loader(
            data_loader, model, "cpu"
        )

    expected_loss = sum(expected_losses) / len(expected_losses)

    assert actual_loss == pytest.approx(expected_loss)


def test_calc_loss_loader_limited_batches(model, data_loader):
    inputs, targets = next(iter(data_loader))

    with torch.no_grad():
        expected_loss = calc_loss_batch(
            inputs, targets, model, "cpu"
        ).item()

        actual_loss = calc_loss_loader(
            data_loader, model, "cpu", num_batches=1
        )

    assert actual_loss == pytest.approx(expected_loss)


def test_calc_loss_loader_excess_batches(model, data_loader):
    with torch.no_grad():
        expected_loss = calc_loss_loader(
            data_loader, model, "cpu"
        )

        actual_loss = calc_loss_loader(
            data_loader, model, "cpu", num_batches=100
        )

    assert actual_loss == pytest.approx(expected_loss)


def test_calc_loss_loader_empty(model):
    assert math.isnan(calc_loss_loader([], model, "cpu"))


class DummyTokenizer:
    def encode(self, text, *, allowed_special=None):
        return [ord(ch) % 32 for ch in text]

    def decode(self, token_ids):
        return "".join(chr(65 + (tid % 26)) for tid in token_ids)


def test_evaluate_model(model, data_loader):
    train_loss, val_loss = evaluate_model(model, data_loader, data_loader, "cpu", eval_iter=1)
    assert math.isfinite(train_loss)
    assert train_loss == pytest.approx(val_loss)
    assert model.training is True


def test_generate_and_print_sample(model, capsys):
    generate_and_print_sample(model, DummyTokenizer(), "cpu", "abc")
    captured = capsys.readouterr().out.strip()
    assert len(captured) == 53
    assert "\n" not in captured
    assert model.training is True


def test_train_model_simple(model, data_loader):
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.0)
    initial_weight = model.tok_emb.weight.detach().clone()

    train_losses, val_losses, tokens_seen = train_model_simple(
        model=model,
        train_loader=data_loader,
        val_loader=data_loader,
        optimizer=optimizer,
        device="cpu",
        num_epochs=3,
        eval_freq=1,
        eval_iter=2,
        start_context="ab",
        tokenizer=DummyTokenizer(),
    )

    assert len(train_losses) == len(val_losses) == len(tokens_seen) == 6
    assert tokens_seen == [8, 16, 24, 32, 40, 48]
    assert not torch.equal(model.tok_emb.weight, initial_weight)
    assert train_losses[-1] < train_losses[0]


def test_plot_losses(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(plt, "show", lambda: None)
    plot_losses([0.0, 0.5, 1.0], [8, 16, 24], [3.0, 2.5, 2.0], [3.1, 2.7, 2.2])
    plot_file = tmp_path / "loss-plot.pdf"
    assert plot_file.is_file()
    assert plot_file.stat().st_size > 0
    plt.close("all")

def test_checkpoint_resumes_same_update(tmp_path, monkeypatch):
    from pathlib import Path
    import runpy

    module = runpy.run_path(str(Path(__file__).resolve().parents[1] / "experiments/05_pretraining.py"))
    monkeypatch.chdir(tmp_path)
    config = dict(vocab_size=16, context_length=4, emb_dim=8, n_heads=2,
                  n_layers=1, drop_rate=0.0, qkv_bias=False)
    model = GPTModel(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

    def update(net, opt):
        opt.zero_grad()
        loss = calc_loss_batch(torch.tensor([[1, 2]]), torch.tensor([[2, 3]]), net, "cpu")
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()

    update(model, optimizer)
    restored, resumed = module["save_and_restore"](model, optimizer, config)
    update(model, optimizer)
    update(restored, resumed)
    torch.testing.assert_close(restored.state_dict(), model.state_dict())
