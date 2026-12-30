import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

pytest.importorskip("pandas")

from classification import (
    calc_accuracy_loader,
    calc_loss_batch,
    calc_loss_loader,
    classify_review,
    evaluate_model,
    train_classifier_simple,
)
from gpt import GPTModel


@pytest.fixture
def cls_model():
    cfg = {
        "vocab_size": 32,
        "context_length": 8,
        "emb_dim": 16,
        "n_heads": 4,
        "n_layers": 2,
        "drop_rate": 0.0,
        "qkv_bias": False,
    }
    torch.manual_seed(123)
    model = GPTModel(cfg)
    model.out_head = torch.nn.Linear(cfg["emb_dim"], 2)
    return model


@pytest.fixture
def cls_loader():
    inputs = torch.tensor([
        [1, 2, 3, 4],
        [5, 6, 7, 8],
        [9, 10, 11, 12],
        [13, 14, 15, 16],
    ])
    targets = torch.tensor([0, 1, 0, 1])
    return DataLoader(TensorDataset(inputs, targets), batch_size=2, shuffle=False)


def test_calc_loss_batch_and_loader(cls_model, cls_loader):
    inputs, targets = next(iter(cls_loader))
    loss = calc_loss_batch(inputs, targets, cls_model, "cpu")
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    avg_loss = calc_loss_loader(cls_loader, cls_model, "cpu")
    assert avg_loss >= 0.0


def test_calc_accuracy_and_evaluate(cls_model, cls_loader):
    acc = calc_accuracy_loader(cls_loader, cls_model, "cpu")
    assert 0.0 <= acc <= 1.0
    train_loss, val_loss = evaluate_model(cls_model, cls_loader, cls_loader, "cpu", eval_iter=1)
    assert train_loss == pytest.approx(val_loss)


def test_train_classifier_simple(cls_model, cls_loader):
    optimizer = torch.optim.AdamW(cls_model.parameters(), lr=1e-2)
    train_losses, val_losses, train_accs, val_accs, examples_seen = train_classifier_simple(
        cls_model, cls_loader, cls_loader, optimizer, "cpu", num_epochs=2, eval_freq=1, eval_iter=1
    )
    assert len(train_losses) == len(val_losses) == 4
    assert len(train_accs) == len(val_accs) == 2
    assert examples_seen == 8


def test_classify_review(cls_model):
    class DummyTokenizer:
        def encode(self, text):
            return [ord(c) % 32 for c in text]

    result = classify_review("win cash", cls_model, DummyTokenizer(), "cpu", max_length=6, pad_token_id=0)
    assert result in ("spam", "not spam")
