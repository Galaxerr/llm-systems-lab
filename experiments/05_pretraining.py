# Modified for LLM Systems Lab. See THIRD_PARTY_NOTICES.md for sources and changes.
# Copyright 2023-2026 Sebastian Raschka (Apache-2.0, see LICENSE).
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import tiktoken
import torch

from dataset import (
    create_dataloader_v1,
    text_to_token_ids,
    token_ids_to_text
)
from gpt import (
    GPT_CONFIG_124M,
    GPTModel,
    generate,
    generate_text_simple,
    load_weights_into_gpt
)
from gpt_download import download_and_load_gpt2
from training import (
    calc_loss_loader,
    plot_losses,
    train_model_simple
)

def save_and_restore(model, optimizer, config):
    torch.save(model.state_dict(), "model.pth")
    torch.save({"model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict()}, "model_and_optimizer.pth")
    restored = GPTModel(config)
    restored.load_state_dict(torch.load("model.pth", map_location="cpu", weights_only=True))
    restored.eval()
    checkpoint = torch.load("model_and_optimizer.pth", map_location="cpu", weights_only=True)
    restored.load_state_dict(checkpoint["model_state_dict"])
    resumed = torch.optim.AdamW(restored.parameters())
    resumed.load_state_dict(checkpoint["optimizer_state_dict"])
    return restored, resumed


TRAIN_CONTEXT = 256


def pretrain(test_mode):
    config = dict(GPT_CONFIG_124M, context_length=TRAIN_CONTEXT)
    if test_mode:
        config.update(emb_dim=12, n_heads=2, n_layers=1)
    torch.manual_seed(123)
    model = GPTModel(config)
    print("Parameters:", sum(p.numel() for p in model.parameters()))
    model.eval()

    start_context = "Every effort moves you"
    tokenizer = tiktoken.get_encoding("gpt2")

    token_ids = generate_text_simple(
        model=model,
        idx=text_to_token_ids(start_context, tokenizer),
        max_new_tokens=10,
        context_size=config["context_length"]
    )

    print("Output text:\n", token_ids_to_text(token_ids, tokenizer))

    inputs = torch.tensor([[16833, 3626, 6100],   # ["every effort moves",
                           [40,    1107, 588]])   #  "I really like"]

    targets = torch.tensor([[3626, 6100, 345  ],  # [" effort moves you",
                            [1107,  588, 11311]]) #  " really like chocolate"]

    with torch.no_grad():
        logits = model(inputs)

    probas = torch.softmax(logits, dim=-1) # Probability of each token in vocabulary
    print(probas.shape) # Shape: (batch_size, num_tokens, vocab_size)

    token_ids = torch.argmax(probas, dim=-1, keepdim=True)
    print("Token IDs:\n", token_ids)

    print(f"Targets batch 1: {token_ids_to_text(targets[0], tokenizer)}")
    print(f"Outputs batch 1: {token_ids_to_text(token_ids[0].flatten(), tokenizer)}")

    text_idx = 0
    target_probas_1 = probas[text_idx, [0, 1, 2], targets[text_idx]]
    print("Text 1:", target_probas_1)

    text_idx = 1
    target_probas_2 = probas[text_idx, [0, 1, 2], targets[text_idx]]
    print("Text 2:", target_probas_2)

    # Compute logarithm of all token probabilities
    log_probas = torch.log(torch.cat((target_probas_1, target_probas_2)))
    print(log_probas)

    # Calculate the average probability for each token
    avg_log_probas = torch.mean(log_probas)
    print(avg_log_probas)

    ## CORSS ENTROPY LOSS ##
    neg_avg_log_probas = avg_log_probas * -1
    print(neg_avg_log_probas)

    ## Previous steps can be made using the "cross_entropy" function in PyTorch ##

    # Logits have shape (batch_size, num_tokens, vocab_size)
    print("Logits shape:", logits.shape)

    # Targets have shape (batch_size, num_tokens)
    print("Targets shape:", targets.shape)

    # Before using cross_entropy we want to flatten these tensors by combining them over the batch dimensions
    logits_flat = logits.flatten(0, 1)
    targets_flat = targets.flatten()

    print("Flattened logits:", logits_flat.shape)
    print("Flattened targets:", targets_flat.shape)

    loss = torch.nn.functional.cross_entropy(logits_flat, targets_flat)
    print(loss)

    ## PERPLEXITY ##
    perplexity = torch.exp(loss)
    print(perplexity)


    text_data = (Path(__file__).resolve().parents[1] / "data/the_verdict.txt").read_text(encoding="utf-8")
    total_characters = len(text_data)
    total_tokens = len(tokenizer.encode(text_data))

    print("Characters:", total_characters)
    print("Tokens:", total_tokens)

    # Train/validation ratio
    train_ratio = 0.90
    split_idx = int(train_ratio * len(text_data))
    train_data = text_data[:split_idx]
    val_data = text_data[split_idx:]


    torch.manual_seed(123)

    train_loader = create_dataloader_v1(
        train_data,
        batch_size=2,
        max_length=config["context_length"],
        stride=config["context_length"],
        drop_last=True,
        shuffle=True,
        num_workers=0
    )

    val_loader = create_dataloader_v1(
        val_data,
        batch_size=2,
        max_length=config["context_length"],
        stride=config["context_length"],
        drop_last=False,
        shuffle=False,
        num_workers=0
    )

    print("Train loader:")
    for x, y in train_loader:
        print(x.shape, y.shape)

    print("\nValidation loader:")
    for x, y in val_loader:
        print(x.shape, y.shape)

    train_tokens = 0
    for input_batch, target_batch in train_loader:
        train_tokens += input_batch.numel()

    val_tokens = 0
    for input_batch, target_batch in val_loader:
        val_tokens += input_batch.numel()

    print("Training tokens:", train_tokens)
    print("Validation tokens:", val_tokens)
    print("All tokens:", train_tokens + val_tokens)


    if test_mode:
        device = torch.device('cpu')
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        # Use PyTorch 2.9 or newer for stable mps results
        major, minor = map(int, torch.__version__.split(".")[:2])
        if (major, minor) >= (2, 9):
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device("cpu")


    print(f"Using {device} device.")


    model.to(device) # no assignment model = model.to(device) necessary for nn.Module classes


    torch.manual_seed(123) # For reproducibility due to the shuffling in the data loader

    with torch.no_grad(): # Disable gradient tracking for efficiency because we are not training, yet
        train_loss = calc_loss_loader(train_loader, model, device)
        val_loss = calc_loss_loader(val_loader, model, device)

    print("Training loss:", train_loss)
    print("Validation loss:", val_loss)


    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0004, weight_decay=0.1)

    num_epochs = 1 if test_mode else 10
    train_losses, val_losses, tokens_seen = train_model_simple(
        model, train_loader, val_loader, optimizer, device,
        num_epochs=num_epochs, eval_freq=5, eval_iter=5,
        start_context="Every effort moves you", tokenizer=tokenizer
    )

    model.eval()
    with torch.no_grad():
        print("Final train loss:", calc_loss_loader(train_loader, model, device))
        print("Final validation loss:", calc_loss_loader(val_loader, model, device))

    epochs_tensor = torch.linspace(0, num_epochs, len(train_losses))
    plot_losses(epochs_tensor, tokens_seen, train_losses, val_losses)


    # NEW: use CPU here as inference is cheap with
    # this model and to ensure readers get same results in the
    # remaining sections of this book
    inference_device = torch.device("cpu")

    model.to(inference_device)
    model.eval()

    tokenizer = tiktoken.get_encoding("gpt2")

    token_ids = generate_text_simple(
        model=model,
        idx=text_to_token_ids("Every effort moves you", tokenizer).to(inference_device),
        max_new_tokens=25,
        context_size=config["context_length"]
    )

    print("Output text:\n", token_ids_to_text(token_ids, tokenizer))

    vocab = {
        "closer": 0,
        "every": 1,
        "effort": 2,
        "forward": 3,
        "inches": 4,
        "moves": 5,
        "pizza": 6,
        "toward": 7,
        "you": 8,
    }

    inverse_vocab = {v: k for k, v in vocab.items()}

    # Suppose input is "every effort moves you", and the LLM
    # returns the following logits for the next token:
    next_token_logits = torch.tensor(
        [4.51, 0.89, -1.90, 6.75, 1.63, -1.62, -1.89, 6.28, 1.79]
    )

    probas = torch.softmax(next_token_logits, dim=0)
    next_token_id = torch.argmax(probas).item()

    # The next generated token is then as follows:
    print(inverse_vocab[next_token_id])

    torch.manual_seed(123)
    next_token_id = torch.multinomial(probas, num_samples=1).item()
    print(inverse_vocab[next_token_id])

    def print_sampled_tokens(probas):
        torch.manual_seed(123) # Manual seed for reproducibility
        sample = [torch.multinomial(probas, num_samples=1).item() for i in range(1_000)]
        sampled_ids = torch.bincount(torch.tensor(sample), minlength=len(probas))
        for i, freq in enumerate(sampled_ids):
            print(f"{freq} x {inverse_vocab[i]}")

    print_sampled_tokens(probas)

    def softmax_with_temperature(logits, temperature):
        scaled_logits = logits / temperature
        return torch.softmax(scaled_logits, dim=0)

    # Temperature values
    temperatures = [1, 0.1, 5]  # Original, higher confidence, and lower confidence

    # Calculate scaled probabilities
    scaled_probas = [softmax_with_temperature(next_token_logits, T) for T in temperatures]

    # Plotting
    x = torch.arange(len(vocab))
    bar_width = 0.15

    fig, ax = plt.subplots(figsize=(5, 3))
    for i, T in enumerate(temperatures):
        rects = ax.bar(x + i * bar_width, scaled_probas[i], bar_width, label=f'Temperature = {T}')

    ax.set_ylabel('Probability')
    ax.set_xticks(x)
    ax.set_xticklabels(vocab.keys(), rotation=90)
    ax.legend()

    plt.tight_layout()
    plt.savefig("temperature-plot.pdf")
    plt.show()

    print_sampled_tokens(scaled_probas[1])
    print_sampled_tokens(scaled_probas[2])

    top_k = 3
    top_logits, top_pos = torch.topk(next_token_logits, top_k)

    print("Top logits:", top_logits)
    print("Top positions:", top_pos)

    new_logits = torch.where(
        condition=next_token_logits < top_logits[-1],
        input=torch.tensor(float("-inf")),
        other=next_token_logits
    )

    print(new_logits)

    topk_probas = torch.softmax(new_logits, dim=0)
    print(topk_probas)

    torch.manual_seed(123)

    token_ids = generate(
        model=model,
        idx=text_to_token_ids("Every effort moves you", tokenizer).to(inference_device),
        max_new_tokens=15,
        context_size=config["context_length"],
        top_k=25,
        temperature=1.4
    )

    print("Output text:\n", token_ids_to_text(token_ids, tokenizer))

    save_and_restore(model, optimizer, config)


def pretrained():
    tokenizer = tiktoken.get_encoding("gpt2")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, params = download_and_load_gpt2(model_size="124M", models_dir="gpt2")
    config = dict(GPT_CONFIG_124M, qkv_bias=True, drop_rate=0.0)
    gpt = GPTModel(config)
    load_weights_into_gpt(gpt, params)
    gpt.to(device).eval()
    print("Loaded GPT-2 124M parameters:", sum(p.numel() for p in gpt.parameters()))
    torch.manual_seed(123)

    token_ids = generate(
        model=gpt,
        idx=text_to_token_ids("Every effort moves you", tokenizer).to(device),
        max_new_tokens=25,
        context_size=config["context_length"],
        top_k=50,
        temperature=1.5
    )

    print("Output text:\n", token_ids_to_text(token_ids, tokenizer))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--test_mode", action="store_true", help="One small CPU epoch, no pretrained weights")
    modes.add_argument("--pretrained-only", action="store_true", help="Only load and sample GPT-2 124M")
    args = parser.parse_args()
    if not args.pretrained_only:
        pretrain(args.test_mode)
    if not args.test_mode:
        pretrained()
