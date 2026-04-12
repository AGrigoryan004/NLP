import copy
import re
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
import requests
from bs4 import BeautifulSoup

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split


# =========================================================
# 1) ՏԵՔՍՏԻ ԲԵՌՆՈՒՄ ԵՎ ՄԱՔՐՈՒՄ
# =========================================================

BOOK_URL = "https://www.gutenberg.org/cache/epub/84/pg84-images.html"
SEQ_LEN = 100
BATCH = 64
EPOCHS = 15
STOP_PATIENCE = 3
LR = 1e-3


def download_book_text(link: str) -> str:
    page = requests.get(link)
    html = BeautifulSoup(page.text, "html.parser")
    text = html.get_text(separator=" ")

    text = text.lower()
    text = re.sub(r'["“”‘’\n\r\t]+', " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


# =========================================================
# 2) ԲԱՌԱՊԱՇԱՐԻ ԿԱՌՈՒՑՈՒՄ ԵՎ ԹՎԱՅՆԱՑՈՒՄ
# =========================================================

def build_dictionary(words):
    counts = defaultdict(int)
    for w in words:
        counts[w] += 1

    token_to_id = {"<PAD>": 0, "<UNK>": 1}
    for w in counts:
        token_to_id[w] = len(token_to_id)

    id_to_token = {idx: tok for tok, idx in token_to_id.items()}
    return token_to_id, id_to_token, counts


def words_to_ids(words, token_to_id):
    return [token_to_id.get(w, token_to_id["<UNK>"]) for w in words]


def make_samples(id_list, seq_len):
    x_data, y_data = [], []

    for start in range(len(id_list) - seq_len):
        part = id_list[start:start + seq_len]
        x_data.append(part[:-1])
        y_data.append(part[-1])

    return x_data, y_data


# =========================================================
# 3) DATASET
# =========================================================

class SequenceDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.tensor(features, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return self.labels.size(0)

    def __getitem__(self, index):
        return self.features[index], self.labels[index]


# =========================================================
# 4) ՄՈԴԵԼ
# =========================================================

class NextWordPredictor(nn.Module):
    def __init__(self, vocab_count, emb_size=64, rnn_hidden=128, rnn_layers=1, drop_rate=0.3):
        super().__init__()

        self.word_embed = nn.Embedding(
            num_embeddings=vocab_count,
            embedding_dim=emb_size,
            padding_idx=0
        )

        self.sequence_model = nn.LSTM(
            input_size=emb_size,
            hidden_size=rnn_hidden,
            num_layers=rnn_layers,
            batch_first=True
        )

        self.regularizer = nn.Dropout(drop_rate)
        self.classifier = nn.Linear(rnn_hidden, vocab_count)

    def forward(self, batch_x):
        emb = self.word_embed(batch_x)
        rnn_output, _ = self.sequence_model(emb)
        final_step = rnn_output[:, -1, :]
        logits = self.classifier(self.regularizer(final_step))
        return logits


# =========================================================
# 5) ՄԵԿ ԷՊՈԽԱՅԻ TRAIN / VALIDATION
# =========================================================

def train_one_round(model, loader, optimizer, loss_fn, run_device):
    model.train()
    total_loss = 0.0

    for batch_x, batch_y in loader:
        batch_x = batch_x.to(run_device)
        batch_y = batch_y.to(run_device)

        optimizer.zero_grad()
        logits = model(batch_x)
        loss = loss_fn(logits, batch_y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


def validate_one_round(model, loader, loss_fn, run_device):
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(run_device)
            batch_y = batch_y.to(run_device)

            logits = model(batch_x)
            loss = loss_fn(logits, batch_y)
            total_loss += loss.item()

    return total_loss / len(loader)


# =========================================================
# 6) ՄՈԴԵԼԻ ՈՒՍՈՒՑՈՒՄ
# =========================================================

def fit_model(model, train_loader, valid_loader, run_device, epochs=15, patience=3, lr=1e-3):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    best_valid = float("inf")
    best_weights = None
    wait = 0

    history_train = []
    history_valid = []

    for ep in range(epochs):
        train_loss = train_one_round(model, train_loader, optimizer, loss_fn, run_device)
        valid_loss = validate_one_round(model, valid_loader, loss_fn, run_device)

        history_train.append(train_loss)
        history_valid.append(valid_loss)

        print(
            f"Epoch {ep + 1:2d}/{epochs} | "
            f"Train: {train_loss:.4f} | Valid: {valid_loss:.4f}"
        )

        if valid_loss < best_valid:
            best_valid = valid_loss
            best_weights = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"\nTraining stopped early at epoch {ep + 1}")
                break

    if best_weights is not None:
        model.load_state_dict(best_weights)

    return history_train, history_valid, best_valid


# =========================================================
# 7) ՏԵՔՍՏԻ ԳԵՆԵՐԱՑԻԱ
# =========================================================

def sample_text(model, prompt, token_to_id, id_to_token, run_device, out_len=100, temp=1.0, context_len=99):
    model.eval()

    start_words = prompt.lower().split()
    start_ids = [token_to_id.get(w, token_to_id["<UNK>"]) for w in start_words]

    current = [token_to_id["<PAD>"]] * max(0, context_len - len(start_ids)) + start_ids
    current = current[-context_len:]

    produced = start_words[:]

    with torch.no_grad():
        for _ in range(out_len):
            x = torch.tensor([current], dtype=torch.long).to(run_device)
            logits = model(x)

            scaled = logits / temp
            probs = torch.softmax(scaled, dim=-1)
            next_id = torch.multinomial(probs, 1).item()

            produced.append(id_to_token.get(next_id, "<UNK>"))
            current = current[1:] + [next_id]

    return " ".join(produced)


# =========================================================
# 8) ԳՐԱՖԻԿՆԵՐ
# =========================================================

def show_loss_curves(train_hist, valid_hist):
    plt.figure(figsize=(8, 4))
    plt.plot(range(1, len(train_hist) + 1), train_hist, marker="o", label="Train Loss")
    plt.plot(range(1, len(valid_hist) + 1), valid_hist, marker="s", label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Progress")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def show_loss_and_perplexity(train_hist, valid_hist):
    train_ppl = [np.exp(v) for v in train_hist]
    valid_ppl = [np.exp(v) for v in valid_hist]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(range(1, len(train_hist) + 1), train_hist, marker="o", label="Train")
    axes[0].plot(range(1, len(valid_hist) + 1), valid_hist, marker="s", label="Validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(range(1, len(train_ppl) + 1), train_ppl, marker="o", label="Train")
    axes[1].plot(range(1, len(valid_ppl) + 1), valid_ppl, marker="s", label="Validation")
    axes[1].set_title("Perplexity")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


# =========================================================
# 9) ՀԻՄՆԱԿԱՆ ՀՈՍՔ
# =========================================================

raw = download_book_text(BOOK_URL)
word_list = raw.split()

print(f"Tokens: {len(word_list)}")
print(" ".join(word_list[:20]))

token_to_id, id_to_token, word_stats = build_dictionary(word_list)

print(f"Unique words: {len(word_stats)}")
print(f"Vocabulary size: {len(token_to_id)}")

encoded_text = words_to_ids(word_list, token_to_id)
print(f"Encoded length: {len(encoded_text)}")

X, Y = make_samples(encoded_text, SEQ_LEN)
print(f"Sequences: {len(X)}")
print(f"Input length: {len(X[0])}")
print(f"Example target: '{id_to_token[Y[0]]}'")

full_dataset = SequenceDataset(X, Y)
train_count = int(0.9 * len(full_dataset))
valid_count = len(full_dataset) - train_count

train_part, valid_part = random_split(full_dataset, [train_count, valid_count])

train_loader = DataLoader(train_part, batch_size=BATCH, shuffle=True)
valid_loader = DataLoader(valid_part, batch_size=BATCH, shuffle=False)

batch_x, batch_y = next(iter(train_loader))
print(f"Train: {train_count} | Val: {valid_count}")
print(f"Batch X: {batch_x.shape} | Batch Y: {batch_y.shape}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

net = NextWordPredictor(vocab_count=len(token_to_id)).to(device)
param_count = sum(p.numel() for p in net.parameters())
print(f"Parameters: {param_count:,}")
print(net)

train_hist, valid_hist, best_valid_loss = fit_model(
    model=net,
    train_loader=train_loader,
    valid_loader=valid_loader,
    run_device=device,
    epochs=EPOCHS,
    patience=STOP_PATIENCE,
    lr=LR
)

print(f"\nBest Validation Loss: {best_valid_loss:.4f}")
show_loss_curves(train_hist, valid_hist)

start_phrase = "the monster looked at me with"

print("=" * 60)
print(f"Seed: '{start_phrase}'")
print("=" * 60)

for temperature in [0.5, 1.0, 1.5]:
    print(f"\nTemperature {temperature}:")
    print(
        sample_text(
            model=net,
            prompt=start_phrase,
            token_to_id=token_to_id,
            id_to_token=id_to_token,
            run_device=device,
            out_len=100,
            temp=temperature,
            context_len=SEQ_LEN - 1
        )
    )

print("\n" + "=" * 60)
print("ANALYSIS")
print("=" * 60)

best_train_loss = min(train_hist)
print(f"\nBest Train Loss: {best_train_loss:.4f}")
print(f"Best Val Loss:   {best_valid_loss:.4f}")
print(f"Train Perplexity: {np.exp(best_train_loss):.1f}")
print(f"Val Perplexity:   {np.exp(best_valid_loss):.1f}")

print("\n<UNK> statistics:")
for temperature in [0.5, 1.0, 1.5]:
    generated = sample_text(
        model=net,
        prompt=start_phrase,
        token_to_id=token_to_id,
        id_to_token=id_to_token,
        run_device=device,
        out_len=100,
        temp=temperature,
        context_len=SEQ_LEN - 1
    )
    generated_words = generated.split()
    unk_count = generated_words.count("<UNK>")
    print(f"  Temperature {temperature}: {unk_count} <UNK> ({unk_count / len(generated_words) * 100:.1f}%)")

show_loss_and_perplexity(train_hist, valid_hist)