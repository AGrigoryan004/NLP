import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
import matplotlib.pyplot as plt
import requests
from bs4 import BeautifulSoup
from collections import Counter

# =========================================
# 1. ՏԵՔՍՏԻ ԲԵՌՆՈՒՄ ԵՎ ՄԱՔՐՈՒՄ
# =========================================

def download_book_text(link):
    html = requests.get(link).text
    soup = BeautifulSoup(html, "html.parser")
    raw = soup.get_text(separator=" ")

    raw = raw.lower()
    for symbol in ['"', "“", "”", "‘", "’", "\n", "\r", "\t"]:
        raw = raw.replace(symbol, " ")

    tokens = raw.split()
    return tokens

book_url = "https://www.gutenberg.org/cache/epub/84/pg84-images.html"
words = download_book_text(book_url)

print("Token count:", len(words))
print("First words:", " ".join(words[:20]))

# =========================================
# 2. ԲԱՌԱՊԱՇԱՐ ԵՎ ԹՎԱՅՆԱՑՈՒՄ
# =========================================

def build_token_maps(token_list, min_freq=1):
    counts = Counter(token_list)

    word_to_num = {
        "<PAD>": 0,
        "<UNK>": 1
    }

    for token, freq in counts.items():
        if freq >= min_freq:
            word_to_num[token] = len(word_to_num)

    num_to_word = {idx: token for token, idx in word_to_num.items()}
    return word_to_num, num_to_word, counts

token_to_id, id_to_token, token_counts = build_token_maps(words, min_freq=1)
encoded_words = [token_to_id.get(w, 1) for w in words]

print("Unique words:", len(token_counts))
print("Vocabulary size:", len(token_to_id))
print("Encoded tokens:", len(encoded_words))

# =========================================
# 3. SEQUENCE-ՆԵՐԻ ՊԱՏՐԱՍՏՈՒՄ
# =========================================

SEQ_LEN = 100

def make_training_examples(token_ids, seq_len):
    x_data = []
    y_data = []

    for start in range(len(token_ids) - seq_len):
        piece = token_ids[start:start + seq_len]
        x_data.append(piece[:-1])
        y_data.append(piece[-1])

    return x_data, y_data

inputs, labels = make_training_examples(encoded_words, SEQ_LEN)

print("Total samples:", len(inputs))
print("Input sample length:", len(inputs[0]))
print("First target word:", id_to_token[labels[0]])

# =========================================
# 4. DATASET
# =========================================

class NextWordDataset(Dataset):
    def __init__(self, sequences, targets):
        self.sequences = torch.tensor(sequences, dtype=torch.long)
        self.targets = torch.tensor(targets, dtype=torch.long)

    def __len__(self):
        return self.targets.size(0)

    def __getitem__(self, index):
        return self.sequences[index], self.targets[index]

full_dataset = NextWordDataset(inputs, labels)

train_count = int(len(full_dataset) * 0.9)
valid_count = len(full_dataset) - train_count

train_part, valid_part = random_split(full_dataset, [train_count, valid_count])

train_stream = DataLoader(train_part, batch_size=64, shuffle=True)
valid_stream = DataLoader(valid_part, batch_size=64, shuffle=False)

sample_x, sample_y = next(iter(train_stream))
print("Train size:", train_count)
print("Validation size:", valid_count)
print("Batch X shape:", sample_x.shape)
print("Batch y shape:", sample_y.shape)

# =========================================
# 5. ՄՈԴԵԼ
# =========================================

class WordPredictor(nn.Module):
    def __init__(self, vocab_size, emb_size=80, hidden_size=160, drop_prob=0.25):
        super().__init__()
        self.lookup = nn.Embedding(vocab_size, emb_size, padding_idx=0)
        self.sequence_model = nn.RNN(
            input_size=emb_size,
            hidden_size=hidden_size,
            batch_first=True
        )
        self.regularizer = nn.Dropout(drop_prob)
        self.classifier = nn.Linear(hidden_size, vocab_size)

    def forward(self, batch_tokens):
        emb = self.lookup(batch_tokens)
        states, _ = self.sequence_model(emb)
        final_state = states[:, -1, :]
        final_state = self.regularizer(final_state)
        scores = self.classifier(final_state)
        return scores

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net = WordPredictor(vocab_size=len(token_to_id)).to(device)

param_total = sum(p.numel() for p in net.parameters())
print("Device:", device)
print("Parameter count:", f"{param_total:,}")
print(net)

# =========================================
# 6. TRAIN / VALID
# =========================================

optimizer = optim.Adam(net.parameters(), lr=0.001)
loss_fn = nn.CrossEntropyLoss()

def one_train_pass(model, loader, optimizer, criterion, clip_value=5.0):
    model.train()
    running_loss = 0.0

    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        optimizer.zero_grad()
        logits = model(batch_x)
        loss = criterion(logits, batch_y)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_value)
        optimizer.step()

        running_loss += loss.item()

    return running_loss / len(loader)

def one_valid_pass(model, loader, criterion):
    model.eval()
    running_loss = 0.0

    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            running_loss += loss.item()

    return running_loss / len(loader)

# =========================================
# 7. ՈՒՍՈՒՑՈՒՄ + EARLY STOPPING
# =========================================

MAX_EPOCHS = 15
WAIT = 3

best_valid = float("inf")
bad_epochs = 0
best_weights = None

loss_history_train = []
loss_history_valid = []

for epoch in range(MAX_EPOCHS):
    train_loss = one_train_pass(net, train_stream, optimizer, loss_fn)
    valid_loss = one_valid_pass(net, valid_stream, loss_fn)

    loss_history_train.append(train_loss)
    loss_history_valid.append(valid_loss)

    print(
        f"Epoch {epoch + 1:02d}/{MAX_EPOCHS} | "
        f"Train: {train_loss:.4f} | "
        f"Valid: {valid_loss:.4f}"
    )

    if valid_loss < best_valid:
        best_valid = valid_loss
        best_weights = copy.deepcopy(net.state_dict())
        bad_epochs = 0
    else:
        bad_epochs += 1
        if bad_epochs >= WAIT:
            print(f"\nStopped early at epoch {epoch + 1}")
            break

net.load_state_dict(best_weights)
print("\nBest validation loss:", round(best_valid, 4))

plt.figure(figsize=(8, 4))
plt.plot(range(1, len(loss_history_train) + 1), loss_history_train, marker="o", label="Train Loss")
plt.plot(range(1, len(loss_history_valid) + 1), loss_history_valid, marker="s", label="Validation Loss")
plt.title("Training Progress")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# =========================================
# 8. ՏԵՔՍՏԻ ԳԵՆԵՐԱՑԻԱ
# =========================================

CONTEXT_SIZE = SEQ_LEN - 1

def sample_next_word(model, context_ids, temp=1.0):
    x = torch.tensor([context_ids], dtype=torch.long).to(device)

    with torch.no_grad():
        logits = model(x)
        logits = logits / temp
        probs = torch.softmax(logits, dim=1)
        next_id = torch.multinomial(probs, num_samples=1).item()

    return next_id

def create_text(model, prompt, dictionary, reverse_dictionary, words_to_generate=80, temp=1.0):
    model.eval()

    prompt_tokens = prompt.lower().split()
    prompt_ids = [dictionary.get(tok, 1) for tok in prompt_tokens]

    history = [0] * max(0, CONTEXT_SIZE - len(prompt_ids)) + prompt_ids
    history = history[-CONTEXT_SIZE:]

    produced = prompt_tokens.copy()

    for _ in range(words_to_generate):
        predicted_id = sample_next_word(model, history, temp=temp)
        predicted_word = reverse_dictionary.get(predicted_id, "<UNK>")

        produced.append(predicted_word)
        history = history[1:] + [predicted_id]

    return " ".join(produced)

start_text = "the monster looked at me with"

print("=" * 60)
print("SEED TEXT")
print("=" * 60)
print(start_text)

for temp in [0.5, 1.0, 1.5]:
    generated = create_text(
        net,
        start_text,
        token_to_id,
        id_to_token,
        words_to_generate=100,
        temp=temp
    )
    print(f"\nTemperature = {temp}")
    print(generated)

# =========================================
# 9. ՎԵՐԼՈՒԾՈՒԹՅՈՒՆ
# =========================================

print("\n" + "=" * 60)
print("RESULT SUMMARY")
print("=" * 60)

best_train_loss = min(loss_history_train)
best_valid_loss = min(loss_history_valid)

print(f"Best train loss: {best_train_loss:.4f}")
print(f"Best valid loss: {best_valid_loss:.4f}")
print(f"Train perplexity: {np.exp(best_train_loss):.1f}")
print(f"Valid perplexity: {np.exp(best_valid_loss):.1f}")

for temp in [0.5, 1.0, 1.5]:
    generated = create_text(
        net,
        start_text,
        token_to_id,
        id_to_token,
        words_to_generate=100,
        temp=temp
    )
    generated_tokens = generated.split()
    unk_count = generated_tokens.count("<UNK>")

    print(
        f"Temperature {temp}: "
        f"{unk_count} unknown tokens "
        f"({100 * unk_count / len(generated_tokens):.1f}%)"
    )

train_ppl = [np.exp(x) for x in loss_history_train]
valid_ppl = [np.exp(x) for x in loss_history_valid]

plt.figure(figsize=(8, 4))
plt.plot(range(1, len(train_ppl) + 1), train_ppl, marker="o", label="Train Perplexity")
plt.plot(range(1, len(valid_ppl) + 1), valid_ppl, marker="s", label="Validation Perplexity")
plt.title("Perplexity by Epoch")
plt.xlabel("Epoch")
plt.ylabel("Perplexity")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()