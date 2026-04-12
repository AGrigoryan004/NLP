import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
import numpy as np
import random
import re
import unicodedata
import matplotlib.pyplot as plt

# =========================================
# 1. ՏԵՔՍՏԻ ՄՇԱԿՈՒՄ ԵՎ ՏՎՅԱԼՆԵՐԻ ԲԵՌՆՈՒՄ
# =========================================

def strip_accents(text):
    return ''.join(
        ch for ch in unicodedata.normalize("NFD", text)
        if unicodedata.category(ch) != "Mn"
    )

def normalize_english(text):
    text = strip_accents(text.lower().strip())
    text = re.sub(r"[^a-zA-Z.!?]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def normalize_russian(text):
    text = text.lower().strip()
    text = re.sub(r"[^а-яёА-ЯЁ.!?]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def read_parallel_corpus(path, limit=30000, max_words=15):
    samples = []

    with open(path, "r", encoding="utf-8") as file:
        for row in file:
            parts = row.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue

            src_text = normalize_english(parts[0])
            tgt_text = normalize_russian(parts[1])

            if len(src_text.split()) <= max_words and len(tgt_text.split()) <= max_words:
                samples.append((src_text, tgt_text))

            if len(samples) >= limit:
                break

    random.shuffle(samples)
    return samples

corpus = read_parallel_corpus("rus.txt", limit=30000, max_words=15)

print(f"Loaded sentence pairs: {len(corpus)}")
for src, tgt in corpus[:5]:
    print("EN:", src)
    print("RU:", tgt)
    print()

# =========================================
# 2. ԲԱՌԱՐԱՆՆԵՐ
# =========================================

class TokenMapper:
    def __init__(self, language_name):
        self.language_name = language_name
        self.token_to_id = {
            "<pad>": 0,
            "<bos>": 1,
            "<eos>": 2,
            "<unk>": 3
        }
        self.id_to_token = {
            0: "<pad>",
            1: "<bos>",
            2: "<eos>",
            3: "<unk>"
        }
        self.size = 4

    def add_text(self, text):
        for token in text.split():
            self.add_token(token)

    def add_token(self, token):
        if token not in self.token_to_id:
            self.token_to_id[token] = self.size
            self.id_to_token[self.size] = token
            self.size += 1

src_vocab = TokenMapper("english")
tgt_vocab = TokenMapper("russian")

cut = int(len(corpus) * 0.9)
train_data_pairs = corpus[:cut]
valid_data_pairs = corpus[cut:]

for src, tgt in train_data_pairs:
    src_vocab.add_text(src)
    tgt_vocab.add_text(tgt)

print(f"English vocab: {src_vocab.size}")
print(f"Russian vocab: {tgt_vocab.size}")
print(f"Train: {len(train_data_pairs)} | Valid: {len(valid_data_pairs)}")

# =========================================
# 3. DATASET + COLLATE
# =========================================

class BilingualDataset(Dataset):
    def __init__(self, sentence_pairs, src_dict, tgt_dict):
        self.sentence_pairs = sentence_pairs
        self.src_dict = src_dict
        self.tgt_dict = tgt_dict

    def __len__(self):
        return len(self.sentence_pairs)

    def __getitem__(self, index):
        src_sentence, tgt_sentence = self.sentence_pairs[index]

        src_ids = [
            self.src_dict.token_to_id.get(word, self.src_dict.token_to_id["<unk>"])
            for word in src_sentence.split()
        ]

        tgt_ids = [self.tgt_dict.token_to_id["<bos>"]] + [
            self.tgt_dict.token_to_id.get(word, self.tgt_dict.token_to_id["<unk>"])
            for word in tgt_sentence.split()
        ] + [self.tgt_dict.token_to_id["<eos>"]]

        return (
            torch.tensor(src_ids, dtype=torch.long),
            torch.tensor(tgt_ids, dtype=torch.long)
        )

def make_batch(batch):
    src_list, tgt_list = zip(*batch)

    src_padded = nn.utils.rnn.pad_sequence(
        src_list,
        batch_first=False,
        padding_value=0
    )
    tgt_padded = nn.utils.rnn.pad_sequence(
        tgt_list,
        batch_first=False,
        padding_value=0
    )

    return src_padded, tgt_padded

train_set = BilingualDataset(train_data_pairs, src_vocab, tgt_vocab)
valid_set = BilingualDataset(valid_data_pairs, src_vocab, tgt_vocab)

train_iter = DataLoader(train_set, batch_size=64, shuffle=True, collate_fn=make_batch)
valid_iter = DataLoader(valid_set, batch_size=64, shuffle=False, collate_fn=make_batch)

sample_src, sample_tgt = next(iter(train_iter))
print("Sample source batch shape:", sample_src.shape)
print("Sample target batch shape:", sample_tgt.shape)

# =========================================
# 4. ՄՈԴԵԼ
# =========================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

EMB_SIZE = 256
HID_SIZE = 1024
DROP_RATE = 0.3

class SourceEncoder(nn.Module):
    def __init__(self, vocab_count, emb_size, hid_size, drop_rate):
        super().__init__()
        self.embedding_layer = nn.Embedding(vocab_count, emb_size, padding_idx=0)
        self.dropout_layer = nn.Dropout(drop_rate)
        self.recurrent_layer = nn.LSTM(emb_size, hid_size)

    def forward(self, source_tokens):
        x = self.embedding_layer(source_tokens)
        x = self.dropout_layer(x)
        _, (hidden_state, cell_state) = self.recurrent_layer(x)
        return hidden_state, cell_state

class TargetDecoder(nn.Module):
    def __init__(self, vocab_count, emb_size, hid_size, drop_rate):
        super().__init__()
        self.embedding_layer = nn.Embedding(vocab_count, emb_size, padding_idx=0)
        self.dropout_layer = nn.Dropout(drop_rate)
        self.recurrent_layer = nn.LSTM(emb_size, hid_size)
        self.classifier = nn.Linear(hid_size, vocab_count)

    def forward(self, input_token, hidden_state, cell_state):
        input_token = input_token.unsqueeze(0)
        emb = self.embedding_layer(input_token)
        emb = self.dropout_layer(emb)

        out, (hidden_state, cell_state) = self.recurrent_layer(emb, (hidden_state, cell_state))
        logits = self.classifier(out.squeeze(0))

        return logits, hidden_state, cell_state

class TranslatorNet(nn.Module):
    def __init__(self, encoder, decoder, run_device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.run_device = run_device

    def forward(self, source, target, teacher_rate=0.5):
        batch_size = source.shape[1]
        target_len = target.shape[0]
        vocab_size = self.decoder.classifier.out_features

        all_outputs = torch.zeros(target_len, batch_size, vocab_size, device=self.run_device)

        hidden_state, cell_state = self.encoder(source)
        current_token = target[0]

        for step in range(1, target_len):
            logits, hidden_state, cell_state = self.decoder(current_token, hidden_state, cell_state)
            all_outputs[step] = logits

            use_teacher = random.random() < teacher_rate
            predicted_token = logits.argmax(dim=1)
            current_token = target[step] if use_teacher else predicted_token

        return all_outputs

encoder_net = SourceEncoder(src_vocab.size, EMB_SIZE, HID_SIZE, DROP_RATE)
decoder_net = TargetDecoder(tgt_vocab.size, EMB_SIZE, HID_SIZE, DROP_RATE)
seq2seq_model = TranslatorNet(encoder_net, decoder_net, device).to(device)

param_count = sum(p.numel() for p in seq2seq_model.parameters() if p.requires_grad)
print(f"Trainable params: {param_count:,}")
print(seq2seq_model)

# =========================================
# 5. TRAIN / VALID FUNCTIONS
# =========================================

optimizer = optim.Adam(seq2seq_model.parameters(), lr=0.001)
loss_function = nn.CrossEntropyLoss(ignore_index=0)

def run_train_epoch(model, loader, optimizer, criterion, grad_clip=1.0):
    model.train()
    total_loss = 0.0

    for source_batch, target_batch in loader:
        source_batch = source_batch.to(device)
        target_batch = target_batch.to(device)

        optimizer.zero_grad()

        predictions = model(source_batch, target_batch, teacher_rate=0.5)

        pred_flat = predictions[1:].reshape(-1, predictions.shape[-1])
        target_flat = target_batch[1:].reshape(-1)

        loss = criterion(pred_flat, target_flat)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)

def run_validation(model, loader, criterion):
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for source_batch, target_batch in loader:
            source_batch = source_batch.to(device)
            target_batch = target_batch.to(device)

            predictions = model(source_batch, target_batch, teacher_rate=0.0)

            pred_flat = predictions[1:].reshape(-1, predictions.shape[-1])
            target_flat = target_batch[1:].reshape(-1)

            loss = criterion(pred_flat, target_flat)
            total_loss += loss.item()

    return total_loss / len(loader)

# =========================================
# 6. ՈՒՍՈՒՑՈՒՄ
# =========================================

EPOCHS = 20
lowest_val_loss = float("inf")
train_curve = []
valid_curve = []

for epoch in range(EPOCHS):
    train_loss = run_train_epoch(seq2seq_model, train_iter, optimizer, loss_function)
    valid_loss = run_validation(seq2seq_model, valid_iter, loss_function)

    train_curve.append(train_loss)
    valid_curve.append(valid_loss)

    if valid_loss < lowest_val_loss:
        lowest_val_loss = valid_loss
        torch.save(seq2seq_model.state_dict(), "translator_best.pt")

    print(
        f"Epoch {epoch+1:02d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Valid Loss: {valid_loss:.4f} | "
        f"Train PPL: {np.exp(train_loss):.2f} | "
        f"Valid PPL: {np.exp(valid_loss):.2f}"
    )

print("\nBest validation loss:", round(lowest_val_loss, 4))

plt.figure(figsize=(8, 4))
plt.plot(range(1, EPOCHS + 1), train_curve, marker="o", label="Train")
plt.plot(range(1, EPOCHS + 1), valid_curve, marker="s", label="Validation")
plt.title("Loss per Epoch")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# =========================================
# 7. ԹԱՐԳՄԱՆՈՒԹՅԱՆ ՖՈՒՆԿՑԻԱ
# =========================================

seq2seq_model.load_state_dict(torch.load("translator_best.pt", map_location=device))
seq2seq_model.eval()

def predict_translation(english_text, max_steps=50):
    english_text = normalize_english(english_text)

    src_ids = [
        src_vocab.token_to_id.get(word, src_vocab.token_to_id["<unk>"])
        for word in english_text.split()
    ]

    source_tensor = torch.tensor(src_ids, dtype=torch.long).unsqueeze(1).to(device)

    with torch.no_grad():
        hidden_state, cell_state = seq2seq_model.encoder(source_tensor)

    next_token = torch.tensor([tgt_vocab.token_to_id["<bos>"]], dtype=torch.long).to(device)
    result_words = []

    with torch.no_grad():
        for _ in range(max_steps):
            logits, hidden_state, cell_state = seq2seq_model.decoder(
                next_token, hidden_state, cell_state
            )

            predicted_id = logits.argmax(dim=1).item()
            predicted_word = tgt_vocab.id_to_token[predicted_id]

            if predicted_word == "<eos>":
                break

            result_words.append(predicted_word)
            next_token = torch.tensor([predicted_id], dtype=torch.long).to(device)

    return " ".join(result_words)

# =========================================
# 8. ՕՐԻՆԱԿՆԵՐ
# =========================================

print("=" * 60)
print("SAMPLE TRANSLATIONS")
print("=" * 60)

examples = [
    "i love you",
    "he is very old",
    "she is beautiful",
    "we are going home",
    "i don t know",
    "let s go",
    "how are you",
    "i am happy",
    "the cat is here",
    "good morning"
]

for sentence in examples:
    translated = predict_translation(sentence)
    print("EN:", sentence)
    print("RU:", translated)
    print()

print("=" * 60)
print("VALIDATION EXAMPLES")
print("=" * 60)

for src_text, true_text in valid_data_pairs[:8]:
    pred_text = predict_translation(src_text)
    print("EN:   ", src_text)
    print("TRUE: ", true_text)
    print("PRED: ", pred_text)
    print()