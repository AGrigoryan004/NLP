import os
import json
import urllib.request
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import seaborn as sns

# =========================================================
# ԿԱՐԳԱՎՈՐՈՒՄՆԵՐ
# =========================================================
VOCAB_LIMIT = 10000
SEQ_LEN = 256
EMB_SIZE = 100
HID_SIZE = 128
BATCH_SIZE = 64
EPOCHS = 10
LR = 0.001

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================================================
# ՏՎՅԱԼՆԵՐԻ ՆԵՐԲԵՌՆՈՒՄ
# =========================================================
def download_if_missing(url, filename):
    if not os.path.exists(filename):
        print(f"Downloading {filename} ...")
        urllib.request.urlretrieve(url, filename)
        print(f"{filename} downloaded.")


def load_imdb():
    imdb_data_url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/imdb.npz"
    imdb_words_url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/imdb_word_index.json"

    data_file = "imdb.npz"
    words_file = "imdb_word_index.json"

    download_if_missing(imdb_data_url, data_file)
    download_if_missing(imdb_words_url, words_file)

    raw_data = np.load(data_file, allow_pickle=True)
    train_x, train_y = raw_data["x_train"], raw_data["y_train"]
    test_x, test_y = raw_data["x_test"], raw_data["y_test"]

    with open(words_file, "r", encoding="utf-8") as f:
        word_to_index = json.load(f)

    index_to_word = {idx + 3: word for word, idx in word_to_index.items()}
    index_to_word[0] = "<PAD>"
    index_to_word[1] = "<START>"
    index_to_word[2] = "<UNK>"

    # Սահմանափակում ենք բառարանի չափը
    train_x = [[token if token < VOCAB_LIMIT else VOCAB_LIMIT - 1 for token in seq] for seq in train_x]
    test_x = [[token if token < VOCAB_LIMIT else VOCAB_LIMIT - 1 for token in seq] for seq in test_x]

    print("Train samples:", len(train_x))
    print("Test samples :", len(test_x))
    print("Example label :", train_y[0], "->", "Positive" if train_y[0] == 1 else "Negative")
    print("Example text  :", " ".join(index_to_word.get(i, "?") for i in train_x[0][:15]))

    return train_x, train_y, test_x, test_y


# =========================================================
# ՏԵՔՍՏԻ ՊԱՏՐԱՍՏՈՒՄ
# =========================================================
def fix_length(sequence, target_len):
    arr = sequence[:target_len]
    if len(arr) < target_len:
        arr = arr + [0] * (target_len - len(arr))
    return arr


class ReviewDataset(Dataset):
    def __init__(self, texts, labels, max_len):
        self.features = [torch.tensor(fix_length(txt, max_len), dtype=torch.long) for txt in texts]
        self.targets = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return self.features[index], self.targets[index]


# =========================================================
# ՄՈԴԵԼ
# =========================================================
class TextClassifier(nn.Module):
    def __init__(self, cell_name):
        super().__init__()

        self.cell_name = cell_name
        self.embedding = nn.Embedding(num_embeddings=VOCAB_LIMIT, embedding_dim=EMB_SIZE, padding_idx=0)
        self.dropout = nn.Dropout(0.3)

        recurrent_layers = {
            "RNN": nn.RNN,
            "LSTM": nn.LSTM,
            "GRU": nn.GRU
        }

        self.recurrent = recurrent_layers[cell_name](
            input_size=EMB_SIZE,
            hidden_size=HID_SIZE,
            num_layers=1,
            batch_first=True
        )

        self.output = nn.Linear(HID_SIZE, 1)

    def forward(self, x):
        x = self.embedding(x)
        x = self.dropout(x)

        if self.cell_name == "LSTM":
            _, (hidden_state, _) = self.recurrent(x)
        else:
            _, hidden_state = self.recurrent(x)

        last_hidden = hidden_state[-1]
        last_hidden = self.dropout(last_hidden)
        logits = self.output(last_hidden).squeeze(1)
        return logits


# =========================================================
# ՈՒՍՈՒՑՄԱՆ ՖՈՒՆԿՑԻԱՆ
# =========================================================
def run_training(model, loader, epochs=EPOCHS, lr=LR):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    loss_history = []
    acc_history = []

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        all_preds = []
        all_true = []

        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()

            logits = model(batch_x)
            loss = criterion(logits, batch_y)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            running_loss += loss.item()

            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).float()

            all_preds.extend(preds.detach().cpu().numpy())
            all_true.extend(batch_y.detach().cpu().numpy())

        epoch_loss = running_loss / len(loader)
        epoch_acc = accuracy_score(all_true, all_preds) * 100

        loss_history.append(epoch_loss)
        acc_history.append(epoch_acc)

        if (epoch + 1) % 2 == 0:
            print(f"Epoch {epoch + 1:02d}/{epochs} | Loss = {epoch_loss:.4f} | Accuracy = {epoch_acc:.2f}%")

    return loss_history, acc_history


# =========================================================
# ԳՆԱՀԱՏՈՒՄ
# =========================================================
def evaluate(model, loader, title):
    model.eval()
    true_labels = []
    pred_labels = []

    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            logits = model(batch_x)
            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).float().cpu().numpy()

            pred_labels.extend(preds)
            true_labels.extend(batch_y.numpy())

    true_labels = np.array(true_labels)
    pred_labels = np.array(pred_labels)

    acc = accuracy_score(true_labels, pred_labels) * 100
    prec = precision_score(true_labels, pred_labels)
    rec = recall_score(true_labels, pred_labels)
    f1 = f1_score(true_labels, pred_labels)
    cm = confusion_matrix(true_labels, pred_labels)

    print("\n" + "=" * 40)
    print(f"{title} evaluation")
    print("=" * 40)
    print(f"Accuracy : {acc:.2f}%")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")

    return {
        "name": title,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "cm": cm
    }


# =========================================================
# ԳՐԱՖԻԿՆԵՐ
# =========================================================
def draw_learning_curves(history_dict):
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)

    for model_name, values in history_dict.items():
        plt.plot(values["loss"], marker="o", label=model_name)

    plt.title("Loss during training")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.subplot(1, 2, 2)

    for model_name, values in history_dict.items():
        plt.plot(values["acc"], marker="o", label=model_name)

    plt.title("Accuracy during training")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


def draw_confusion_matrices(results):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    palettes = ["Blues", "Oranges", "Greens"]

    for ax, res, cmap in zip(axes, results, palettes):
        sns.heatmap(
            res["cm"],
            annot=True,
            fmt="d",
            cmap=cmap,
            cbar=False,
            xticklabels=["Negative", "Positive"],
            yticklabels=["Negative", "Positive"],
            ax=ax
        )
        ax.set_title(f"{res['name']} Confusion Matrix")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.tight_layout()
    plt.show()


def print_summary_table(results):
    print("\n" + "=" * 60)
    print(f"{'Model':<10}{'Accuracy':>12}{'Precision':>12}{'Recall':>12}{'F1':>12}")
    print("=" * 60)

    for res in results:
        print(
            f"{res['name']:<10}"
            f"{res['accuracy']:>11.2f}%"
            f"{res['precision']:>12.4f}"
            f"{res['recall']:>12.4f}"
            f"{res['f1']:>12.4f}"
        )

    print("=" * 60)
    winner = max(results, key=lambda x: x["f1"])
    print(f"Best model: {winner['name']} (F1 = {winner['f1']:.4f})")


# =========================================================
# ՀԻՄՆԱԿԱՆ ՄԱՍ
# =========================================================
train_x, train_y, test_x, test_y = load_imdb()

train_data = ReviewDataset(train_x, train_y, SEQ_LEN)
test_data = ReviewDataset(test_x, test_y, SEQ_LEN)

train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)

sample_x, sample_y = next(iter(train_loader))
print("Batch X shape:", sample_x.shape)
print("Batch Y shape:", sample_y.shape)
print("Running on   :", device)

models = {
    "RNN": TextClassifier("RNN").to(device),
    "LSTM": TextClassifier("LSTM").to(device),
    "GRU": TextClassifier("GRU").to(device)
}

example_model = models["RNN"]
param_count = sum(p.numel() for p in example_model.parameters())
print(f"Parameters in each model: {param_count:,}")
print(example_model)

training_history = {}
evaluation_results = []

for model_name, model in models.items():
    print("\n" + "=" * 50)
    print(f"Training {model_name}")
    print("=" * 50)

    losses, accs = run_training(model, train_loader)
    training_history[model_name] = {
        "loss": losses,
        "acc": accs
    }

for model_name, model in models.items():
    result = evaluate(model, test_loader, model_name)
    evaluation_results.append(result)

draw_learning_curves(training_history)
draw_confusion_matrices(evaluation_results)
print_summary_table(evaluation_results)