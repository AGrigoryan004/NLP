import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from sklearn.decomposition import PCA

# =========================================
# 1. ՍԿԶԲՆԱԿԱՆ ՏՎՅԱԼՆԵՐ
# =========================================

sports_samples = [
    "Lakers win championship after amazing comeback",
    "Football team scores three goals in final match",
    "Tennis star wins grand slam tournament",
    "Olympic athlete breaks world record",
    "Basketball game ends in dramatic overtime",
    "Soccer team advances to finals",
    "Runner wins marathon in record time",
    "Baseball team clinches playoff spot",
    "Swimmer wins gold medal at Olympics",
    "Hockey team defeats rival in shootout",
    "Gymnast performs perfect routine at competition",
    "Boxer wins title fight in final round",
    "Cycling champion wins Tour de France stage",
    "Golfer sinks incredible putt to win tournament",
    "Figure skater lands difficult jump perfectly",
    "Wrestling champion defends title successfully",
    "Cricket team wins test match series",
    "Rugby team scores last minute try",
    "Volleyball team wins championship match",
    "Badminton player wins international tournament",
    "Team celebrates victory after tough game",
    "Players train hard for upcoming season",
    "Coach announces new strategy for playoffs",
    "Stadium packed with fans for final game",
    "Athletes compete in regional championship",
    "Team captain leads squad to victory",
    "Young player shows great potential",
    "Fans celebrate team winning streak",
    "Manager signs new contract with club",
    "Training camp begins for new season",
    "Team wins away game against rivals",
    "Player receives award for performance",
    "Championship game draws huge crowd",
    "Team prepares for important match",
    "Coach praises players after victory",
    "Athletes set new records at event",
    "Team qualifies for next round",
    "Player scores hat trick in match",
    "Championship trophy awarded to winners",
    "Team celebrates historic achievement",
    "Players excited for tournament start",
    "Coach announces starting lineup today",
    "Team practices before big game",
    "Victory parade celebrates championship win",
    "Players sign autographs for fans",
    "Team mascot entertains crowd at game",
    "Championship banner raised at stadium",
    "Team dominates in playoff series",
    "Player injury sidelines star athlete",
    "Team rebuilds roster for season",
    "Coach implements new training program",
    "Players bond during team retreat",
    "Stadium renovations completed for season",
    "Team announces ticket prices for games",
    "Player traded to rival team",
    "Coach resigns after disappointing season",
    "Team practices penalty kicks for game",
    "Championship ring ceremony held today",
    "Team wins tournament in overtime",
    "Player breaks scoring record in game",
    "Coach gives motivational speech to team",
    "Team celebrates winning season finale",
    "Athletes train for upcoming competition",
    "Player signs endorsement deal today",
    "Team unveils new uniform design",
    "Championship parade draws massive crowd",
    "Coach analyzes game film with players",
    "Team defeats defending champions convincingly",
    "Player receives sportsmanship award today",
    "Team holds charity event for fans",
    "Athletes prepare for championship match",
    "Coach praises team effort after win",
    "Team advances in tournament bracket",
    "Player scores winning goal in match",
    "Championship celebrations continue all week",
    "Team announces preseason schedule today",
    "Players work hard during practice",
    "Coach happy with team performance",
    "Team wins decisive game at home",
    "Athletes excited for season opener",
    "Player makes incredible save in game",
    "Team rallies from behind for victory",
    "Coach confident before important match",
    "Championship run inspires young athletes",
    "Team prepares strategy for rivals",
    "Player demonstrates leadership on field",
    "Team celebrates milestone victory today",
    "Coach reviews tactics with players",
    "Athletes compete in regional finals",
    "Player achieves personal best in event",
    "Team practices formations for game",
    "Championship trophy displayed at stadium",
    "Coach motivates team before playoffs",
    "Team wins thrilling match in finale",
    "Player earns spot on national team",
    "Athletes train for international competition",
    "Team holds press conference today"
]

tech_samples = [
    "New smartphone features advanced AI technology",
    "Tech company releases latest software update",
    "Scientists develop breakthrough quantum computer",
    "Artificial intelligence system improves healthcare",
    "New app helps users learn programming",
    "Electric vehicle company announces new model",
    "Researchers create faster internet connection",
    "Social media platform adds new features",
    "Cloud computing service expands globally",
    "Cybersecurity system protects against attacks",
    "Virtual reality headset launches next month",
    "Machine learning algorithm solves complex problem",
    "New programming language released by developers",
    "Tech startup raises millions in funding",
    "5G network expands to more cities",
    "Robotics company builds autonomous system",
    "Data center uses renewable energy",
    "Blockchain technology improves security",
    "New laptop features powerful processor",
    "Software update fixes major bugs",
    "Company develops innovative tech solution",
    "Algorithm improves search accuracy online",
    "Digital platform streamlines business operations",
    "Innovation drives tech industry forward",
    "Startup creates app for education",
    "Computer chip breakthrough announced today",
    "Technology advances medical research capabilities",
    "New software helps developers code faster",
    "Tech firm invests in AI research",
    "Digital transformation changes business landscape",
    "Scientists program robot for tasks",
    "Tech company expands into new markets",
    "Innovation lab opens in Silicon Valley",
    "New technology revolutionizes communication industry",
    "Software engineers develop better tools",
    "Tech conference showcases latest innovations",
    "Startup creates platform for collaboration",
    "Computer vision system recognizes objects accurately",
    "Technology enables remote work solutions",
    "Digital security measures protect data",
    "Algorithm optimizes supply chain operations",
    "Tech giant announces quarterly earnings today",
    "Innovation accelerates in artificial intelligence",
    "Software update enhances user experience",
    "Tech startup disrupts traditional industry",
    "Computer scientists breakthrough in research",
    "Digital platform connects developers worldwide",
    "Technology transforms healthcare delivery system",
    "New app simplifies complex tasks",
    "Innovation drives efficiency in business",
    "Tech company partners with university",
    "Software development tools improve productivity",
    "Algorithm processes data faster now",
    "Technology enables smart home systems",
    "Digital innovation changes customer experience",
    "Tech firm releases open source software",
    "Computer program automates repetitive work",
    "Innovation creates new tech opportunities",
    "Software engineers collaborate on project",
    "Technology advances renewable energy solutions",
    "Digital tools help students learn",
    "Tech startup solves infrastructure problem",
    "Algorithm improves recommendation system accuracy",
    "Innovation drives semiconductor industry growth",
    "Software platform integrates multiple services",
    "Technology enables precision medicine approach",
    "Digital assistant becomes more intelligent",
    "Tech company invests in quantum research",
    "Computer network expands bandwidth capacity",
    "Innovation transforms financial services industry",
    "Software developers build mobile applications",
    "Technology improves agricultural productivity significantly",
    "Digital marketplace connects buyers sellers",
    "Tech firm announces new partnership",
    "Algorithm detects patterns in data",
    "Innovation accelerates autonomous vehicle development",
    "Software update adds security features",
    "Technology enables virtual collaboration tools",
    "Digital platform supports remote learning",
    "Tech startup creates innovative solution",
    "Computer system processes information quickly",
    "Innovation drives biotechnology research forward",
    "Software engineers optimize application performance",
    "Technology transforms manufacturing processes today",
    "Digital tools enhance creative workflows",
    "Tech company expands research division",
    "Algorithm improves translation accuracy significantly",
    "Innovation creates sustainable technology solutions",
    "Software platform enables data analysis",
    "Technology advances space exploration capabilities",
    "Digital infrastructure supports cloud services",
    "Tech firm develops edge computing solution",
    "Computer scientists research neural networks",
    "Innovation drives telecommunications industry growth",
    "Software development becomes more accessible",
    "Technology enables personalized learning experiences",
    "Digital security protects online transactions"
]

x_train_texts = sports_samples + tech_samples
y_train = [0] * len(sports_samples) + [1] * len(tech_samples)

x_test_texts = [
    "Team wins game in final seconds",
    "Player scores amazing goal today",
    "Coach proud of team performance",
    "Athletes compete in championship finals",
    "Team defeats rivals in playoff",
    "Player breaks record in tournament",
    "Championship game ends in victory",
    "Team prepares for important match",
    "Athletes train for upcoming season",
    "Player receives award for excellence",
    "Team celebrates winning streak today",
    "Coach announces strategy for game",
    "Championship trophy presented to team",
    "Player scores in overtime win",
    "Team advances to next round",
    "Athletes perform well at competition",
    "Coach motivates players before match",
    "Team wins decisive playoff game",
    "Player demonstrates skill on field",
    "Championship victory celebrated by fans",
    "Team dominates in tournament play",
    "Athletes excited for season start",
    "Player achieves milestone in career",
    "Team practices before big match",
    "Championship parade honors winning team",
    "Software company releases new product",
    "Algorithm improves system performance significantly",
    "Tech startup develops innovative platform",
    "Digital tools enhance productivity today",
    "Innovation drives technology sector forward",
    "Computer program solves difficult problem",
    "Technology transforms business operations completely",
    "Software engineers create better solutions",
    "Tech firm announces breakthrough research",
    "Digital platform connects users globally",
    "Algorithm processes information efficiently now",
    "Innovation accelerates in tech industry",
    "Software update improves functionality greatly",
    "Technology enables new capabilities today",
    "Tech company invests in development",
    "Digital system automates complex tasks",
    "Innovation creates technology opportunities now",
    "Software platform integrates services seamlessly",
    "Technology advances research capabilities significantly",
    "Tech startup solves industry challenge",
    "Algorithm optimizes operations effectively today",
    "Innovation drives digital transformation forward",
    "Software developers build applications efficiently",
    "Technology improves user experience greatly",
    "Digital innovation changes industry landscape"
]

y_test = [0] * 25 + [1] * 25

print("Train size:", len(x_train_texts))
print("Test size :", len(x_test_texts))
print("Sports train:", len(sports_samples))
print("Tech train  :", len(tech_samples))

# =========================================
# 2. ԲԱՌԱՊԱՇԱՐԻ ԿԱՌՈՒՑՈՒՄ
# =========================================

def split_words(sentence):
    return sentence.lower().strip().split()

def make_dictionary(sentences):
    freq = defaultdict(int)
    for sentence in sentences:
        for token in split_words(sentence):
            freq[token] += 1

    token_to_id = {"<PAD>": 0, "<UNK>": 1}
    for token in freq:
        token_to_id[token] = len(token_to_id)

    return token_to_id, freq

vocab_map, token_freq = make_dictionary(x_train_texts)

print("Vocabulary size:", len(vocab_map))
print("Example index for 'team':", vocab_map.get("team", 1))
print("Example index for 'software':", vocab_map.get("software", 1))

# =========================================
# 3. DATASET
# =========================================

class SentenceDataset(Dataset):
    def __init__(self, texts, labels, mapper, seq_len=12):
        self.texts = texts
        self.labels = labels
        self.mapper = mapper
        self.seq_len = seq_len

    def text_to_ids(self, sentence):
        ids = [self.mapper.get(tok, 1) for tok in split_words(sentence)]
        if len(ids) < self.seq_len:
            ids = ids + [0] * (self.seq_len - len(ids))
        else:
            ids = ids[:self.seq_len]
        return ids

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        vector = torch.tensor(self.text_to_ids(self.texts[index]), dtype=torch.long)
        label = torch.tensor(self.labels[index], dtype=torch.long)
        return vector, label

train_data = SentenceDataset(x_train_texts, y_train, vocab_map, seq_len=12)
test_data  = SentenceDataset(x_test_texts, y_test, vocab_map, seq_len=12)

train_batches = DataLoader(train_data, batch_size=16, shuffle=True)
test_batches  = DataLoader(test_data, batch_size=16, shuffle=False)

# =========================================
# 4. ՄՈԴԵԼ
# =========================================

class AverageEmbeddingNet(nn.Module):
    def __init__(self, dictionary_size, emb_dim=64, mid_dim=32, class_count=2):
        super().__init__()
        self.word_vectors = nn.Embedding(dictionary_size, emb_dim, padding_idx=0)
        self.layer1 = nn.Linear(emb_dim, mid_dim)
        self.activation = nn.Tanh()
        self.layer2 = nn.Linear(mid_dim, class_count)

    def forward(self, batch_tokens):
        emb = self.word_vectors(batch_tokens)              # [B, L, E]

        mask = (batch_tokens != 0).unsqueeze(-1).float()  # [B, L, 1]
        masked_emb = emb * mask

        real_lengths = mask.sum(dim=1).clamp(min=1.0)     # [B, 1]
        sentence_emb = masked_emb.sum(dim=1) / real_lengths

        h = self.activation(self.layer1(sentence_emb))
        logits = self.layer2(h)
        return logits

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net = AverageEmbeddingNet(dictionary_size=len(vocab_map)).to(device)

print(net)
print("Running on:", device)

# =========================================
# 5. TRAIN
# =========================================

loss_fn = nn.CrossEntropyLoss()
optimizer = optim.Adam(net.parameters(), lr=0.001)

watch_words = ["team", "game", "software"]
before_training = {}

for w in watch_words:
    idx = vocab_map[w]
    before_training[w] = net.word_vectors.weight[idx].detach().cpu().clone()

history_loss = []
history_acc = []

epochs = 20

for step in range(epochs):
    net.train()
    total_loss = 0.0
    total_correct = 0
    total_count = 0

    for batch_x, batch_y in train_batches:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        optimizer.zero_grad()
        scores = net(batch_x)
        loss = loss_fn(scores, batch_y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds = scores.argmax(dim=1)
        total_correct += (preds == batch_y).sum().item()
        total_count += batch_y.size(0)

    avg_epoch_loss = total_loss / len(train_batches)
    epoch_acc = 100 * total_correct / total_count

    history_loss.append(avg_epoch_loss)
    history_acc.append(epoch_acc)

    if (step + 1) % 5 == 0:
        print(f"Epoch {step+1:02d} | loss={avg_epoch_loss:.4f} | acc={epoch_acc:.2f}%")

after_training = {}
for w in watch_words:
    idx = vocab_map[w]
    after_training[w] = net.word_vectors.weight[idx].detach().cpu().clone()

# =========================================
# 6. TEST
# =========================================

net.eval()
correct_test = 0
count_test = 0

with torch.no_grad():
    for batch_x, batch_y in test_batches:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        scores = net(batch_x)
        preds = scores.argmax(dim=1)

        correct_test += (preds == batch_y).sum().item()
        count_test += batch_y.size(0)

test_acc = 100 * correct_test / count_test
print(f"\nTest accuracy: {test_acc:.2f}%")

# =========================================
# 7. EMBEDDING-ՆԵՐԻ ՀԱՄԵՄԱՏՈՒԹՅՈՒՆ
# =========================================

def cos_sim(a, b):
    a = a.numpy()
    b = b.numpy()
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

pairs_to_compare = [
    ("team", "game"),
    ("team", "software"),
    ("game", "software")
]

print("\nSimilarity comparison")
print("-" * 50)
for a, b in pairs_to_compare:
    s1 = cos_sim(before_training[a], before_training[b])
    s2 = cos_sim(after_training[a], after_training[b])
    sign = "↑" if s2 > s1 else "↓"
    print(f"{a:>10} vs {b:<10} | start={s1:.3f} | end={s2:.3f} | {sign}")
print("-" * 50)

print("\nVector movement:")
for w in watch_words:
    dist = torch.norm(after_training[w] - before_training[w]).item()
    print(f"{w:<10} -> {dist:.4f}")

# =========================================
# 8. LOSS ԳՐԱՖԻԿ
# =========================================

plt.figure(figsize=(8, 4))
plt.plot(range(1, epochs + 1), history_loss, marker="o")
plt.title("Loss During Training")
plt.xlabel("Epoch")
plt.ylabel("Cross-Entropy Loss")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# =========================================
# 9. PCA VISUALIZATION
# =========================================

sports_probe = ["team", "game", "player", "coach", "championship",
                "match", "victory", "athletes", "season", "tournament"]

tech_probe = ["software", "algorithm", "technology", "digital", "innovation",
              "computer", "platform", "data", "tech", "system"]

probe_words = [w for w in sports_probe + tech_probe if w in vocab_map]

embedding_matrix = []
for w in probe_words:
    wid = vocab_map[w]
    embedding_matrix.append(net.word_vectors.weight[wid].detach().cpu().numpy())

embedding_matrix = np.array(embedding_matrix)

pca = PCA(n_components=2)
points = pca.fit_transform(embedding_matrix)

sports_count = len([w for w in sports_probe if w in vocab_map])

plt.figure(figsize=(10, 7))
plt.scatter(points[:sports_count, 0], points[:sports_count, 1], s=120, label="Sports")
plt.scatter(points[sports_count:, 0], points[sports_count:, 1], s=120, label="Technology")

for i, word in enumerate(probe_words):
    plt.annotate(word, (points[i, 0], points[i, 1]), xytext=(6, 4), textcoords="offset points")

plt.title("Word Embeddings in 2D (PCA)")
plt.xlabel("Component 1")
plt.ylabel("Component 2")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

print(f"PCA explained variance: {pca.explained_variance_ratio_.sum() * 100:.2f}%")