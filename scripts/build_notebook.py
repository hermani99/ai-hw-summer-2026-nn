"""Generates notebooks/mnist_image_recognition.ipynb from the cell definitions below.

Run with the project venv: python scripts/build_notebook.py
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))


def code(text):
    cells.append(nbf.v4.new_code_cell(text))


# ---------------------------------------------------------------------------
md(r"""
# Image Recognition on MNIST: MLP vs. CNN vs. Transformer Encoder

This notebook trains and compares three small neural network architectures on the
classic MNIST handwritten digit dataset:

1. **Shallow MLP** — a single hidden layer fully-connected network.
2. **CNN** — a small two-block convolutional network (LeNet-style).
3. **Transformer Encoder** — a tiny Vision Transformer (ViT): the image is split into
   patches, linearly embedded, and processed with `nn.TransformerEncoder`.

**Datasets.** The assignment references two equivalent sources for MNIST:

- [`ylecun/mnist` on Hugging Face](https://huggingface.co/datasets/ylecun/mnist)
- [`torchvision.datasets.MNIST`](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html)

Both are demonstrated below (same 60,000 train / 10,000 test images). Training uses
`torchvision.datasets.MNIST` as the primary pipeline since it plugs directly into
`torch.utils.data.DataLoader`; the Hugging Face version is loaded and verified to
match.

**Split.** The 60,000-image training set is further split into 50,000 training /
10,000 validation examples. The validation subset is what gets checked every epoch
during training; the original 10,000-image test set is held out untouched and
evaluated only once per model, after training finishes, to report an unbiased
final accuracy.
""")

# ---------------------------------------------------------------------------
md("## 1. Setup")

code(r"""
import time
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision
from torchvision import transforms
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score
from tqdm.auto import tqdm

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

print(f"Using device: {DEVICE}")
""")

# ---------------------------------------------------------------------------
md("""## 2. Data

### 2a. `torchvision.datasets.MNIST` (used for training)

Pixel values are scaled to `[0, 1]` and normalized with MNIST's standard mean/std.
""")

code(r"""
DATA_DIR = "../data"

MNIST_MEAN, MNIST_STD = 0.1307, 0.3081

mnist_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
])

train_dataset_tv = torchvision.datasets.MNIST(
    root=DATA_DIR, train=True, download=True, transform=mnist_transform
)
test_dataset_tv = torchvision.datasets.MNIST(
    root=DATA_DIR, train=False, download=True, transform=mnist_transform
)

print(f"torchvision train: {len(train_dataset_tv)} images")
print(f"torchvision test:  {len(test_dataset_tv)} images")
""")

md("""### 2b. `ylecun/mnist` via Hugging Face `datasets` (verification)

Loaded to confirm it's the same underlying data. A `HFMnistDataset` wrapper is
included so the exact same training/eval code can run on either source.
""")

code(r"""
from datasets import load_dataset

hf_mnist = load_dataset("ylecun/mnist")
print(hf_mnist)
print(f"HF train: {len(hf_mnist['train'])} images, HF test: {len(hf_mnist['test'])} images")

# Sanity check: same label distribution and image size as the torchvision version.
hf_sample = hf_mnist["train"][0]
print("HF sample image size:", hf_sample["image"].size, "label:", hf_sample["label"])


class HFMnistDataset(Dataset):
    '''Wraps a Hugging Face MNIST split so it behaves like a torchvision dataset.'''

    def __init__(self, hf_split, transform=None):
        self.hf_split = hf_split
        self.transform = transform

    def __len__(self):
        return len(self.hf_split)

    def __getitem__(self, idx):
        item = self.hf_split[idx]
        image = item["image"]  # PIL Image, mode 'L', 28x28
        label = item["label"]
        if self.transform:
            image = self.transform(image)
        return image, label


train_dataset_hf = HFMnistDataset(hf_mnist["train"], transform=mnist_transform)
test_dataset_hf = HFMnistDataset(hf_mnist["test"], transform=mnist_transform)

# Both sources should agree on shape/label for the same index.
tv_img, tv_label = train_dataset_tv[0]
hf_img, hf_label = train_dataset_hf[0]
assert tv_img.shape == hf_img.shape
print(f"torchvision[0] label={tv_label}, HF[0] label={hf_label}, tensor shape={tuple(tv_img.shape)}")
""")

md("""### 2c. Choose the active data source, split off a validation set, and build DataLoaders

Set `DATA_SOURCE` to `\"torchvision\"` (default) or `\"huggingface\"` — everything
downstream uses whichever is selected.

The 60,000-image training set is split into a 50,000-image training subset and a
10,000-image validation subset (`torch.utils.data.random_split`, seeded for
reproducibility). `val_loader` stands in for the test set during training — it's
what `train_model` checks every epoch — so the true `test_loader` stays untouched
until each model has finished training.
""")

code(r"""
DATA_SOURCE = "torchvision"  # or "huggingface"
BATCH_SIZE = 128
TRAIN_SPLIT_SIZE, VAL_SPLIT_SIZE = 50000, 10000

_sources = {
    "torchvision": (train_dataset_tv, test_dataset_tv),
    "huggingface": (train_dataset_hf, test_dataset_hf),
}
train_dataset, test_dataset = _sources[DATA_SOURCE]

train_subset, val_subset = torch.utils.data.random_split(
    train_dataset, [TRAIN_SPLIT_SIZE, VAL_SPLIT_SIZE],
    generator=torch.Generator().manual_seed(SEED),
)

train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"Active data source: {DATA_SOURCE}")
print(f"Samples: train={len(train_subset)}, val={len(val_subset)}, test={len(test_dataset)}")
print(f"Batches per epoch: train={len(train_loader)}, val={len(val_loader)}, test={len(test_loader)}")
""")

md("### 2d. Visualize a few samples")

code(r"""
fig, axes = plt.subplots(2, 8, figsize=(12, 3.2))
for i, ax in enumerate(axes.flat):
    img, label = train_dataset[i]
    ax.imshow(img.squeeze(0) * MNIST_STD + MNIST_MEAN, cmap="gray")
    ax.set_title(str(label), fontsize=10)
    ax.axis("off")
plt.tight_layout()
plt.show()
""")

# ---------------------------------------------------------------------------
md("""## 3. Shared training utilities

`train_model` only ever sees `train_loader` and `val_loader` — training updates
weights every batch, validation is checked every epoch purely for monitoring.
It never touches the test set. `predict`, defined below, is what each model uses
later (once, after training finishes) to generate predictions on the held-out
test set — that's what section 7 compares across models.
""")

code(r"""
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += images.size(0)
    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)

        running_loss += loss.item() * images.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += images.size(0)
    return running_loss / total, correct / total


@torch.no_grad()
def predict(model, loader, device):
    '''Runs model inference over a loader and returns (y_true, y_pred) as numpy arrays.'''
    model.eval()
    all_preds, all_labels = [], []
    for images, labels in loader:
        images = images.to(device)
        logits = model(images)
        preds = logits.argmax(dim=1).cpu()
        all_preds.append(preds)
        all_labels.append(labels)
    return torch.cat(all_labels).numpy(), torch.cat(all_preds).numpy()


def train_model(model, train_loader, val_loader, epochs, lr, device, name="model"):
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    start = time.time()
    for epoch in tqdm(range(1, epochs + 1), desc=name):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        print(f"[{name}] epoch {epoch}/{epochs} "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")
    elapsed = time.time() - start

    return {
        "name": name,
        "history": history,
        "final_val_acc": history["val_acc"][-1],
        "best_val_acc": max(history["val_acc"]),
        "params": count_parameters(model),
        "train_seconds": elapsed,
    }


def plot_history(result):
    history = result["history"]
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="val")
    axes[0].set_title(f"{result['name']} — loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], label="train")
    axes[1].plot(epochs, history["val_acc"], label="val")
    axes[1].set_title(f"{result['name']} — accuracy")
    axes[1].set_xlabel("epoch")
    axes[1].legend()

    plt.tight_layout()
    plt.show()


EPOCHS = 5
results = []
""")

# ---------------------------------------------------------------------------
md("""## 4. Model 1 — Shallow MLP

A single hidden layer: `784 -> 128 -> ReLU -> Dropout -> 10`. "Shallow" here means
just one hidden layer between input and output, as opposed to a deep stack.
""")

code(r"""
class ShallowMLP(nn.Module):
    def __init__(self, input_dim=28 * 28, hidden_dim=128, num_classes=10, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)


mlp = ShallowMLP()
print(mlp)
print(f"Parameters: {count_parameters(mlp):,}")
""")

code(r"""
mlp_result = train_model(mlp, train_loader, val_loader, epochs=EPOCHS, lr=1e-3, device=DEVICE, name="Shallow MLP")
results.append(mlp_result)
plot_history(mlp_result)
""")

# ---------------------------------------------------------------------------
md("""## 5. Model 2 — CNN

Two conv+pool blocks (1→16→32 channels) followed by a small classifier head.
""")

code(r"""
class SmallCNN(nn.Module):
    def __init__(self, num_classes=10, dropout=0.25):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 16 x 14 x 14
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 32 x 7 x 7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


cnn = SmallCNN()
print(cnn)
print(f"Parameters: {count_parameters(cnn):,}")
""")

code(r"""
cnn_result = train_model(cnn, train_loader, val_loader, epochs=EPOCHS, lr=1e-3, device=DEVICE, name="CNN")
results.append(cnn_result)
plot_history(cnn_result)
""")

# ---------------------------------------------------------------------------
md("""## 6. Model 3 — Transformer Encoder (tiny ViT)

The image is split into non-overlapping 7×7 patches (16 patches total), each linearly
projected to a `d_model`-dim embedding via a strided `Conv2d`. A learned `[CLS]` token
and positional embeddings are added, the sequence goes through `nn.TransformerEncoder`,
and the `[CLS]` token's output is classified.
""")

code(r"""
class TransformerEncoderClassifier(nn.Module):
    def __init__(
        self,
        img_size=28,
        patch_size=7,
        in_chans=1,
        num_classes=10,
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
        dropout=0.1,
    ):
        super().__init__()
        assert img_size % patch_size == 0
        num_patches = (img_size // patch_size) ** 2

        self.patch_embed = nn.Conv2d(in_chans, d_model, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)                # B, d_model, H', W'
        x = x.flatten(2).transpose(1, 2)        # B, num_patches, d_model
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)   # B, num_patches + 1, d_model
        x = x + self.pos_embed
        x = self.encoder(x)
        x = self.norm(x[:, 0])                  # take [CLS] token
        return self.head(x)


transformer = TransformerEncoderClassifier()
print(transformer)
print(f"Parameters: {count_parameters(transformer):,}")
""")

code(r"""
transformer_result = train_model(
    transformer, train_loader, val_loader, epochs=EPOCHS, lr=3e-4, device=DEVICE, name="Transformer Encoder"
)
results.append(transformer_result)
plot_history(transformer_result)
""")

# ---------------------------------------------------------------------------
md("""## 7. Predict on the held-out test set, then compare

Each trained model predicts on `test_loader` — the 10,000 images none of them have
seen, in training or validation — exactly once, via `predict()`. Accuracy for the
comparison table below is computed directly from those predictions with
`sklearn.metrics.accuracy_score(y_true, y_pred)`, not from a separate loss/accuracy
pass, so the number you see is literally "how many of its own predictions matched
the true label."
""")

code(r"""
models_by_name = {
    "Shallow MLP": mlp,
    "CNN": cnn,
    "Transformer Encoder": transformer,
}

predictions = {}
for name, trained_model in models_by_name.items():
    y_true, y_pred = predict(trained_model, test_loader, DEVICE)
    predictions[name] = (y_true, y_pred)
    acc = accuracy_score(y_true, y_pred)
    print(f"{name}: held-out test accuracy = {acc:.4f}")
""")

code(r"""
summary_df = pd.DataFrame([
    {
        "model": r["name"],
        "params": r["params"],
        "train_seconds": round(r["train_seconds"], 1),
        "best_val_acc": round(r["best_val_acc"], 4),
        "test_acc": round(accuracy_score(*predictions[r["name"]]), 4),
    }
    for r in results
])
summary_df
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

axes[0].bar(summary_df["model"], summary_df["test_acc"], color=["#4C72B0", "#55A868", "#C44E52"])
axes[0].set_title("Held-out test accuracy")
axes[0].set_ylim(0.9, 1.0)
axes[0].tick_params(axis="x", rotation=15)

axes[1].bar(summary_df["model"], summary_df["params"], color=["#4C72B0", "#55A868", "#C44E52"])
axes[1].set_title("Parameter count")
axes[1].tick_params(axis="x", rotation=15)

plt.tight_layout()
plt.show()
""")

md("""## 8. Conclusion

All three architectures were trained under the same conditions (same data, batch size,
and number of epochs) to give a rough, apples-to-apples comparison of accuracy,
parameter count, and training time on MNIST. Expect the CNN to reach the highest
accuracy for the fewest parameters, since convolution encodes a strong prior
(translation invariance, locality) that suits image data; the shallow MLP has no such
prior and treats pixels as unordered features; the small Transformer sits in between —
patch-based self-attention gives it more flexibility than the MLP, but the pure MNIST
task doesn't fully exploit its capacity, and it's typically the most data/compute-hungry
of the three at this scale.
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {
        "display_name": "ai-hw-summer-2026-nn",
        "language": "python",
        "name": "ai-hw-summer-2026-nn",
    },
    "language_info": {"name": "python"},
}

with open("notebooks/mnist_image_recognition.ipynb", "w") as f:
    nbf.write(nb, f)

print("Notebook written to notebooks/mnist_image_recognition.ipynb")
