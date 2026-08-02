# ai-hw-summer-2026-nn

Small image recognition neural networks on MNIST: a shallow MLP, a CNN, and a
Transformer Encoder (tiny ViT), trained and compared in one notebook.

## Datasets

- [`ylecun/mnist`](https://huggingface.co/datasets/ylecun/mnist) (Hugging Face `datasets`)
- [`torchvision.datasets.MNIST`](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html)

Both are loaded and cross-checked in the notebook; training uses the torchvision
source by default (`DATA_SOURCE` variable in the notebook can be switched to
`"huggingface"`).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name ai-hw-summer-2026-nn --display-name "ai-hw-summer-2026-nn"
```

## Run

```bash
jupyter notebook notebooks/mnist_image_recognition.ipynb
```

Select the `ai-hw-summer-2026-nn` kernel and run all cells. MNIST is downloaded on
first run into `data/` (git-ignored).

## Contents

`notebooks/mnist_image_recognition.ipynb`:

1. Data loading from both sources, sample visualization
2. Shared training/evaluation utilities
3. **Shallow MLP** — one hidden layer (784 → 128 → 10)
4. **CNN** — two conv+pool blocks (LeNet-style)
5. **Transformer Encoder** — tiny ViT: 7×7 patch embeddings + `nn.TransformerEncoder`
6. Accuracy / parameter-count / training-time comparison across all three
