# Vision Transformer from scratch

A Vision Transformer (ViT) image classifier written in PyTorch. It can be trained on MNIST, CIFAR-10 or CIFAR-100.

## Setup

Install [uv](https://docs.astral.sh/uv/), then run this in the project folder:

```bash
uv sync
```

This creates a `.venv` folder with the package versions listed in `uv.lock`.

## Training

```bash
# Default settings: ViT-B on CIFAR-10
uv run train_vit.py

# A smaller model
uv run train_vit.py --embed-dim 192 --heads 3 --layers 6 --mlp-nodes 768 --checkpoint checkpoints/small.pth

# Show all options
uv run train_vit.py --help
```

The dataset is downloaded on the first run. The model with the best validation accuracy is saved in `checkpoints/`, and is evaluated on the test set at the end of training.

Two plots are saved in `figures/`: random training images of every class, and the trained model's predictions on random test images. Add `--show-plots` to also open them in a window.

## Files

| File | Contents |
| --- | --- |
| `train_vit.py` | Main script: options, data, training and testing |
| `engine.py` | Functions to train for one epoch and to evaluate |
| `visualize.py` | Plots of the data and the predictions |
| `models/vit.py` | The complete Vision Transformer |
| `models/patch_embedding.py` | Splits an image into patches and embeds them |
| `models/encoder.py` | Transformer encoder block |
| `models/mlp_head.py` | Classification head |
| `export_embeddings.py` | Creates an interactive embedding explorer (MNIST and CIFAR-10 models) |
