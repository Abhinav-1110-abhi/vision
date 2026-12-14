# Plots of the data and of the model's predictions

import os

import matplotlib.pyplot as plt
import numpy as np
import torch


def sample_per_class(dataset, indices, per_class, seed):
    """Randomly pick `per_class` images of every class. Returns one list of indices per class."""
    generator = torch.Generator().manual_seed(seed) # separate, so training is not affected
    indices = torch.as_tensor(indices)
    labels = torch.as_tensor(dataset.targets)[indices]

    samples = []
    for c in range(len(dataset.classes)):
        candidates = indices[labels == c]
        chosen = torch.randperm(len(candidates), generator=generator)[:per_class]
        samples.append(candidates[chosen].tolist())
    return samples


def plot_grid(dataset, samples, per_class, titles, colors, heading, save_path, show):
    """Draw one row per class, using the original images (not normalized or augmented)."""
    fig, axes = plt.subplots(len(samples), per_class, squeeze=False, layout="constrained",
                             figsize=(1.6 * per_class, 1.6 * len(samples)))
    for ax in axes.flat:
        ax.axis("off")
    for row, row_indices in enumerate(samples):
        for col, i in enumerate(row_indices):
            axes[row, col].imshow(np.asarray(dataset.data[i]), cmap="gray")
            axes[row, col].set_title(titles[i], color=colors[i], fontsize=8)
    fig.suptitle(heading)

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=150)
    print(f"Saved {save_path}")
    if show:
        plt.show()
    plt.close(fig)


def show_samples(dataset, indices, save_path, per_class=5, seed=42, show=False):
    """Show random images of every class with their labels."""
    samples = sample_per_class(dataset, indices, per_class, seed)
    titles, colors = {}, {}
    for c, row_indices in enumerate(samples):
        for i in row_indices:
            titles[i] = dataset.classes[c]
            colors[i] = "black"
    plot_grid(dataset, samples, per_class, titles, colors, "Training images", save_path, show)


@torch.no_grad()
def show_predictions(model, dataset, device, save_path, per_class=5, seed=42, show=False):
    """Show random images of every class with the true label and the model's prediction."""
    model.eval()
    samples = sample_per_class(dataset, range(len(dataset)), per_class, seed)
    titles, colors = {}, {}
    for c, row_indices in enumerate(samples):
        images = torch.stack([dataset[i][0] for i in row_indices]).to(device)
        predictions = torch.argmax(model(images), dim=1).tolist()
        for i, p in zip(row_indices, predictions):
            mark = "✓" if p == c else "✗"
            titles[i] = f"true: {dataset.classes[c]}\npred: {dataset.classes[p]} {mark}"
            colors[i] = "green" if p == c else "red"
    plot_grid(dataset, samples, per_class, titles, colors, "Predictions on test images",
              save_path, show)
