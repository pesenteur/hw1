from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from hw1_mlp.utils import ensure_dir, load_checkpoint


def plot_history(history_path: Path, output_dir: Path) -> None:
    with history_path.open("r", encoding="utf-8") as file:
        history = json.load(file)

    ensure_dir(output_dir)

    epochs = np.arange(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], label="Train Loss")
    plt.plot(epochs, history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "loss_curve.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["val_accuracy"], label="Val Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "val_accuracy_curve.png", dpi=200)
    plt.close()


def visualize_first_layer(checkpoint_path: Path, output_dir: Path) -> None:
    weights, metadata = load_checkpoint(checkpoint_path)
    config = metadata["config"]
    image_size = config["image_size"]
    fc1_weight = weights["fc1.weight"]

    ensure_dir(output_dir)
    num_filters = min(16, fc1_weight.shape[1])
    plt.figure(figsize=(12, 12))
    for idx in range(num_filters):
        plt.subplot(4, 4, idx + 1)
        patch = fc1_weight[:, idx].reshape(image_size, image_size, 3)
        patch = patch - patch.min()
        patch = patch / max(patch.max(), 1e-8)
        plt.imshow(patch)
        plt.axis("off")
        plt.title(f"Neuron {idx}")
    plt.tight_layout()
    plt.savefig(output_dir / "first_layer_weights.png", dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Create training and weight visualizations.")
    parser.add_argument("--history", default="artifacts/history.json")
    parser.add_argument("--checkpoint", default="artifacts/best_model.npz")
    parser.add_argument("--output-dir", default="figures")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    plot_history(Path(args.history), output_dir)
    visualize_first_layer(Path(args.checkpoint), output_dir)


if __name__ == "__main__":
    main()

