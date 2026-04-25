from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from hw1_mlp.data import IMG_EXTENSIONS, build_class_index, compute_normalization_stats, train_val_test_split
from hw1_mlp.model import MLPClassifier
from hw1_mlp.train import load_state_dict
from hw1_mlp.utils import ensure_dir, load_checkpoint


def collect_samples(root: Path) -> tuple[list[Path], np.ndarray, dict[str, int]]:
    class_to_idx = build_class_index(root)
    paths: list[Path] = []
    labels: list[int] = []
    for class_name, class_idx in class_to_idx.items():
        class_dir = root / class_name
        for image_path in sorted(class_dir.iterdir()):
            if image_path.suffix.lower() in IMG_EXTENSIONS:
                paths.append(image_path)
                labels.append(class_idx)
    return paths, np.asarray(labels, dtype=np.int64), class_to_idx


def load_flattened_image(image_path: Path, image_size: int) -> np.ndarray:
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        resized = rgb.resize((image_size, image_size), resample=Image.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
    return arr.reshape(-1)


def load_display_image(image_path: Path) -> np.ndarray:
    with Image.open(image_path) as img:
        return np.asarray(img.convert("RGB"))


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    return exp_scores / exp_scores.sum(axis=1, keepdims=True)


def select_representative_errors(
    paths: Sequence[Path],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probabilities: np.ndarray,
    class_names: Sequence[str],
    max_examples: int = 6,
) -> list[dict]:
    grouped: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for idx, (true_label, pred_label) in enumerate(zip(y_true, y_pred)):
        if true_label == pred_label:
            continue
        grouped[(int(true_label), int(pred_label))].append(
            {
                "path": str(paths[idx]),
                "true_label": int(true_label),
                "pred_label": int(pred_label),
                "confidence": float(probabilities[idx, pred_label]),
            }
        )

    ranked_pairs = sorted(grouped.items(), key=lambda item: len(item[1]), reverse=True)
    selected: list[dict] = []
    for (true_label, pred_label), items in ranked_pairs:
        items.sort(key=lambda item: item["confidence"], reverse=True)
        candidate = items[0]
        candidate["true_name"] = class_names[true_label]
        candidate["pred_name"] = class_names[pred_label]
        candidate["pair_count"] = len(items)
        selected.append(candidate)
        if len(selected) >= max_examples:
            break
    return selected


def save_error_grid(examples: Sequence[dict], output_path: Path) -> None:
    if not examples:
        return
    ensure_dir(output_path.parent)
    cols = 3
    rows = int(np.ceil(len(examples) / cols))
    plt.figure(figsize=(cols * 5, rows * 4.5))
    for idx, example in enumerate(examples, start=1):
        plt.subplot(rows, cols, idx)
        image = load_display_image(Path(example["path"]))
        plt.imshow(image)
        plt.axis("off")
        plt.title(
            f"T:{example['true_name']}\nP:{example['pred_name']} ({example['confidence']:.2f})",
            fontsize=10,
        )
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate misclassification examples for error analysis.")
    parser.add_argument("--data-dir", default="EuroSAT_RGB")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default="error_analysis")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    weights, metadata = load_checkpoint(Path(args.checkpoint))
    config = metadata["config"]
    image_size = int(config["image_size"])

    all_paths, all_labels, class_to_idx = collect_samples(Path(args.data_dir))
    x = np.stack([load_flattened_image(path, image_size) for path in all_paths], axis=0).astype(np.float32)
    train_split, _, test_split = train_val_test_split(x, all_labels, seed=args.seed)

    _, _, test_paths_split = train_val_test_split(
        np.arange(len(all_paths)).reshape(-1, 1),
        all_labels,
        seed=args.seed,
    )
    test_indices = test_paths_split.features.reshape(-1).astype(int)
    test_paths = [all_paths[idx] for idx in test_indices]

    mean, std = compute_normalization_stats(train_split.features)
    test_features = (test_split.features - mean) / std

    class_names = list(class_to_idx.keys())
    model = MLPClassifier(
        input_dim=test_features.shape[1],
        hidden_dim1=int(config["hidden_dim1"]),
        hidden_dim2=int(config["hidden_dim2"]),
        num_classes=len(class_names),
        activation=config["activation"],
        dropout=float(config.get("dropout", 0.0)),
        seed=int(config["seed"]),
    )
    load_state_dict(model, weights)
    model.eval()

    logits = model.forward(test_features)
    probabilities = softmax(logits)
    predictions = probabilities.argmax(axis=1)

    examples = select_representative_errors(
        paths=test_paths,
        y_true=test_split.labels,
        y_pred=predictions,
        probabilities=probabilities,
        class_names=class_names,
        max_examples=6,
    )

    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)
    save_error_grid(examples, output_dir / "misclassified_examples.png")
    with (output_dir / "misclassified_examples.json").open("w", encoding="utf-8") as file:
        json.dump(examples, file, indent=2)

    for example in examples:
        print(
            f"{Path(example['path']).name}: "
            f"true={example['true_name']} pred={example['pred_name']} "
            f"confidence={example['confidence']:.4f} pair_count={example['pair_count']}"
        )


if __name__ == "__main__":
    main()
