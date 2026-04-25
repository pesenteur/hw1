from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import List

from hw1_mlp.train import TrainConfig, train
from hw1_mlp.utils import ensure_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Grid search for NumPy MLP hyperparameters.")
    parser.add_argument("--data-dir", default="EuroSAT_RGB")
    parser.add_argument("--output-dir", default="search_runs")
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-per-class", type=int, default=None)
    args = parser.parse_args()

    learning_rates = [0.1, 0.01, 0.001]
    hidden_pairs = [(256, 128), (512, 256)]
    weight_decays = [0.0, 1e-4, 1e-3]
    activations = ["relu", "tanh"]

    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)

    results: List[dict] = []
    for idx, (lr, hidden_pair, weight_decay, activation) in enumerate(
        itertools.product(learning_rates, hidden_pairs, weight_decays, activations),
        start=1,
    ):
        run_dir = output_dir / f"run_{idx:02d}"
        config = TrainConfig(
            data_dir=args.data_dir,
            output_dir=str(run_dir),
            image_size=args.image_size,
            hidden_dim1=hidden_pair[0],
            hidden_dim2=hidden_pair[1],
            activation=activation,
            batch_size=args.batch_size,
            epochs=args.epochs,
            lr=lr,
            weight_decay=weight_decay,
            seed=args.seed,
            limit_per_class=args.limit_per_class,
        )
        history = train(config)
        best_val_acc = max(history["val_accuracy"]) if history["val_accuracy"] else 0.0
        result = {
            "run_dir": str(run_dir),
            "lr": lr,
            "hidden_dim1": hidden_pair[0],
            "hidden_dim2": hidden_pair[1],
            "weight_decay": weight_decay,
            "activation": activation,
            "best_val_accuracy": best_val_acc,
        }
        results.append(result)
        print(result)

    results.sort(key=lambda item: item["best_val_accuracy"], reverse=True)
    with (output_dir / "grid_search_results.json").open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)


if __name__ == "__main__":
    main()

