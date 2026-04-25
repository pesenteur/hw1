from __future__ import annotations

from typing import Dict

import numpy as np

from hw1_mlp.layers import Dropout, Linear, Module, Parameter, ReLU, Sigmoid, Tanh


def build_activation(name: str):
    normalized = name.lower()
    if normalized == "relu":
        return ReLU()
    if normalized == "sigmoid":
        return Sigmoid()
    if normalized == "tanh":
        return Tanh()
    raise ValueError(f"Unsupported activation: {name}")


class MLPClassifier(Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim1: int,
        hidden_dim2: int,
        num_classes: int,
        activation: str = "relu",
        dropout: float = 0.0,
        seed: int = 42,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.fc1 = Linear(input_dim, hidden_dim1, rng)
        self.act1 = build_activation(activation)
        self.drop1 = Dropout(dropout)
        self.fc2 = Linear(hidden_dim1, hidden_dim2, rng)
        self.act2 = build_activation(activation)
        self.drop2 = Dropout(dropout)
        self.fc3 = Linear(hidden_dim2, num_classes, rng)
        self.training = True

    def train(self) -> None:
        self.training = True
        self.drop1.training = True
        self.drop2.training = True

    def eval(self) -> None:
        self.training = False
        self.drop1.training = False
        self.drop2.training = False

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        x = self.fc1.forward(inputs)
        x = self.act1.forward(x)
        x = self.drop1.forward(x)
        x = self.fc2.forward(x)
        x = self.act2.forward(x)
        x = self.drop2.forward(x)
        x = self.fc3.forward(x)
        return x

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        grad = self.fc3.backward(grad_output)
        grad = self.drop2.backward(grad)
        grad = self.act2.backward(grad)
        grad = self.fc2.backward(grad)
        grad = self.drop1.backward(grad)
        grad = self.act1.backward(grad)
        grad = self.fc1.backward(grad)
        return grad

    def parameters(self) -> Dict[str, Parameter]:
        return {
            "fc1.weight": self.fc1.weight,
            "fc1.bias": self.fc1.bias,
            "fc2.weight": self.fc2.weight,
            "fc2.bias": self.fc2.bias,
            "fc3.weight": self.fc3.weight,
            "fc3.bias": self.fc3.bias,
        }
