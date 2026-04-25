from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass
class Parameter:
    data: np.ndarray
    grad: np.ndarray

    @classmethod
    def zeros(cls, shape: tuple[int, ...], dtype: np.dtype = np.float32) -> "Parameter":
        data = np.zeros(shape, dtype=dtype)
        grad = np.zeros_like(data)
        return cls(data=data, grad=grad)


class Module:
    def parameters(self) -> Dict[str, Parameter]:
        return {}

    def zero_grad(self) -> None:
        for parameter in self.parameters().values():
            parameter.grad.fill(0.0)


class Linear(Module):
    def __init__(self, in_features: int, out_features: int, rng: np.random.Generator) -> None:
        scale = np.sqrt(2.0 / max(in_features, 1))
        weight = rng.normal(0.0, scale, size=(in_features, out_features)).astype(np.float32)
        bias = np.zeros((1, out_features), dtype=np.float32)
        self.weight = Parameter(weight, np.zeros_like(weight))
        self.bias = Parameter(bias, np.zeros_like(bias))
        self._input: np.ndarray | None = None

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        self._input = inputs
        return inputs @ self.weight.data + self.bias.data

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self._input is None:
            raise RuntimeError("Linear.backward called before forward")
        batch_size = self._input.shape[0]
        self.weight.grad += (self._input.T @ grad_output) / batch_size
        self.bias.grad += grad_output.mean(axis=0, keepdims=True)
        return grad_output @ self.weight.data.T

    def parameters(self) -> Dict[str, Parameter]:
        return {"weight": self.weight, "bias": self.bias}


class ReLU(Module):
    def __init__(self) -> None:
        self._mask: np.ndarray | None = None

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        self._mask = inputs > 0.0
        return np.maximum(inputs, 0.0)

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self._mask is None:
            raise RuntimeError("ReLU.backward called before forward")
        return grad_output * self._mask


class Sigmoid(Module):
    def __init__(self) -> None:
        self._output: np.ndarray | None = None

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        self._output = 1.0 / (1.0 + np.exp(-inputs))
        return self._output

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self._output is None:
            raise RuntimeError("Sigmoid.backward called before forward")
        return grad_output * self._output * (1.0 - self._output)


class Tanh(Module):
    def __init__(self) -> None:
        self._output: np.ndarray | None = None

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        self._output = np.tanh(inputs)
        return self._output

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self._output is None:
            raise RuntimeError("Tanh.backward called before forward")
        return grad_output * (1.0 - self._output ** 2)


class Dropout(Module):
    def __init__(self, p: float = 0.5) -> None:
        if not 0.0 <= p < 1.0:
            raise ValueError("dropout probability must be in [0, 1)")
        self.p = p
        self.training = True
        self._mask: np.ndarray | None = None

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        if not self.training or self.p == 0.0:
            self._mask = None
            return inputs
        keep_prob = 1.0 - self.p
        self._mask = (np.random.random(inputs.shape) < keep_prob).astype(inputs.dtype) / keep_prob
        return inputs * self._mask

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if not self.training or self.p == 0.0 or self._mask is None:
            return grad_output
        return grad_output * self._mask
