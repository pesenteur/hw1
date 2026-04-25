from __future__ import annotations

from typing import Dict

from hw1_mlp.layers import Parameter


class SGD:
    def __init__(
        self,
        parameters: Dict[str, Parameter],
        lr: float,
        weight_decay: float = 0.0,
        momentum: float = 0.0,
    ) -> None:
        self.parameters = parameters
        self.lr = lr
        self.weight_decay = weight_decay
        self.momentum = momentum
        self.velocity = {
            name: 0.0 * parameter.data for name, parameter in parameters.items()
        }

    def step(self) -> None:
        for name, parameter in self.parameters.items():
            grad = parameter.grad
            if self.weight_decay > 0.0 and name.endswith("weight"):
                grad = grad + self.weight_decay * parameter.data
            if self.momentum > 0.0:
                self.velocity[name] = self.momentum * self.velocity[name] - self.lr * grad
                parameter.data += self.velocity[name]
            else:
                parameter.data -= self.lr * grad

    def set_lr(self, lr: float) -> None:
        self.lr = lr
