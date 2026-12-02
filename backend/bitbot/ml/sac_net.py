"""Обученная нейросеть SAC без PyTorch: несколько матриц и три действия numpy.

Из обученной модели SB3 нужен только «актёр» — то, что по наблюдению выбирает долю. В файле
модели лежит несколько таких сетей: они учились на одних данных с разного случайного начала,
и решает их среднее. Случайная удача одной сети так не становится решением бота.

Файл — обычный архив numpy (расширение .zip прежнее: по нему живут реестр, откат и допуск).
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray

Layer = Tuple[NDArray[np.float32], NDArray[np.float32]]  # веса, сдвиг


class Net:
    """Полносвязная сеть: ReLU между слоями, tanh на выходе, доля в [low, 1]."""

    def __init__(self, layers: Sequence[Layer], low: float) -> None:
        self.layers, self.low = list(layers), float(low)

    def __call__(self, obs: Any) -> NDArray[np.float32]:
        x = np.atleast_2d(np.asarray(obs, np.float32))
        for w, b in self.layers[:-1]:
            x = np.maximum(x @ w + b, 0.0)
        w, b = self.layers[-1]
        out = np.tanh(x @ w + b)[:, 0]
        return np.asarray(self.low + (out + 1.0) * 0.5 * (1.0 - self.low), np.float32)


class Ensemble:
    """Несколько сетей, решение — среднее."""

    def __init__(self, nets: Sequence[Net]) -> None:
        if not nets:
            raise ValueError("нет ни одной сети")
        self.nets = list(nets)

    def __call__(self, obs: Any) -> NDArray[np.float32]:
        return np.asarray(np.mean([n(obs) for n in self.nets], axis=0), np.float32)

    def save(self, path: str) -> None:
        data: Dict[str, Any] = {}
        for i, net in enumerate(self.nets):
            data[f"{i}_low"] = np.float32(net.low)
            for j, (w, b) in enumerate(net.layers):
                data[f"{i}_{j}_w"], data[f"{i}_{j}_b"] = w, b
        with open(path, "wb") as f:  # файлом, а не путём: иначе numpy допишет .npz
            np.savez(f, **data)

    @classmethod
    def load(cls, path: str) -> "Ensemble":
        with np.load(path, allow_pickle=False) as data:
            nets: List[Net] = []
            while f"{len(nets)}_low" in data:
                i, layers = len(nets), []  # type: int, List[Layer]
                while f"{i}_{len(layers)}_w" in data:
                    j = len(layers)
                    layers.append((data[f"{i}_{j}_w"], data[f"{i}_{j}_b"]))
                nets.append(Net(layers, float(data[f"{i}_low"])))
        return cls(nets)


def from_sb3(model: Any) -> Net:
    """Достаёт «актёра» из обученной модели stable-baselines3."""
    actor = model.policy.actor
    linear = [m for m in actor.latent_pi if hasattr(m, "weight")] + [actor.mu]
    layers = [
        (
            m.weight.detach().cpu().numpy().T.astype(np.float32),
            m.bias.detach().cpu().numpy().astype(np.float32),
        )
        for m in linear
    ]
    return Net(layers, float(model.action_space.low[0]))
