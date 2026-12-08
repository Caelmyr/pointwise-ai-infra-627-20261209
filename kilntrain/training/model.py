from dataclasses import dataclass
from math import fsum, isfinite

from kilntrain.events import Setup, Vector


def prediction(weights: Vector, features: Vector) -> float:
    if len(weights) != len(features):
        raise ValueError('model width and feature width differ')
    return fsum(weight * x for weight, x in zip(weights, features))


@dataclass(frozen=True, slots=True)
class Model:
    weights: Vector
    velocity: Vector
    version: int = 0

    @classmethod
    def from_setup(cls, setup: Setup) -> 'Model':
        return cls(setup.weights, (0.0,) * setup.width)

    def advance(self, gradient: Vector, setup: Setup) -> 'Model':
        if len(gradient) != len(self.weights):
            raise ValueError('gradient width and model width differ')
        velocity = tuple(fsum((setup.momentum * old, g)) for old, g in zip(self.velocity, gradient))
        weights = tuple(fsum((w, -setup.rate * v)) for w, v in zip(self.weights, velocity))
        if not all(map(isfinite, (*weights, *velocity))):
            raise ArithmeticError('training update is not finite')
        return Model(weights, velocity, self.version + 1)
