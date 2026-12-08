from dataclasses import dataclass
from typing import Literal, TypeAlias

from kilntrain.events import Vector
from kilntrain.training import Model, StepResult, prediction

Scalar: TypeAlias = str | float | int | bool | None
Receipt: TypeAlias = dict[str, Scalar | Vector]


@dataclass(frozen=True, slots=True)
class ReceiptBook:
    session: str
    sequence: int

    def _event(self, kind: str, version: int) -> Receipt:
        return {'event': kind, 'session': self.session, 'sequence': self.sequence, 'version': version}

    def open(self, model: Model) -> Receipt:
        return self._event('begin', model.version) | {'weights': model.weights}

    def step(self, name: str, batch: StepResult, model: Model) -> Receipt:
        status: Literal['applied', 'empty'] = 'applied' if batch.has_signal else 'empty'
        return self._event('step', model.version) | {
            'id': name,
            'status': status,
            'rows': batch.rows,
            'parcels': batch.parcels,
            'primary_mass': batch.primary.weight,
            'auxiliary_mass': batch.auxiliary.weight,
            'primary_loss': batch.primary.loss,
            'auxiliary_loss': batch.auxiliary.loss,
            'gradient': batch.gradient,
            'weights': model.weights,
            'velocity': model.velocity,
        }

    def score(self, name: str, features: Vector, threshold: float, model: Model) -> Receipt:
        value = round(prediction(model.weights, features), 12)
        return self._event('score', model.version) | {
            'id': name,
            'prediction': value,
            'threshold': threshold,
            'decision': 'hold' if value >= threshold else 'release',
        }

    def close(self, model: Model, rows: int, steps: int, scores: int) -> Receipt:
        return self._event('end', model.version) | {
            'weights': model.weights,
            'rows': rows,
            'steps': steps,
            'scores': scores,
        }
