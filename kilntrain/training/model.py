from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN, localcontext
from math import fsum
from typing import Union

from kilntrain.events import Setup, Vector

# The committed numeric state keeps 18 fractional decimal digits and published
# point readings keep 12, both rounded to nearest with ties to even.
STATE_PLACES = Decimal('1e-18')
READING_PLACES = Decimal('1e-12')
WORKING_PRECISION = 50

Number = Union[int, float, Decimal]


def as_decimal(value: Number) -> Decimal:
    """Exact decimal view of a wire number: the literal a float round-trips to."""
    if isinstance(value, Decimal):
        return value
    if isinstance(value, int):
        return Decimal(value)
    return Decimal(repr(value))


def _quantize(value: Decimal, places: Decimal, message: str) -> Decimal:
    if not value.is_finite():
        raise ArithmeticError(message)
    digits = value.adjusted() - places.adjusted() + 1
    with localcontext(prec=max(WORKING_PRECISION, digits)):
        return value.quantize(places, rounding=ROUND_HALF_EVEN)


def quantize_state(value: Decimal) -> Decimal:
    return _quantize(value, STATE_PLACES, 'training update is not finite')


def prediction(weights: Vector, features: Vector) -> float:
    if len(weights) != len(features):
        raise ValueError('model width and feature width differ')
    return fsum(weight * x for weight, x in zip(weights, features))


def committed_reading(weights: Vector, features: Vector) -> Decimal:
    """Published point reading on the committed model, at 12 fractional digits."""
    if len(weights) != len(features):
        raise ValueError('model width and feature width differ')
    with localcontext(prec=WORKING_PRECISION):
        total = sum((as_decimal(weight) * as_decimal(x)
                     for weight, x in zip(weights, features)), Decimal(0))
    return _quantize(total, READING_PLACES, 'point reading is not finite')


@dataclass(frozen=True, slots=True)
class Model:
    weights: Vector
    velocity: Vector
    version: int = 0

    @classmethod
    def from_setup(cls, setup: Setup) -> 'Model':
        weights = tuple(quantize_state(as_decimal(w)) for w in setup.weights)
        return cls(weights, (Decimal(0),) * setup.width)

    def advance(self, gradient: Vector, setup: Setup) -> 'Model':
        if len(gradient) != len(self.weights):
            raise ValueError('gradient width and model width differ')
        try:
            with localcontext(prec=WORKING_PRECISION):
                rate = as_decimal(setup.rate)
                momentum = as_decimal(setup.momentum)
                updates = tuple(momentum * as_decimal(old) + as_decimal(g)
                                for old, g in zip(self.velocity, gradient))
        except InvalidOperation as exc:
            raise ArithmeticError('training update is not finite') from exc
        velocity = tuple(quantize_state(v) for v in updates)
        try:
            with localcontext(prec=WORKING_PRECISION):
                weights = tuple(as_decimal(w) - rate * v
                                for w, v in zip(self.weights, velocity))
        except InvalidOperation as exc:
            raise ArithmeticError('training update is not finite') from exc
        return Model(tuple(quantize_state(w) for w in weights), velocity, self.version + 1)
