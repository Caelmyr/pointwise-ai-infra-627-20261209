from dataclasses import dataclass
from decimal import Decimal, localcontext
from math import isfinite

from kilntrain.events import Label, Observation, Vector

from .model import WORKING_PRECISION, as_decimal, prediction


class Sum:
    """Compensated online sum for signed readings arriving in wire order."""

    __slots__ = ('total', 'remainder')

    def __init__(self) -> None:
        self.total = 0.0
        self.remainder = 0.0

    def add(self, value: float) -> None:
        new = self.total + value
        if abs(self.total) >= abs(value):
            self.remainder += (self.total - new) + value
        else:
            self.remainder += (value - new) + self.total
        self.total = new

    def absorb(self, partial: 'Sum') -> None:
        self.add(partial.total)
        self.add(partial.remainder)

    def value(self) -> float:
        result = self.total + self.remainder
        if not isfinite(result):
            raise ArithmeticError('training statistics are not finite')
        return result


@dataclass(frozen=True, slots=True)
class ChannelReport:
    gradient: Vector
    weight: float
    loss: float | None


class Channel:
    def __init__(self, width: int):
        self.moment = tuple(Sum() for _ in range(width))
        self.weight = Sum()
        self.loss = Sum()

    def add(self, label: Label | None, features: Vector, estimate: float) -> None:
        if label is None or label.weight == 0:
            return
        residual = estimate - label.target
        weighted_residual = label.weight * residual
        for coordinate, feature in zip(self.moment, features):
            coordinate.add(weighted_residual * feature)
        self.loss.add(weighted_residual * (0.5 * residual))
        self.weight.add(label.weight)

    def absorb(self, partial: 'Channel') -> None:
        for total, local in zip(self.moment, partial.moment):
            total.absorb(local)
        self.absorb_totals(partial)

    def absorb_totals(self, partial: 'Channel') -> None:
        self.weight.absorb(partial.weight)
        self.loss.absorb(partial.loss)

    def report(self) -> ChannelReport:
        weight = self.weight.value()
        if weight == 0:
            return ChannelReport((Decimal(0),) * len(self.moment), 0.0, None)
        with localcontext(prec=WORKING_PRECISION):
            gradient = tuple(as_decimal(moment.value()) / as_decimal(weight)
                             for moment in self.moment)
        return ChannelReport(gradient, weight, self.loss.value() / weight)


class Observations:
    def __init__(self, width: int):
        self.primary = Channel(width)
        self.auxiliary = Channel(width)
        self.rows = 0

    def add(self, row: Observation, weights: Vector) -> None:
        estimate = prediction(weights, row.features)
        self.primary.add(row.primary, row.features, estimate)
        self.auxiliary.add(row.auxiliary, row.features, estimate)
        self.rows += 1
