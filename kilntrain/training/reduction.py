from dataclasses import dataclass
from decimal import Decimal, localcontext

from kilntrain.events import Observation, Setup, Vector

from .measurements import ChannelReport, Observations
from .model import WORKING_PRECISION, Model, as_decimal


def admissible(primary: Vector, auxiliary: Vector) -> Vector:
    with localcontext(prec=WORKING_PRECISION):
        primary = tuple(as_decimal(value) for value in primary)
        auxiliary = tuple(as_decimal(value) for value in auxiliary)
        primary_scale = max(map(abs, primary))
        aux_scale = max(map(abs, auxiliary))
        if primary_scale == 0 or aux_scale == 0:
            return auxiliary
        direction = tuple(value / primary_scale for value in primary)
        scaled_aux = tuple(value / aux_scale for value in auxiliary)
        association = sum((p * a for p, a in zip(direction, scaled_aux)), Decimal(0))
        if association >= 0:
            return auxiliary
        norm_sq = sum((p * p for p in direction), Decimal(0))
        adjustment = association / norm_sq
        return tuple((a - adjustment * p) * aux_scale
                     for p, a in zip(direction, scaled_aux))


@dataclass(frozen=True, slots=True)
class StepResult:
    primary: ChannelReport
    auxiliary: ChannelReport
    gradient: Vector
    rows: int
    parcels: int

    @property
    def has_signal(self) -> bool:
        return self.primary.weight > 0 or self.auxiliary.weight > 0


class TrainingStep:
    def __init__(self, setup: Setup, model: Model, parcel_rows: int):
        self.setup = setup
        self.estimate_weights = tuple(float(weight) for weight in model.weights)
        self.parcel_rows = parcel_rows
        self.current = Observations(setup.width)
        self.accumulated = Observations(setup.width)
        self.parcels = 0

    @property
    def rows(self) -> int:
        return self.current.rows + self.accumulated.rows

    def append(self, row: Observation) -> None:
        self.current.add(row, self.estimate_weights)
        if self.parcel_rows and self.current.rows == self.parcel_rows:
            self.close_parcel()

    def close_parcel(self) -> None:
        # Parcels only stage observations for transmission; the training
        # reduction always covers the whole step, so raw moments are merged
        # here and the direction filter runs once in finish().
        if self.current.rows == 0:
            return
        self.accumulated.primary.absorb(self.current.primary)
        self.accumulated.auxiliary.absorb(self.current.auxiliary)
        self.accumulated.rows += self.current.rows
        self.parcels += 1
        self.current = Observations(self.setup.width)

    def finish(self) -> StepResult:
        self.close_parcel()
        primary = self.accumulated.primary.report()
        auxiliary = self.accumulated.auxiliary.report()
        correction = admissible(primary.gradient, auxiliary.gradient)
        with localcontext(prec=WORKING_PRECISION):
            gain = as_decimal(self.setup.aux_gain)
            gradient = tuple(p + gain * a
                             for p, a in zip(primary.gradient, correction))
        return StepResult(primary, auxiliary, gradient, self.rows, self.parcels)
