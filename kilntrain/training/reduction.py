from dataclasses import dataclass
from math import fsum

from kilntrain.events import Observation, Setup, Vector

from .measurements import ChannelReport, Observations
from .model import Model


def admissible(primary: Vector, auxiliary: Vector) -> Vector:
    primary_scale = max(map(abs, primary))
    aux_scale = max(map(abs, auxiliary))
    if primary_scale == 0 or aux_scale == 0:
        return auxiliary
    direction = tuple(value / primary_scale for value in primary)
    scaled_aux = tuple(value / aux_scale for value in auxiliary)
    association = fsum(p * a for p, a in zip(direction, scaled_aux))
    if association >= 0:
        return auxiliary
    norm_sq = fsum(p * p for p in direction)
    adjustment = association / norm_sq
    return tuple(fsum((a, -(adjustment * p))) * aux_scale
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
        self.model = model
        self.parcel_rows = parcel_rows
        self.current = Observations(setup.width)
        self.accumulated = Observations(setup.width)
        self.parcels = 0

    @property
    def rows(self) -> int:
        return self.current.rows + self.accumulated.rows

    def append(self, row: Observation) -> None:
        self.current.add(row, self.model.weights)
        if self.parcel_rows and self.current.rows == self.parcel_rows:
            self.close_parcel()

    def close_parcel(self) -> None:
        if self.current.rows == 0:
            return
        current = self.current
        accumulated = self.accumulated
        accumulated.primary.absorb(current.primary)
        primary = current.primary.report()
        auxiliary = current.auxiliary.report()
        correction = admissible(primary.gradient, auxiliary.gradient)
        for total, value in zip(accumulated.auxiliary.moment, correction):
            total.add(value * auxiliary.weight)
        accumulated.auxiliary.absorb_totals(current.auxiliary)
        accumulated.rows += current.rows
        self.parcels += 1
        self.current = Observations(self.setup.width)

    def finish(self) -> StepResult:
        self.close_parcel()
        primary = self.accumulated.primary.report()
        auxiliary = self.accumulated.auxiliary.report()
        gradient = tuple(fsum((p, self.setup.aux_gain * a))
                         for p, a in zip(primary.gradient, auxiliary.gradient))
        return StepResult(primary, auxiliary, gradient, self.rows, self.parcels)
