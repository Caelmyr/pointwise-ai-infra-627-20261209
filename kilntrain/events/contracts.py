from dataclasses import dataclass
from typing import TypeAlias

Vector: TypeAlias = tuple[float, ...]


@dataclass(frozen=True, slots=True)
class Setup:
    session: str
    weights: Vector
    rate: float
    momentum: float
    aux_gain: float

    @property
    def width(self) -> int:
        return len(self.weights)


@dataclass(frozen=True, slots=True)
class Label:
    target: float
    weight: float


@dataclass(frozen=True, slots=True)
class Observation:
    features: Vector
    primary: Label | None
    auxiliary: Label | None


@dataclass(frozen=True, slots=True)
class Commit:
    id: str


@dataclass(frozen=True, slots=True)
class Score:
    id: str
    features: Vector
    threshold: float


@dataclass(frozen=True, slots=True)
class End:
    pass


Event: TypeAlias = Setup | Observation | Commit | Score | End


class InputError(ValueError):
    def __init__(self, code: str, message: str, *, line: int | None = None):
        super().__init__(message)
        self.code = code
        self.line = line


MAX_WIDTH = 32
MAX_LINE_BYTES = 16_384
MAX_MAGNITUDE = 1_000_000
