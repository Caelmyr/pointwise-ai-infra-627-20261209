from dataclasses import dataclass
from itertools import zip_longest
from math import isfinite
from typing import Iterable


@dataclass(frozen=True, slots=True)
class Difference:
    field: str
    expected: object
    observed: object


@dataclass(frozen=True, slots=True)
class Comparison:
    checked: int
    difference: Difference | None = None

    @property
    def equal(self) -> bool:
        return self.difference is None


_ABSENT = object()


def _display(value: object) -> object:
    return {'missing': True} if value is _ABSENT else value


def _numbers(left: object, right: object) -> bool:
    return type(left) in (int, float) and type(right) in (int, float)


def _compare_values(expected: object, observed: object, tolerance: float,
                    path: str) -> Difference | None:
    if isinstance(expected, list) and isinstance(observed, list):
        for index, (left, right) in enumerate(zip_longest(expected, observed, fillvalue=_ABSENT)):
            difference = _compare_values(left, right, tolerance, f'{path}[{index}]')
            if difference is not None:
                return difference
        return None
    if _numbers(expected, observed):
        equal = abs(expected - observed) <= tolerance
    else:
        equal = type(expected) is type(observed) and expected == observed
    if equal:
        return None
    return Difference(path, _display(expected), _display(observed))


def compare(expected: Iterable[dict], observed: Iterable[dict], tolerance: float) -> Comparison:
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError('tolerance must be finite and nonnegative')
    count = 0
    for left, right in zip_longest(expected, observed):
        count += 1
        if left is None or right is None:
            return Comparison(count - 1, Difference('event', left, right))
        keys = left.keys() | right.keys()
        for key in sorted(keys):
            if key == 'parcels' and left.get('event') == right.get('event') == 'step':
                continue
            exact = key in {'rows', 'version', 'sequence', 'scores', 'steps'}
            left_value = left.get(key, _ABSENT)
            right_value = right.get(key, _ABSENT)
            difference = _compare_values(left_value, right_value, 0.0 if exact else tolerance, key)
            if difference is not None:
                return Comparison(count - 1, difference)
    return Comparison(count)
