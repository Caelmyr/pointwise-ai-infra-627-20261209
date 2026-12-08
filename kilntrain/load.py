"""Deterministic long furnace shift used for local throughput checks."""
import json
from collections.abc import Iterator


_LOAD_TEMPLATE = (
    ([1, 0, 1], [-1, 1], [2, 3]),
    ([0, 1, 0], [-3, 2], [-2, 1]),
    ([1, -1, 2], [3, 4], None),
    ([-1, 1, 0], None, [0, 2]),
    ([2, 0, -1], [-2, 3], [-1, 1]),
    ([0, -2, 1], [0, 0], [-12, 4]),
    ([1, 1, 1], [0, 1], [-5, 1]),
    ([-1, -1, 2], [-2, 2], [3, 0]),
    ([2, 1, 1], [-3, 1], [4, 2]),
)


def _line(data: dict) -> str:
    return json.dumps(data, separators=(',', ':')) + '\n'


def shift_lines(rows: int) -> Iterator[str]:
    yield _line({'op': 'begin', 'session': 'endurance', 'weights': [0, 0, 0],
                 'rate': 0.125, 'momentum': 0.5, 'aux_gain': 0.75})
    pattern = tuple(_line({'op': 'row', 'features': features, 'primary': primary, 'auxiliary': auxiliary})
                    for features, primary, auxiliary in _LOAD_TEMPLATE)
    repeats, tail = divmod(rows, len(pattern))
    for _ in range(repeats):
        yield from pattern
    yield from pattern[:tail]
    yield _line({'op': 'step', 'id': 'calibrate'})
    yield _line({'op': 'score', 'id': 'port-a', 'features': [1, -1, 1], 'threshold': 0.285})
    yield _line({'op': 'end'})
