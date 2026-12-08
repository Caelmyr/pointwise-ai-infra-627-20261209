import json
from decimal import Decimal, InvalidOperation
from collections.abc import Iterator
from typing import BinaryIO

from .contracts import (
    MAX_LINE_BYTES, MAX_MAGNITUDE, MAX_WIDTH, Commit, End, Event, InputError,
    Label, Observation, Score, Setup, Vector,
)


def wire_lines(stream: BinaryIO) -> Iterator[tuple[int, bytes]]:
    line_number = 0
    while raw := stream.readline(MAX_LINE_BYTES + 1):
        line_number += 1
        if len(raw) > MAX_LINE_BYTES:
            raise InputError('line_size', f'line exceeds {MAX_LINE_BYTES} bytes', line=line_number)
        if raw.strip():
            yield line_number, raw


def object_fields(items: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in items:
        if key in result:
            raise InputError('duplicate_field', f'duplicate field {key!r}')
        result[key] = value
    return result


def number(value: object, field: str, low: int = -MAX_MAGNITUDE,
           high: int | Decimal = MAX_MAGNITUDE) -> float:
    if type(value) not in (int, Decimal):
        raise InputError('number', f'{field} must be a number in [{low}, {high}]')
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise InputError('number', f'{field} must be finite')
        if value:
            parts = value.as_tuple()
            places = -parts.exponent
            for digit in reversed(parts.digits):
                if digit or places <= 18:
                    break
                places -= 1
            if places > 18:
                raise InputError('precision', f'{field} must have at most 18 fractional decimal digits')
    if not low <= value <= high:
        raise InputError('number', f'{field} must be a number in [{low}, {high}]')
    return float(value)


def identifier(value: object, field: str) -> str:
    if (not isinstance(value, str) or not 1 <= len(value) <= 80
            or not value.isprintable() or not value.strip()):
        raise InputError('id', f'{field} must contain 1–80 printable characters')
    return value


def vector(value: object, field: str, width: int | None = None) -> Vector:
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_WIDTH:
        raise InputError('shape', f'{field} must be a vector of length 1–{MAX_WIDTH}')
    if width is not None and len(value) != width:
        raise InputError('shape', f'{field} needs {width} coordinates')
    return tuple(number(entry, field) for entry in value)


def label(value: object, field: str) -> Label | None:
    if value is None:
        return None
    if not isinstance(value, list) or len(value) != 2:
        raise InputError('label', f'{field} must be null or [target, weight]')
    return Label(number(value[0], f'{field} target'), number(value[1], f'{field} weight', 0))


_FIELDS = {
    'begin': frozenset({'session', 'weights', 'rate', 'momentum', 'aux_gain'}),
    'row': frozenset({'features', 'primary', 'auxiliary'}),
    'step': frozenset({'id'}),
    'score': frozenset({'id', 'features', 'threshold'}),
    'end': frozenset(),
}


def decode(raw: bytes, width: int | None) -> Event:
    try:
        data = json.loads(raw.decode('utf-8'), object_pairs_hook=object_fields, parse_float=Decimal)
    except (ValueError, RecursionError, InvalidOperation) as exc:
        if isinstance(exc, InputError):
            raise
        raise InputError('json', 'expected one UTF-8 JSON record') from exc
    if not isinstance(data, dict):
        raise InputError('record', 'expected a JSON object')
    op = data.pop('op', None)
    if not isinstance(op, str) or op not in _FIELDS:
        raise InputError('operation', 'unrecognized op')
    expected = _FIELDS[op]
    if data.keys() != expected:
        missing = sorted(expected - data.keys())
        unknown = sorted(data.keys() - expected)
        raise InputError('fields', f'{op}: missing {missing}, unknown {unknown}')
    if op == 'begin':
        rate = number(data['rate'], 'rate', 0, 1)
        if rate == 0:
            raise InputError('number', 'rate must be positive')
        return Setup(identifier(data['session'], 'session'), vector(data['weights'], 'weights'),
                     rate, number(data['momentum'], 'momentum', 0, Decimal('0.999999999999999999')),
                     number(data['aux_gain'], 'aux_gain', 0, 4))
    if op == 'row':
        return Observation(vector(data['features'], 'features', width),
                           label(data['primary'], 'primary'), label(data['auxiliary'], 'auxiliary'))
    if op == 'step':
        return Commit(identifier(data['id'], 'id'))
    if op == 'score':
        return Score(identifier(data['id'], 'id'), vector(data['features'], 'features', width),
                     number(data['threshold'], 'threshold'))
    return End()
