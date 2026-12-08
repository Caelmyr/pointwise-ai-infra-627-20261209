from math import isfinite


_REQUIRED = {
    'begin': {'weights'},
    'step': {'id', 'status', 'rows', 'parcels', 'primary_mass', 'auxiliary_mass',
             'primary_loss', 'auxiliary_loss', 'gradient', 'weights', 'velocity'},
    'score': {'id', 'prediction', 'threshold', 'decision'},
    'end': {'weights', 'rows', 'steps', 'scores'},
}
_COMMON = {'event', 'session', 'sequence', 'version'}


def _numeric(value: object) -> bool:
    return type(value) is int or (type(value) is float and isfinite(value))


def _require_count(record: dict, name: str, minimum: int = 0) -> None:
    value = record[name]
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer of at least {minimum}')


def _require_vector(record: dict, name: str, width: int | None = None) -> None:
    value = record[name]
    if not isinstance(value, list) or not 1 <= len(value) <= 32:
        raise ValueError(f'{name} must be a vector of at most 32 coordinates')
    if width is not None and len(value) != width:
        raise ValueError(f'{name} must have {width} coordinates')
    if not all(map(_numeric, value)):
        raise ValueError(f'{name} contains a nonfinite or nonnumeric coordinate')


def _check_step(record: dict) -> None:
    _require_count(record, 'rows')
    _require_count(record, 'parcels')
    rows, parcels = record['rows'], record['parcels']
    if not (0 <= parcels <= rows and bool(rows) == bool(parcels)):
        raise ValueError('parcels must account for the reported rows')
    if record['status'] not in ('applied', 'empty'):
        raise ValueError('status must be applied or empty')
    for name in ('primary', 'auxiliary'):
        mass = record[f'{name}_mass']
        loss = record[f'{name}_loss']
        if not _numeric(mass) or mass < 0:
            raise ValueError(f'{name} mass must be nonnegative')
        if (mass == 0 and loss is not None) or (mass > 0 and (not _numeric(loss) or loss < 0)):
            raise ValueError(f'{name} loss inconsistent with mass')
    _require_vector(record, 'gradient', len(record['weights']))
    _require_vector(record, 'velocity', len(record['weights']))


def validate(record: object) -> None:
    if not isinstance(record, dict):
        raise ValueError('expected a receipt object')
    kind = record.get('event')
    if not isinstance(kind, str) or kind not in _REQUIRED:
        raise ValueError('unrecognized receipt event')
    missing = (_COMMON | _REQUIRED[kind]) - record.keys()
    if missing:
        raise ValueError(f'missing receipt fields: {", ".join(sorted(missing))}')
    if not isinstance(record['session'], str) or not record['session']:
        raise ValueError('session must be a nonempty string')
    _require_count(record, 'sequence', 1)
    _require_count(record, 'version')
    if kind != 'score':
        _require_vector(record, 'weights')
    if kind in ('score', 'step') and (not isinstance(record['id'], str) or not record['id']):
        raise ValueError('id must be a nonempty string')
    if kind == 'step':
        _check_step(record)
    if kind == 'score':
        if record['decision'] not in ('hold', 'release'):
            raise ValueError('decision must be hold or release')
        if not _numeric(record['prediction']) or not _numeric(record['threshold']):
            raise ValueError('prediction and threshold must be finite numbers')
    if kind == 'end':
        for count in ('rows', 'steps', 'scores'):
            _require_count(record, count)
