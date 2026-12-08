import json
import math
from collections.abc import Iterator
from typing import TextIO

from .schema import validate


class ReceiptError(ValueError):
    pass


def receipts(stream: TextIO, source: str) -> Iterator[dict]:
    for line, text in enumerate(stream, 1):
        if not text.strip():
            continue
        try:
            record = json.loads(text)
            validate(record)
            for name, value in record.items():
                for atom in value if isinstance(value, list) else (value,):
                    if type(atom) is float and not math.isfinite(atom):
                        raise ValueError(f'{name} contains a nonfinite value')
                    if type(atom) not in (str, int, float, bool, type(None)):
                        raise ValueError(f'{name} contains a non-scalar value')
        except (ValueError, RecursionError) as exc:
            raise ReceiptError(f'{source} line {line}: {exc}') from exc
        yield record
