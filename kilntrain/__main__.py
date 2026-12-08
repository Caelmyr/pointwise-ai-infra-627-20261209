import argparse
from dataclasses import asdict
import json
import sys
from typing import BinaryIO, TextIO

from .audit import compare, receipts
from .events import InputError, decode, wire_lines
from .load import shift_lines
from .runlog import Replay


def _write(sink: TextIO, event: dict) -> None:
    print(json.dumps(event, ensure_ascii=True, separators=(',', ':'), allow_nan=False), file=sink, flush=True)


def run(stream: BinaryIO, sink: TextIO, diagnostics: TextIO, parcel_rows: int) -> int:
    replay = Replay(parcel_rows)
    line = 0
    try:
        for line, raw in wire_lines(stream):
            receipt = replay.accept(decode(raw, replay.width))
            if receipt is not None:
                _write(sink, receipt)
        replay.finish()
    except InputError as exc:
        if exc.code == 'incomplete_session':
            _write(diagnostics, {'error': exc.code, 'line': None, 'message': str(exc)})
        else:
            _write(diagnostics, {'error': exc.code, 'line': exc.line or line, 'message': str(exc)})
        return 2
    except (ArithmeticError, ValueError) as exc:
        _write(diagnostics, {'error': 'numerical_range', 'line': line, 'message': str(exc)})
        return 2
    return 0


def audit(expected: str, observed: str, tolerance: float, sink: TextIO, diagnostics: TextIO) -> int:
    try:
        with open(expected, encoding='utf-8') as reference, open(observed, encoding='utf-8') as current:
            result = compare(receipts(reference, 'expected'), receipts(current, 'observed'), tolerance)
    except (OSError, ValueError) as exc:
        _write(diagnostics, {'error': 'audit_input', 'message': str(exc)})
        return 2
    _write(sink, {'match': result.equal, **asdict(result)})
    return 0 if result.equal else 1


def nonnegative(value: str) -> int:
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError('requires a nonnegative integer') from exc
    if result < 0:
        raise argparse.ArgumentTypeError('requires a nonnegative integer')
    return result


def main() -> int:
    parser = argparse.ArgumentParser(prog='python3 -m kilntrain')
    commands = parser.add_subparsers(dest='command', required=True)
    train = commands.add_parser('run', help='replay NDJSON observations and return receipts')
    train.add_argument('--parcel-rows', type=nonnegative, default=0,
                       help='observations per parcel, or 0 to keep each step together')
    generate = commands.add_parser('generate', help='emit a deterministic long shift as NDJSON')
    generate.add_argument('--rows', type=nonnegative, required=True)
    check = commands.add_parser('audit', help='compare two replay receipt streams')
    check.add_argument('expected')
    check.add_argument('observed')
    check.add_argument('--atol', type=float, default=1e-10)
    args = parser.parse_args()
    try:
        if args.command == 'generate':
            sys.stdout.writelines(shift_lines(args.rows))
            return 0
        if args.command == 'audit':
            return audit(args.expected, args.observed, args.atol, sys.stdout, sys.stderr)
        return run(sys.stdin.buffer, sys.stdout, sys.stderr, args.parcel_rows)
    except BrokenPipeError:
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
