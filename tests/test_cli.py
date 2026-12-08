import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


class TestCli(unittest.TestCase):
    def invoke(self, *args, data=None):
        return subprocess.run([sys.executable, '-B', '-m', 'kilntrain', *args],
                              cwd=ROOT, input=data, capture_output=True, check=False)

    def test_reference_capacity_runs_real_fixture(self):
        data = (ROOT / 'sample_data' / 'divergence.ndjson').read_bytes()
        result = self.invoke('run', '--parcel-rows', '0', data=data)
        self.assertEqual(result.returncode, 0, result.stderr)
        begin, step, score, end = map(json.loads, result.stdout.splitlines())
        self.assertEqual((begin['version'], end['version']), (0, 1))
        self.assertEqual(step['gradient'], [0, 2])
        self.assertEqual(score['decision'], 'hold')

    def test_parcel_capacity_does_not_change_receipts(self):
        def strip_parcels(records):
            return [{key: value for key, value in record.items() if key != 'parcels'}
                    for record in records]

        for name in ('divergence.ndjson', 'split-labels.ndjson', 'threshold.ndjson'):
            data = (ROOT / 'sample_data' / name).read_bytes()
            whole = self.invoke('run', '--parcel-rows', '0', data=data)
            self.assertEqual(whole.returncode, 0, whole.stderr)
            reference = list(map(json.loads, whole.stdout.splitlines()))
            for capacity in ('1', '2', '17'):
                with self.subTest(name=name, capacity=capacity):
                    result = self.invoke('run', '--parcel-rows', capacity, data=data)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    receipts = list(map(json.loads, result.stdout.splitlines()))
                    self.assertEqual(strip_parcels(receipts), strip_parcels(reference))

    def test_threshold_tie_is_held(self):
        data = (ROOT / 'sample_data' / 'threshold.ndjson').read_bytes()
        result = self.invoke('run', '--parcel-rows', '0', data=data)
        self.assertEqual(result.returncode, 0, result.stderr)
        _, _, tie, below, above, _ = map(json.loads, result.stdout.splitlines())
        self.assertEqual(tie['prediction'], -9472)
        self.assertEqual(tie['decision'], 'hold')
        self.assertEqual(below['decision'], 'release')
        self.assertEqual(above['decision'], 'hold')

    def test_generator_runs_empty_and_partial_pattern_lengths(self):
        for count in (0, 1, 10):
            with self.subTest(count=count):
                fixture = self.invoke('generate', '--rows', str(count))
                self.assertEqual(fixture.returncode, 0)
                result = self.invoke('run', '--parcel-rows', '4', data=fixture.stdout)
                self.assertEqual(result.returncode, 0, result.stderr)
                _, step, _, end = map(json.loads, result.stdout.splitlines())
                self.assertEqual(step['rows'], count)
                self.assertEqual(step['parcels'], (count + 3) // 4)
                self.assertEqual(end['rows'], count)

    def test_cli_error_preserves_prior_receipt_and_physical_line(self):
        data = b'{"op":"begin","session":"k","weights":[0],"rate":0.25,"momentum":0,"aux_gain":1}\n\n{"op":"end","x":0}\n'
        result = self.invoke('run', data=data)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(json.loads(result.stdout)['event'], 'begin')
        error = json.loads(result.stderr)
        self.assertEqual(error['error'], 'fields')
        self.assertEqual(error['line'], 3)

    def test_cli_reports_unclosed_session_at_eof(self):
        data = b'{"op":"begin","session":"k","weights":[0],"rate":0.25,"momentum":0,"aux_gain":1}'
        result = self.invoke('run', data=data)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(json.loads(result.stderr)['error'], 'incomplete_session')
        self.assertIsNone(json.loads(result.stderr)['line'])

    def test_audit_compares_full_cli_receipts(self):
        from tempfile import TemporaryDirectory

        record = (ROOT / 'sample_data' / 'divergence.ndjson').read_bytes()
        base = self.invoke('run', '--parcel-rows', '0', data=record)
        self.assertEqual(base.returncode, 0)
        with TemporaryDirectory() as temp:
            expected = Path(temp) / 'reference.ndjson'
            observed = Path(temp) / 'output.ndjson'
            expected.write_bytes(base.stdout)
            observed.write_bytes(base.stdout)
            result = self.invoke('audit', str(expected), str(observed))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)['checked'], 4)
            altered = [json.loads(line) for line in base.stdout.splitlines()]
            altered[2]['decision'] = 'release'
            observed.write_text('\n'.join(map(json.dumps, altered)), encoding='utf-8')
            result = self.invoke('audit', str(expected), str(observed))
            self.assertEqual(result.returncode, 1, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report['checked'], 2)
            self.assertEqual(report['difference']['field'], 'decision')

    def test_stream_can_score_before_first_and_after_last_step(self):
        data = [{"op": "begin", "session": "s", "weights": [3], "rate": 0.125,
                 "momentum": 0.5, "aux_gain": 0.5},
                {"op": "score", "features": [1], "id": "initial", "threshold": 2.75},
                {"op": "row", "features": [1], "primary": [1, 1], "auxiliary": None},
                {"op": "step", "id": "m"},
                {"op": "score", "features": [1], "id": "updated", "threshold": 2.75},
                {"op": "end"}]
        run = self.invoke('run', data='\n'.join(map(json.dumps, data)).encode())
        self.assertEqual(run.returncode, 0, run.stderr)
        _, initial, step, updated, end = map(json.loads, run.stdout.splitlines())
        self.assertEqual(initial['prediction'], 3)
        self.assertEqual(step['weights'], [2.75])
        self.assertEqual(updated['prediction'], 2.75)
        self.assertEqual(updated['decision'], 'hold')
        self.assertEqual(end['scores'], 2)

    def test_oversized_blank_line_reports_location(self):
        data = b'\n\n' + b' ' * 17000 + b'\n'
        run = self.invoke('run', data=data)
        self.assertEqual(run.returncode, 2)
        self.assertEqual(run.stdout, b'')
        record = json.loads(run.stderr)
        self.assertEqual(record['error'], 'line_size')
        self.assertEqual(record['line'], 3)
