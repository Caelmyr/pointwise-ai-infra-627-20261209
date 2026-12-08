from io import StringIO
import json
import unittest

from kilntrain.audit import ReceiptError, receipts


class TestAuditStream(unittest.TestCase):
    def envelope(self, event, **fields):
        return {'event': event, 'session': 'east', 'sequence': 1, 'version': 1} | fields

    def step(self, **fields):
        usual = {'id': 'heat', 'status': 'applied', 'rows': 3, 'parcels': 2,
                 'primary_mass': 2, 'primary_loss': 1.25, 'auxiliary_mass': 0,
                 'auxiliary_loss': None, 'weights': [0, 1], 'velocity': [1, 1], 'gradient': [1, 1]}
        return self.envelope('step', **(usual | fields))

    def read(self, event):
        source = StringIO(json.dumps(event) + '\n')
        return next(receipts(source, 'input'))

    def test_reads_incrementally_without_parsing_later_bad_record(self):
        begin = self.envelope('begin', weights=[0, 1], version=0)
        stream = StringIO(json.dumps(begin) + '\n\n{"event":"row"}\n')
        records = receipts(stream, 'actual')
        self.assertEqual(next(records)['weights'], [0, 1])
        with self.assertRaisesRegex(ReceiptError, 'actual line 3'):
            next(records)

    def test_nonfinite_vector_entry_is_a_read_error(self):
        with self.assertRaisesRegex(ReceiptError, 'nonfinite'):
            self.read(self.step(weights=[0, float('inf')]))

    def test_valid_step_keeps_zero_mass_and_null_loss(self):
        step = self.step()
        self.assertEqual(self.read(step), step)

    def test_missing_counter_is_an_input_error(self):
        for key in ('rows', 'parcels', 'primary_loss', 'velocity'):
            record = self.step()
            del record[key]
            with self.subTest(field=key), self.assertRaisesRegex(ReceiptError, key):
                self.read(record)

    def test_inconsistent_parcel_receipt_fails(self):
        for count in (0, 5, -1, True):
            with self.subTest(parcels=count), self.assertRaisesRegex(ReceiptError, 'parcels'):
                self.read(self.step(parcels=count))

    def test_bad_channel_loss_fails(self):
        for fields in ({'primary_loss': None}, {'primary_loss': -1}, {'auxiliary_loss': 0}):
            with self.subTest(fields=fields), self.assertRaisesRegex(ReceiptError, 'loss'):
                self.read(self.step(**fields))

    def test_coordinate_shapes_are_checked(self):
        for field in ('gradient', 'velocity'):
            with self.subTest(field=field), self.assertRaisesRegex(ReceiptError, f'{field} must have 2'):
                self.read(self.step(**{field: [1]}))

    def test_score_values_are_finite(self):
        good = self.envelope('score', id='hot', decision='hold', prediction=1.25, threshold=1.125)
        self.assertEqual(self.read(good), good)
        for key in ('prediction', 'threshold'):
            broken = good | {key: float('nan')}
            with self.subTest(key=key), self.assertRaisesRegex(ReceiptError, 'finite'):
                self.read(broken)

    def test_end_preserves_counter_types(self):
        good = self.envelope('end', rows=3, steps=1, scores=0, weights=[1, 2])
        self.assertEqual(self.read(good), good)
        with self.assertRaisesRegex(ReceiptError, 'steps'):
            self.read(good | {'steps': 1.0})
