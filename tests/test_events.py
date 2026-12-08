import json
import unittest

from kilntrain.events import InputError, Label, Observation, Setup, decode


class TestEvent(unittest.TestCase):
    def setup_record(self, **changes):
        return {'op': 'begin', 'session': '窑炉 2', 'weights': [0, 1], 'rate': 0.125,
                'momentum': 0.5, 'aux_gain': 1} | changes

    def parse(self, record, width=None):
        return decode(json.dumps(record).encode(), width)

    def test_begin_preserves_identifier_and_dimensions(self):
        event = self.parse(self.setup_record())
        self.assertIsInstance(event, Setup)
        self.assertEqual(event.session, '窑炉 2')
        self.assertEqual(event.weights, (0, 1))
        self.assertEqual(event.width, 2)

    def test_boolean_rejected_for_numeric_fields(self):
        for field in ('rate', 'momentum', 'aux_gain'):
            with self.subTest(field=field), self.assertRaisesRegex(InputError, 'number'):
                self.parse(self.setup_record(**{field: True}))

    def test_disallows_empty_and_oversized_model(self):
        for weights in ([], [0] * 33):
            with self.subTest(weights=weights), self.assertRaisesRegex(InputError, 'length'):
                self.parse(self.setup_record(weights=weights))

    def test_invalid_momentum_and_rate(self):
        for fields in ({'rate': 0}, {'momentum': 1}, {'rate': 2}, {'momentum': -1}):
            with self.subTest(fields=fields), self.assertRaises(InputError):
                self.parse(self.setup_record(**fields))

    def test_missing_label_and_zero_weight_are_distinct_inputs(self):
        event = self.parse({'op': 'row', 'features': [1, 2], 'primary': None, 'auxiliary': [3, 0]}, 2)
        self.assertEqual(event, Observation((1, 2), None, Label(3, 0)))

    def test_row_and_score_require_session_shape(self):
        for record in ({'op': 'row', 'features': [1], 'primary': None, 'auxiliary': None},
                       {'op': 'score', 'features': [1], 'id': 'q', 'threshold': 1}):
            with self.subTest(record=record), self.assertRaisesRegex(InputError, '2 coordinates'):
                self.parse(record, 2)

    def test_rejects_label_with_negative_weight(self):
        invalid = {'op': 'row', 'features': [1], 'primary': [3, -1], 'auxiliary': None}
        with self.assertRaisesRegex(InputError, 'primary weight'):
            self.parse(invalid, 1)
