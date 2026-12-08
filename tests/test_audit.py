import unittest

from kilntrain.audit import compare


class TestAudit(unittest.TestCase):
    def test_parcels_are_excluded_from_receipt_equivalence(self):
        expected = [{'event': 'step', 'rows': 3, 'parcels': 1, 'gradient': [1, 2]}]
        observed = [{'event': 'step', 'rows': 3, 'parcels': 3, 'gradient': [1, 2.000000000001]}]
        self.assertTrue(compare(expected, observed, 1e-10).equal)

    def test_event_order_and_numbers_are_checked(self):
        expected = [{'event': 'step', 'gradient': [1, 2]}]
        observed = [{'event': 'step', 'gradient': [1, 2.01]}]
        result = compare(expected, observed, 1e-10)
        self.assertFalse(result.equal)
        self.assertEqual(result.checked, 0)
        self.assertEqual(result.difference.field, 'gradient[1]')

    def test_tolerance_cannot_hide_wrong_model_version(self):
        expected = [{'event': 'step', 'version': 1}]
        observed = [{'event': 'step', 'version': 2}]
        result = compare(expected, observed, 2)
        self.assertEqual(result.difference.field, 'version')

    def test_missing_receipt_fails_after_matching_prefix(self):
        opening = {'event': 'begin', 'weights': [1, 2]}
        result = compare([opening, {'event': 'end'}], [opening], 0)
        self.assertEqual(result.checked, 1)
        self.assertEqual(result.difference.field, 'event')
        self.assertIsNone(result.difference.observed)

    def test_tolerance_rejects_bad_numbers(self):
        for number in (-1, float('nan'), float('inf')):
            with self.subTest(number=number), self.assertRaises(ValueError):
                compare([], [], number)

    def test_missing_and_null_fields_are_distinct(self):
        expected = [{'event': 'step', 'primary_loss': None}]
        observed = [{'event': 'step'}]
        diff = compare(expected, observed, 0).difference
        self.assertEqual(diff.field, 'primary_loss')
        self.assertIsNone(diff.expected)
        self.assertEqual(diff.observed, {'missing': True})

    def test_vector_length_differences_are_reported_in_order(self):
        expected = [{'event': 'step', 'gradient': [1, 2]}]
        observed = [{'event': 'step', 'gradient': [1]}]
        diff = compare(expected, observed, 1e-10).difference
        self.assertEqual(diff.field, 'gradient[1]')
        self.assertEqual(diff.expected, 2)
        self.assertEqual(diff.observed, {'missing': True})
