import unittest

from kilntrain.training import Model
from kilntrain.runlog import ReceiptBook


class TestReceipt(unittest.TestCase):
    def setUp(self):
        self.book = ReceiptBook('batch', 14)
        self.model = Model((2, 1), (3, 4), 3)

    def test_threshold_equality_holds(self):
        result = self.book.score('port', (3, 0), 6, self.model)
        self.assertEqual(result['prediction'], 6)
        self.assertEqual(result['decision'], 'hold')
        self.assertEqual(result['sequence'], 14)
        self.assertEqual(result['version'], 3)

    def test_below_threshold_releases(self):
        result = self.book.score('port', (3, 0), 6.125, self.model)
        self.assertEqual(result['decision'], 'release')

    def test_close_uses_actual_counters_and_last_model(self):
        result = self.book.close(self.model, rows=19, steps=3, scores=7)
        self.assertEqual(result['weights'], (2, 1))
        self.assertEqual((result['rows'], result['steps'], result['scores']), (19, 3, 7))
