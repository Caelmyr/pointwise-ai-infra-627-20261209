import unittest
from decimal import Decimal

from kilntrain.events import Setup
from kilntrain.training import Model, committed_reading, prediction


class TestModel(unittest.TestCase):
    def setUp(self):
        self.setup = Setup('east', (2, -1), 0.25, 0.5, 1)

    def test_dot_product_handles_cancelling_coordinates(self):
        self.assertEqual(prediction((1e16, 1.0, -1e16), (1, 1, 1)), 1)

    def test_gradient_advances_model_without_mutating_previous_version(self):
        model = Model.from_setup(self.setup)
        result = model.advance((4, -2), self.setup)
        self.assertEqual(model.weights, (2, -1))
        self.assertEqual(result.weights, (1, -0.5))
        self.assertEqual(result.version, 1)
        self.assertEqual(result.velocity, (4, -2))

    def test_next_step_carries_momentum(self):
        model = Model((1, 1), (4, -4), 5)
        result = model.advance((0, 2), self.setup)
        self.assertEqual(result.velocity, (2, 0))
        self.assertEqual(result.weights, (0.5, 1))
        self.assertEqual(result.version, 6)

    def test_mismatched_width_fails(self):
        model = Model.from_setup(self.setup)
        with self.assertRaisesRegex(ValueError, 'width'):
            model.advance((1,), self.setup)
        with self.assertRaisesRegex(ValueError, 'width'):
            prediction((1, 2), (1,))

    def test_committed_state_keeps_18_fractional_digits(self):
        setup = Setup('edge', (0, 0), 0.125, 0.5, 1)
        model = Model.from_setup(setup)
        gradient = (Decimal(-11328) / Decimal(37), Decimal(-1664) / Decimal(37))
        result = model.advance(gradient, setup)
        self.assertEqual(result.velocity,
                         (Decimal('-306.162162162162162162'), Decimal('-44.972972972972972973')))
        self.assertEqual(result.weights,
                         (Decimal('38.270270270270270270'), Decimal('5.621621621621621622')))

    def test_committed_reading_is_exact_on_the_committed_state(self):
        weights = (Decimal('38.270270270270270270'), Decimal('5.621621621621621622'))
        self.assertEqual(committed_reading(weights, (-224, -160)), Decimal('-9472.000000000000'))
