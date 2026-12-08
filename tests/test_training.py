import unittest

from kilntrain.events import Label, Observation, Setup
from kilntrain.training import Model, TrainingStep, admissible


class TestTraining(unittest.TestCase):
    def make_step(self, capacity):
        setup = Setup('shift', (0, 0), 0.25, 0.5, 1)
        return TrainingStep(setup, Model.from_setup(setup), capacity)

    def test_zero_primary_preserves_auxiliary_signal(self):
        # TRAP-46
        step = self.make_step(1)
        step.append(Observation((1, 2), None, Label(2, 3)))
        result = step.finish()
        self.assertTrue(result.has_signal)
        self.assertEqual(result.gradient, (-2, -4))
        self.assertEqual(result.primary.weight, 0)

    def test_commit_flushes_the_final_short_parcel(self):
        step = self.make_step(2)
        for _ in range(3):
            step.append(Observation((1, 2), Label(-1, 1), None))
        result = step.finish()
        self.assertEqual((result.rows, result.parcels), (3, 2))
        self.assertEqual(result.primary.weight, 3)
        self.assertEqual(result.gradient, (1, 2))

    def test_empty_step_has_no_signal_in_any_parcel_mode(self):
        for capacity in (0, 1, 13):
            with self.subTest(capacity=capacity):
                result = self.make_step(capacity).finish()
                self.assertEqual((result.rows, result.parcels), (0, 0))
                self.assertEqual(result.gradient, (0, 0))
                self.assertFalse(result.has_signal)

    def test_direction_filter_handles_two_axis_reading(self):
        self.assertEqual(admissible((2, 0), (-4, 2)), (0, 2))
        self.assertEqual(admissible((2, 0), (4, 2)), (4, 2))
