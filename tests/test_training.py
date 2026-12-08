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

    def test_parcel_capacity_does_not_change_the_step_reduction(self):
        rows = [
            Observation((1, 0), Label(-1, 1), Label(1, 1)),
            Observation((0, 1), Label(-1, 1), Label(-3, 1)),
            Observation((1, 1), None, Label(2, 1)),
        ]

        def run(capacity):
            step = self.make_step(capacity)
            for row in rows:
                step.append(row)
            return step.finish()

        whole = run(0)
        for capacity, parcels in ((1, 3), (2, 2), (3, 1), (100, 1)):
            with self.subTest(capacity=capacity):
                result = run(capacity)
                self.assertEqual(result.parcels, parcels)
                self.assertEqual(result.rows, whole.rows)
                self.assertEqual(result.gradient, whole.gradient)
                self.assertEqual(result.primary.weight, whole.primary.weight)
                self.assertEqual(result.primary.loss, whole.primary.loss)
                self.assertEqual(result.auxiliary.weight, whole.auxiliary.weight)
                self.assertEqual(result.auxiliary.loss, whole.auxiliary.loss)

    def test_split_channels_filter_applies_to_the_whole_step_once(self):
        rows = [
            Observation((1, 0), Label(-1, 1), None),
            Observation((1, 1), None, Label(1, 1)),
        ]
        for capacity, parcels in ((0, 1), (1, 2), (2, 1)):
            with self.subTest(capacity=capacity):
                step = self.make_step(capacity)
                for row in rows:
                    step.append(row)
                result = step.finish()
                self.assertEqual(result.parcels, parcels)
                self.assertEqual(result.gradient, (1, -1))
