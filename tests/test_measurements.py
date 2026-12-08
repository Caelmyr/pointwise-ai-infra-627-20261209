import unittest

from kilntrain.events import Label, Observation
from kilntrain.training import Channel, Observations, Sum


class TestMeasurement(unittest.TestCase):
    def test_channel_without_weight_returns_null_loss(self):
        # TRAP-32
        channel = Channel(2)
        channel.add(None, (3, 4), -99)
        channel.add(Label(9999, 0), (3, 4), -99)
        result = channel.report()
        self.assertEqual(result.weight, 0)
        self.assertEqual(result.gradient, (0, 0))
        self.assertIsNone(result.loss)

    def test_signed_moments_preserve_small_contribution(self):
        # TRAP-60
        first, second = Sum(), Sum()
        first.add(1e16)
        first.add(1.0)
        second.add(-1e16)
        first.absorb(second)
        self.assertEqual(first.value(), 1)

    def test_channel_grads_and_loss_are_weighted(self):
        channel = Channel(2)
        channel.add(Label(1, 1), (2, 0), 3)
        channel.add(Label(2, 3), (0, 3), 5)
        result = channel.report()
        self.assertEqual(result.gradient, (1, 6.75))
        self.assertEqual(result.weight, 4)
        self.assertEqual(result.loss, 3.875)

    def test_channels_keep_independent_active_weights(self):
        stats = Observations(2)
        stats.add(Observation((1, 2), Label(1, 2), None), (0, 0))
        stats.add(Observation((0, 2), None, Label(3, 5)), (0, 1))
        self.assertEqual(stats.rows, 2)
        self.assertEqual(stats.primary.report().gradient, (-1, -2))
        self.assertEqual(stats.auxiliary.report().gradient, (0, -2))
        self.assertEqual((stats.primary.report().weight, stats.auxiliary.report().weight), (2, 5))

    def test_absorption_does_not_reset_the_source(self):
        total, local = Channel(1), Channel(1)
        total.add(Label(1, 2), (1,), 2)
        local.add(Label(4, 2), (1,), 3)
        total.absorb(local)
        self.assertEqual(local.report().gradient, (-1,))
        self.assertEqual(total.report().gradient, (0,))
        self.assertEqual(total.report().loss, 0.5)
