import unittest

from kilntrain.events import Commit, End, InputError, Label, Observation, Score, Setup
from kilntrain.runlog import Replay


class TestReplay(unittest.TestCase):
    def setUp(self):
        self.replay = Replay(2)
        self.setup = Setup('reused', (0.0, 0.0), 0.25, 0.5, 1)
        self.row = Observation((3, 2), Label(1, 1), None)

    def test_reused_session_names_have_separate_state(self):
        # TRAP-57
        first = self.replay.accept(self.setup)
        self.replay.accept(self.row)
        self.replay.accept(Commit('step'))
        self.replay.accept(End())
        second = self.replay.accept(self.setup)
        self.assertEqual(first['session'], second['session'])
        self.assertEqual((first['sequence'], second['sequence']), (1, 2))
        self.assertEqual(second['version'], 0)
        self.assertEqual(second['weights'], (0, 0))

    def test_pending_rows_block_end(self):
        # TRAP-58
        self.replay.accept(self.setup)
        self.replay.accept(self.row)
        with self.assertRaises(InputError) as error:
            self.replay.accept(End())
        self.assertEqual(error.exception.code, 'pending_rows')
        self.replay.accept(Commit('step'))
        self.assertEqual(self.replay.accept(End())['rows'], 1)

    def test_score_with_pending_data_uses_last_commit(self):
        self.replay.accept(self.setup)
        self.replay.accept(self.row)
        prior = self.replay.accept(Score('q', (1, 0), 0.5))
        self.replay.accept(Commit('step'))
        after = self.replay.accept(Score('q', (1, 0), 0.5))
        self.assertEqual((prior['version'], prior['decision']), (0, 'release'))
        self.assertEqual((after['version'], after['decision']), (1, 'hold'))

    def test_empty_step_counts_but_does_not_change_momentum(self):
        self.replay.accept(self.setup)
        self.replay.accept(self.row)
        applied = self.replay.accept(Commit('same'))
        empty = self.replay.accept(Commit('same'))
        self.assertEqual(empty['status'], 'empty')
        for field in ('weights', 'velocity', 'version'):
            self.assertEqual(empty[field], applied[field])
        self.assertEqual(self.replay.accept(End())['steps'], 2)

    def test_stream_requires_explicit_close(self):
        self.replay.accept(self.setup)
        with self.assertRaisesRegex(InputError, 'end before EOF'):
            self.replay.finish()
        self.replay.accept(End())
        self.replay.finish()

    def test_nested_begin_is_rejected_and_current_session_remains_live(self):
        self.replay.accept(self.setup)
        self.replay.accept(self.row)
        with self.assertRaises(InputError) as error:
            self.replay.accept(Setup('other', (1.0,), 0.25, 0.5, 0.25))
        self.assertEqual(error.exception.code, 'active_session')
        self.assertEqual(self.replay.width, 2)
        result = self.replay.accept(Commit('calibrate'))
        self.assertEqual((result['sequence'], result['rows'], result['version']), (1, 1, 1))
        self.assertEqual(self.replay.accept(End())['session'], 'reused')

    def test_receipts_outside_sessions_do_not_allocate_a_sequence(self):
        for event in (Commit('orphan'), Score('orphan', (1.0,), 0.5), End(), self.row):
            with self.subTest(event=event), self.assertRaises(InputError) as error:
                self.replay.accept(event)
            self.assertEqual(error.exception.code, 'no_session')
        self.assertEqual(self.replay.accept(self.setup)['sequence'], 1)

    def test_threshold_tie_holds_on_the_committed_reading(self):
        replay = Replay(0)
        replay.accept(Setup('edge', (0.0, 0.0), 0.125, 0.5, 1))
        replay.accept(Observation((-224.0, -160.0), Label(-1, 1), None))
        replay.accept(Observation((-64.0, 128.0), None, Label(-1, 1)))
        replay.accept(Commit('orthogonal'))
        features = (-224.0, -160.0)
        tie = replay.accept(Score('tie', features, -9472.0))
        self.assertEqual(tie['prediction'], -9472.0)
        self.assertEqual(tie['decision'], 'hold')
        below = replay.accept(Score('below', features, -9471.999999999998))
        self.assertEqual(below['decision'], 'release')
        above = replay.accept(Score('above', features, -9472.000000000002))
        self.assertEqual(above['decision'], 'hold')
        self.assertEqual(replay.accept(End())['scores'], 3)

    def test_many_sessions_keep_independent_versions(self):
        replay = Replay(3)
        for session in range(64):
            replay.accept(Setup('rotating', (0.0,), 0.25, 0.5, 1))
            for step in range(8):
                replay.accept(Observation((2.0,), Label(1, 1), None))
                receipt = replay.accept(Commit(f's{step}'))
                self.assertEqual((receipt['sequence'], receipt['version']), (session + 1, step + 1))
            end = replay.accept(End())
            self.assertEqual((end['sequence'], end['version'], end['steps']), (session + 1, 8, 8))
        replay.finish()
