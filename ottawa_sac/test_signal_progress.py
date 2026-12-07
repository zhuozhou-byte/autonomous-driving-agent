"""Regression tests for stop-line crossings within one ego control step."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from train_sac_route import RouteEnv, junction


class SignalFixture(RouteEnv):
    vehicle = SimpleNamespace(LENGTH=4.0, speed=5.0)

    def __init__(self):
        self.signals = [(10.0, 'tls', 0), (10.5, 'tls', 1), (20.0, 'tls', 0)]
        self.signal_index = self.signals_crossed = 0
        self.link_states = [('', False)] * len(self.signals)

    def refresh(self):
        self.refresh_signal_states()
        self.dist_light, self.light_state = self.read_light()


class SignalProgressTests(unittest.TestCase):
    def setUp(self):
        self.env = SignalFixture()
        self.phases = self.enterContext(patch.object(junction.libsumo.trafficlight, 'getRedYellowGreenState'))

    def frame(self, front, phases):
        self.env.station = front - self.env.vehicle.LENGTH / 2
        self.phases.return_value = phases
        self.env.refresh()

    def test_multiple_links_on_one_controller(self):
        for phases, expected in [('Gg', (False, False)), ('Gr', (True, False)), ('uG', (True, False))]:
            with self.subTest(phases=phases):
                self.env = SignalFixture()
                self.frame(9.75, phases)
                self.assertEqual(self.env.crossed_signal_violations(9.75, 10.6), expected)
                self.assertEqual((self.env.signal_index, self.env.signals_crossed), (2, 2))

    def test_secondary_yellow_permission_is_decided_at_onset(self):
        for onset, expected in [(0.0, True), (9.75, False)]:
            with self.subTest(onset=onset):
                self.env = SignalFixture()
                self.frame(onset, 'Gy')
                self.frame(9.75, 'Gy')
                self.assertEqual(self.env.crossed_signal_violations(9.75, 10.6), (False, expected))

    def test_new_yellow_cycle_has_new_permission(self):
        self.frame(0.0, 'Gy')
        self.frame(9.4, 'Gr')
        self.frame(9.8, 'Gy')
        self.assertEqual(self.env.crossed_signal_violations(9.8, 10.6), (False, False))

    def test_pre_step_phase_and_exact_endpoints(self):
        self.frame(9.0, 'GG')
        self.phases.return_value = 'rr'
        self.assertEqual(self.env.crossed_signal_violations(9.0, 10.0), (False, False))
        self.assertEqual(self.env.crossed_signal_violations(10.0, 10.0), (False, False))
        self.assertEqual(self.env.crossed_signal_violations(10.0, 9.0), (False, False))
        self.assertEqual(self.env.signals_crossed, 1)
        self.assertEqual(self.env.crossed_signal_violations(9.0, 10.5), (False, False))
        self.assertEqual(self.env.signals_crossed, 2)

    def test_reset_skips_spawn_lines_and_clears_old_yellow(self):
        self.env.station = 10.5 - self.env.vehicle.LENGTH / 2
        self.env.link_states = [('y', True)] * len(self.env.signals)
        self.phases.return_value = 'GG'
        with patch.object(RouteEnv.__mro__[1], '_get_reset_return', return_value=None):
            self.env._get_reset_return({})
        self.assertEqual((self.env.signal_index, self.env.signals_crossed), (2, 0))
        self.assertEqual(self.env.read_light(), (9.5, 'g'))
        self.assertFalse(any(permitted for _, permitted in self.env.link_states))


if __name__ == '__main__':
    unittest.main()
