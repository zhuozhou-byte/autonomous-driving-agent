"""Regression tests for downstream signals and vehicles merging onto the ego path."""

import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from test_signal_progress import SignalFixture
from train_sac_city_traffic import MultiTrafficEnv
from train_sac_route import RouteEnv, junction
from merge_geometry import SharedLaneInterval


class SignalObservationTests(unittest.TestCase):
    def setUp(self):
        self.env = SignalFixture()
        self.env.vehicle = SimpleNamespace(LENGTH=4.0, speed=5.0)
        self.phases = self.enterContext(patch.object(junction.libsumo.trafficlight, "getRedYellowGreenState"))

    def frame(self, front, phases):
        self.env.station = front - self.env.vehicle.LENGTH / 2
        self.phases.return_value = phases
        self.env.refresh()

    def test_hidden_red_is_observed_without_advancing_crossing_cursor(self):
        self.frame(9.75, "Gr")
        self.assertEqual((self.env.signal_index, self.env.control_signal_index), (0, 1))
        self.assertEqual(self.env.read_light(), (0.75, "r"))
        self.assertEqual(self.env.crossed_signal_violations(9.75, 10.2), (False, False))
        self.assertEqual(self.env.crossed_signal_violations(10.2, 10.6), (True, False))
        self.assertEqual(self.env.signals_crossed, 2)

    def test_far_signal_preserves_observation_until_braking_horizon(self):
        self.env.signals = [(10.0, "tls", 0), (50.0, "tls", 1)]
        self.env.link_states = [("", False)] * 2
        self.frame(0.0, "Gr")
        self.assertEqual(self.env.read_light(), (10.0, "g"))
        self.env.vehicle.speed = 20.0
        self.frame(0.0, "Gr")
        self.assertEqual(self.env.read_light(), (50.0, "r"))

    def test_secondary_yellow_uses_its_onset_permission(self):
        self.frame(0.0, "Gy")
        self.frame(9.75, "Gy")
        self.assertEqual(self.env.control_signal_index, 1)
        self.env.link_states = [("", False)] * 3
        self.frame(9.75, "Gy")
        self.assertEqual(self.env.control_signal_index, 0)

    def test_reset_skips_physical_lines_when_observation_selects_future_red(self):
        self.env.signals = [(10.0, "tls", 0), (10.5, "tls", 0), (20.0, "tls", 1)]
        self.env.station = 8.5
        self.phases.return_value = "Gr"
        with patch.object(RouteEnv.__mro__[1], "_get_reset_return", return_value=None):
            self.env._get_reset_return({})
        self.assertEqual((self.env.signal_index, self.env.signals_crossed), (2, 0))
        self.assertEqual(self.env.read_light(), (9.5, "r"))


class LeadFixture(MultiTrafficEnv):
    vehicle = None

    def __init__(self):
        self.points = np.array([[0., 0.], [50., 0.], [100., 0.]])
        self.lengths = np.array([50., 50.])
        self.stations = np.array([0., 50., 100.])
        self.directions = np.array([[1., 0.], [1., 0.]])
        self.station, self.segment_idx = 10., 0
        self.vehicle = SimpleNamespace(WIDTH=2., LENGTH=4., speed=5., velocity=np.array([5., 0.]))
        self.population = SimpleNamespace(active=[])
        self.intervals = (SharedLaneInterval("shared", 0., 200., 900., 1100.),)

    def shared_lanes(self, candidate):
        return self.intervals


def driver(x, y=0., heading=0., velocity=(3., 0.), kind="cross", station=999., speed=99.):
    car = SimpleNamespace(position=np.array([x, y]), heading_theta=heading,
                          velocity=np.array(velocity), WIDTH=2., LENGTH=4., id="npc")
    return SimpleNamespace(vehicle=car, kind=kind, station=station, speed=speed,
                           ego_cross_s=90., cross_s=990.)


class MergedLeadTests(unittest.TestCase):
    def setUp(self):
        self.env = LeadFixture()

    def test_cross_vehicle_uses_ego_station_and_projected_speed(self):
        merged = driver(20., velocity=(3., 1.))
        self.env.population.active = [driver(30., kind="lead", station=30., speed=4.), merged]
        lead = self.env.nearest_lead()
        self.assertIs(lead.vehicle, merged.vehicle)
        self.assertEqual(self.env.lead_state(lead), (6., 3., 5.))
        self.assertEqual(merged.station, 999.)

    def test_adjacent_opposite_crossing_and_behind_vehicles_are_not_leads(self):
        cases = [driver(20., 3.2), driver(20., heading=math.pi),
                 driver(20., heading=math.pi / 2), driver(5.), driver(100.)]
        for candidate in cases:
            with self.subTest(candidate=candidate):
                self.env.population.active = [candidate]
                self.assertIsNone(self.env.nearest_lead())

    def test_body_width_filter_and_existing_lead_behavior(self):
        self.env.population.active = [driver(20., 2.0)]
        self.assertIsNotNone(self.env.nearest_lead())
        self.env.population.active = [driver(20., 2.01)]
        self.assertIsNone(self.env.nearest_lead())
        self.env.population.active = [driver(90., kind="lead", station=90., speed=4.)]
        self.assertEqual(self.env.lead_state(self.env.nearest_lead()), (76., 4., 5.))

    def test_vehicle_past_route_endpoint_keeps_actual_longitudinal_gap(self):
        self.env.station = 95.
        self.env.segment_idx = 1
        self.env.population.active = [driver(105.)]
        self.assertEqual(self.env.lead_state(self.env.nearest_lead()), (6., 3., 5.))

    def test_cross_vehicle_must_have_entered_the_shared_lane(self):
        self.env.intervals = (SharedLaneInterval("shared", 15., 40., 100., 125.),)
        for station in (99.9, 125.1):
            self.env.population.active = [driver(20., station=station)]
            self.assertIsNone(self.env.nearest_lead())
        self.env.population.active = [driver(20., station=105.)]
        self.assertIsNotNone(self.env.nearest_lead())
        self.env.population.active = [driver(45., station=105.)]
        self.assertIsNone(self.env.nearest_lead())

    def test_blocked_crossing_uses_projected_lead_station(self):
        merged = driver(20., velocity=(0., 0.))
        self.env.population.active = [merged]
        state = self.env.crossing_state(merged, 21., 1000.)
        self.assertTrue(state["blocked"])


class SharedEntryConflictTests(unittest.TestCase):
    def setUp(self):
        self.env = LeadFixture()
        self.cross = driver(20., station=15., speed=2.)
        self.cross.ego_cross_s, self.cross.cross_s = 65., 45.
        self.env.population.active = [self.cross]
        self.env.intervals = (SharedLaneInterval("shared", 40., 100., 20., 80.),)

    def test_merge_entry_is_observed_before_later_geometric_intersection(self):
        self.env.update_conflicts()
        self.assertAlmostEqual(self.env.conflict_state["distance"], 25.7)
        self.assertTrue(self.env.conflict_state["unsafe"])
        self.assertIsNone(self.env.nearest_lead())
        self.assertEqual((self.cross.ego_cross_s, self.cross.cross_s, self.cross.kind), (65., 45., "cross"))

    def test_continuous_shared_lanes_do_not_create_another_merge(self):
        self.env.station, self.cross.station = 30., 35.
        self.cross.ego_cross_s, self.cross.cross_s = 90., 80.
        self.env.intervals = (SharedLaneInterval("a", 20., 40., 10., 30.),
                              SharedLaneInterval("b", 40., 60., 30., 50.))
        self.env.update_conflicts()
        self.assertAlmostEqual(self.env.conflict_state["distance"], 55.7)


if __name__ == "__main__":
    unittest.main()
