"""Static checks for clipped shared-lane intervals."""

import unittest
from types import SimpleNamespace

import numpy as np

from merge_geometry import shared_lane_intervals


class MergeGeometryTests(unittest.TestCase):
    def setUp(self):
        shapes = {"a": [[0, 0], [10, 0], [20, 0]], "b": [[0, 3], [20, 3]]}
        self.net = SimpleNamespace(getLane=lambda lane_id: SimpleNamespace(getShape=lambda: shapes[lane_id]))
        self.ego = self.plan(("a",), [[5, 0], [10, 0], [17, 0]])

    @staticmethod
    def plan(lane_ids, points):
        return SimpleNamespace(lane_ids=lane_ids, points=np.asarray(points, dtype=float))

    def intervals(self, lane_ids, points):
        return shared_lane_intervals(self.net, self.ego, self.plan(lane_ids, points))

    def test_partial_start_and_end(self):
        result, = self.intervals(("a",), [[0, 0], [10, 0], [14, 0]])
        np.testing.assert_allclose([result.ego_entry_s, result.ego_exit_s,
                                    result.npc_entry_s, result.npc_exit_s], [0, 9, 5, 14])

    def test_no_shared_lane_id(self):
        self.assertEqual(self.intervals((), [[5, 0], [17, 0]]), ())

    def test_parallel_different_lane(self):
        self.assertEqual(self.intervals(("b",), [[0, 3], [20, 3]]), ())

    def test_disjoint_parts_of_same_lane(self):
        self.assertEqual(self.intervals(("a",), [[18, 0], [20, 0]]), ())

    def test_opposite_direction(self):
        self.assertEqual(self.intervals(("a",), [[17, 0], [5, 0]]), ())

    def test_point_crossing(self):
        self.assertEqual(self.intervals(("a",), [[9, -2], [9, 2]]), ())

    def test_lane_change_entry(self):
        result, = self.intervals(("b", "a"), [[0, 3], [5, 3], [10, 0], [20, 0]])
        np.testing.assert_allclose([result.ego_entry_s, result.ego_exit_s], [5, 12])
        np.testing.assert_allclose([result.npc_entry_s, result.npc_exit_s],
                                   [5 + np.sqrt(34), 12 + np.sqrt(34)])


if __name__ == "__main__":
    unittest.main()
