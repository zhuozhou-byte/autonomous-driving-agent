"""Vehicle footprints and route polylines shared by the SAC environments and scripted traffic."""

import math

import numpy as np

# Sharp bends are driven on a slightly widened line, as a human driver would.
TIGHT_BEND_CURVATURE = 0.27
NARROW_LANE_M = 3.3
NARROW_BEND_CURVATURE = 0.12
BEND_SEPARATION_M = 7.0
BEND_PREVIEW_STATIONS_M = (-16., -7., -2., 1., 4., 8., 16.)
BEND_OUTWARD_OFFSETS_M = (0., 0.14, 0.73, 1.00, -0.25, -0.15, 0.)
NARROW_BEND_OFFSETS_M = (0., 0.27, 0.50, 0.58, 0.38, -0.03, 0.)
PROJECTION_WINDOW_M = 9


def vehicle_corners(vehicle):
    """The four corners of a vehicle's footprint."""
    forward = np.asarray(vehicle.heading)
    side = np.array([-forward[1], forward[0]])
    half_length, half_width = forward * (vehicle.LENGTH / 2), side * (vehicle.WIDTH / 2)
    return (vehicle.position + end + edge for end in (half_length, -half_length)
            for edge in (half_width, -half_width))


def rectangle_clearance(a, b):
    """Distance between two vehicle footprints; zero when they overlap."""
    rectangles = []
    for car in (a, b):
        forward = np.asarray(car.heading) * car.LENGTH / 2
        side = np.array([-car.heading[1], car.heading[0]]) * car.WIDTH / 2
        rectangles.append(np.array([car.position + forward + side, car.position + forward - side,
                                    car.position - forward - side, car.position - forward + side]))
    separated = False
    closest = math.inf
    for polygon, other in (rectangles, rectangles[::-1]):
        for start, end in zip(polygon, np.roll(polygon, -1, axis=0), strict=True):
            edge = end - start
            normal = np.array([-edge[1], edge[0]])
            p, q = polygon @ normal, other @ normal
            separated |= p.max() < q.min() or q.max() < p.min()
            t = np.clip((other - start) @ edge / (edge @ edge), 0, 1)
            closest = min(closest, float(np.linalg.norm(other - start - t[:, None] * edge, axis=1).min()))
    return closest if separated else 0.0


class RoutePolyline:
    """Arc-length geometry of a planned route, with widened lines through sharp bends.

    Subclasses call ``build_polyline(plan)`` and then use ``segment``, ``position_at`` and
    ``project``. The learning environment and every scripted car use this same geometry.
    """

    def build_polyline(self, plan, narrow_lane_m=NARROW_LANE_M):
        self.points = np.asarray(plan.points, dtype=float)
        vectors = np.diff(self.points, axis=0)
        self.lengths = np.linalg.norm(vectors, axis=1)
        self.directions = vectors / self.lengths[:, None]
        self.stations = np.r_[0., self.lengths.cumsum()]
        self.length = float(self.stations[-1])
        angles = np.unwrap(np.arctan2(self.directions[:, 1], self.directions[:, 0]))
        curvature = np.diff(angles) / (0.5 * (self.lengths[:-1] + self.lengths[1:]))
        narrow = np.minimum(plan.segment_widths[:-1], plan.segment_widths[1:]) < narrow_lane_m
        sharp = np.flatnonzero(np.abs(curvature) > np.where(narrow, NARROW_BEND_CURVATURE, TIGHT_BEND_CURVATURE))
        separated = ((np.diff(self.stations[sharp + 1]) > BEND_SEPARATION_M) |
                     (np.diff(np.sign(curvature[sharp])) != 0))
        bends = [group for group in np.split(sharp, np.flatnonzero(separated) + 1) if len(group)]
        self.bend_stations = np.array([self.stations[group + 1].mean() for group in bends])
        self.bend_signs = np.array([np.sign(curvature[group[0]]) for group in bends])
        self.bend_offsets = [NARROW_BEND_OFFSETS_M if narrow[group].all() and
                             np.max(np.abs(curvature[group])) <= TIGHT_BEND_CURVATURE else BEND_OUTWARD_OFFSETS_M
                             for group in bends]

    def segment(self, station):
        return min(max(int(self.stations.searchsorted(station, side="right")) - 1, 0), len(self.lengths) - 1)

    def position_at(self, station):
        """Driving line at an arc length, shifted outward through sharp bends."""
        s = min(max(0.0, station), self.length)
        i = self.segment(s)
        center = self.points[i] + self.directions[i] * (s - self.stations[i])
        if len(self.bend_stations):
            bend = int(np.argmin(abs(self.bend_stations - s)))
            offset = np.interp(s - self.bend_stations[bend], BEND_PREVIEW_STATIONS_M, self.bend_offsets[bend])
            normal = np.array([-self.directions[i, 1], self.directions[i, 0]])
            center -= offset * self.bend_signs[bend] * normal
        return center

    def extended_position(self, station):
        """Like position_at, but continues straight past the route end."""
        if station > self.length:
            return self.points[-1] + self.directions[-1] * (station - self.length)
        return self.position_at(station)

    def project(self, position, near):
        """Arc length, leftward offset and segment index of a point close to station ``near``."""
        # A local window prevents jumps to later sections at overpasses or close parallel lanes.
        a, b = self.segment(near - PROJECTION_WINDOW_M), self.segment(near + PROJECTION_WINDOW_M) + 1
        delta = np.asarray(position) - self.points[a:b]
        dirs = self.directions[a:b]
        along = np.clip((delta * dirs).sum(axis=1), 0, self.lengths[a:b])
        residual = delta - along[:, None] * dirs
        k = int(np.argmin((residual * residual).sum(axis=1)))
        lat = dirs[k, 0] * residual[k, 1] - dirs[k, 1] * residual[k, 0]
        i = a + k
        return float(self.stations[i] + along[k]), float(lat), i

    def max_heading_change(self, i, station, behind=5, ahead=12):
        """Largest sine of the heading change between segment i and the segments near a station."""
        a, b = self.segment(station - behind), self.segment(station + ahead) + 1
        return a, b, np.max(np.abs(self.directions[a:b, 0] * self.directions[i, 1]
                                   - self.directions[a:b, 1] * self.directions[i, 0]))


class PlanGeometry(RoutePolyline):
    """Stand-alone geometry for a scripted car's own route."""

    def __init__(self, plan, narrow_lane_m=NARROW_LANE_M):
        self.plan = plan
        self.build_polyline(plan, narrow_lane_m)
