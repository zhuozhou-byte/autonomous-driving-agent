"""Adapt background vehicle paths and yielding rules for Ottawa PPO experiments."""

import numpy as np
from types import MethodType
from driving.sac import dense_traffic as dense
from driving.sac.geometry import PlanGeometry, BEND_PREVIEW_STATIONS_M, vehicle_corners
from driving.ppo.sumo_eval import PhysicalEnv


class BoundedNpcGeometry(PlanGeometry):
    """Limit bend offsets using lane and vehicle widths."""
    def __init__(self, plan, length, width):
        super().__init__(plan, narrow_lane_m=dense.DENSE_NPC_NARROW_LANE_M)
        self.vehicle_length, self.vehicle_width = length, width

    def position_at(self, station):
        s = float(np.clip(station, 0, self.length))
        i = self.segment(s)
        center = self.points[i] + self.directions[i] * (s - self.stations[i])
        if not len(self.bend_stations):
            return center
        bend = int(np.argmin(abs(self.bend_stations - s)))
        anchor, profile = self.bend_stations[bend], self.bend_offsets[bend]
        half_length = self.vehicle_length / 2
        a = self.segment(anchor + BEND_PREVIEW_STATIONS_M[0] - half_length)
        b = self.segment(anchor + BEND_PREVIEW_STATIONS_M[-1] + half_length) + 1
        margin = max(0, float(min(self.plan.segment_widths[a:b]) - self.vehicle_width) / 2)
        peak = max(abs(v) for v in profile)
        scale = min(1, margin / peak) if peak else 1
        offset = np.interp(s-anchor, BEND_PREVIEW_STATIONS_M, profile) * scale
        normal = np.array([-self.directions[i, 1], self.directions[i, 0]])
        return center - offset * self.bend_signs[bend] * normal


def signal_aware_yield(driver, other):
    """Avoid unnecessary yielding to vehicles waiting at red lights before the crossing area."""
    if not dense.DenseNpcDriver.should_yield_to_cross(driver, other):
        return False
    if (other.speed < dense.DENSE_NPC_STOPPED_MPS
            and np.linalg.norm(other.vehicle.velocity) < dense.DENSE_NPC_STOPPED_MPS
            and other.cross_s-other.station > dense.city.NPC_OCCUPIED_HALF_LENGTH_M
            and other.signal_index < len(other.plan.signals)):
        stop, tls, link = other.plan.signals[other.signal_index]
        front = max(other.geometry.project(point, other.station)[0] for point in vehicle_corners(other.vehicle))
        if front < stop < other.cross_s and dense.sumo.light_state(tls, link) in dense.route.STOP_STATES:
            metrics = driver.population.metrics
            metrics['red_wait_yield_exemptions'] = metrics.get('red_wait_yield_exemptions', 0) + 1
            return False
    return True


class BoundedPopulation(dense.DensePopulation):
    def spawn(self, *args, **kwargs):
        """Create a background vehicle and apply the signal-aware yielding rule."""
        spawned = super().spawn(*args, **kwargs)
        if spawned:
            driver = self.active[-1]
            driver.should_yield_to_cross = MethodType(signal_aware_yield, driver)
        return spawned

    def geometry(self, plan):
        """Build or reuse the background vehicle path geometry."""
        key = id(plan)
        if key not in self._geometry:
            self._geometry[key] = BoundedNpcGeometry(plan, self.env.vehicle.LENGTH, self.env.vehicle.WIDTH)
        return self._geometry[key]


class OttawaPhysicalEnv(PhysicalEnv):
    """Use the adapted background traffic in the PPO environment."""
    def _get_reset_return(self, info):
        if self.population is None:
            self.population = BoundedPopulation(self, self.net, density=self.density)
        return super()._get_reset_return(info)
