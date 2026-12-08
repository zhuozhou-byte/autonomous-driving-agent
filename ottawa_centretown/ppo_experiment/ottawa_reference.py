"""Prepare and check reference paths for selected turns."""

from types import SimpleNamespace
import hashlib
import numpy as np
from driving.ppo import sumo_steering as corner
from driving.sac.geometry import vehicle_corners


class SampledNetwork:
    """Add points along lane shapes to support turn-path searches."""
    def __init__(self, net):
        self.net = net

    def getLane(self, lane_id):
        lane = self.net.getLane(lane_id)
        points = np.asarray(lane.getShape())
        sampled = []
        for a, b in zip(points[:-1], points[1:]):
            count = max(1, int(np.ceil(np.linalg.norm(b-a))))
            sampled.extend(a + (b-a)*t for t in np.arange(count)/count)
        sampled.append(points[-1])
        return SimpleNamespace(getShape=lambda: [tuple(p) for p in sampled],
            getWidth=lane.getWidth, getID=lane.getID)


def prepare_selected(env, lane_ids, sampling='native'):
    """Find turn paths, check vehicle clearance and direction, and add them to the environment."""
    env.ottawa_reference_checks = []
    for lane_id in lane_ids:
        lanes = list(env.plan.lane_ids)
        if lanes.count(lane_id) != 1 or not lane_id.startswith(':'):
            raise ValueError(f'Expected one internal lane in this route: {lane_id}')
        index = lanes.index(lane_id)
        if index == 0 or index == len(lanes)-1:
            raise ValueError('A turn reference needs both incoming and outgoing lanes.')
        if any(r['lane'] == lane_id for r in env.ppo_references):
            raise ValueError('Selected lane already has a native reference.')
        key = (lanes[index-1], lane_id, lanes[index+1])
        search_net = SampledNetwork(env.net) if sampling == 'sampled' else env.net
        result = corner.turn_reference.search_turn(search_net, lane_id, incoming_id=key[0], outgoing_id=key[2])
        env._ppo_reference_cache[key] = result
        if not result['success']:
            raise RuntimeError(f'No checked reference found for {lane_id}; route was not replaced.')
        points = np.array([[p['x'], p['y']] for p in result['path']]) + np.asarray(result['origin'])
        max_excess = -np.inf
        for point, pose in zip(points, result['path']):
            heading = np.array([np.cos(pose['theta']), np.sin(pose['theta'])])
            center = point + corner.turn_reference.REAR_AXLE_M * heading
            near = env.stations[np.argmin(np.linalg.norm(env.points-center, axis=1))]
            station, _, segment = env.project(center, near)
            if heading @ env.directions[segment] <= 0:
                raise RuntimeError('Reference points against the fixed route.')
            car = SimpleNamespace(position=center, heading=heading, LENGTH=env.vehicle.LENGTH, WIDTH=env.vehicle.WIDTH)
            for vertex in vehicle_corners(car):
                _, lateral, i = env.project(vertex, station)
                max_excess = max(max_excess, abs(lateral) - env.plan.segment_widths[i] / 2)
        if not np.isfinite(max_excess) or max_excess > corner.turn_reference.MAX_EXCESS:
            raise RuntimeError(f'Reference fails the existing footprint bound: {max_excess}')
        stations = np.r_[0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
        anchors = [env.project(point, env.stations[np.argmin(np.linalg.norm(env.points-point, axis=1))])[0]
                   for point in points[[0, -1]]]
        env.ppo_references.append(dict(lane=lane_id, points=points, stations=stations, anchors=anchors))
        env.ottawa_reference_checks.append(dict(lane=lane_id, incoming=key[0], outgoing=key[2],
            sampling=sampling,
            poses=len(points), max_footprint_excess_m=float(max_excess), existing_bound_m=corner.turn_reference.MAX_EXCESS,
            path_sha256=hashlib.sha256(points.tobytes()).hexdigest(), search_nodes=result['nodes']))
