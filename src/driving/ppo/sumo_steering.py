"""Short-preview PPO steering for SUMO routes."""

import math
import numpy as np

from driving.ppo import turn_reference

PREVIEW_M = (2.5, 5.0, 10.0)
PREVIEW_SCALE = 2.0
SPEED_SCALE_KMH = 40.0
LATERAL_SCALE_M = 1.75
WIDENING = 0.0
CURVE_WINDOW_M = 2.0
CURVE_SPACING_M = 1.0
CURVE_PREVIEW_M = 35.0
LATERAL_ACCEL_MPS2 = 1.2
MIN_CURVE_MPS = 1.7
CURVE_BUFFER_M = 5.0
CURVE_DECEL_MPS2 = 1.3
REFERENCE_RADIUS_M = 3.5
REFERENCE_LOOKAHEAD_M = 1.5
REFERENCE_SPEED_MPS = 1.0
REFERENCE_SPEED_BUFFER_M = 6.0
REFERENCE_EXIT_BUFFER_M = 5.0
REFERENCE_MATCH_M = 3.0
NOMINAL_WHEELBASE_M = 2.46894


def prepare(env):
    if not hasattr(env, '_ppo_reference_cache'):
        env._ppo_reference_cache = {}
    references = []
    lanes = env.plan.lane_ids
    for i, lane_id in enumerate(lanes):
        if not lane_id.startswith(':') or i == 0 or i == len(lanes)-1:
            continue
        vectors = np.diff(np.asarray(env.net.getLane(lane_id).getShape()), axis=0)
        if len(vectors) < 2:
            continue
        angles = np.unwrap(np.arctan2(vectors[:, 1], vectors[:, 0]))
        change = abs(float(angles[-1]-angles[0]))
        if change < 0.5 or np.linalg.norm(vectors, axis=1).sum()/change >= REFERENCE_RADIUS_M:
            continue
        key = (lanes[i-1], lane_id, lanes[i+1])
        if key not in env._ppo_reference_cache:
            env._ppo_reference_cache[key] = turn_reference.search_turn(env.net, lane_id,
                incoming_id=lanes[i-1], outgoing_id=lanes[i+1])
        result = env._ppo_reference_cache[key]
        if not result['success']:
            continue
        points = np.array([[p['x'], p['y']] for p in result['path']]) + np.asarray(result['origin'])
        stations = np.r_[0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
        anchors = [env.project(p, env.stations[np.argmin(np.linalg.norm(env.points-p, axis=1))])[0]
                   for p in points[[0, -1]]]
        references.append(dict(lane=lane_id, points=points, stations=stations, anchors=anchors))
    env.ppo_references = references
    env._ppo_reference_plan = env.plan


def references(env):
    if getattr(env, '_ppo_reference_plan', None) is not env.plan:
        prepare(env)
    return env.ppo_references


def position(env, station):
    s = float(np.clip(station, 0.0, env.length))
    i = env.segment(s)
    raw = env.points[i] + env.directions[i] * (s - env.stations[i])
    return raw + WIDENING * (env.position_at(s) - raw)


def observe(controller):
    sim, v = controller.sim, controller.sim.env.vehicle
    station, lateral = sim._position()
    heading = np.asarray(v.heading)
    side = np.array([-heading[1], heading[0]])
    values = [v.speed_km_h / SPEED_SCALE_KMH, lateral / LATERAL_SCALE_M,
              heading @ sim.side, heading @ sim.direction, sim.last_action[0]]
    for preview in PREVIEW_M:
        delta = position(sim.physical, station + preview) - v.position
        values.extend((delta @ heading / (PREVIEW_SCALE * preview),
                       delta @ side / (PREVIEW_SCALE * preview)))
    rear = v.position - turn_reference.REAR_AXLE_M*heading
    for reference in references(sim.physical):
        points, stations = reference['points'], reference['stations']
        nearest = int(np.argmin(np.linalg.norm(points-rear, axis=1)))
        if 0 < nearest < len(points)-5 and np.linalg.norm(points[nearest]-rear) < REFERENCE_MATCH_M:
            ahead = min(len(points)-1, int(np.searchsorted(stations, stations[nearest]+REFERENCE_LOOKAHEAD_M)))
            delta = (points[ahead]-rear) * (NOMINAL_WHEELBASE_M / turn_reference.WHEELBASE)
            values[5:7] = [delta @ heading / (PREVIEW_SCALE*PREVIEW_M[0]),
                           delta @ side / (PREVIEW_SCALE*PREVIEW_M[0])]
            break
    return np.clip(values, -1, 1).astype(np.float32)


def teacher(observation, wheelbase=2.46894, max_steering_deg=40.0):
    x, y = np.asarray(observation)[..., 5], np.asarray(observation)[..., 6]
    length = PREVIEW_SCALE * PREVIEW_M[0]
    angle = np.arctan(2 * wheelbase * y / (length * np.maximum(x*x + y*y, 0.002)))
    return np.clip(angle / math.radians(max_steering_deg), -1, 1)


def curve_speed(controller, cruise):
    sim, env = controller.sim, controller.sim.physical
    station = sim._position()[0]
    distances = np.arange(-2.0, CURVE_PREVIEW_M, CURVE_SPACING_M)
    s = np.clip(station + distances, 0.0, env.length)
    a = np.clip(np.searchsorted(env.stations, s-CURVE_WINDOW_M, side='right')-1, 0, len(env.directions)-1)
    b = np.clip(np.searchsorted(env.stations, s+CURVE_WINDOW_M, side='right')-1, 0, len(env.directions)-1)
    h0, h1 = env.directions[a], env.directions[b]
    angle = np.abs(np.arctan2(h0[:, 0]*h1[:, 1] - h0[:, 1]*h1[:, 0], np.sum(h0*h1, axis=1)))
    curvature = angle / (2*CURVE_WINDOW_M)
    local = np.clip(np.sqrt(LATERAL_ACCEL_MPS2 / np.maximum(curvature, 0.001)), MIN_CURVE_MPS, cruise)
    speeds = np.sqrt(local*local + 2*CURVE_DECEL_MPS2*np.maximum(0.0, distances-CURVE_BUFFER_M))
    limit = float(speeds.min())
    for reference in references(env):
        start, end = reference['anchors']
        if station <= end+REFERENCE_EXIT_BUFFER_M:
            approach = math.sqrt(REFERENCE_SPEED_MPS**2 + 2*CURVE_DECEL_MPS2*
                max(0.0, start-station-REFERENCE_SPEED_BUFFER_M))
            limit = min(limit, approach)
    return limit
