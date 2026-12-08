"""Provide the Ottawa PPO environment and signal checks for evaluation."""

import hashlib
import math
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from driving import _runtime
_runtime.hide_metadrive_checkout()

import numpy as np
from driving.ppo import sumo_eval as native
from driving.sac import route_planner
from fixed_route import plan_saved_route
from ottawa_reference import prepare_selected
from ottawa_traffic import OttawaPhysicalEnv

MAP = HERE.parent / "map/centretown.net.xml"
ROUTES = HERE / "routes/test_routes.json"
ADAPTER_VERSION = 'ottawa_ppo_front_stopline_v3_point_gates'


def junctions_for(env):
    """Locate junction entries and exits"""
    plan, points = env.plan, env.points
    result, inside = [], False
    for lane_id in plan.lane_ids:
        lane = env.net.getLane(lane_id)
        internal = lane_id.startswith(':')
        if internal:
            shape = np.asarray(lane.getShape())
            first = int(np.argmin(np.linalg.norm(points - shape[0], axis=1)))
            last = int(np.argmin(np.linalg.norm(points - shape[-1], axis=1)))
            start_s, end_s = float(env.stations[first]), float(env.stations[last])
            if not inside:
                tls = min(plan.signals, key=lambda item: abs(item[0] - start_s), default=None)
                tls = tls if tls is not None and abs(tls[0] - start_s) < 3.0 else None
                result.append(dict(stop_s=tls[0] if tls else start_s, exit_s=end_s,
                                   tls=tls[1:] if tls else None, lanes=[lane_id]))
            else:
                result[-1]['exit_s'] = max(result[-1]['exit_s'], end_s)
                result[-1]['lanes'].append(lane_id)
        inside = internal
    for item in result:
        if item['exit_s'] > item['stop_s']:
            continue
        shapes = [np.asarray(env.net.getLane(lane).getShape()) for lane in item['lanes']]
        # Allow zero length only when all geometry points coincide.
        coincident = all(np.array_equal(shape, np.broadcast_to(shapes[0][0], shape.shape)) for shape in shapes)
        if not (item['exit_s'] == item['stop_s'] and coincident):
            raise AssertionError(item)
    return result


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class StopLineTracker:
    """Track stop lines crossed by the vehicle's front bumper."""
    def __init__(self, stations, front):
        self.stations = list(stations)
        if any(b < a for a, b in zip(self.stations, self.stations[1:])):
            raise ValueError('Junction stop lines are not in route order.')
        self.entered = {i for i, s in enumerate(self.stations) if s < front}

    @property
    def next_index(self):
        return next((i for i in range(len(self.stations)) if i not in self.entered), len(self.stations))

    def advance(self, before, after):
        crossed = [i for i, s in enumerate(self.stations) if i not in self.entered and before <= s < after]
        self.entered.update(crossed)
        return crossed


class AuditedSimulation(native.SumoSimulation):
    """Track upcoming stop lines and independently check signal crossings."""
    def reset(self, **kwargs):
        """Initialize the route, turn references and signal tracking."""
        # Use Ottawa junction handling only during this reset.
        with patch.object(native, 'junctions_for', junctions_for):
            result = super().reset(**kwargs)
        compiled = getattr(self.physical, 'compiled_reference', None)
        if compiled is None:
            prepare_selected(self.physical, getattr(self.physical, 'requested_reference_lanes', ()),
                getattr(self.physical, 'reference_sampling', 'native'))
        else:
            from geometric_reference import install_references
            install_references(self.physical, compiled)
        self.audited_crossings = []
        self.seen_signals = set()
        self.stop_tracker = StopLineTracker([j['stop_s'] for j in self.junctions], self._position()[0] + self._footprint()[0])
        self.signal_index = self.stop_tracker.next_index
        self._activate()
        return result

    def step(self, action):
        """Independently record signal crossings after each driving step."""
        before = self._position()[0] + self._footprint()[0]
        colors = [native.sumo.light_state(tls, link) for _, tls, link in self.plan.signals]
        result = self._step_with_stop_lines(action)
        after = self._position()[0] + self._footprint()[0]
        for index, (station, tls, link) in enumerate(self.plan.signals):
            if index not in self.seen_signals and before <= station < after:
                self.seen_signals.add(index)
                self.audited_crossings.append(dict(index=index, station_m=station, tls=tls, link=link,
                    state=colors[index], seconds=self.steps * self.dt))
        return result

    def _step_with_stop_lines(self, action):
        """Move the vehicle one step and check traffic violations and arrival."""
        env, vehicle = self.physical, self.env.vehicle
        color, _ = self.signal_state()
        before = self._position()[0] + self._footprint()[0]
        states = [native.sumo.light_state(*j['tls']) if j['tls'] else 'G' for j in self.junctions]
        self.last_action = np.asarray(action)
        env.step(self.last_action)
        self.steps += 1
        position, _ = self._position()
        crossed = self.stop_tracker.advance(before, position + self._footprint()[0])
        for index in crossed:
            state = states[index]
            event_color = 'red' if state in ('r', 'u') else 'yellow' if state == 'y' else 'green'
            self.crossings.append(dict(junction=index, color=event_color, seconds=self.steps * self.dt,
                speed_kmh=float(vehicle.speed_km_h), tls=self.junctions[index]['tls']))

        # Use the native PPO safety and arrival rules.
        collision = any(bool(getattr(vehicle, k)) for k in ('crash_vehicle', 'crash_object', 'crash_human', 'crash_sidewalk', 'crash_building'))
        clearance = math.inf
        for driver in env.population.active:
            if np.linalg.norm(vehicle.position - driver.vehicle.position) < 10.0:
                clearance = min(clearance, native.rectangle_clearance(vehicle, driver.vehicle))
        collision |= clearance <= 0.0
        width = self.plan.segment_widths[env.segment_idx]
        excess = max(abs(lat) - self.plan.segment_widths[i] / 2
            for _, lat, i in (env.project(p, env.station) for p in native.vehicle_corners(vehicle)))
        current = dict(collision=collision, red=any(states[i] in ('r', 'u') for i in crossed),
            off_road=excess > native.ppo.road.LANE_EDGE_TOLERANCE_M, wrong_way=float(vehicle.heading @ self.direction) <= 0)
        self.violations = {k: self.violations[k] or bool(v) for k, v in current.items()}
        failure = any(self.violations.values())
        success = position >= self.goal_s and not failure
        timeout = self.steps >= self.max_steps and not (success or failure)
        reason = next((k for k, v in self.violations.items() if v), 'success' if success else 'timeout' if timeout else 'running')
        self.signal_index = self.stop_tracker.next_index
        self._activate()
        return None, 0.0, bool(success or failure or timeout), False, dict(
            is_success=bool(success), outcome=reason, seconds=self.steps * self.dt,
            route_completion=float(np.clip((position - self.start_s) / self.route_length, 0, 1)),
            collision=self.violations['collision'], red_light_violation=self.violations['red'],
            out_of_road=self.violations['off_road'], wrong_way=self.violations['wrong_way'], timeout=timeout,
            boundary_excess_m=float(excess), clearance_m=clearance, signal_during_step=color,
            lane_width_m=float(width), speed_limit_mps=float(env.speed_limit))


def run_one(saved, original, speed, steering, traffic, seed, reference_lanes=(), reference_sampling='native', compiled_reference=None):
    """Run PPO on one fixed route and return results with signal checks."""
    physical = OttawaPhysicalEnv(MAP, traffic)
    physical.requested_reference_lanes = tuple(reference_lanes)
    physical.reference_sampling = reference_sampling
    physical.compiled_reference = compiled_reference
    controller = None
    try:
        translated = plan_saved_route(physical.net, saved["edges"])
        if translated.lane_ids != original.lane_ids or translated.edge_ids != original.edge_ids:
            raise RuntimeError("Coordinate translation changed the fixed route.")
        np.testing.assert_allclose(translated.points, original.points + physical.map_translation, rtol=0, atol=1e-6)
        np.testing.assert_allclose(translated.length_m, original.length_m, rtol=0, atol=1e-6)
        sim = AuditedSimulation(physical, translated)
        controller = native.ppo.TrafficEnv(steering, simulation=sim,
            steering_observer=native.corner.observe, speed_limiter=native.corner.curve_speed)
        observation, _ = controller.reset(seed=seed)
        if not speed.observation_space.contains(observation):
            raise RuntimeError("Invalid speed-controller observation.")
        if not steering.observation_space.contains(native.corner.observe(controller)):
            raise RuntimeError("Invalid steering-controller observation.")
        print(f"RUN {saved['route_id']} | {traffic} | seed={seed} | coordinates={sim.coordinate_error_m:.3g} m", flush=True)
        while True:
            action, _ = speed.predict(observation, deterministic=True)
            observation, _, done, truncated, info = controller.step(action)
            if sim.steps % 200 == 0 or done or truncated:
                print(f"  {sim.steps * sim.dt:.1f} s | completion={info['route_completion']:.1%} | {info['outcome']}", flush=True)
            if done or truncated:
                break
        native_events = [item for item in sim.crossings if item['tls'] is not None]
        audit_red = [item for item in sim.audited_crossings if item['state'] in ('r', 'u')]
        native_keys = [(item['tls'][0], item['tls'][1], item['color'], item['seconds']) for item in native_events]
        audit_keys = [(item['tls'], item['link'], 'red' if item['state'] in ('r', 'u') else 'yellow' if item['state'] == 'y' else 'green', item['seconds']) for item in sim.audited_crossings]
        issues = []
        if native_keys != audit_keys:
            issues.append("adapter_signal_events_disagree_with_independent_audit")
        if audit_red:
            issues.append("independent_audit_detected_red_crossing")
        print(f"  Adapter outcome: {info['outcome']} | signal events adapter/audit: {len(native_events)}/{len(audit_keys)} | issues: {issues}", flush=True)
        return native.clean(dict(route_id=saved['route_id'], traffic=traffic, seed=seed,
            fixed_edges=translated.edge_ids, fixed_lanes=translated.lane_ids,
            driving_path_m=translated.length_m, map_translation=physical.map_translation,
            coordinate_error_m=sim.coordinate_error_m, adapter_version=ADAPTER_VERSION, result=info,
            selected_reference_lanes=list(reference_lanes), reference_checks=physical.ottawa_reference_checks,
            reference_sampling=reference_sampling,
            reference_rule=compiled_reference['rule_version'] if compiled_reference else 'explicit_selection',
            npc_reference='lane_width_bounded_v1',
            terminal_speed_kmh=physical.vehicle.speed_km_h,
            endpoint_distance_m=np.linalg.norm(physical.vehicle.position - translated.points[-1]),
            signal_links_on_path=len(translated.signals), adapter_crossings=sim.crossings,
            audited_crossings=sim.audited_crossings, integration_issues=issues,
            evaluation_only=True, traffic_metrics=physical.population.metrics,
            turn_references=[dict(lane=r['lane'], anchors=r['anchors']) for r in physical.ppo_references],
            turn_searches=[dict(lane=r['lane'], success=r['success'], nodes=r['nodes'])
                          for r in physical._ppo_reference_cache.values()]))
    finally:
        if controller is not None:
            controller.close()
        else:
            physical.close()


