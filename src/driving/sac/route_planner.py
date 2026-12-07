"""Legal lane-level route planning on SUMO networks (no simulator needed).

Routes follow passenger lane connections, including SUMO's internal junction lanes, and fall
back to planned lane changes when no connection-only path exists.
"""

from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
from math import dist, isfinite
from xml.etree.ElementTree import iterparse

import numpy as np
import sumolib
from sumolib import geomhelper
from sumolib.miscutils import openz

CHANGE_RUN_M = 27.0
CHANGE_MARGIN_M = 4.0
CHANGE_SAMPLE_M = 1.5
ROUTE_BANK_SIZE = 60
RANDOM_ROUTE_LENGTH_M = (300.0, 1800.0)
RANDOM_ROUTE_ATTEMPTS = 200
RANDOM_ENDPOINT_MARGIN_M = 7.0
RANDOM_ROUTE_SEED_OFFSET = 47_891
ROUTE_BANK_SEED = 217
TRAIN_HOPS = (1, 6)


@dataclass
class RoutePlan:
    lane_ids: tuple
    edge_ids: tuple
    points: np.ndarray
    segment_speeds: np.ndarray
    segment_widths: np.ndarray
    length_m: float
    signals: tuple
    lane_changes: tuple = ()


def read_network(path):
    net = sumolib.net.readNet(str(path), withInternal=True, withPrograms=True)
    net.route_map_path = str(path)
    return net


def list_endpoints(net):
    return sorted(lane.getID() for edge in net.getEdges(withInternal=False)
                  for lane in edge.getLanes() if lane.allows("passenger"))


def _endpoint_lanes(net, name):
    try:
        lane = net.getLane(name)
        if lane.getID() == name and not lane.getEdge().getFunction() and lane.allows("passenger"):
            return [lane]
    except (ValueError, KeyError, IndexError):
        pass
    if net.hasEdge(name) and not net.getEdge(name).getFunction():
        lanes = [lane for lane in net.getEdge(name).getLanes() if lane.allows("passenger")]
        if lanes:
            return lanes
    raise ValueError(f"{name!r} is not an external passenger lane or edge.")


def snap_point(net, x, y):
    """Snap SUMO map coordinates to an external passenger lane. Offset is geometric arc length."""
    if not isfinite(x) or not isfinite(y):
        raise ValueError("Map coordinates must be finite.")
    closest = None
    for edge in net.getEdges(withInternal=False):
        for lane in edge.getLanes():
            if lane.allows("passenger"):
                offset, distance = geomhelper.polygonOffsetAndDistanceToPoint((x, y), lane.getShape())
                candidate = (distance, lane.getID(), offset)
                if closest is None or candidate < closest:
                    closest = candidate
    if closest is None:
        raise ValueError("The map has no external passenger lanes.")
    _, lane_id, offset = closest
    snapped = geomhelper.positionAtShapeOffset(net.getLane(lane_id).getShape(), offset)
    return lane_id, float(offset), tuple(snapped)


def _turn_paths(net, connection):
    """Resolve split junction lanes while retaining the turning movement's destination."""
    destination = connection.getToLane()
    pending = [(connection, ())]
    while pending:
        link, path = pending.pop()
        if not link.allows("passenger") or not destination.allows("passenger"):
            continue
        via_id = link.getViaLaneID()
        if not via_id:
            separation = dist(link.getFromLane().getShape()[-1], destination.getShape()[0])
            internal_exit = bool(link.getFromLane().getEdge().getFunction())
            if link.getDirection() == "s" or (internal_exit and separation < 0.25):
                yield path + ((link, destination),)
            continue
        via = net.getLane(via_id)
        if via.allows("passenger") and all(lane != via for _, lane in path):
            for continuation in via.getOutgoing():
                if continuation.getToLane() == destination:
                    pending.append((continuation, path + ((link, via),)))


def _slice_shape(shape, low, high):
    arc = 0.0
    clipped = [geomhelper.positionAtShapeOffset(shape, low)]
    for a, b in zip(shape, shape[1:]):
        arc += dist(a, b)
        if low < arc < high:
            clipped.append(b)
    clipped.append(geomhelper.positionAtShapeOffset(shape, high))
    return clipped


def _assemble_pieces(pieces):
    points, speeds, widths, signals = [], [], [], []
    lane_ids, edge_ids, changes = [], [], []
    station = 0.0
    for lane, shape, crossing, change_from in pieces:
        if not lane_ids or lane_ids[-1] != lane.getID():
            lane_ids.append(lane.getID())
        edge = lane.getEdge()
        if not edge.getFunction() and (not edge_ids or edge_ids[-1] != edge.getID()):
            edge_ids.append(edge.getID())
        start = station
        speed = min(lane.getSpeed(), change_from.getSpeed()) if change_from else lane.getSpeed()
        width = min(lane.getWidth(), change_from.getWidth()) if change_from else lane.getWidth()
        for point in shape:
            if points:
                segment_length = dist(points[-1], point)
                if segment_length < 1e-6:
                    continue
                station += segment_length
                speeds.append(speed)
                widths.append(width)
            points.append(point)
        if crossing and crossing.getTLSID():
            signals.append((station, crossing.getTLSID(), crossing.getTLLinkIndex()))
        if change_from:
            changes.append((start, station, change_from.getID(), lane.getID()))
    if len(points) < 2:
        raise ValueError("The selected start and destination are the same point.")
    return RoutePlan(tuple(lane_ids), tuple(edge_ids), np.asarray(points), np.asarray(speeds),
                     np.asarray(widths), station, tuple(signals), tuple(changes))


def _make_route(start_lane, turns, start_offset, end_offset):
    lanes = [start_lane, *(lane for _, lane in turns)]
    pieces = []
    for i, lane in enumerate(lanes):
        shape = lane.getShape()
        low = start_offset if i == 0 else 0.0
        high = end_offset if i == len(lanes) - 1 else geomhelper.polyLength(shape)
        pieces.append((lane, _slice_shape(shape, low, high), turns[i][0] if i < len(turns) else None, None))
    return _assemble_pieces(pieces)


def _change_restrictions(net):
    if not hasattr(net, "route_change_restrictions"):
        restrictions = {}
        with openz(net.route_map_path, "rb") as stream:
            for _, lane in iterparse(stream):
                if lane.tag == "lane":
                    for sign, key in ((1, "changeLeft"), (-1, "changeRight")):
                        if key in lane.attrib:
                            classes = lane.get(key).split()
                            restrictions[lane.get("id"), sign] = "passenger" in classes or "all" in classes
                lane.clear()
        net.route_change_restrictions = restrictions
    return net.route_change_restrictions


def _edge_maneuver(entry, exit_lane, low, high, length, permissions):
    if entry == exit_lane:
        if low <= high:
            return [(entry, _slice_shape(entry.getShape(), low, high), None, None)]
        return None
    a, b = entry.getIndex(), exit_lane.getIndex()
    sign = 1 if b > a else -1
    lanes = [entry.getEdge().getLane(i) for i in range(a, b + sign, sign)]
    if any(not lane.allows("passenger") for lane in lanes):
        return None
    if any(not permissions.get((lane.getID(), sign), True) for lane in lanes[:-1]):
        return None
    min_length = min(length(lane) for lane in lanes)
    first, last = low / length(entry), high / length(exit_lane)
    run = CHANGE_RUN_M / min_length
    room = last - first - run * (len(lanes) - 1)
    if room * min_length < 2 * CHANGE_MARGIN_M:
        return None
    f = first + room / 2
    pieces = [(entry, _slice_shape(entry.getShape(), low, f * length(entry)), None, None)]
    for lane, neighbor in zip(lanes, lanes[1:]):
        points = []
        for t in np.linspace(0, 1, int(np.ceil(CHANGE_RUN_M / CHANGE_SAMPLE_M)) + 1):
            u = f + t * run
            p = np.asarray(geomhelper.positionAtShapeOffset(lane.getShape(), u * length(lane)))
            q = np.asarray(geomhelper.positionAtShapeOffset(neighbor.getShape(), u * length(neighbor)))
            if dist(p, q) > 0.6 * (lane.getWidth() + neighbor.getWidth()):
                return None
            blend = t**3 * (10 - 15 * t + 6 * t**2)
            points.append(p + blend * (q - p))
        pieces.append((neighbor, points, None, lane))
        f += run
    pieces.append((exit_lane, _slice_shape(exit_lane.getShape(), f * length(exit_lane), high), None, None))
    return pieces


def _route_with_changes(net, origins, targets, length):
    permissions = _change_restrictions(net)
    queue, previous, distances = [], {}, {}
    ticket = count()
    for lane in origins:
        key = (lane, False)
        distances[key] = 0.0
        heappush(queue, (0.0, next(ticket), key))
    best, last_step = float("inf"), None
    while queue:
        cost, _, key = heappop(queue)
        if cost >= best:
            break
        if cost != distances[key]:
            continue
        entry, moved = key
        low = 0.0 if moved else origins[entry]
        for exit_lane in entry.getEdge().getLanes():
            if exit_lane in targets:
                finish = _edge_maneuver(entry, exit_lane, low, targets[exit_lane], length, permissions)
                if finish:
                    total = cost + sum(geomhelper.polyLength(shape) for _, shape, _, _ in finish)
                    if total < best:
                        best, last_step = total, (key, finish)
            pieces = _edge_maneuver(entry, exit_lane, low, length(exit_lane), length, permissions)
            if not pieces:
                continue
            road_cost = sum(geomhelper.polyLength(shape) for _, shape, _, _ in pieces)
            for connection in exit_lane.getOutgoing():
                for turn in _turn_paths(net, connection):
                    target = (turn[-1][1], True)
                    tail = exit_lane.getShape()[-1]
                    combined = pieces[:-1] + [(exit_lane, pieces[-1][1], connection, None)]
                    next_cost = cost + road_cost
                    for i, (_, lane) in enumerate(turn):
                        next_cost += dist(tail, lane.getShape()[0])
                        if i + 1 < len(turn):
                            combined.append((lane, lane.getShape(), turn[i + 1][0], None))
                            next_cost += length(lane)
                        tail = lane.getShape()[-1]
                    if next_cost < distances.get(target, float("inf")):
                        distances[target] = next_cost
                        previous[target] = key, combined
                        heappush(queue, (next_cost, next(ticket), target))
    if last_step is not None:
        key, finish = last_step
        sections = [finish]
        while key in previous:
            key, pieces = previous[key]
            sections.append(pieces)
        return _assemble_pieces(piece for section in reversed(sections) for piece in section)


def plan_route(net, start, end, *, start_offset=None, end_offset=None):
    """Shortest passenger path along lane connections, including internal junction geometry."""
    starts = _endpoint_lanes(net, start)
    ends = _endpoint_lanes(net, end)
    lengths = {}

    def length(lane):
        if lane not in lengths:
            lengths[lane] = geomhelper.polyLength(lane.getShape())
        return lengths[lane]

    def endpoints(lanes, offset, at_end):
        if offset is not None and (not isfinite(offset) or offset < 0):
            raise ValueError("Lane offsets must be finite, nonnegative metres.")
        positions = {lane: offset if offset is not None else (length(lane) if at_end else 0.0)
                     for lane in lanes if offset is None or offset <= length(lane) + 1e-6}
        if not positions:
            raise ValueError("The selected offset lies beyond the lane endpoint.")
        return {lane: min(pos, length(lane)) for lane, pos in positions.items()}

    origins = endpoints(starts, start_offset, False)
    targets = endpoints(ends, end_offset, True)
    queue, distances, previous = [], {}, {}
    ticket = count()
    for lane, offset in origins.items():
        key = (lane, False)
        distances[key] = -offset
        heappush(queue, (-offset, next(ticket), key))
    best, winner = float("inf"), None
    while queue:
        cost, _, key = heappop(queue)
        if cost >= best:
            break
        if cost != distances[key]:
            continue
        lane, traversed = key
        if lane in targets and (traversed or targets[lane] >= origins[lane]):
            finish_cost = cost + targets[lane]
            if finish_cost < best:
                best, winner = finish_cost, key
        for connection in lane.getOutgoing():
            for turn in _turn_paths(net, connection):
                target = (turn[-1][1], True)
                next_cost = cost + length(lane)
                tail = lane.getShape()[-1]
                for _, entered in turn:
                    next_cost += dist(tail, entered.getShape()[0])
                    if entered != target[0]:
                        next_cost += length(entered)
                    tail = entered.getShape()[-1]
                if next_cost < distances.get(target, float("inf")):
                    distances[target] = next_cost
                    previous[target] = (key, turn)
                    heappush(queue, (next_cost, next(ticket), target))
    if winner is None:
        if hasattr(net, "route_map_path") and any(len(e.getLanes()) > 1 for e in net.getEdges(withInternal=False)):
            plan = _route_with_changes(net, origins, targets, length)
            if plan is not None:
                return plan
        raise ValueError(f"No passenger route connects {start!r} to {end!r} by legal lane connections.")
    key = winner
    sections = []
    while key in previous:
        key, turn = previous[key]
        sections.append(turn)
    turns = [step for section in reversed(sections) for step in section]
    return _make_route(key[0], turns, origins[key[0]], targets[winner[0]])



def training_routes(net, seed=ROUTE_BANK_SEED):
    """A fixed bank of random connected routes used for training."""
    rng = np.random.default_rng(seed)
    endpoints = list_endpoints(net)
    if not endpoints:
        raise ValueError("This network has no passenger lanes.")
    plans = {}
    for _ in range(ROUTE_BANK_SIZE * 20):
        start = str(rng.choice(endpoints))
        lane = net.getLane(start)
        for _ in range(int(rng.integers(TRAIN_HOPS[0], TRAIN_HOPS[1] + 1))):
            turns = [c for c in lane.getOutgoing() if c.getToLane().allows("passenger")]
            if not turns:
                break
            forward = [c for c in turns if c.getDirection() != "t"]
            options = forward or turns
            lane = options[int(rng.integers(len(options)))].getToLane()
        end = lane.getID()
        if start == end or (start, end) in plans:
            continue
        try:
            plan = plan_route(net, start, end)
        except ValueError:
            continue
        plans[start, end] = plan
        if len(plans) >= ROUTE_BANK_SIZE:
            break
    if not plans:
        raise ValueError("Training needs at least two connected passenger lanes.")
    return list(plans.values())



def sample_route(net, rng, endpoints=None, length_range=RANDOM_ROUTE_LENGTH_M, excluded_pairs=(), *,
                 attempts=RANDOM_ROUTE_ATTEMPTS, margin_m=RANDOM_ENDPOINT_MARGIN_M):
    """A random connected route between two passenger lanes, with interior start and end points."""
    lanes = endpoints if endpoints is not None else list_endpoints(net)
    if len(lanes) < 2:
        raise ValueError("Random routing needs two connected passenger lanes.")
    for _ in range(attempts):
        start, end = rng.choice(lanes, size=2, replace=False)
        if (start, end) in excluded_pairs:
            continue
        offsets = []
        for lane in (start, end):
            length = geomhelper.polyLength(net.getLane(lane).getShape())
            margin = min(margin_m, length * 0.2)
            offsets.append(float(rng.uniform(margin, length - margin)))
        try:
            plan = plan_route(net, str(start), str(end), start_offset=offsets[0], end_offset=offsets[1])
        except ValueError:
            continue
        if length_range[0] <= plan.length_m <= length_range[1]:
            return plan, dict(start=str(start), end=str(end), start_offset=offsets[0],
                              end_offset=offsets[1], length_m=plan.length_m)
    raise ValueError(f"No connected route in length range {length_range} after {attempts} attempts.")


def evaluation_route(net, seed, endpoints=None, length_range=RANDOM_ROUTE_LENGTH_M):
    """The random route used for evaluation seed ``seed`` (the same rule as dense-traffic driving)."""
    return sample_route(net, np.random.default_rng(seed + RANDOM_ROUTE_SEED_OFFSET), endpoints, length_range)[0]


def select_on_map(net):
    """Pick a start and destination with the mouse; returns the plan or None."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    fig, ax = plt.subplots(figsize=(11, 8))
    lanes = list_endpoints(net)
    if not lanes:
        raise ValueError("The map has no passenger lanes.")
    ax.add_collection(LineCollection([net.getLane(lane).getShape() for lane in lanes],
                                     colors="#81919a", linewidths=1))
    ax.autoscale()
    ax.set_aspect("equal")
    ax.set(xlabel="SUMO x (m)", ylabel="SUMO y (m)")
    start_mark, = ax.plot([], [], "o", color="#128247", zorder=4)
    end_mark, = ax.plot([], [], "o", color="#bd482f", zorder=4)
    line, = ax.plot([], [], color="#006ac3", linewidth=2.5)
    start, plan, accepted = None, None, False
    initial = "Zoom to a road, then click the start lane. Backspace resets the selection."
    ax.set_title(initial)

    def click(event):
        nonlocal start, plan
        toolbar = getattr(fig.canvas.manager, "toolbar", None)
        if event.inaxes is not ax or event.button != 1 or getattr(toolbar, "mode", "") or plan is not None:
            return
        lane, offset, xy = snap_point(net, event.xdata, event.ydata)
        if start is None:
            start = lane, offset
            start_mark.set_data([xy[0]], [xy[1]])
            ax.set_title(f"Start: {lane}. Click the destination lane.")
        else:
            try:
                plan = plan_route(net, start[0], lane, start_offset=start[1], end_offset=offset)
            except ValueError as exc:
                ax.set_title(f"{exc}\nChoose a different destination or press Backspace.")
            else:
                end_mark.set_data([xy[0]], [xy[1]])
                line.set_data(plan.points[:, 0], plan.points[:, 1])
                ax.set_title(f"{start[0]} to {lane} | {plan.length_m:.0f} m | Enter to confirm, Backspace to reset")
        fig.canvas.draw_idle()

    def key(event):
        nonlocal start, plan, accepted
        if event.key == "enter" and plan is not None:
            accepted = True
            plt.close(fig)
        elif event.key == "backspace":
            start = plan = None
            for artist in (start_mark, end_mark, line):
                artist.set_data([], [])
            ax.set_title(initial)
            fig.canvas.draw_idle()

    fig.canvas.mpl_connect("button_press_event", click)
    fig.canvas.mpl_connect("key_press_event", key)
    plt.show(block=True)
    return plan if accepted else None
