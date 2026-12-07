"""Plan low-speed turns within the existing lane corridor."""
import heapq
import math
import numpy as np
WHEELBASE = 2.668
REAR_AXLE_M = 1.551
LENGTH_M = 4.515
WIDTH_M = 1.852
MAX_STEER = math.radians(40)
DS = 0.2
POSITION_GRID = 0.08
ANGLE_GRID = math.radians(2)
MAX_STATES = 250000
MAX_EXCESS = 0.035
STEERS = (-1.0, -0.5, 0.0, 0.5, 1.0)

def search_turn(net, lane_id, max_excess=MAX_EXCESS, incoming_id=None, outgoing_id=None):
    lane = net.getLane(lane_id)
    incoming = net.getLane(incoming_id) if incoming_id else lane.getIncoming()[0]
    outgoing = net.getLane(outgoing_id) if outgoing_id else lane.getOutgoing()[0].getToLane()
    half_width = min(incoming.getWidth(), lane.getWidth(), outgoing.getWidth()) / 2
    raw = np.array(incoming.getShape() + lane.getShape() + outgoing.getShape())
    raw = raw[np.r_[True, np.linalg.norm(np.diff(raw, axis=0), axis=1) > 1e-06]]
    origin = np.asarray(lane.getShape()[0])
    raw -= origin
    keep = np.linalg.norm(raw, axis=1) < 15
    raw = raw[keep]
    vectors = np.diff(raw, axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    directions = vectors / lengths[:, None]
    stations = np.r_[0, lengths.cumsum()]

    def project(points):
        diff = np.asarray(points)[:, None, :] - raw[:-1][None, :, :]
        along = np.clip(np.sum(diff * directions[None, :, :], axis=-1), 0, lengths)
        residual = diff - along[:, :, None] * directions
        idx = np.argmin(np.sum(residual ** 2, axis=-1), axis=-1)
        pick = residual[np.arange(len(idx)), idx]
        lat = directions[idx, 0] * pick[:, 1] - directions[idx, 1] * pick[:, 0]
        return (lat, idx, stations[idx] + along[np.arange(len(idx)), idx])

    def boundary(x, y, theta):
        head = np.array([math.cos(theta), math.sin(theta)])
        side = np.array([-head[1], head[0]])
        center = np.array([x, y]) + REAR_AXLE_M * head
        corners = center + np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]]) @ np.stack([LENGTH_M / 2 * head, WIDTH_M / 2 * side])
        lat, _, _ = project(corners)
        c_lat, idx, progress = project([center])
        return (float(np.max(np.abs(lat)) - half_width), float(c_lat[0]), float(progress[0]), float(head @ directions[idx[0]]))
    start_center = raw[0] + directions[0] * 2
    end_center = raw[-1] - directions[-1] * 2
    start_angle = math.atan2(*directions[0][::-1])
    end_angle = math.atan2(*directions[-1][::-1])
    start_rear = start_center - REAR_AXLE_M * directions[0]
    goal_rear = end_center - REAR_AXLE_M * directions[-1]

    def angle_delta(a, b):
        return (a - b + math.pi) % (2 * math.pi) - math.pi

    def key(x, y, theta):
        return (round(x / POSITION_GRID), round(y / POSITION_GRID), round(((theta + math.pi) % (2 * math.pi) - math.pi) / ANGLE_GRID))

    def heuristic(x, y, theta):
        return np.linalg.norm(np.array([x, y]) - goal_rear) + 0.3 * abs(angle_delta(theta, end_angle))
    nodes = [(*start_rear, start_angle, -1, 0.0, 0.0)]
    queue = [(float(heuristic(*start_rear, start_angle)), 0)]
    best = {key(*start_rear, start_angle): 0.0}
    solved = None
    while queue and len(nodes) < MAX_STATES:
        _, index = heapq.heappop(queue)
        x, y, theta, parent, cost, laststeer = nodes[index]
        if np.linalg.norm(np.array([x, y]) - goal_rear) < 0.65 and abs(angle_delta(theta, end_angle)) < math.radians(8):
            solved = index
            break
        if cost > best.get(key(x, y, theta), math.inf) + 1e-06:
            continue
        for steer in STEERS:
            curvature = math.tan(steer * MAX_STEER) / WHEELBASE
            new_theta = theta + curvature * DS
            if abs(curvature) > 1e-06:
                xx = x + (math.sin(new_theta) - math.sin(theta)) / curvature
                yy = y - (math.cos(new_theta) - math.cos(theta)) / curvature
            else:
                xx = x + DS * math.cos(theta)
                yy = y + DS * math.sin(theta)
            excess, lat, progress, alignment = boundary(xx, yy, new_theta)
            if excess > max_excess or alignment <= 0 or progress < 0.1 or (progress > stations[-1]):
                continue
            next_cost = cost + DS * (1 + 0.08 * lat * lat + 0.2 / max(0.1, 0.05 - excess)) + 0.015 * abs(steer - laststeer)
            next_key = key(xx, yy, new_theta)
            if next_cost >= best.get(next_key, math.inf):
                continue
            best[next_key] = next_cost
            next_index = len(nodes)
            nodes.append((xx, yy, new_theta, index, next_cost, steer))
            heapq.heappush(queue, (next_cost + float(heuristic(xx, yy, new_theta)), next_index))
    path = []
    while solved is not None and solved >= 0:
        node = nodes[solved]
        path.append(dict(x=node[0], y=node[1], theta=node[2], steer=node[-1], boundary_excess=boundary(*node[:3])[0]))
        solved = node[3]
    path.reverse()
    result = dict(lane=lane_id, incoming=incoming.getID(), outgoing=outgoing.getID(), success=bool(path), nodes=len(nodes), raw_points=raw.tolist(), origin=origin.tolist(), path=path, parameters=dict(ds=DS, max_excess=max_excess, rear_axle=REAR_AXLE_M))
    return result
