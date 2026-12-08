"""Rebuild fixed lane paths using the original SAC/Teacher route planner."""

import numpy as np
from driving.sac import route_planner


def plan_saved_route(net, edge_ids, start_offset=5.0):
    """Build a lane path along saved roads using the original lane-change rules."""
    route = route_planner

    if not edge_ids:
        raise ValueError("The saved road sequence is empty.")

    permissions = route._change_restrictions(net)

    def length(lane):
        return route.geomhelper.polyLength(lane.getShape())

    def path_length(pieces):
        total = sum(route.geomhelper.polyLength(shape) for _, shape, _, _ in pieces)
        total += sum(route.dist(a[1][-1], b[1][0]) for a, b in zip(pieces, pieces[1:]))
        return total

    states = {
        lane: (0.0, [])
        for lane in net.getEdge(edge_ids[0]).getLanes()
        if lane.allows("passenger") and length(lane) > start_offset
    }

    for index, edge_id in enumerate(edge_ids):
        next_states = {}
        finishes = []
        last = index == len(edge_ids) - 1

        for entry, (_, history) in states.items():
            low = start_offset if index == 0 else 0.0

            for exit_lane in net.getEdge(edge_id).getLanes():
                if not exit_lane.allows("passenger"):
                    continue

                pieces = route._edge_maneuver(entry, exit_lane, low, length(exit_lane), length, permissions)
                if not pieces:
                    continue

                if last:
                    combined = history + pieces
                    finishes.append((path_length(combined), combined))
                    continue

                for connection in exit_lane.getOutgoing():
                    if connection.getToLane().getEdge().getID() != edge_ids[index + 1]:
                        continue

                    for turn in route._turn_paths(net, connection):
                        target = turn[-1][1]
                        combined = history + pieces[:-1]
                        combined.append((exit_lane, pieces[-1][1], connection, pieces[-1][3]))

                        for position, (_, lane) in enumerate(turn[:-1]):
                            combined.append((lane, lane.getShape(), turn[position + 1][0], None))

                        cost = path_length(combined) + route.dist(combined[-1][1][-1], target.getShape()[0])
                        if target not in next_states or cost < next_states[target][0]:
                            next_states[target] = (cost, combined)

        if last:
            if not finishes:
                raise ValueError(f"No feasible lane path finishes on {edge_id}.")

            plan = route._assemble_pieces(min(finishes, key=lambda item: item[0])[1])
            if list(plan.edge_ids) != list(edge_ids):
                raise RuntimeError("The generated path differs from the saved road sequence.")
            check_driving_geometry(plan)
            return plan

        if not next_states:
            raise ValueError(f"No feasible lane transition: {edge_id} -> {edge_ids[index + 1]}")
        states = next_states


def check_driving_geometry(plan, vehicle_width=1.852):
    """Reject physically incompatible paths before evaluating."""
    if float(min(plan.segment_widths)) < vehicle_width:
        raise ValueError(f"Path contains a lane narrower than the {vehicle_width:.3f} m ego vehicle.")
    vectors = np.diff(plan.points, axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    if not np.isfinite(plan.points).all() or np.any(lengths <= 1e-6):
        raise ValueError("Path contains non-finite coordinates or zero-length segments.")
    directions = vectors / lengths[:, None]
    if np.any(np.sum(directions[:-1] * directions[1:], axis=1) < -0.5):
        raise ValueError("Path contains a heading reversal greater than 120 degrees.")
