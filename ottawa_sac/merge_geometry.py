"""Locate shared SUMO lane intervals on two clipped route polylines."""

from dataclasses import dataclass

import numpy as np


SHAPE_TOLERANCE_M = 1e-5
MIN_OVERLAP_M = 1e-6


@dataclass(frozen=True)
class SharedLaneInterval:
    lane_id: str
    ego_entry_s: float
    ego_exit_s: float
    npc_entry_s: float
    npc_exit_s: float


def _polyline(points):
    points = np.asarray(points, dtype=float)[:, :2]
    vectors = np.diff(points, axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    valid = lengths > MIN_OVERLAP_M
    stations = np.r_[0., lengths.cumsum()]
    return points[:-1][valid], vectors[valid] / lengths[valid, None], lengths[valid], stations[:-1][valid]


def _lane_spans(path, shape):
    """Return (lane start, lane end, route start, route end) for matching arcs."""
    points, directions, lengths, stations = path
    spans = []
    for origin, tangent, lane_length, lane_station in zip(*_polyline(shape)):
        delta = points - origin
        along = delta @ tangent
        alignment = directions @ tangent
        lateral = delta[:, 0] * tangent[1] - delta[:, 1] * tangent[0]
        end_delta = delta + directions * lengths[:, None]
        end_lateral = end_delta[:, 0] * tangent[1] - end_delta[:, 1] * tangent[0]
        low = np.maximum(0., along)
        high = np.minimum(lane_length, along + lengths * alignment)
        matches = ((alignment > 1. - 1e-10) & (abs(lateral) <= SHAPE_TOLERANCE_M)
                   & (abs(end_lateral) <= SHAPE_TOLERANCE_M) & (high - low > MIN_OVERLAP_M))
        for i in np.flatnonzero(matches):
            spans.append((float(lane_station + low[i]), float(lane_station + high[i]),
                          float(stations[i] + (low[i] - along[i]) / alignment[i]),
                          float(stations[i] + (high[i] - along[i]) / alignment[i])))
    merged = []
    for span in sorted(spans, key=lambda item: item[2]):
        if (merged and abs(merged[-1][1] - span[0]) <= SHAPE_TOLERANCE_M
                and abs(merged[-1][3] - span[2]) <= SHAPE_TOLERANCE_M):
            previous = merged[-1]
            merged[-1] = (previous[0], span[1], previous[2], span[3])
        else:
            merged.append(span)
    return merged


def shared_lane_intervals(net, ego_plan, npc_plan):
    """Return common lane arcs actually followed by both plans; cache per plan pair.

    Partial first/last lanes and lane changes are clipped using each route's
    geometry. Point crossings and adjacent lanes do not constitute a shared arc.
    Intervals end with the shared lane, even when a route later diverges.
    """
    common = set(ego_plan.lane_ids).intersection(npc_plan.lane_ids)
    if not common:
        return ()
    ego_path, npc_path = _polyline(ego_plan.points), _polyline(npc_plan.points)
    intervals = []
    for lane_id in sorted(common):
        shape = net.getLane(lane_id).getShape()
        ego_spans, npc_spans = _lane_spans(ego_path, shape), _lane_spans(npc_path, shape)
        for ego in ego_spans:
            for npc in npc_spans:
                low, high = max(ego[0], npc[0]), min(ego[1], npc[1])
                if high - low <= MIN_OVERLAP_M:
                    continue

                def station(span, offset):
                    return span[2] + (offset - span[0]) * (span[3] - span[2]) / (span[1] - span[0])

                intervals.append(SharedLaneInterval(lane_id, station(ego, low), station(ego, high),
                                                    station(npc, low), station(npc, high)))
    return tuple(sorted(intervals, key=lambda item: (item.ego_entry_s, item.npc_entry_s, item.lane_id)))
