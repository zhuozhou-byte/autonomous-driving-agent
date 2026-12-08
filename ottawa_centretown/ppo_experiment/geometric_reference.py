"""Build, check and load PPO turn reference paths."""

import hashlib
import json
from types import SimpleNamespace
import numpy as np
from driving.sac.geometry import PlanGeometry, vehicle_corners
from driving.ppo import sumo_steering as corner
from ottawa_reference import SampledNetwork
import local_turn_search
import refine_turn

RULE_VERSION = 'footprint_trigger_v3_trajectory_refinement'


def install_references(env, compiled):
    """Load checked reference paths and align them with the map coordinates."""
    if not compiled['ready'] or compiled['rule_version'] != RULE_VERSION:
        raise RuntimeError('Reference bundle is blocked or uses another rule version.')
    if list(env.plan.edge_ids) != compiled['fixed_edges'] or list(env.plan.lane_ids) != compiled['fixed_lanes']:
        raise RuntimeError('Reference bundle belongs to another fixed lane path.')
    if not np.allclose([env.vehicle.LENGTH,env.vehicle.WIDTH], [corner.turn_reference.LENGTH_M,corner.turn_reference.WIDTH_M],rtol=0,atol=1e-6):
        raise RuntimeError('Reference vehicle dimensions differ.')
    env.ppo_references = [dict(lane=r['lane'],points=np.asarray(r['points'])+env.map_translation,
        stations=np.asarray(r['stations']),anchors=r['anchors']) for r in compiled['references']]
    env._ppo_reference_plan = env.plan
    env.ottawa_reference_checks = compiled['checks']


def movements(net, plan, geometry):
    """Find junction crossings along the fixed lane path."""
    lanes, cursor, index = list(plan.lane_ids), 0, 0
    while index < len(lanes):
        if not lanes[index].startswith(':'):
            index += 1
            continue
        begin = index
        while index < len(lanes) and lanes[index].startswith(':'):
            index += 1
        ids = lanes[begin:index]
        if begin == 0 or index == len(lanes):
            raise ValueError('Internal movement lacks an incoming or outgoing lane.')
        shape = np.asarray([point for lid in ids for point in net.getLane(lid).getShape()])
        shape = shape[np.r_[True, np.linalg.norm(np.diff(shape, axis=0), axis=1) > 1e-6]]
        a = cursor + int(np.argmin(np.linalg.norm(geometry.points[cursor:]-shape[0], axis=1)))
        b = a + int(np.argmin(np.linalg.norm(geometry.points[a:]-shape[-1], axis=1)))
        if max(np.linalg.norm(geometry.points[a]-shape[0]), np.linalg.norm(geometry.points[b]-shape[-1])) > 1e-6:
            raise ValueError('Internal movement does not match the fixed polyline.')
        cursor = b
        yield dict(lanes=ids, incoming=lanes[begin-1], outgoing=lanes[index], shape=shape,
            start=float(geometry.stations[a]), end=float(geometry.stations[b]))


def excess(geometry, center, heading, near):
    car = SimpleNamespace(position=center, heading=heading,
        LENGTH=corner.turn_reference.LENGTH_M, WIDTH=corner.turn_reference.WIDTH_M)
    return max(abs(lat)-geometry.plan.segment_widths[i]/2
        for _,lat,i in (geometry.project(point,near) for point in vehicle_corners(car)))


def trigger(geometry, movement):
    """Check whether vehicle clearance or a tight bend requires a new reference path."""
    peak = -np.inf
    stations = np.r_[np.arange(movement['start'], movement['end'], corner.turn_reference.DS), movement['end']]
    for s in stations:
        i = geometry.segment(s)
        center = geometry.points[i] + geometry.directions[i]*(s-geometry.stations[i])
        peak = max(peak, excess(geometry, center, geometry.directions[i], s))
    vectors = np.diff(movement['shape'], axis=0)
    angles = np.unwrap(np.arctan2(vectors[:,1],vectors[:,0])) if len(vectors) else np.array([0])
    change = abs(float(angles[-1]-angles[0]))
    radius = float(np.linalg.norm(vectors,axis=1).sum()/change) if change > 1e-9 else None
    tight = change >= 0.5 and radius < corner.REFERENCE_RADIUS_M
    return dict(required=bool(peak > corner.turn_reference.MAX_EXCESS or tight),
        centerline_footprint_excess_m=float(peak), effective_radius_m=radius, native_tight_radius=bool(tight))


class MovementNetwork(SampledNetwork):
    """Provide lane shapes and widths for the turn search."""
    def __init__(self, net, movement):
        super().__init__(net)
        self.movement = movement

    def getLane(self, lane_id):
        if 'search_shapes' in self.movement:
            index = 1 if lane_id == self.movement['lanes'][0] else 0 if lane_id == self.movement['incoming'] else 2
            points = [tuple(point) for point in self.movement['search_shapes'][index]]
            width = self.movement['search_widths'][index]
            return SimpleNamespace(getShape=lambda:points,getWidth=lambda:width,getID=lambda:lane_id)
        if lane_id != self.movement['lanes'][0]:
            lane = super().getLane(lane_id)
            shape = np.asarray(lane.getShape())
            distances = np.r_[0,np.linalg.norm(np.diff(shape,axis=0),axis=1).cumsum()]
            lead = 2*corner.turn_reference.LENGTH_M
            low,high = (max(0,distances[-1]-lead),distances[-1]) if lane_id==self.movement['incoming'] else (0,min(lead,distances[-1]))
            samples = np.r_[low,distances[(distances>low)&(distances<high)],high]
            points = list(zip(np.interp(samples,distances,shape[:,0]),np.interp(samples,distances,shape[:,1])))
            return SimpleNamespace(getShape=lambda:points,getWidth=lane.getWidth,getID=lane.getID)
        shape = self.movement['shape']
        points = []
        for a,b in zip(shape[:-1],shape[1:]):
            count = max(1,int(np.ceil(np.linalg.norm(b-a))))
            points.extend(tuple(a+(b-a)*t) for t in np.arange(count)/count)
        points.append(tuple(shape[-1]))
        width = min(self.net.getLane(lid).getWidth() for lid in self.movement['lanes'])
        return SimpleNamespace(getShape=lambda:points, getWidth=lambda:width, getID=lambda:lane_id)


def validate(geometry, movement, search):
    """Check vehicle clearance, travel direction and coverage of the whole turn."""
    if not search['success']:
        raise ValueError('native_search_exhausted')
    points = np.array([[pose['x'],pose['y']] for pose in search['path']])+search['origin']
    peak, previous, centers, joinable = -np.inf, -np.inf, [], []
    for point,pose in zip(points,search['path']):
        heading = np.array([np.cos(pose['theta']),np.sin(pose['theta'])])
        center = point + corner.turn_reference.REAR_AXLE_M*heading
        near = movement['start'] if not centers else centers[-1]
        station,lateral,i = geometry.project(center,near)
        if station < previous-1e-6 or heading @ geometry.directions[i] <= 0:
            raise ValueError('reference_reverses_on_fixed_path')
        previous = station
        centers.append(station)
        heading_error = abs(np.arctan2(heading[0]*geometry.directions[i,1]-heading[1]*geometry.directions[i,0],heading @ geometry.directions[i]))
        # Check where the reference can join the original path.
        joinable.append(abs(lateral)<0.65 and heading_error<np.radians(8))
        peak = max(peak,excess(geometry,center,heading,station))
    if peak > corner.turn_reference.MAX_EXCESS:
        raise ValueError(f'reference_footprint_excess:{peak:.6f}')
    if centers[0] > movement['start']+1e-6 or centers[-1] < movement['end']-1e-6:
        raise ValueError('reference_does_not_cover_entire_turn')
    # Trim extra approach and exit points, keeping room for steering lookahead.
    starts = [i for i,s in enumerate(centers) if s<=movement['start']-corner.REFERENCE_LOOKAHEAD_M and joinable[i]]
    ends = [i for i,s in enumerate(centers) if s>=movement['end']+corner.REFERENCE_LOOKAHEAD_M and joinable[i]]
    first,last = (starts[-1] if starts else 0),(ends[0] if ends else len(points)-1)
    points = points[first:last+1]
    centers = centers[first:last+1]
    anchors = [geometry.project(point,near)[0] for point,near in zip(points[[0,-1]],(centers[0],centers[-1]))]
    return dict(lane=movement['lanes'][0], lanes=movement['lanes'], points=points.tolist(),
        stations=np.r_[0,np.linalg.norm(np.diff(points,axis=0),axis=1).cumsum()].tolist(), anchors=anchors,
        max_footprint_excess_m=float(peak), search_nodes=search['nodes'], search_poses=len(search['path']),
        retained_poses=len(points), trim_indices=[first,last])


def compile_references(net, plan, cache):
    """Build checked turn references and record any unresolved geometry problems."""
    geometry = PlanGeometry(plan)
    checks, references, issues = [], [], []
    selected = []
    for movement in movements(net,plan,geometry):
        check = dict(lanes=movement['lanes'], incoming=movement['incoming'], outgoing=movement['outgoing'],
            start=movement['start'], end=movement['end'], **trigger(geometry,movement))
        checks.append(check)
        # Search nearby junctions together so the reference does not end inside the next bend.
        if selected and movement['start']-selected[-1]['end'] < 4*corner.turn_reference.LENGTH_M:
            selected[-1]['lanes'] += movement['lanes']
            selected[-1]['outgoing'] = movement['outgoing']
            selected[-1]['end'] = movement['end']
            selected[-1]['required'] |= check['required']
        else:
            selected.append(dict(movement,lanes=list(movement['lanes']),required=check['required']))
    for movement in selected:
        if not movement['required']:
            continue
        check = dict(lanes=movement['lanes'],start=movement['start'],end=movement['end'],kind='compiled_group')
        checks.append(check)
        lead = 2*corner.turn_reference.LENGTH_M
        limits = (max(0,movement['start']-lead),movement['start'],movement['end'],min(geometry.length,movement['end']+lead))
        shapes, widths = [], []
        for low,high in zip(limits[:-1],limits[1:]):
            stations = np.unique(np.r_[np.arange(low,high,1.0),geometry.stations[(geometry.stations>low)&(geometry.stations<high)],high])
            shapes.append(np.column_stack([np.interp(stations,geometry.stations,geometry.points[:,i]) for i in (0,1)]))
            widths.append(float(min(plan.segment_widths[geometry.segment(low):geometry.segment(high)+1])))
        movement['search_shapes'], movement['search_widths'] = shapes,widths
        # Reuse search results only when path shapes and widths match.
        key = hashlib.sha256(json.dumps([np.round(shape,9).tolist() for shape in shapes]+[widths]).encode()).hexdigest()
        if key not in cache:
            print('SEARCH', ' -> '.join(movement['lanes']), flush=True)
            cache[key] = search_reference(net, geometry, movement)
        try:
            result = cache[key]['search']
            if result is None:
                raise ValueError('bounded_search_unresolved')
            dense = validate(geometry,movement,dict(result,path=local_turn_search.dense_path(result['path'],0.01 if 'refinement' in result else 0.05)))
            reference = validate(geometry,movement,result)
            reference['dense_max_footprint_excess_m'] = dense['max_footprint_excess_m']
            reference['search_attempts'] = cache[key]['attempts']
            reference['refinement'] = result.get('refinement')
            reference['dense_validation_spacing_m'] = 0.01 if 'refinement' in result else 0.05
            if references and reference['anchors'][0] < references[-1]['anchors'][1]-1e-6:
                raise ValueError('adjacent_reference_intervals_overlap')
            references.append(reference)
            check['status'] = 'validated'
        except ValueError as exc:
            check['status'] = 'blocked'
            check['reason'] = str(exc)
            issues.append(dict(lanes=movement['lanes'],reason=str(exc),attempts=cache[key]['attempts']))
    return dict(rule_version=RULE_VERSION, fixed_edges=list(plan.edge_ids), fixed_lanes=list(plan.lane_ids),
        path_sha256=hashlib.sha256(np.asarray(plan.points,dtype='<f8').tobytes()).hexdigest(),
        length_m=plan.length_m, checks=checks, references=references, issues=issues,
        ready=not issues)


def search_reference(net, geometry, movement):
    """Try turn searches and path refinement until a candidate passes the checks."""
    attempts = []
    stages = [dict(weight=2, seconds=30), dict(weight=5, seconds=20),
              dict(weight=5, fine=True, seconds=180),
              dict(weight=5, guarded=True, max_states=30000, seconds=30),
              dict(weight=5, guarded=True, fine=True, max_states=30000, seconds=45)]
    for settings in stages:
        result = local_turn_search.search_turn(MovementNetwork(net,movement),movement['lanes'][0],
            incoming_id=movement['incoming'],outgoing_id=movement['outgoing'],**settings)
        attempt = dict(settings=result['search_settings'], nodes=result['nodes'], reason=result['stop_reason'])
        attempts.append(attempt)
        if not result['success']:
            continue
        for method in (None,refine_turn.refine_pose,refine_turn.refine_controls):
            candidate = result if method is None else method(result)
            try:
                if method is not None:
                    refine_turn.check_placement(candidate)
                spacing = 0.05 if method is None else 0.01
                validate(geometry,movement,dict(candidate,path=local_turn_search.dense_path(candidate['path'],spacing)))
                validate(geometry,movement,candidate)
                attempt['accepted_method'] = 'search' if method is None else method.__name__
                return dict(search=candidate,attempts=attempts)
            except ValueError as exc:
                attempt.setdefault('validation_failures',[]).append(dict(method='search' if method is None else method.__name__,reason=str(exc)))
    return dict(search=None,attempts=attempts)
