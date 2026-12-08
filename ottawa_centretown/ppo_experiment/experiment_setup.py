"""Load PPO experiment settings, routes and models, and check environment setup."""
import argparse
import ast
import hashlib
import json
import numpy as np
import ppo_env as env

HERE = env.HERE
SCENARIOS = tuple(f'{group}_{traffic}' for group in ('short', 'medium', 'long') for traffic in ('none', 'mixed'))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_scenario(name):
    """Check experiment inputs and select routes with their assigned seeds."""
    require(name in SCENARIOS, f'Unknown scenario: {name}')
    common = read_json(HERE/'configs/common.json')
    scenario = read_json(HERE/'configs'/f'{name}.json')
    data = read_json(HERE/common['routes_file'])
    bundle = read_json(HERE/common['references_file'])
    require((HERE/common['map_file']).resolve() == env.MAP.resolve(), 'Unexpected map path.')
    require(scenario['scenario_name'] == name == f"{scenario['route_group']}_{scenario['traffic']}", 'Scenario name mismatch.')
    require(scenario['density'] == 'moderate' and scenario['seed_base'] == 61001, 'Unexpected traffic density or seed base.')
    require(scenario['routes_file'] == common['routes_file'], 'Scenario uses a different route file.')
    require(common['scenario'] == data['scenario'], 'Road-rule scenario mismatch.')
    require(common['routes_per_group'] == 50, 'Expected 50 routes per group.')
    require(env.digest(env.MAP) == data['map_sha256'] == bundle['map_sha256'], 'Map hash mismatch.')
    require(env.digest(HERE/common['routes_file']) == bundle['routes_sha256'], 'Fixed routes changed.')
    require(env.digest(HERE/common['references_file']) == common['references_sha256'], 'Frozen reference bundle changed.')
    from geometric_reference import RULE_VERSION
    require(bundle['route_set'] == 'test' and bundle['rule_version'] == RULE_VERSION, 'Reference version mismatch.')
    routes = data['routes']
    require(len(routes) == len(bundle['routes']) == 150, 'Expected 150 routes and references.')
    ids = [r['route_id'] for r in routes]
    require(len(set(ids)) == 150 and ids == [r['route_id'] for r in bundle['routes']], 'Route IDs or order changed.')
    references = dict(zip(ids, bundle['routes']))
    for route in routes:
        ref = references[route['route_id']]
        require(ref['ready'] and not ref['issues'], f"Blocked reference: {route['route_id']}")
        require(ref['fixed_edges'] == route['edges'] and ref['fixed_lanes'] == route['lane_ids'], 'Fixed path mismatch.')
        require(abs(ref['length_m']-route['length_m']) < 1e-6, 'Route length mismatch.')
    for group, (lower, upper) in common['length_groups_m'].items():
        items = [r for r in routes if r['group'] == group]
        require(len(items) == 50 and all(lower <= r['length_m'] < upper for r in items), f'Invalid group: {group}')
    require(set(common['length_groups_m']) == {'short', 'medium', 'long'}, 'Unexpected length groups.')
    for role, path in common['models'].items():
        require(env.digest(HERE/path) == common['model_sha256'][role], f'{role} checkpoint changed.')
    require(set(common['models']) == {'steering', 'speed'}, 'Expected the two validated PPO controllers.')
    selected = [(r, scenario['seed_base']+i) for i, r in enumerate(routes) if r['group'] == scenario['route_group']]
    return common, scenario, selected, references


def select_route(name, route_id):
    common, scenario, selected, refs = load_scenario(name)
    matches = [(r, seed) for r, seed in selected if r['route_id'] == route_id]
    require(len(matches) == 1, f'{route_id} does not belong to {name}.')
    route, seed = matches[0]
    return common, scenario, route, seed, refs[route_id]


def make_plan(route, reference):
    """Build the lane path and check it against the saved reference."""
    net = env.route_planner.read_network(env.MAP)
    plan = env.plan_saved_route(net, route['edges'], route.get('start_offset_m', 5))
    require(list(plan.edge_ids) == reference['fixed_edges'] and list(plan.lane_ids) == reference['fixed_lanes'], 'Planner changed the fixed route.')
    require(hashlib.sha256(np.asarray(plan.points, dtype='<f8').tobytes()).hexdigest() == reference['path_sha256'], 'Base path geometry changed.')
    require(len(plan.signals) == route['signal_links'] and len(plan.lane_changes) == route['lane_changes'], 'Signal or lane-change count mismatch.')
    return plan


def load_models(common):
    """Load the speed and steering models with the validated settings."""
    env.native.torch.set_num_threads(1)
    env.native.route.DRIVE_DT_S = env.native.DT
    env.native.route.SPAWN_SPEED_MPS = (0, 20/3.6)
    env.native.route.MAX_SPAWN_LATERAL_M = 0
    speed = env.native.PPO.load((HERE/common['models']['speed']).resolve(), device='cpu')
    steering = env.native.PPO.load((HERE/common['models']['steering']).resolve(), device='cpu')
    return speed, steering


def provenance(common, scenario):
    """Record experiment settings and file hashes to identify the run."""
    files = [p for p in HERE.glob('*.py') if not p.name.startswith('test_')]
    files += sorted((env.PROJECT/'src/driving').rglob('*.py'))
    sources = {str(p.relative_to(env.PROJECT)): hashlib.sha256(ast.dump(ast.parse(p.read_text(encoding='utf-8-sig'))).encode()).hexdigest() for p in files}
    return dict(common=common, scenario=scenario, map_sha256=env.digest(env.MAP), routes_sha256=env.digest(HERE/common['routes_file']),
                references_sha256=env.digest(HERE/common['references_file']), model_sha256=common['model_sha256'], code_ast_sha256=sources)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list-scenarios', action='store_true')
    parser.add_argument('--scenario', choices=SCENARIOS)
    parser.add_argument('--route')
    args = parser.parse_args()
    if args.list_scenarios:
        for name in SCENARIOS:
            _, _, selected, _ = load_scenario(name)
            print(f'{name}: {len(selected)} routes | seeds {selected[0][1]}-{selected[-1][1]}')
        print('Configuration checks passed. No environment created.')
        return
    if not args.scenario or not args.route:
        parser.error('Provide --list-scenarios or both --scenario and --route.')
    common, scenario, route, seed, ref = select_route(args.scenario, args.route)
    plan = make_plan(route, ref)
    speed, steering = load_models(common)
    physical = env.OttawaPhysicalEnv(env.MAP, scenario['traffic'])
    physical.compiled_reference = ref
    controller = None
    try:
        translated = env.plan_saved_route(physical.net, route['edges'])
        np.testing.assert_allclose(translated.points, plan.points+physical.map_translation, rtol=0, atol=1e-6)
        simulation = env.AuditedSimulation(physical, translated)
        controller = env.native.ppo.TrafficEnv(steering, simulation=simulation, steering_observer=env.native.corner.observe, speed_limiter=env.native.corner.curve_speed)
        observation, _ = controller.reset(seed=seed)
        require(speed.observation_space.contains(observation), 'Invalid speed observation.')
        require(steering.observation_space.contains(env.native.corner.observe(controller)), 'Invalid steering observation.')
        print(f'Scenario: {args.scenario} | Route: {args.route} | Seed: {seed}')
        print(f'Path: {plan.length_m:.2f} m | Signals: {len(plan.signals)} | Lane changes: {len(plan.lane_changes)}')
        print(f'Background vehicles after reset: {len(physical.population.active)}')
        print('Reset check passed. No driving steps, policy inference or result files.')
    finally:
        controller.close() if controller is not None else physical.close()


if __name__ == '__main__':
    main()
