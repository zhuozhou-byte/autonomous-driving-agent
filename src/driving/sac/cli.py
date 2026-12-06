"""Command-line pieces shared by the route-driving stages."""

from datetime import datetime
import math
from pathlib import Path

from driving import paths, runinfo
from driving.evaluation import success_summary
from driving.sac import route_planner

SEED_LIMIT = 2**31 - 1


def add_endpoint_arguments(parser):
    """--pick, or a start and destination given by SUMO ID or map coordinates."""
    parser.add_argument("--pick", action="store_true", help="Click a start and destination on the map, then press Enter.")
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--start", help="Start edge or lane ID, at its upstream end.")
    start.add_argument("--from-xy", nargs=2, type=float, metavar=("X", "Y"), help="Start in SUMO map metres.")
    end = parser.add_mutually_exclusive_group()
    end.add_argument("--end", help="Destination edge or lane ID, at its downstream end.")
    end.add_argument("--to-xy", nargs=2, type=float, metavar=("X", "Y"), help="Destination in SUMO map metres.")


def add_training_arguments(parser, default_model, default_steps, *, train_flag="--train-from"):
    parser.add_argument("--model", type=Path, default=default_model, help="Checkpoint to drive with.")
    parser.add_argument(train_flag, type=Path, metavar="MODEL", help="Train, starting from this checkpoint.")
    parser.add_argument("--output", type=Path, help="Where to save the trained checkpoint.")
    parser.add_argument("--steps", type=int, default=default_steps, help="Online SAC steps for training.")
    parser.add_argument("--seed", type=int, default=42, help="Signal phases, traffic and spawn state for driving.")
    parser.add_argument("--render", action="store_true", help="Show the drive in MetaDrive.")


def has_endpoints(args):
    return any(value is not None for value in (args.start, args.from_xy, args.end, args.to_xy))


def choose_plan(parser, net, args, *, verbose=False):
    """The route from --pick or explicit endpoints; None if the map window was closed."""
    if args.pick or not has_endpoints(args):
        return route_planner.select_on_map(net)

    def endpoint(name, xy):
        if name is not None:
            return name, None
        if xy is None:
            parser.error("Supply both endpoints, or use --pick.")
        lane, offset, point = route_planner.snap_point(net, *xy)
        if verbose:
            print(f"Selected {lane} at ({point[0]:.2f}, {point[1]:.2f}), {math.dist(xy, point):.2f} m from input.")
        return lane, offset

    try:
        origin, begin = endpoint(args.start, args.from_xy)
        goal, finish = endpoint(args.end, args.to_xy)
        return route_planner.plan_route(net, origin, goal, start_offset=begin, end_offset=finish)
    except ValueError as exc:
        parser.error(str(exc))


def add_batch_arguments(parser):
    """--random --episodes N: drive N random routes and report the success rate."""
    parser.add_argument("--random", action="store_true",
                        help="Drive random connected routes (one per seed) and report the success rate.")
    parser.add_argument("--episodes", type=int, default=1, help="Number of random trips (with --random).")
    parser.add_argument("--route-length", type=float, nargs=2, metavar=("MIN", "MAX"),
                        default=route_planner.RANDOM_ROUTE_LENGTH_M, help="Random route length range in metres.")


def check_batch_arguments(parser, args):
    if args.episodes < 1 or not 0 <= args.seed <= SEED_LIMIT - args.episodes:
        parser.error("Choose a positive episode count and seeds within the simulator range.")
    if args.episodes > 1 and not args.random:
        parser.error("Use --random for multiple trips.")
    if args.random and (args.pick or has_endpoints(args)):
        parser.error("Choose --random or endpoints, not both.")
    if not 0 < args.route_length[0] <= args.route_length[1]:
        parser.error("--route-length needs 0 < MIN <= MAX.")


def drive_random_routes(env, net, model, drive, args):
    """``drive(env, plan, model, seed, render) -> bool`` on one random route per seed."""
    endpoints = route_planner.list_endpoints(net)
    passed = 0
    for seed in range(args.seed, args.seed + args.episodes):
        plan = route_planner.evaluation_route(net, seed, endpoints, tuple(args.route_length))
        print(f"\nSeed {seed}: {plan.lane_ids[0]} -> {plan.lane_ids[-1]}, {plan.length_m:.0f} m, "
              f"{len(plan.signals)} signals", flush=True)
        passed += bool(drive(env, plan, model, seed, args.render))
    print("\n" + success_summary(passed, args.episodes, "Successful trips"), flush=True)
    return passed


def _non_negative_int(text):
    value = int(text)
    if value < 0:
        raise ValueError(text)
    return value


def add_run_options(parser):
    """Optional training outputs: an imitation-only snapshot and periodic checkpoints."""
    parser.add_argument("--save-bc", type=Path, metavar="PATH",
                        help="Also save the imitation-only policy (before online SAC), for a BC-vs-SAC ablation.")
    parser.add_argument("--checkpoint-every", type=_non_negative_int, default=0, metavar="STEPS",
                        help="Save a checkpoint every STEPS online SAC steps (default: never).")


def run_options(parser, args, stage):
    """RunOptions from --save-bc and --checkpoint-every; checkpoints go to demo_outputs/checkpoints/STAGE/."""
    folder = paths.OUTPUT_DIR / "checkpoints" / stage / datetime.now().strftime("%Y%m%d_%H%M%S")
    return runinfo.RunOptions(bc_snapshot=args.save_bc, checkpoint_every=args.checkpoint_every, checkpoint_dir=folder)


def save_model(model, path, *modules):
    runinfo.save_model(model, path, *modules)
