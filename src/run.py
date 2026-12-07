"""Run PPO: python src/run.py ppo-sumo [options]. Use --list for commands."""

import importlib
import sys

from driving import _runtime

COMMANDS = {
    'ppo-sumo': ('driving.ppo.sumo_eval', 'Evaluate the latest PPO on eight SUMO maps'),
    'ppo-sumo-train': ('driving.ppo.train_sumo_steering', 'Warm-start and train PPO steering'),
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ('-h', '--help', '--list'):
        print(__doc__)
        for name, (_, description) in COMMANDS.items():
            print(f'  {name}: {description}')
        return 0
    name = sys.argv[1]
    if name not in COMMANDS:
        print(f'Unknown command: {name}. Use --list.', file=sys.stderr)
        return 2
    _runtime.ensure_simulator(('torch', 'stable_baselines3', 'metadrive'))
    module = importlib.import_module(COMMANDS[name][0])
    sys.argv = [f'{sys.argv[0]} {name}', *sys.argv[2:]]
    result = module.main()
    return result if isinstance(result, int) else 0


if __name__ == '__main__':
    sys.exit(main())
