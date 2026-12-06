"""Run PPO evaluation: python src/run.py ppo-traffic [--train] [--resume]."""

import importlib
import sys

from driving import _runtime

COMMANDS = {
    'ppo-traffic': ('driving.ppo.traffic_speed', 'PPO pedals and steering with traffic and signals'),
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
    _runtime.ensure_simulator()
    module = importlib.import_module(COMMANDS[name][0])
    sys.argv = [f'{sys.argv[0]} {name}', *sys.argv[2:]]
    result = module.main()
    return result if isinstance(result, int) else 0


if __name__ == '__main__':
    sys.exit(main())
