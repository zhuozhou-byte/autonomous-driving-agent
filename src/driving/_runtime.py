"""Interpreter and import-path setup shared by every entry point.

Two problems used to be solved separately at the top of each script:

1. The project folder contains a MetaDrive source checkout called ``metadrive/``. When the
   project folder is on ``sys.path`` (PyCharm adds it by default), Python imports that folder
   instead of the installed simulator.
2. MetaDrive lives in a dedicated conda environment, so a script started with another
   interpreter had to re-launch itself with that environment's Python.

Both are handled once here.
"""

import importlib
import importlib.abc
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

PROJECT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_METADRIVE_PYTHON = Path(r'D:\conda-envs\metadrive\python.exe')

# Old top-level script names -> new modules. Older checkpoints pickled classes such as
# ``train_sac_route.RoutePolicy`` by module name, so these names must stay importable.
LEGACY_MODULES = {
    'train_sac': 'driving.sac.stage_one',
    'train_sac_signals': 'driving.sac.signals',
    'train_sac_follow': 'driving.sac.follow',
    'train_sac_route': 'driving.sac.route',
    'train_sac_route_traffic': 'driving.sac.route_traffic',
    'train_sac_city_traffic': 'driving.sac.city_traffic',
    'train_sac_dense_traffic': 'driving.sac.dense_traffic',
    'train_ppo': 'driving.ppo.curve',
    'train_intersection_ppo': 'driving.ppo.intersection',
    'train_stop_restart_ppo': 'driving.ppo.stop_restart',
}


def _same_path(entry, folder):
    try:
        return Path(entry or '.').resolve() == folder
    except OSError:
        return False


def hide_metadrive_checkout():
    """Keep the project folder off sys.path so ``import metadrive`` finds the installed package."""
    sys.path[:] = [entry for entry in sys.path if not _same_path(entry, PROJECT_DIR)]


class _LegacyAliasFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Import ``train_sac_route`` and friends as aliases of their new modules."""

    def find_spec(self, name, path=None, target=None):
        if name in LEGACY_MODULES:
            return importlib.util.spec_from_loader(name, self)
        return None

    def create_module(self, spec):
        module = importlib.import_module(LEGACY_MODULES[spec.name])
        sys.modules[spec.name] = module
        return module

    def exec_module(self, module):
        pass


def install_legacy_aliases():
    if not any(isinstance(finder, _LegacyAliasFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _LegacyAliasFinder())


def metadrive_python():
    return Path(os.environ.get('METADRIVE_PYTHON', DEFAULT_METADRIVE_PYTHON))


def ensure_simulator(modules=('metadrive', 'stable_baselines3')):
    """Re-run this command with the MetaDrive interpreter if the simulator is missing here."""
    try:
        for name in modules:
            importlib.import_module(name)
    except ImportError as error:
        python = metadrive_python()
        if python.is_file() and python.resolve() != Path(sys.executable).resolve():
            print(f'Using the MetaDrive environment: {python}', flush=True)
            try:
                raise SystemExit(subprocess.call([str(python), '-B', *sys.orig_argv[1:]]))
            except KeyboardInterrupt:
                raise SystemExit(130) from None
        raise SystemExit(
            f'Could not import {error.name or "a simulator package"} ({error}).\n'
            'Select the Python environment where MetaDrive is installed, or set METADRIVE_PYTHON '
            'to that interpreter.'
        ) from error
