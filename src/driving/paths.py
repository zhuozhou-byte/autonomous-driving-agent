"""Project folders and data files, all relative to the project root."""

from driving._runtime import PROJECT_DIR

MODELS_DIR = PROJECT_DIR / 'models'
RESULTS_DIR = PROJECT_DIR / 'results'
OUTPUT_DIR = PROJECT_DIR / 'demo_outputs'

# SUMO road networks
SIGNAL_NET = PROJECT_DIR / 'sumo_signal.net.xml'    # four-arm signalised junction
SMALL_NET = PROJECT_DIR / 'sumo_small.net.xml'      # import test junction
CITY_NET = PROJECT_DIR / 'sumo_city.net.xml'        # route-training network
REGION_NET = PROJECT_DIR / 'sumo_region.net.xml'    # larger driving/evaluation network


def relative_to_project(path):
    """Return a project-relative POSIX path when possible, for result files."""
    path = path.resolve()
    return path.relative_to(PROJECT_DIR).as_posix() if path.is_relative_to(PROJECT_DIR) else path.as_posix()
