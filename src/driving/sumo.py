"""Small wrappers around libsumo used by the SUMO-backed environments."""

import libsumo


def start(net_file, step_length):
    """Start a headless SUMO simulation of a road network."""
    if libsumo.isLoaded():
        raise RuntimeError('Close the active SUMO simulation before opening another.')
    libsumo.start(['sumo', '--net-file', str(net_file), '--step-length', str(step_length),
                   '--no-step-log', 'true', '--duration-log.disable', 'true'])


def light_state(tls_id, link_index):
    """Lower-case SUMO signal state of one controlled link: 'r', 'u', 'y', 'g', ..."""
    return libsumo.trafficlight.getRedYellowGreenState(tls_id)[link_index].lower()
