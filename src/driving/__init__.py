"""ELG 5255 project: learned driving policies in MetaDrive with SUMO road networks.

Run commands through ``src/run.py`` (see the README). Importing this package keeps the local
MetaDrive checkout from shadowing the installed simulator and keeps old checkpoint module
names (``train_sac_route`` and so on) loadable.
"""

from driving import _runtime

_runtime.hide_metadrive_checkout()
_runtime.install_legacy_aliases()
