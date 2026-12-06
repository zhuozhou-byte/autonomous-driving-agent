"""Record how a checkpoint was produced, inside the checkpoint itself."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import platform
import sys

from driving._runtime import PROJECT_DIR


def git_commit():
    """Current commit of the project repository, read without calling git; None if unknown."""
    git = PROJECT_DIR / ".git"
    try:
        head = (git / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref: "):
            return head
        ref = head[5:]
        loose = git / ref
        if loose.is_file():
            return loose.read_text(encoding="utf-8").strip()
        for line in (git / "packed-refs").read_text(encoding="utf-8").splitlines():
            if line.endswith(" " + ref):
                return line.split()[0]
    except OSError:
        pass
    return None


def _plain(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return repr(value)


def describe_run(*modules):
    """Command line, environment, commit and all UPPER_CASE settings of the given modules."""
    settings = {}
    for module in modules:
        settings[module.__name__] = {name: _plain(value) for name, value in vars(module).items()
                                     if name.isupper() and not name.startswith("_")}
    return dict(command=" ".join(sys.argv), saved_at=datetime.now().isoformat(timespec="seconds"),
                git_commit=git_commit(), python=platform.python_version(), settings=settings)


def save_model(model, path, *modules):
    """Save a checkpoint with its training history: one ``describe_run`` entry per training run."""
    model.run_history = [*getattr(model, "run_history", []), describe_run(*modules)]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)
    print(f"Saved {path}", flush=True)


@dataclass
class RunOptions:
    """Optional outputs of a training run; the defaults change nothing."""
    bc_snapshot: Path | None = None     # save the imitation-only policy before online SAC
    checkpoint_every: int = 0           # save the model every N online steps (0 = never)
    checkpoint_dir: Path | None = None
