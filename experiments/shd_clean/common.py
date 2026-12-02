"""Provenance helpers shared by the clean-protocol drivers."""

from __future__ import annotations

import datetime as _dt
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]


def git_state() -> Dict[str, object]:
    def _run(args: List[str]) -> str:
        try:
            return subprocess.check_output(["git", *args], cwd=REPO_ROOT, stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            return ""
    commit = _run(["rev-parse", "HEAD"])
    if not commit and os.environ.get("ESFA_GIT_COMMIT"):
        # cloud runs ship `git archive HEAD` (no .git); the entry script reads the
        # commit id from the archive's pax header and exports it
        return {"commit": os.environ["ESFA_GIT_COMMIT"], "branch": os.environ.get("ESFA_GIT_BRANCH", ""),
                "tracked_files_dirty": False, "source": "git archive pax header"}
    status = _run(["status", "--porcelain", "--untracked-files=no"])
    return {"commit": commit, "branch": _run(["rev-parse", "--abbrev-ref", "HEAD"]),
            "tracked_files_dirty": bool(status)}


def environment() -> Dict[str, object]:
    import numpy as np
    import torch

    env: Dict[str, object] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor(),
    }
    try:
        import h5py
        env["h5py"] = h5py.__version__
    except Exception:
        pass
    return env


def sanitized_command(argv: List[str], placeholders: Dict[str, Optional[str]]) -> str:
    """Return the command line with local absolute paths replaced by names."""
    out = []
    reps = {str(Path(v).resolve()): k for k, v in placeholders.items() if v}
    reps.update({v: k for k, v in placeholders.items() if v})
    for a in argv:
        b = a
        for path, name in sorted(reps.items(), key=lambda kv: -len(kv[0])):
            if path and path in b:
                b = b.replace(path, name)
        try:
            p = Path(b)
            if p.is_absolute():
                try:
                    b = str(p.resolve().relative_to(REPO_ROOT)).replace("\\", "/")
                except ValueError:
                    b = "<ABS>/" + p.name
        except (OSError, ValueError):
            pass
        out.append(b)
    script = Path(out[0])
    try:
        out[0] = str(script.resolve().relative_to(REPO_ROOT)).replace("\\", "/")
    except (ValueError, OSError):
        out[0] = script.name
    return "python " + " ".join(out)


def now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _no_nan(o):
    """NaN is not valid JSON; runs without a validation set record None."""
    if isinstance(o, float) and o != o:
        return None
    if isinstance(o, dict):
        return {k: _no_nan(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_no_nan(v) for v in o]
    return o


def write_json(path: Path, obj: Dict[str, object]) -> None:
    obj = _no_nan(obj)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)
