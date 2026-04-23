"""Persistent user preferences for medlp.

External-tool paths (``--tango-path``, ``--moe-path``, etc.) provided on the
CLI are saved to a JSON file at ``$XDG_CONFIG_HOME/medlp/prefs.json``
(defaults to ``~/.config/medlp/prefs.json``).  On subsequent runs they are
loaded automatically so the user does not need to re-specify them.

Priority order (highest → lowest):
  1. Explicit CLI flag
  2. Environment variable  (``TANGO_PATH``, ``MOE_PATH``, …)
  3. Saved preferences     (this module)
  4. ``shutil.which()``    auto-detection from ``$PATH``
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Keys that are persisted
PERSISTED_KEYS = ("moe_path", "tango_path", "tango_options", "netmhcii_path")

_XDG_CONFIG_HOME = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
PREFS_PATH = _XDG_CONFIG_HOME / "medlp" / "prefs.json"


def load_prefs() -> dict[str, str]:
    """Return the saved preferences dict (empty dict if none saved yet)."""
    if not PREFS_PATH.is_file():
        return {}
    try:
        with PREFS_PATH.open() as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            return {}
        return {k: v for k, v in data.items() if isinstance(v, str)}
    except Exception as exc:
        logger.warning("Could not read prefs from %s: %s", PREFS_PATH, exc)
        return {}


def save_prefs(updates: dict[str, Any]) -> None:
    """Merge *updates* into the saved preferences, writing only non-None values.

    Only keys listed in :data:`PERSISTED_KEYS` are accepted.
    """
    filtered = {k: str(v) for k, v in updates.items() if k in PERSISTED_KEYS and v is not None}
    if not filtered:
        return

    existing = load_prefs()
    existing.update(filtered)

    try:
        PREFS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with PREFS_PATH.open("w") as fh:
            json.dump(existing, fh, indent=2)
        logger.debug("Saved prefs to %s: %s", PREFS_PATH, list(filtered.keys()))
    except Exception as exc:
        logger.warning("Could not save prefs to %s: %s", PREFS_PATH, exc)


def clear_prefs() -> None:
    """Delete the saved preferences file."""
    if PREFS_PATH.is_file():
        PREFS_PATH.unlink()
