"""Which of the two maps to draw, and remembering that choice between runs.

The map is normally drawn by the GPU (deck.gl over WebGL 2). Many virtual machines have no
GPU the browser engine will use; there the page draws parcel tiles made in Python instead
(``tiles.py``). The page works out which it can do when it starts; this module holds what the
user chose in View > Map Renderer and what was learned the last time the GPU map was tried.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

AUTO = "auto"  # the GPU if the page finds one that works, else tiles
GPU = "gpu"  # WebGL whatever it runs on
TILES = "tiles"  # never WebGL
# WebGL on the CPU, through Windows' software Direct3D (WARP). Not offered in the menu: on a
# county of parcels it loses its graphics context on a recolor as often as not (the map then
# falls back to tiles anyway). It is here for trying on a machine where nothing else is known
# to work, and can only be asked for through the environment, since it needs engine flags.
SOFTWARE = "software"
CHOICES = (AUTO, GPU, TILES)  # what the menu offers and the settings file may hold

# Overrides the saved choice, for IT to set machine-wide: auto, gpu, tiles or software.
ENV = "LAND_PAINTER_MAP_RENDERER"
CHROMIUM_FLAGS_ENV = "QTWEBENGINE_CHROMIUM_FLAGS"
SOFTWARE_FLAGS = ("--use-angle=d3d11-warp", "--ignore-gpu-blocklist")


def settings_path() -> Path:
    base = os.environ.get("LOCALAPPDATA")
    return (Path(base) if base else Path.home() / ".local" / "share") / "LandPainter" / "map.json"


@dataclass
class MapSettings:
    renderer: str = AUTO
    # Why the GPU map did not come up the last time Automatic tried it ("" if it did, or was
    # never tried). While set, Automatic goes straight to tiles and skips the wait to find out
    # again; choosing a renderer in the menu clears it.
    gpu_failed: str = ""
    # While a neighborhood is selected, the others are drawn mostly grey (View > Fade Other
    # Neighborhoods), so that what is being edited, and any piece of it lying apart, stands out.
    fade_others: bool = True

    @classmethod
    def load(cls, path: Path | None = None) -> MapSettings:
        try:
            data = json.loads((path or settings_path()).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        if not isinstance(data, dict):
            data = {}
        renderer, failed, fade = data.get("renderer"), data.get("gpu_failed"), data.get("fade_others")
        return cls(renderer if renderer in CHOICES else AUTO, failed if isinstance(failed, str) else "",
                   fade if isinstance(fade, bool) else True)

    def save(self, path: Path | None = None) -> None:
        path = path or settings_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"renderer": self.renderer, "gpu_failed": self.gpu_failed,
                                        "fade_others": self.fade_others}), encoding="utf-8")
        except OSError:
            pass  # a choice that cannot be saved still holds for this run


def forced() -> str | None:
    """The renderer the environment insists on, if any."""
    value = os.environ.get(ENV, "").strip().lower()
    return value if value in (*CHOICES, SOFTWARE) else None


def chosen(settings: MapSettings | None = None) -> str:
    return forced() or (settings or MapSettings.load()).renderer


def page_mode(settings: MapSettings | None = None) -> tuple[str, str]:
    """What to ask the page for, and why if it is not simply the user's choice.

    The page knows three modes: ``auto`` (it decides), ``gpu`` and ``tiles``.
    """
    settings = settings or MapSettings.load()
    choice = chosen(settings)
    if choice == AUTO and settings.gpu_failed:
        return TILES, f"the GPU map did not start last time ({settings.gpu_failed})"
    if choice == SOFTWARE:
        return GPU, ""
    return choice, ""


def apply_startup_flags() -> None:
    """Add the engine flags the chosen renderer needs. Call before the QApplication exists."""
    if chosen() != SOFTWARE or sys.platform != "win32":
        return
    flags = os.environ.get(CHROMIUM_FLAGS_ENV, "").split()
    flags += [flag for flag in SOFTWARE_FLAGS if flag not in flags]
    os.environ[CHROMIUM_FLAGS_ENV] = " ".join(flags)


def remote_session() -> bool | None:
    """Whether this is a remote desktop session (None where that cannot be told)."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes

        return bool(ctypes.windll.user32.GetSystemMetrics(0x1000))  # SM_REMOTESESSION
    except (OSError, AttributeError):
        return None
