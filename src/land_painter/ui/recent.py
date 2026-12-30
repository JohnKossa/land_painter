"""What the app remembers of earlier runs: the session files last used, and the folders file
dialogs were last in. Kept per computer, as the section and map settings are.

Only what is needed to list a session is stored; nothing in a session file is read for it.
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

LIMIT = 10  # sessions listed
WAIT = 0.4  # s, for all the files together to say whether they are there

SESSIONS, DATA, EXPORTS = "sessions", "data", "exports"  # what a remembered folder is for


@dataclass(frozen=True)
class RecentSession:
    path: str
    opened: str  # ISO date and time, local
    parcels: int

    @property
    def name(self) -> str:
        return Path(self.path).stem

    @property
    def folder(self) -> str:
        return str(Path(self.path).parent)


def settings_path() -> Path:
    base = os.environ.get("LOCALAPPDATA")
    return (Path(base) if base else Path.home() / ".local" / "share") / "LandPainter" / "recent.json"


def _read() -> dict:
    try:
        data = json.loads(settings_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write(**changes) -> None:
    path = settings_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**_read(), **changes}), encoding="utf-8")
    except OSError:
        pass  # not being able to remember must not get in the way of the work


# --- Sessions ----------------------------------------------------------------------------------


def load() -> list[RecentSession]:
    """The sessions last used, latest first."""
    found = []
    listed = _read().get("sessions")
    for entry in listed if isinstance(listed, list) else []:
        try:
            session = RecentSession(str(entry["path"]), str(entry["opened"]), int(entry["parcels"]))
            datetime.fromisoformat(session.opened)
        except (KeyError, TypeError, ValueError):
            continue
        found.append(session)
    return found[:LIMIT]


def _same(a: str | Path, b: str | Path) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def _save(sessions: list[RecentSession]) -> None:
    _write(sessions=[asdict(s) for s in sessions[:LIMIT]])


def add(path: str | Path, parcels: int) -> None:
    """Put a session file that was just opened or saved first, and remember its folder."""
    path = os.path.abspath(path)
    now = datetime.now().isoformat(timespec="seconds")
    _save([RecentSession(path, now, int(parcels)), *others(path)])
    remember_folder(SESSIONS, path)


def others(path: str | Path | None) -> list[RecentSession]:
    """The recent sessions but the one at ``path``."""
    return [s for s in load() if path is None or not _same(s.path, path)]


def remove(path: str | Path) -> None:
    """Take a session off the list. The file is left alone."""
    _save(others(path))


def clear() -> None:
    _save([])


def missing(sessions: list[RecentSession], wait: float = WAIT) -> set[str]:
    """The paths among these where there is no file. A drive that is slow to answer (a network
    share that is away can take many seconds) isn't waited for: its files count as there."""
    gone: set[str] = set()

    def look(path: str) -> None:
        if not os.path.exists(path):
            gone.add(path)

    threads = [threading.Thread(target=look, args=(s.path,), daemon=True) for s in sessions]
    for thread in threads:
        thread.start()
    until = time.monotonic() + wait
    for thread in threads:
        thread.join(max(0.0, until - time.monotonic()))
    return set(gone)


def when_text(opened: str, now: datetime | None = None) -> str:
    """When a session was last opened, as people say it: the time only for today's."""
    then, now = datetime.fromisoformat(opened), now or datetime.now()
    days = (now.date() - then.date()).days
    if days == 0:
        return f"Today {then.hour % 12 or 12}:{then:%M} {'AM' if then.hour < 12 else 'PM'}"
    if days == 1:
        return "Yesterday"
    return f"{then:%b} {then.day}" + ("" if then.year == now.year else f", {then.year}")


# --- Folders -------------------------------------------------------------------------------------


def folder(kind: str) -> str:
    """The folder a file dialog for ``kind`` was last in; empty (the system's choice) if none or gone."""
    folders = _read().get("folders")
    path = folders.get(kind) if isinstance(folders, dict) else None
    return path if isinstance(path, str) and os.path.isdir(path) else ""


def remember_folder(kind: str, chosen: str | Path) -> None:
    """Remember the folder of a file chosen in a dialog."""
    folders = _read().get("folders")
    _write(folders={**(folders if isinstance(folders, dict) else {}),
                    kind: os.path.dirname(os.path.abspath(chosen))})
