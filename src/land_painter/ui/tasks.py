"""Running slow work (file reads, geometry loading) off the UI thread."""

from __future__ import annotations

import contextlib
import gc
import threading
from collections.abc import Callable

from PySide6.QtCore import QEventLoop, QObject, Qt, Signal, Slot
from PySide6.QtWidgets import QProgressDialog, QWidget


class _Relay(QObject):
    finished = Signal(object, object)  # result, exception


class LatestOnly(QObject):
    """Runs work off the UI thread without blocking it, for a result that is only wanted if
    nothing newer has been asked for since: a figure for the selected neighborhood, when the
    selection may move on before it is ready.

    One piece of work runs at a time. Asking again while one runs replaces whatever was
    waiting behind it, so a burst of requests costs the one that is running and the last.
    ``done`` is called on the UI thread with the result, and only for the latest request.
    ``work`` must not touch state the UI thread changes: hand it what it needs.
    """

    _finished = Signal(int, object, object)  # token, result, exception

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._token = 0  # of the latest request; an older one's result is dropped
        self._waiting: tuple[int, Callable, Callable] | None = None
        self._running: dict[int, Callable] = {}  # token -> done, for the work on the thread
        self._finished.connect(self._on_finished, Qt.ConnectionType.QueuedConnection)

    @property
    def busy(self) -> bool:
        return bool(self._running) or self._waiting is not None

    def start(self, work: Callable[[], object], done: Callable[[object], None]) -> None:
        self._token += 1
        self._waiting = (self._token, work, done)
        self._next()

    def cancel(self) -> None:
        """Drop whatever is waiting, and the result of whatever is running."""
        self._token += 1
        self._waiting = None

    def _next(self) -> None:
        if self._running or self._waiting is None:
            return
        token, work, done = self._waiting
        self._waiting = None
        self._running[token] = done

        def target():
            try:
                outcome = (work(), None)
            except BaseException as exc:  # noqa: BLE001 - re-raised on the UI thread
                outcome = (None, exc)
            with contextlib.suppress(RuntimeError):  # the window (and this object with it) closed meanwhile
                self._finished.emit(token, *outcome)

        threading.Thread(target=target, daemon=True).start()

    @Slot(int, object, object)
    def _on_finished(self, token: int, result, error) -> None:
        done = self._running.pop(token)
        self._next()
        if error is not None:
            raise error
        if token == self._token:
            done(result)


def run_with_progress[T](parent: QWidget | None, label: str, work: Callable[[], T]) -> T:
    """Run ``work`` on a worker thread behind a modal busy dialog; return its result.

    Exceptions raised by ``work`` are re-raised here, on the UI thread.
    """
    dialog = QProgressDialog(label, None, 0, 0, parent)
    dialog.setWindowTitle("Land Painter")
    dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
    dialog.setMinimumDuration(300)
    dialog.setCancelButton(None)

    relay = _Relay()
    loop = QEventLoop()
    outcome: list = []

    def finished(result, error):
        outcome.extend([result, error])
        loop.quit()

    relay.finished.connect(finished, Qt.ConnectionType.QueuedConnection)

    def target():
        try:
            relay.finished.emit(work(), None)
        except BaseException as exc:  # noqa: BLE001 - re-raised on the UI thread
            relay.finished.emit(None, exc)

    # Free garbage now, on the UI thread: a closed dialog caught in a reference cycle would
    # otherwise be freed whenever the work's allocations set off a collection, possibly on the
    # worker thread or mid-way through the loop below, and deleting Qt widgets there crashes.
    gc.collect()
    threading.Thread(target=target, daemon=True).start()
    loop.exec()
    dialog.close()
    result, error = outcome
    if error is not None:
        raise error
    return result
