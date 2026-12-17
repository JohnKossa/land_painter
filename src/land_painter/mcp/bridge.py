"""Run a callable on the Qt (UI) thread from another thread, and hand back its result.

All session state lives on the UI thread and none of it is thread-safe, so the server thread
never touches it: every tool call is posted here and the server thread waits for the answer.
Calls run one at a time, in the order they arrive, between the UI's own events (including
inside a modal dialog's event loop).
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future

from PySide6.QtCore import QObject, Qt, QThread, Signal, Slot

from .server import ToolError

CALL_TIMEOUT = 120.0  # seconds to wait for the UI thread before giving up on a call


class Bridge(QObject):
    """Create on the UI thread. ``call`` may then be used from any thread."""

    _posted = Signal(object)

    def __init__(self, parent: QObject | None = None, timeout: float = CALL_TIMEOUT):
        super().__init__(parent)
        self.timeout = timeout
        self._posted.connect(self._run, Qt.ConnectionType.QueuedConnection)

    def call[T](self, work: Callable[[], T]) -> T:
        """Run ``work`` on this object's thread and return its result (or raise what it raised)."""
        if QThread.currentThread() is self.thread():
            return work()
        future: Future = Future()
        self._posted.emit((work, future))
        try:
            return future.result(self.timeout)
        except TimeoutError:
            future.cancel()  # if it hasn't started, it never will
            raise ToolError(f"Land Painter did not answer within {self.timeout:g} seconds: it is busy, or waiting "
                            "on the user. Try again shortly.") from None

    @Slot(object)
    def _run(self, job) -> None:
        work, future = job
        if not future.set_running_or_notify_cancel():
            return  # the caller gave up waiting
        try:
            future.set_result(work())
        except BaseException as exc:  # noqa: BLE001 - re-raised in the calling thread
            future.set_exception(exc)
