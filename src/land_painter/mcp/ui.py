"""The app side of the MCP server: the Tools → AI Model Connections submenu, the server's
lifecycle, connection details and the activity log.

One ``Connections`` object serves the whole application, not a window: a session can be
replaced mid-run (New, Open, Data Sources each build a new window), so every tool call looks up
the current window. The rest of the app touches this package at one point only:
``MainWindow`` calls ``install`` when the package is present.

The server is off until the user turns it on from the menu, each time the app runs. Nothing
else starts it: no launch flag, no environment variable, no saved setting. What is saved (in
``%LOCALAPPDATA%\\LandPainter\\mcp.json``) is the port and the token, so a client is configured
once, that the use-at-your-own-risk notice has been read, and the last session id given out.
"""

from __future__ import annotations

import datetime
import json
import os
import secrets
from collections import deque
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QAction, QActionGroup, QGuiApplication
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from ..ui.colors import AMBER, themed
from .bridge import Bridge
from .server import McpServer, ToolError
from .tools import FULL, INSTRUCTIONS, READ_ONLY, Context, mcp_tools

DEFAULT_PORT = 47800
PORT_ATTEMPTS = 20  # ports tried, counting up from the configured one, when it is taken
ACTIVITY_KEPT = 1000
SERVER_NAME = "land-painter"
ACCESS_LABELS = {READ_ONLY: "Read-only", FULL: "Full"}
ACCESS_MENU = {READ_ONLY: "&Read-only: the model can read and preview",
               FULL: "&Full: the model can also apply land tables"}

NOTICE = (
    "<p><b>Use at your own risk.</b></p>"
    "<p>This lets an AI model you connect read this session: neighborhoods, land tables, sales, parcel "
    "attributes and the metrics you see. Land Painter makes no promise about what a connected model does with "
    "that data, or about the quality of what it tells you.</p>"
    "<p><b>The data goes wherever your AI client sends it.</b> Land Painter itself stays offline, but whatever a "
    "model reads is sent to that model: nowhere beyond the office with an in-house model, to its provider with a "
    "cloud one. That includes parcel and sales data and the full paths of your input files. An in-house model is "
    "recommended. The choice, and what follows from it, is yours.</p>"
    "<p>Access starts <b>read-only</b>: a model can read and run what-if previews, and cannot change the "
    "session. You can let it apply land tables by setting Access to Full in this menu; that lasts only for the "
    "session you have open, and every change it makes is undoable. "
    "Connections are accepted from this computer only, need the token shown under Connection details, and are "
    "off again the next time Land Painter starts.</p>"
    "<p>Allow connections?</p>")


def config_path() -> Path:
    base = os.environ.get("LOCALAPPDATA")
    return (Path(base) if base else Path.home() / ".local" / "share") / "LandPainter" / "mcp.json"


@dataclass
class Settings:
    """What persists between runs: where to listen and the client's credentials. Never whether
    the server is on, and never an access level."""
    port: int = DEFAULT_PORT
    token: str = ""
    notice_read: bool = False
    last_session: int = 0  # the last session id given to a model (see ``Connections.context``)

    @classmethod
    def load(cls, path: Path) -> Settings:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        if not isinstance(data, dict):
            data = {}
        port, token = data.get("port"), data.get("token")
        settings = cls(port if isinstance(port, int) and 1024 <= port <= 65535 else DEFAULT_PORT,
                       token if isinstance(token, str) and len(token) >= 16 else "",
                       data.get("notice_read") is True, cls.session_counter(data))
        if not settings.token:
            settings.token = secrets.token_urlsafe(32)
            settings.save(path)
        return settings

    @staticmethod
    def session_counter(data) -> int:
        value = data.get("last_session") if isinstance(data, dict) else None
        return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0

    def save(self, path: Path) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"port": self.port, "token": self.token, "notice_read": self.notice_read,
                                        "last_session": self.last_session}, indent=2), encoding="utf-8")
        except OSError:
            pass  # not fatal: the token then lasts for this run only


@dataclass(frozen=True)
class Call:
    """One tool call, for the activity log."""
    time: datetime.datetime
    tool: str
    arguments: dict
    error: str | None


def _version() -> str:
    try:
        return metadata.version("land-painter")
    except metadata.PackageNotFoundError:
        return "0"


class Connections(QObject):
    """The server and its state. Lives on the UI thread; ``changed`` and ``called`` may be
    emitted from the server thread (Qt queues them to the UI)."""

    changed = Signal()  # the server started or stopped
    called = Signal()  # a tool call was logged

    def __init__(self, path: Path | None = None, parent: QObject | None = None):
        super().__init__(parent)
        self.path = path or config_path()
        self._settings: Settings | None = None  # read on first use, so opening a window touches no file
        self.access = READ_ONLY  # never saved: every fresh session starts here (see ``set_access``)
        self.activity: deque[Call] = deque(maxlen=ACTIVITY_KEPT)
        self.bridge = Bridge(self)
        self.server: McpServer | None = None
        # The revision a model sees must keep rising across session replacements, so each
        # session's own counter is offset by everything counted before it.
        self._revision_offset = 0
        self._revision_session = None
        self._revision_seen = 0
        self._session_id = 0  # of ``_revision_session``; see ``_next_session_id``

    @property
    def settings(self) -> Settings:
        if self._settings is None:
            self._settings = Settings.load(self.path)
        return self._settings

    # --- Lifecycle -----------------------------------------------------------------------------

    @property
    def running(self) -> bool:
        return self.server is not None

    @property
    def url(self) -> str | None:
        return self.server.url if self.server is not None else None

    def start(self) -> None:
        """Start listening on the configured port, or the next free one. Raises OSError if none is."""
        if self.server is not None:
            return
        server = McpServer(mcp_tools(self.context), self.settings.token, name=SERVER_NAME, version=_version(),
                           instructions=INSTRUCTIONS, run=self.bridge.call, log=self._log)
        error: OSError | None = None
        for port in range(self.settings.port, self.settings.port + PORT_ATTEMPTS):
            try:
                server.start(port)
                break
            except OSError as exc:  # taken, e.g. by a second Land Painter
                error = exc
        else:
            raise OSError(f"No free port from {self.settings.port} to {self.settings.port + PORT_ATTEMPTS - 1}: "
                          f"{error}")
        self.server = server
        self.changed.emit()

    def stop(self) -> None:
        if self.server is None:
            return
        server, self.server = self.server, None
        server.stop()
        self.changed.emit()

    def set_access(self, access: str) -> None:
        """Read-only or Full. Takes effect on the next tool call. Never saved: ``install`` puts
        it back to Read-only for every new window, which is every session created or opened
        (including the reload after a Data Sources change), so a model never finds itself with
        write access to a session nobody granted it for."""
        if access not in ACCESS_LABELS:
            raise ValueError(access)
        if access != self.access:
            self.access = access
            self.changed.emit()

    def status(self) -> str:
        if self.server is None:
            return ""
        text = f"AI connections on · {ACCESS_LABELS[self.access]} access · port {self.server.port}"
        if self.activity:
            text += f" · last call {self.activity[-1].time:%H:%M:%S}"
        return text

    # --- Tool calls ----------------------------------------------------------------------------

    def window(self):
        """The window showing the current session; None when there is none."""
        from ..app import _windows

        return _windows[-1] if _windows else None

    def context(self) -> Context:
        """What a tool call works on, read from the current window. Runs on the UI thread."""
        window = self.window()
        if window is None:
            raise ToolError("Land Painter has no session open.")
        session = window.session
        if session is not self._revision_session:
            if self._revision_session is not None:
                # Past anything the model can have seen: the last call may itself have been an
                # edit, which moved the old session's counter one beyond what was read here.
                self._revision_offset = self._revision_seen + 2
            self._revision_session = session
            self._session_id = self._next_session_id()
        self._revision_seen = self._revision_offset + session.revision
        panel = getattr(window, "land_panel", None)
        return Context(session, self._revision_offset, self.access, window.selected,
                       panel.neighborhood if panel is not None and panel.dirty else None,
                       busy=self._busy(), client=self.client_name(), writer=window, session_id=self._session_id)

    def _next_session_id(self) -> int:
        """A new id for a session a model is about to see for the first time: one more than the
        last given out. A model compares ids to notice that the session it knew has been replaced
        or reopened, and the dangerous moment is after the app restarts, so the counter is kept
        in the settings file. The file is read again first, in case a second Land Painter has
        counted on since."""
        settings = self.settings
        try:
            on_disk = Settings.session_counter(json.loads(self.path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            on_disk = 0
        settings.last_session = max(settings.last_session, on_disk) + 1
        settings.save(self.path)
        return settings.last_session

    @staticmethod
    def _busy() -> str | None:
        """Why an edit can't be taken right now. Tool calls run between the UI's events, and so
        also inside a modal dialog's event loop, where the dialog may hold state an edit would
        pull out from under it (the adjustment dialog works from a base land table)."""
        modal = QApplication.activeModalWidget()
        if modal is None:
            return None
        title = modal.windowTitle()
        return f"the user has a dialog open in Land Painter ({title})" if title else \
            "the user has a dialog open in Land Painter"

    def client_name(self) -> str:
        """What the connected client calls itself (from its ``initialize``), for attributing edits."""
        info = self.server.client_info if self.server is not None else {}
        name = info.get("title") or info.get("name")
        return " ".join(str(name).split())[:40] if name else "AI model"

    def _log(self, name: str, arguments: dict, error: str | None) -> None:
        # Called on the server thread. A deque append is atomic; the signal is queued to the UI.
        self.activity.append(Call(datetime.datetime.now(), name, arguments, error))
        self.called.emit()

    # --- Client setup --------------------------------------------------------------------------

    def claude_code_command(self) -> str:
        return (f"claude mcp add --transport http {SERVER_NAME} {self.url} "
                f"--header \"Authorization: Bearer {self.settings.token}\"")

    def client_config(self) -> str:
        return json.dumps({"mcpServers": {SERVER_NAME: {
            "type": "http", "url": self.url,
            "headers": {"Authorization": f"Bearer {self.settings.token}"}}}}, indent=2)


_connections: Connections | None = None


def connections() -> Connections:
    """The application's one ``Connections``, created on first use."""
    global _connections
    if _connections is None:
        _connections = Connections()
        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(_connections.stop)
    return _connections


# --- Menu ------------------------------------------------------------------------------------


class _Indicator(QLabel):
    """Status-bar text while the server is on; hidden while it is off."""

    def __init__(self, state: Connections, parent=None):
        super().__init__(parent)
        self._state = state
        state.changed.connect(self.refresh)
        state.called.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        text = self._state.status()
        full = self._state.access == FULL
        self.setText(text)
        self.setStyleSheet(f"color: {themed(AMBER)}; font-weight: bold" if full else "")
        self.setToolTip(("An AI model can read this session and apply land tables to it." if full
                         else "An AI model can read this session. It cannot change it.")
                        + " Change this under Tools → AI Model Connections.")
        self.setVisible(bool(text))


def install(window, tools_menu: QMenu, state: Connections | None = None) -> QMenu:
    """Add the AI Model Connections submenu to a main window's Tools menu, and the status-bar
    indicator. Every window shares the application's one server.

    A new window is a new session (created, opened, or reloaded), so access goes back to
    Read-only here: Full is granted for the session in front of the user, each time."""
    state = state or connections()
    state.set_access(READ_ONLY)
    menu = tools_menu.addMenu("&AI Model Connections")

    allow = QAction("&Allow connections", menu)
    allow.setCheckable(True)
    allow.setChecked(state.running)
    allow.triggered.connect(lambda checked: _toggle(window, state, checked, allow))
    access = QMenu("A&ccess", menu)
    access.setToolTipsVisible(True)
    levels = QActionGroup(access)
    for level, text in ACCESS_MENU.items():
        choice = levels.addAction(text)
        choice.setCheckable(True)
        choice.setData(level)
        choice.triggered.connect(lambda _checked, level=level: _set_access(window, state, level))
        access.addAction(choice)
    levels.actions()[0].setToolTip("A connected model can read everything and run what-if previews. It cannot "
                                   "change the session.")
    levels.actions()[1].setToolTip("A connected model can also apply land tables itself. Each change is one "
                                   "undoable action, labelled in the Undo menu. Lasts for this session only.")
    details = QAction("&Connection details…", menu)
    details.triggered.connect(lambda: ConnectionDetails(state, window).exec())
    activity = QAction("Ac&tivity…", menu)
    activity.triggered.connect(lambda: _show_activity(window, state))
    menu.addAction(allow)
    menu.addMenu(access)
    menu.addSeparator()
    menu.addActions([details, activity])
    menu.setToolTipsVisible(True)

    def sync() -> None:
        allow.setChecked(state.running)
        details.setEnabled(state.running)
        access.setTitle(f"A&ccess: {ACCESS_LABELS[state.access]}")
        for choice in levels.actions():
            choice.setChecked(choice.data() == state.access)

    menu.aboutToShow.connect(sync)
    sync()
    window.statusBar().addPermanentWidget(_Indicator(state, window))
    return menu


def _toggle(window, state: Connections, on: bool, action: QAction) -> None:
    if not on:
        state.stop()
        window.statusBar().showMessage("AI model connections are off", 5000)
        return
    if not state.settings.notice_read:
        box = QMessageBox(QMessageBox.Icon.Warning, "Allow AI model connections", NOTICE,
                          QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel, window)
        box.setTextFormat(Qt.TextFormat.RichText)
        box.button(QMessageBox.StandardButton.Ok).setText("Allow connections")
        box.setDefaultButton(QMessageBox.StandardButton.Cancel)
        if box.exec() != QMessageBox.StandardButton.Ok:
            action.setChecked(False)
            return
        state.settings.notice_read = True
        state.settings.save(state.path)
    try:
        state.start()
    except OSError as exc:
        action.setChecked(False)
        QMessageBox.critical(window, "Could not allow connections", str(exc))
        return
    note = "" if state.server.port == state.settings.port else (
        f" (port {state.settings.port} was taken: clients set up for it must be pointed at this one)")
    window.statusBar().showMessage(f"AI model connections are on at {state.url}{note}", 10000)


def _set_access(window, state: Connections, access: str) -> None:
    state.set_access(access)
    window.statusBar().showMessage(
        "A connected AI model can now apply land tables to this session. Each change can be undone."
        if access == FULL else "A connected AI model can read this session and cannot change it.", 8000)


def _show_activity(window, state: Connections) -> None:
    dialog = getattr(window, "_mcp_activity", None)
    if dialog is None:
        dialog = window._mcp_activity = ActivityDialog(state, window)
    dialog.show()
    dialog.raise_()


# --- Dialogs ---------------------------------------------------------------------------------


class ConnectionDetails(QDialog):
    """Where to point a client: the URL, the token, and copy-paste setup."""

    def __init__(self, state: Connections, parent=None):
        super().__init__(parent)
        self.setWindowTitle("AI model connection details")
        self.resize(760, 420)

        def read_only_line(text: str) -> QLineEdit:
            line = QLineEdit(text)
            line.setReadOnly(True)
            return line

        intro = QLabel("Any MCP client on this computer can connect with these. The token is the only thing "
                       "protecting the connection: treat it like a password.")
        intro.setWordWrap(True)
        form = QFormLayout()
        form.addRow("URL:", read_only_line(state.url or ""))
        form.addRow("Token:", read_only_line(state.settings.token))
        form.addRow("Access:", QLabel(ACCESS_LABELS[state.access]))
        self.command = read_only_line(state.claude_code_command())
        copy_command = QPushButton("Copy")
        copy_command.clicked.connect(lambda: QGuiApplication.clipboard().setText(self.command.text()))
        self.config = QPlainTextEdit(state.client_config())
        self.config.setReadOnly(True)
        copy_config = QPushButton("Copy")
        copy_config.clicked.connect(lambda: QGuiApplication.clipboard().setText(self.config.toPlainText()))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(intro)
        layout.addLayout(form)
        layout.addWidget(QLabel("Claude Code (run once in a terminal):"))
        layout.addWidget(self.command)
        layout.addWidget(copy_command, 0, Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(QLabel("Clients configured with JSON:"))
        layout.addWidget(self.config, 1)
        layout.addWidget(copy_config, 0, Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(buttons)


class ActivityDialog(QDialog):
    """Every tool call a model has made this run, newest first. Updates as calls arrive."""

    HEADERS = ["Time", "Tool", "Arguments", "Result"]

    def __init__(self, state: Connections, parent=None):
        super().__init__(parent)
        self.setWindowTitle("AI model activity")
        self.resize(900, 520)
        self._state = state
        self.summary = QLabel()
        self.table = QTableWidget(0, len(self.HEADERS))
        self.table.setHorizontalHeaderLabels(self.HEADERS)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setVisible(False)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        clear = QPushButton("Clear")
        clear.clicked.connect(self._clear)
        buttons.addButton(clear, QDialogButtonBox.ButtonRole.ActionRole)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(self.summary)
        layout.addWidget(self.table, 1)
        layout.addWidget(buttons)
        state.called.connect(self.refresh)
        state.changed.connect(self.refresh)
        self.refresh()

    def _clear(self) -> None:
        self._state.activity.clear()
        self.refresh()

    def refresh(self) -> None:
        calls = list(self._state.activity)[::-1]
        failed = sum(c.error is not None for c in calls)
        on = "Connections are on." if self._state.running else "Connections are off."
        self.summary.setText(f"{on} {len(calls):,} tool calls this run" + (f", {failed:,} refused or failed."
                                                                          if failed else "."))
        self.table.setRowCount(len(calls))
        for r, call in enumerate(calls):
            arguments = json.dumps(call.arguments, ensure_ascii=False)
            cells = [f"{call.time:%H:%M:%S}", call.tool, arguments, call.error or "OK"]
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text if len(text) <= 300 else text[:300] + "…")
                item.setToolTip(text)
                self.table.setItem(r, c, item)
