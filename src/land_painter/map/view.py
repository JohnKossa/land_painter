"""Map widget: a QWebEngineView hosting the map page, plus the QWebChannel bridge.

The page draws the map with the GPU (deck.gl) where it can and from parcel tiles where it
cannot; see ``renderer.py``. This widget asks for one or the other, watches that something
actually gets drawn, and switches to tiles when the GPU map does not come up.
"""

from __future__ import annotations

import itertools
import json
import os
import platform
from pathlib import Path

import PySide6
from PySide6.QtCore import QCoreApplication, QObject, QStandardPaths, QTimer, QUrl, QUrlQuery, Signal, Slot
from PySide6.QtWebChannel import QWebChannel
from PySide6.QtWebEngineCore import QWebEnginePage, QWebEngineProfile, qWebEngineChromiumVersion
from PySide6.QtWebEngineWidgets import QWebEngineView

from . import basemap
from . import renderer as rendering
from .scheme import SCHEME, AppSchemeHandler

# Cap on the on-disk basemap tile cache. Tiles are small; this holds plenty.
HTTP_CACHE_MAX_BYTES = 256 * 1024 * 1024  # 256 MB
USER_AGENT_APP = "LandPainter/0.1 (+https://github.com/JohnKossa/land_painter)"

# How long the page may stay silent before the map is taken to have failed: first until its
# script answers at all, then between signs of progress until the first picture is drawn.
# A map that cannot use the GPU often fails silently (a blank page), so silence is the signal.
PAGE_SECONDS = 20
DRAW_SECONDS = 60

RENDERER_NAMES = {rendering.GPU: "GPU", rendering.TILES: "Compatibility (no GPU)"}

_shared: tuple[QWebEngineProfile, AppSchemeHandler] | None = None
_view_ids = itertools.count(1)


def _shared_profile() -> tuple[QWebEngineProfile, AppSchemeHandler]:
    """The one web profile (and app:// handler) every map view uses.

    A named profile is persistent (the default profile is off-the-record and caches
    only in memory, so every launch would re-download every basemap tile). A disk
    HTTP cache lets Chromium serve already-seen tiles straight from disk between
    runs, honoring the tile server's caching headers, as OpenStreetMap's tile policy asks
    (see basemap.py).

    It must be shared: two live profiles with the same storage name contend for the
    same on-disk data, and the second one's page never finishes loading. That is
    what happens when a window is replaced (open session, change data sources),
    since the new window's map starts before the old one is gone.
    """
    global _shared
    if _shared is None:
        profile = QWebEngineProfile("land_painter", QCoreApplication.instance())
        cache_dir = Path(QStandardPaths.writableLocation(
            QStandardPaths.StandardLocation.CacheLocation)) / "web"
        cache_dir.mkdir(parents=True, exist_ok=True)
        profile.setCachePath(str(cache_dir))
        profile.setHttpCacheType(QWebEngineProfile.HttpCacheType.DiskHttpCache)
        profile.setHttpCacheMaximumSize(HTTP_CACHE_MAX_BYTES)
        # Identify the app to basemap tile servers. OpenStreetMap's tile policy asks for a
        # User-Agent that names the app and says never to impersonate a browser; the engine's
        # own is a full Chrome one, which tile servers can take for a website stripping its
        # Referer, and block. (A request interceptor cannot change it: Chromium overrides it.)
        # Nothing on the map page reads it beyond deck.gl checking for Electron and Edge.
        profile.setHttpUserAgent(USER_AGENT_APP)
        handler = AppSchemeHandler(profile)
        profile.installUrlSchemeHandler(SCHEME, handler)
        _shared = (profile, handler)
    return _shared


class MapBridge(QObject):
    """Small messages between Python and the map. Bulk data goes over app://data."""

    # Python -> JS
    assignmentChanged = Signal(int, str)  # version, neighborhood palette JSON
    selectionChanged = Signal(int)  # selected neighborhood index
    fadeChanged = Signal(bool)  # whether the neighborhoods not selected are drawn mostly grey
    salesChanged = Signal(int)  # version; the map re-fetches sale points and colors
    highlightRings = Signal(str)  # JSON list of [start, end) vertex ranges to outline; "[]" clears
    flyTo = Signal(float, float, float)  # longitude, latitude, zoom
    focusChanged = Signal(int)  # version; the map re-fetches the per-part focus mask (empty = no focus)
    fitBounds = Signal(float, float, float, float)  # min lng, min lat, max lng, max lat

    # JS -> Python (re-emitted from slots so Python code can connect normally)
    ready = Signal()
    partClicked = Signal(int)
    saleClicked = Signal(int)  # index into the currently shown sale points
    lassoDrawn = Signal(object, str)  # list of [lng, lat], mode ("create" or "reassign")
    clearRequested = Signal()  # Escape on the map, with no drag in progress
    timingReported = Signal(str, float)
    started = Signal(str, str, str)  # renderer the page chose ("gpu" or "tiles"), why, what it found (JSON)
    failed = Signal(str)  # the page could not draw the map, and why

    @Slot()
    def jsReady(self):
        self.ready.emit()

    @Slot(int)
    def clickPart(self, part: int):
        self.partClicked.emit(part)

    @Slot(int)
    def clickSale(self, index: int):
        self.saleClicked.emit(index)

    @Slot(str, str)
    def lasso(self, coords_json: str, mode: str):
        self.lassoDrawn.emit(json.loads(coords_json), mode)

    @Slot()
    def clearSelection(self):
        self.clearRequested.emit()

    @Slot(str, float)
    def reportTiming(self, name: str, ms: float):
        self.timingReported.emit(name, ms)

    @Slot(str, str, str)
    def rendererStarted(self, name: str, reason: str, found_json: str):
        self.started.emit(name, reason, found_json)

    @Slot(str)
    def mapFailed(self, reason: str):
        self.failed.emit(reason)

    @Slot(str)
    def log(self, message: str):
        print(f"[map] {message}", flush=True)


class MapView(QWebEngineView):
    rendererChanged = Signal(str, str)  # "gpu" or "tiles", and a note for the user ("" if nothing to say)
    problem = Signal(str)  # the map could not be drawn by either renderer

    def __init__(self, parent=None):
        super().__init__(parent)

        self.profile, handler = _shared_profile()
        self.view_id = str(next(_view_ids))
        self.scheme_handler = handler.add_view(self.view_id)  # this view's app://data buffers
        self.destroyed.connect(lambda *_, view=self.view_id: handler.remove_view(view))

        self.renderer = ""  # what the page is drawing with, once it has said
        self.reason = ""  # why, when that was not simply what was asked for
        self.found: dict = {}  # what the page found out about WebGL here
        self.last_failure = ""
        self._asked = rendering.AUTO
        self._drawn = False
        self._watchdog = QTimer(self)
        self._watchdog.setSingleShot(True)
        self._watchdog.timeout.connect(self._silent)

        self.bridge = MapBridge(self)
        self.bridge.ready.connect(lambda: self._watchdog.start(DRAW_SECONDS * 1000))
        self.bridge.started.connect(self._on_started)
        self.bridge.failed.connect(self._fail)
        self.bridge.timingReported.connect(self._on_timing)
        self._page = QWebEnginePage(self.profile, self)
        self._page.renderProcessTerminated.connect(self._on_process_ended)
        self.setPage(self._page)
        self._channel = QWebChannel(self._page)
        self._channel.registerObject("bridge", self.bridge)
        self._page.setWebChannel(self._channel)

    def start(self, mode: str | None = None, why: str = "") -> None:
        """Load the map. ``mode`` is auto, gpu or tiles (default: the saved choice); ``why`` is
        shown to the user when the mode is not what they chose. Calling it again restarts the
        map, which picks its state (selection, focus, sales) back up from the controller."""
        if mode is None:
            mode, why = rendering.page_mode()
        self._asked, self._drawn = mode, False
        self.renderer = ""
        url = QUrl("app://map/index.html")
        query = QUrlQuery()
        query.addQueryItem("view", self.view_id)  # the page fetches its data from app://data/<view>/
        query.addQueryItem("renderer", mode)
        if why:  # free text (it may quote an error from the page), so encoded in full
            query.addQueryItem("why", bytes(QUrl.toPercentEncoding(why)).decode())
        url.setQuery(query)
        self._watchdog.start(PAGE_SECONDS * 1000)
        self.load(url)

    # --- Watching that the map comes up ---------------------------------------------------

    def _on_started(self, name: str, reason: str, found_json: str) -> None:
        self.renderer, self.reason = name, reason
        try:
            self.found = json.loads(found_json)
        except ValueError:
            self.found = {}
        self._watchdog.start(DRAW_SECONDS * 1000)
        self.rendererChanged.emit(name, reason)

    def _on_timing(self, name: str, _ms: float) -> None:
        if name == "first_render":
            self._drawn = True
            self._watchdog.stop()
        elif not self._drawn:
            self._watchdog.start(DRAW_SECONDS * 1000)  # progress: keep waiting

    def _silent(self) -> None:
        self._fail("the map page did not answer" if not self.renderer
                   else f"nothing was drawn within {DRAW_SECONDS} seconds")

    def _on_process_ended(self, status, code: int) -> None:
        if status != QWebEnginePage.RenderProcessTerminationStatus.NormalTerminationStatus:
            self._fail(f"the map's browser process ended unexpectedly (code {code})")

    def _fail(self, reason: str) -> None:
        self.last_failure = reason
        print(f"[map] failed: {reason}", flush=True)
        self._watchdog.stop()
        if rendering.TILES in (self._asked, self.renderer):
            self.problem.emit(reason)  # nothing further to fall back to
            return
        # A GPU map that never drew is not worth waiting on again at the next start. One that
        # drew and then broke (a remote desktop reconnect loses the GPU) is, so only this run changes.
        if not self._drawn and rendering.forced() is None:
            settings = rendering.MapSettings.load()
            if settings.renderer == rendering.AUTO:
                settings.gpu_failed = reason
                settings.save()
        self.start(rendering.TILES, f"the GPU map could not be used: {reason}")

    def diagnostics(self) -> str:
        """What a support person needs to know about how the map is being drawn here."""
        settings = rendering.MapSettings.load()
        remote = rendering.remote_session()
        found = self.found
        lines = [
            f"Map renderer in use: {RENDERER_NAMES.get(self.renderer, 'none yet')}",
            f"Reason: {self.reason or 'as chosen'}",
            f"Chosen in View > Map Renderer: {settings.renderer}",
            f"Basemap: {basemap.BasemapSettings.load().source}",
            f"{rendering.ENV}: {os.environ.get(rendering.ENV, '(not set)')}",
            f"GPU map failed earlier: {settings.gpu_failed or 'no'}",
            f"Last failure this run: {self.last_failure or 'none'}",
            f"First picture drawn: {'yes' if self._drawn else 'no'}",
            f"WebGL 2 available: {found.get('webgl2', 'unknown')}",
            f"WebGL renderer: {found.get('renderer', 'unknown')}",
            f"WebGL runs in software: {found.get('software', 'unknown')}",
            f"Screen scale: {found.get('dpr', 'unknown')}",
            f"Remote desktop session: {'unknown' if remote is None else 'yes' if remote else 'no'}",
            f"{rendering.CHROMIUM_FLAGS_ENV}: {os.environ.get(rendering.CHROMIUM_FLAGS_ENV, '(not set)')}",
            f"Qt {PySide6.QtCore.qVersion()}, PySide6 {PySide6.__version__}, Chromium {qWebEngineChromiumVersion()}",
            f"Platform: {platform.platform()}",
        ]
        return "\n".join(lines)
