"""Map widget: a QWebEngineView hosting deck.gl, plus the QWebChannel bridge."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

from PySide6.QtCore import QCoreApplication, QObject, QStandardPaths, QUrl, QUrlQuery, Signal, Slot
from PySide6.QtWebChannel import QWebChannel
from PySide6.QtWebEngineCore import QWebEnginePage, QWebEngineProfile
from PySide6.QtWebEngineWidgets import QWebEngineView

from .scheme import SCHEME, AppSchemeHandler

# Cap on the on-disk basemap tile cache. Tiles are small; this holds plenty.
HTTP_CACHE_MAX_BYTES = 256 * 1024 * 1024  # 256 MB

_shared: tuple[QWebEngineProfile, AppSchemeHandler] | None = None
_view_ids = itertools.count(1)


def _shared_profile() -> tuple[QWebEngineProfile, AppSchemeHandler]:
    """The one web profile (and app:// handler) every map view uses.

    A named profile is persistent (the default profile is off-the-record and caches
    only in memory, so every launch would re-download every basemap tile). A disk
    HTTP cache lets Chromium serve already-seen tiles straight from disk between
    runs, keeping us within the shared Carto key's budget.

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
        # Identify the app to basemap tile servers, as their usage policies ask.
        profile.setHttpUserAgent(f"{profile.httpUserAgent()} LandPainter/0.1")
        handler = AppSchemeHandler(profile)
        profile.installUrlSchemeHandler(SCHEME, handler)
        _shared = (profile, handler)
    return _shared


class MapBridge(QObject):
    """Small messages between Python and the map. Bulk data goes over app://data."""

    # Python -> JS
    assignmentChanged = Signal(int, str)  # version, neighborhood palette JSON
    selectionChanged = Signal(int)  # selected neighborhood index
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
    timingReported = Signal(str, float)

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

    @Slot(str, float)
    def reportTiming(self, name: str, ms: float):
        self.timingReported.emit(name, ms)

    @Slot(str)
    def log(self, message: str):
        print(f"[map] {message}", flush=True)


class MapView(QWebEngineView):
    def __init__(self, parent=None):
        super().__init__(parent)

        self.profile, handler = _shared_profile()
        self.view_id = str(next(_view_ids))
        self.scheme_handler = handler.add_view(self.view_id)  # this view's app://data buffers
        self.destroyed.connect(lambda *_, view=self.view_id: handler.remove_view(view))

        self.bridge = MapBridge(self)
        self._page = QWebEnginePage(self.profile, self)
        self.setPage(self._page)
        self._channel = QWebChannel(self._page)
        self._channel.registerObject("bridge", self.bridge)
        self._page.setWebChannel(self._channel)

    def start(self) -> None:
        url = QUrl("app://map/index.html")
        query = QUrlQuery()
        query.addQueryItem("view", self.view_id)  # map.js fetches its data from app://data/<view>/
        url.setQuery(query)
        self.load(url)
