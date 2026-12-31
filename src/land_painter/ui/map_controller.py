"""Owns the map view: the bulk-data buffers it serves and the small signals it emits.

This keeps the main window's control flow free of map plumbing — version counters,
JSON/byte packing, and ``bridge.*.emit`` calls. The window calls intent methods
(``refresh_assignment``, ``focus_parcels``, …); this class handles the mechanics.

Static parcel geometry is served once; everything else updates attributes. Sale
points and colours depend on the sales pane, so the window supplies those
producers via ``provide_sales`` rather than this class reaching into the UI.

The page can be restarted at any time (the map falls back to parcel tiles when the GPU
cannot draw it, and the user can switch renderers), so what it shows beyond the data —
the selection, the focus, the highlighted parcel — is kept here and handed over in ``meta``.
"""

from __future__ import annotations

import json
from collections.abc import Callable

import numpy as np
import shapely

from ..map import MapView
from ..map.tiles import TileRaster, TileServer
from ..session import Session


def versioned(build: Callable[[], bytes], version: Callable[[], int]) -> Callable[[], bytes]:
    """Wrap a byte producer so it only rebuilds when ``version()`` changes.

    The map cache-busts every re-fetch, so a buffer is normally rebuilt once per
    version bump. This helps when a shared signal re-fetches a buffer whose own
    inputs did not change — e.g. a sale-flag change bumps the colors but not the
    visible set, so the sale points should not be rebuilt.
    """
    cache: dict = {"version": object(), "bytes": b""}  # sentinel version != any real one
    def produce() -> bytes:
        v = version()
        if v != cache["version"]:
            cache["bytes"] = build()
            cache["version"] = v
        return cache["bytes"]
    return produce


class MapController:
    def __init__(self, map_view: MapView, session: Session, basemap: Callable[[], dict | None],
                 fade: bool = True):
        self.map = map_view
        self.session = session
        self.layer = session.layer
        self._basemap = basemap  # see map/basemap.py: BasemapSettings.page_config
        self._fade = fade  # the other neighborhoods drawn mostly grey while one is selected
        self._assignment_version = 0
        self._sales_version = 0
        self._focus_version = 0
        self._focus_parts = b""  # per-part focus mask (empty = no focus)
        self._selected = 0
        self._highlight = "[]"  # JSON list of [start, end) vertex ranges of the highlighted parcel

        handler = map_view.scheme_handler
        handler.provide("meta", self._meta)
        handler.provide("positions", lambda: self.layer.positions.tobytes())
        handler.provide("starts", lambda: self.layer.starts.tobytes())
        handler.provide("rings", lambda: self.layer.ring_starts.tobytes())
        handler.provide("indices", lambda: self.layer.indices.tobytes())
        handler.provide("assignment", self._part_assignment)
        handler.provide("focus", lambda: self._focus_parts)
        handler.provide("highlight", self._highlight_rings)
        # Parcel tiles, for the map that needs no GPU. Nothing is drawn until the page asks.
        self.tiles = handler.tiles = TileServer(TileRaster(self.layer), map_view)
        map_view.destroyed.connect(lambda *_, tiles=self.tiles: tiles.stop())

    def provide_sales(self, points: Callable[[], bytes], colors: Callable[[], bytes],
                      shapes: Callable[[], bytes]) -> None:
        """Register the sale-point producers (they depend on the sales pane): float64 lng, lat, 0
        per shown sale, RGBA bytes per sale, and a marker byte per sale (sales.sale_shapes)."""
        self.map.scheme_handler.provide("sale_points", points)
        self.map.scheme_handler.provide("sale_colors", colors)
        self.map.scheme_handler.provide("sale_shapes", shapes)

    # --- Bulk-data producers (served over app://data) ----------------------------------

    def _meta(self) -> bytes:
        return json.dumps({
            "n_parcels": self.layer.n_parcels,
            "bounds": self.layer.bounds,
            "palette": self.session.neighborhoods.palette(),
            "basemap": self._basemap(),
            # What the map is showing beyond the data, for a page that replaces an earlier one.
            "selected": self._selected,
            "fade": self._fade,
            "focus": self._focus_version if self._focus_parts else 0,  # 0 = nothing focused
            "highlight": json.loads(self._highlight),
        }).encode()

    def _highlight_rings(self) -> bytes:
        """The highlighted parcel's rings as JSON lists of [lng, lat, lng, lat, ...]: the tile
        map has no copy of the parcel geometry to cut them from."""
        xy = self.layer.positions
        return json.dumps([xy[2 * start:2 * end].tolist() for start, end in json.loads(self._highlight)]).encode()

    def _part_assignment(self) -> bytes:
        return self.session.neighborhoods.assignment[self.layer.part_parcel].tobytes()

    # --- Attribute updates and camera (small messages over the bridge) -----------------

    def refresh_assignment(self) -> None:
        """Tell the map to re-fetch neighborhood assignment and recolor."""
        self._assignment_version += 1
        self.map.bridge.assignmentChanged.emit(
            self._assignment_version, json.dumps(self.session.neighborhoods.palette()))

    def refresh_sales(self) -> None:
        """Tell the map to re-fetch the sale points and colors."""
        self._sales_version += 1
        self.map.bridge.salesChanged.emit(self._sales_version)

    def select(self, neighborhood: int) -> None:
        self._selected = neighborhood
        self.map.bridge.selectionChanged.emit(neighborhood)

    def set_fade(self, on: bool) -> None:
        """Draw the neighborhoods other than the selected one (and those under it) mostly grey, or not."""
        self._fade = on
        self.map.bridge.fadeChanged.emit(on)

    def highlight_rings(self, rings_json: str) -> None:
        self._highlight = rings_json
        self.map.bridge.highlightRings.emit(rings_json)

    def fly_to(self, longitude: float, latitude: float, zoom: float) -> None:
        self.map.bridge.flyTo.emit(longitude, latitude, zoom)

    def focus_parcels(self, parcels: np.ndarray | None) -> None:
        """Make ``parcels`` stand out on the map and fade the rest; None or empty clears it."""
        if parcels is None or not len(parcels):
            self._focus_parts = b""
        else:
            mask = np.zeros(self.layer.n_parcels, dtype=bool)
            mask[parcels] = True
            self._focus_parts = mask[self.layer.part_parcel].astype(np.uint8).tobytes()
        self._focus_version += 1
        self.map.bridge.focusChanged.emit(self._focus_version)

    def zoom_to_parcels(self, parcels: np.ndarray | None) -> None:
        if parcels is None or not len(parcels):
            return
        mask = np.zeros(self.layer.n_parcels, dtype=bool)
        mask[parcels] = True
        bounds = shapely.bounds(self.layer.parts[mask[self.layer.part_parcel]])
        self.map.bridge.fitBounds.emit(float(bounds[:, 0].min()), float(bounds[:, 1].min()),
                                       float(bounds[:, 2].max()), float(bounds[:, 3].max()))
