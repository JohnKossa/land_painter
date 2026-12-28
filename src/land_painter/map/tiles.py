"""Parcel tiles for the map that needs no GPU.

Where WebGL cannot run (most virtual machines), the page cannot draw half a million polygons
itself. Parcel shapes never change, though: only their colors do. So each map tile is drawn
once, here, with a parcel *part number* in every pixel instead of a color. The page turns the
numbers into colors with a lookup, which makes recoloring, selection and focus a pass over
the pixels on screen, and makes a click a matter of reading the number under the cursor.

A tile is 256 x 256 uint32, row by row: 0 where there is no parcel, else part index + 1.
Tiles follow the usual web map scheme (level, x, y), level 0 being the whole world.
"""

from __future__ import annotations

import math
import threading
import zlib
from collections import OrderedDict
from collections.abc import Callable

import numpy as np
import shapely
import shiboken6
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPolygonF

from ..parcels import ParcelLayer

TILE = 256
MAX_LEVEL = 20  # the page stretches these beyond; a pixel here is already about 15 cm
# A part narrower than this many pixels is a dot, not a shape: it is written as one pixel.
# Far out, that is nearly every part, which is what keeps a county-wide tile quick.
DOT_PIXELS = 1.5
# Qt's rasterizer misdraws coordinates far outside the image, so parts that stretch this many
# pixels are cut to the tile first.
FAR_PIXELS = 8000.0
KEPT_TILES = 4000  # compressed, about 2-20 kB each
IDLE_SECONDS = 30.0  # a worker with nothing to draw for this long ends; the next request starts one


def to_world(lng: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Longitude and latitude as web-mercator positions in 0..1 (y down from the north)."""
    x = (lng + 180.0) / 360.0
    y = 0.5 - np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)) / (2 * np.pi)
    return x, y


def tile_bounds(level: int, x: int, y: int) -> tuple[float, float, float, float]:
    """A tile's (west, south, east, north) in degrees."""
    n = 2 ** level

    def lat(row: float) -> float:
        return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * row / n))))

    return x / n * 360 - 180, lat(y + 1), (x + 1) / n * 360 - 180, lat(y)


class TileRaster:
    """Draws parcel-number tiles for one parcel layer. ``render`` may be called from any thread."""

    def __init__(self, layer: ParcelLayer):
        self.layer = layer
        self._lock = threading.Lock()
        self._ready = False

    def _prepare(self) -> None:
        with self._lock:
            if self._ready:
                return
            layer = self.layer
            xy = layer.positions.reshape(-1, 2)
            self._x, self._y = to_world(xy[:, 0], xy[:, 1])
            self._first = layer.starts[:-1].astype(np.intp)
            self._end = layer.starts[1:].astype(np.intp)
            if len(self._first):
                self._west = np.minimum.reduceat(self._x, self._first)
                self._east = np.maximum.reduceat(self._x, self._first)
                self._north = np.minimum.reduceat(self._y, self._first)
                self._south = np.maximum.reduceat(self._y, self._first)
            else:
                self._west = self._east = self._north = self._south = np.zeros(0)
            self._span = np.maximum(self._east - self._west, self._south - self._north)
            self._center_x = (self._west + self._east) / 2
            self._center_y = (self._north + self._south) / 2
            # Rings of each part: ring r of part p covers vertices ring_starts[r]..ring_starts[r + 1].
            self._ring_first = np.searchsorted(layer.ring_starts, layer.starts[:-1]).astype(np.intp)
            self._ring_end = np.searchsorted(layer.ring_starts, layer.starts[1:]).astype(np.intp)
            self._ready = True

    def render(self, level: int, x: int, y: int) -> np.ndarray:
        """The tile as a (256, 256) uint32 array of part index + 1 (0 = no parcel)."""
        self._prepare()
        n = 2 ** level
        if not (0 <= level <= MAX_LEVEL and 0 <= x < n and 0 <= y < n):
            raise ValueError(f"no such tile: {level}/{x}/{y}")
        scale = n * TILE  # pixels per world unit
        left, top, size, pixel = x / n, y / n, 1 / n, 1 / scale
        hit = np.flatnonzero((self._east >= left - pixel) & (self._west <= left + size + pixel)
                             & (self._south >= top - pixel) & (self._north <= top + size + pixel))
        span = self._span[hit] * scale
        dots = hit[span < DOT_PIXELS]
        shapes = hit[span >= DOT_PIXELS]
        # Largest first, so a small parcel lying on a big one (a unit on its common area) shows.
        shapes = shapes[np.argsort(-self._span[shapes], kind="stable")]

        image = QImage(TILE, TILE, QImage.Format.Format_RGB32)
        image.fill(0xFF000000)
        if len(shapes):
            self._paint(image, shapes, left, top, scale, level, x, y)
        # Qt hands back a read-only view of the image; the copy is ours to write on.
        out = np.frombuffer(image.constBits(), dtype=np.uint32).reshape(TILE, TILE) & 0xFFFFFF
        if len(dots):
            col = np.floor((self._center_x[dots] - left) * scale).astype(np.intp)
            row = np.floor((self._center_y[dots] - top) * scale).astype(np.intp)
            inside = (col >= 0) & (col < TILE) & (row >= 0) & (row < TILE)
            out[row[inside], col[inside]] = dots[inside] + 1
        return out

    def _paint(self, image: QImage, shapes: np.ndarray, left: float, top: float, scale: float,
               level: int, x: int, y: int) -> None:
        far = self._span[shapes] * scale > FAR_PIXELS
        near = shapes[~far]
        # Every vertex of the nearby parts goes into one Qt polygon in a single copy; each part
        # is then a slice of it, which costs far less than building a polygon per part.
        first, end = self._first[near], self._end[near]
        length = end - first
        offset = np.zeros(len(near) + 1, dtype=np.intp)
        np.cumsum(length, out=offset[1:])
        total = int(offset[-1])
        points = QPolygonF()
        if total:
            source = np.arange(total, dtype=np.intp) + np.repeat(first - offset[:-1], length)
            points.resize(total)
            buffer = np.frombuffer(shiboken6.VoidPtr(points.data(), total * 16, True), dtype=np.float64)
            pixels = buffer.reshape(-1, 2)
            pixels[:, 0] = (self._x[source] - left) * scale
            pixels[:, 1] = (self._y[source] - top) * scale
        rings = self.layer.ring_starts
        ring_first, ring_end = self._ring_first[near], self._ring_end[near]
        one_ring = (ring_end - ring_first) == 1

        painter = QPainter(image)
        painter.setPen(Qt.PenStyle.NoPen)
        near_index = 0
        for i, part in enumerate(shapes.tolist()):
            painter.setBrush(QColor.fromRgb(part + 1))
            if far[i]:
                painter.drawPath(self._clipped(part, left, top, scale, level, x, y))
                continue
            k = near_index
            near_index += 1
            start = int(offset[k])
            if one_ring[k]:
                painter.drawPolygon(points.mid(start, int(length[k])))
                continue
            path = QPainterPath()  # odd-even fill: the holes stay empty
            base = int(first[k])
            for r in range(int(ring_first[k]), int(ring_end[k])):
                path.addPolygon(points.mid(start + int(rings[r]) - base, int(rings[r + 1]) - int(rings[r])))
            painter.drawPath(path)
        painter.end()

    def _clipped(self, part: int, left: float, top: float, scale: float,
                 level: int, x: int, y: int) -> QPainterPath:
        """A very large part, cut down to the tile (and a margin) so its coordinates stay small."""
        west, south, east, north = tile_bounds(level, x, y)
        pad_x, pad_y = (east - west) * 0.25, (north - south) * 0.25
        cut = shapely.clip_by_rect(self.layer.parts[part], west - pad_x, south - pad_y, east + pad_x, north + pad_y)
        path = QPainterPath()
        for polygon in shapely.get_parts(cut).tolist():
            if polygon.geom_type != "Polygon" or polygon.is_empty:
                continue
            for ring in (polygon.exterior, *polygon.interiors):
                lnglat = np.asarray(ring.coords)
                wx, wy = to_world(lnglat[:, 0], lnglat[:, 1])
                points = QPolygonF()
                points.resize(len(wx))
                pixels = np.frombuffer(shiboken6.VoidPtr(points.data(), len(wx) * 16, True),
                                       dtype=np.float64).reshape(-1, 2)
                pixels[:, 0] = (wx - left) * scale
                pixels[:, 1] = (wy - top) * scale
                path.addPolygon(points)
        return path


class TileServer(QObject):
    """Hands out tiles without holding up the UI: they are drawn on worker threads and kept
    (compressed) for the next time the same place is shown.

    ``request`` and its ``reply`` both happen on the UI thread. The most recently asked tile is
    drawn first, and one nobody is waiting for any more (the map has moved on) is skipped.
    Workers start with the first request and end when idle, so a map drawn by the GPU, which
    never asks for a tile, costs no thread.
    """

    _drawn = Signal(object, object)  # key, bytes (None if drawing failed)

    def __init__(self, raster: TileRaster, parent: QObject | None = None, workers: int = 2):
        super().__init__(parent)
        self.raster = raster
        self._kept: OrderedDict[tuple[int, int, int], bytes] = OrderedDict()
        self._waiting: dict[tuple[int, int, int], list[tuple[Callable, Callable[[], bool]]]] = {}
        self._queue: list[tuple[int, int, int]] = []
        self._wake = threading.Condition()
        self._stopped = False
        self._max_workers = workers
        self._workers = 0
        self._drawn.connect(self._deliver)

    def request(self, key: tuple[int, int, int], reply: Callable[[bytes | None], None],
                wanted: Callable[[], bool] = lambda: True) -> None:
        """Call ``reply`` with the tile's bytes (None if there is no such tile), now or later.
        ``wanted`` says whether the asker still cares; a tile no one wants is not drawn."""
        kept = self._kept.get(key)
        if kept is not None:
            self._kept.move_to_end(key)
            reply(zlib.decompress(kept))
            return
        with self._wake:
            waiting = self._waiting.setdefault(key, [])
            waiting.append((reply, wanted))
            if len(waiting) == 1:
                self._queue.append(key)
                if self._workers < self._max_workers and not self._stopped:
                    self._workers += 1
                    threading.Thread(target=self._work, daemon=True).start()
                self._wake.notify()

    def stop(self) -> None:
        with self._wake:
            self._stopped = True
            self._wake.notify_all()

    def _work(self) -> None:
        while True:
            with self._wake:
                if not self._queue and not self._stopped:
                    self._wake.wait(IDLE_SECONDS)
                if self._stopped or not self._queue:
                    self._workers -= 1
                    return
                key = self._queue.pop()  # newest first: it is what the map shows now
            try:
                body = self.raster.render(*key).tobytes() if self._wanted(key) else None
            except Exception:  # a bad tile address, or a shape Qt or GEOS cannot draw
                body = None
            try:
                self._drawn.emit(key, body)
            except RuntimeError:  # the server was deleted while this tile was being drawn
                with self._wake:
                    self._workers -= 1
                return

    def _wanted(self, key: tuple[int, int, int]) -> bool:
        with self._wake:
            waiting = list(self._waiting.get(key, ()))
        try:
            return any(wanted() for _, wanted in waiting)
        except RuntimeError:
            return False

    def _deliver(self, key: tuple[int, int, int], body: bytes | None) -> None:
        with self._wake:
            waiting = self._waiting.pop(key, [])
        if body is not None:
            self._kept[key] = zlib.compress(body, 1)
            while len(self._kept) > KEPT_TILES:
                self._kept.popitem(last=False)
        for reply, wanted in waiting:
            if wanted():
                reply(body)
