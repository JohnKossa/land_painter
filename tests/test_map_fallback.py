"""The map without a GPU: parcel tiles, the choice of renderer, and falling back.

Where WebGL cannot run (most virtual machines) the page draws from tiles that Python
rasterizes, one parcel part number per pixel. These tests check that the tiles say the right
parcel is under each pixel, that they are served without blocking, that the choice of renderer
is remembered and overridable, and that a GPU map which does not come up is replaced.
"""

import json
import os
from urllib.parse import unquote

import geopandas as gpd
import numpy as np
import pytest
import shapely
from test_core import synthetic

from land_painter.data.config import parcel_only_config
from land_painter.data.dataset import build_dataset
from land_painter.data.sources import inspect
from land_painter.map import renderer as rendering
from land_painter.map.tiles import TILE, TileRaster, TileServer, tile_bounds, to_world
from land_painter.parcels import build_layer
from land_painter.session import Session

WEST, SOUTH, SIDE = -80.0, 35.0, 0.001  # a 10 x 10 block of parcels, each about 100 m across


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def layer():
    squares = [shapely.box(WEST + i * SIDE, SOUTH + j * SIDE, WEST + (i + 1) * SIDE, SOUTH + (j + 1) * SIDE)
               for j in range(10) for i in range(10)]
    # A large parcel with a hole in it, east of the block.
    big = shapely.Polygon(shapely.box(-79.98, 35.0, -79.93, 35.05).exterior.coords,
                          [shapely.box(-79.96, 35.02, -79.95, 35.03).exterior.coords])
    gdf = gpd.GeoDataFrame({"key": [f"P{i}" for i in range(101)]}, geometry=[*squares, big], crs="EPSG:4326")
    return build_layer(gdf, "key")


def tile_at(level: int, lng: float, lat: float) -> tuple[int, int, int]:
    x, y = to_world(np.array([lng]), np.array([lat]))
    return level, int(x[0] * 2 ** level), int(y[0] * 2 ** level)


def pixel_centers(level: int, x: int, y: int) -> np.ndarray:
    """Longitude and latitude of every pixel center of a tile, row by row."""
    n = 2 ** level
    cols = (x + (np.arange(TILE) + 0.5) / TILE) / n
    rows = (y + (np.arange(TILE) + 0.5) / TILE) / n
    lng = cols * 360 - 180
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * rows))))
    return np.stack(np.meshgrid(lng, lat), axis=-1).reshape(-1, 2)


def test_tile_pixels_name_the_parcel_under_them(layer):
    """Each pixel holds part index + 1 of the parcel its center lies in, and 0 where there is none."""
    key = tile_at(15, WEST + 5 * SIDE, SOUTH + 5 * SIDE)
    tile = TileRaster(layer).render(*key)
    assert tile.shape == (TILE, TILE) and tile.dtype == np.uint32

    centers = shapely.points(pixel_centers(*key))
    expected = np.zeros(TILE * TILE, dtype=np.uint32)
    point, part = layer.tree.query(centers, predicate="within")
    expected[point] = part + 1
    got = tile.ravel()
    assert len(np.unique(got)) > 20  # many parcels in view, not a blank or single-color tile
    wrong = got != expected
    # Only pixels on a parcel edge may differ (which side of the line a center falls is a toss-up).
    west, south, east, north = tile_bounds(*key)
    pixel = (east - west) / TILE
    edges = shapely.union_all(shapely.boundary(layer.parts))
    assert wrong.mean() < 0.02
    assert (shapely.distance(centers[wrong], edges) < 1.5 * pixel).all()


def test_holes_stay_empty_and_huge_parcels_fill_deep_tiles(layer):
    """Zoomed far into one large parcel, its coordinates run to tens of thousands of pixels:
    the tile is still filled with it, and a tile inside its hole is empty."""
    raster = TileRaster(layer)
    solid = raster.render(*tile_at(20, -79.94, 35.01))
    assert (solid == 101).all()  # part 100, the large parcel
    hole = raster.render(*tile_at(20, -79.955, 35.025))
    assert (hole == 0).all()
    # At a middling zoom both show: the parcel around, the hole in it.
    both = raster.render(*tile_at(14, -79.955, 35.025))
    assert (both == 101).any() and (both == 0).any()


def test_far_out_every_parcel_still_shows_as_a_dot(layer):
    """At county scale a parcel is smaller than a pixel. It must not vanish."""
    tile = TileRaster(layer).render(*tile_at(9, WEST, SOUTH))
    ids = np.unique(tile)
    assert ids.max() <= layer.n_parts
    assert 101 in ids  # the large parcel is a shape even here
    assert ((ids >= 1) & (ids <= 100)).any()  # and the small ones are there as dots


def test_no_such_tile(layer):
    with pytest.raises(ValueError):
        TileRaster(layer).render(3, 99, 0)


def spin(qapp, done, seconds=20.0):
    import time

    deadline = time.monotonic() + seconds
    while not done() and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.005)
    return done()


def test_tiles_are_served_off_the_ui_thread_and_kept(qapp, layer):
    server = TileServer(TileRaster(layer))
    key = tile_at(15, WEST + 5 * SIDE, SOUTH + 5 * SIDE)
    got = []
    server.request(key, got.append)
    assert got == []  # drawn on a worker: the caller is not held up
    assert spin(qapp, lambda: bool(got))
    assert len(got[0]) == TILE * TILE * 4
    assert np.array_equal(np.frombuffer(got[0], np.uint32).reshape(TILE, TILE), TileRaster(layer).render(*key))

    again = []
    server.request(key, again.append)
    assert again == got  # kept: answered at once the second time

    # A tile nobody is waiting for any more (the map moved on) is not drawn or delivered.
    other = tile_at(15, WEST + 5 * SIDE, SOUTH - 0.2)
    dropped = []
    server.request(other, dropped.append, wanted=lambda: False)
    bad = []
    server.request((3, 99, 0), bad.append)
    assert spin(qapp, lambda: bool(bad))
    assert bad == [None]  # no such tile
    assert dropped == [] and other not in server._kept
    server.stop()


# --- Choosing a renderer -------------------------------------------------------------------


def test_renderer_choice_is_saved_and_the_environment_overrides_it(tmp_path, monkeypatch):
    monkeypatch.delenv(rendering.ENV, raising=False)
    path = tmp_path / "LandPainter" / "map.json"
    assert rendering.MapSettings.load(path) == rendering.MapSettings(rendering.AUTO, "")
    rendering.MapSettings(rendering.TILES).save(path)
    assert rendering.MapSettings.load(path).renderer == rendering.TILES
    path.write_text('{"renderer": "nonsense", "gpu_failed": 7}')
    assert rendering.MapSettings.load(path) == rendering.MapSettings(rendering.AUTO, "")

    settings = rendering.MapSettings(rendering.AUTO)
    assert rendering.page_mode(settings) == (rendering.AUTO, "")
    # Automatic does not wait on a GPU map that failed before: it goes straight to tiles.
    settings.gpu_failed = "nothing was drawn"
    mode, why = rendering.page_mode(settings)
    assert mode == rendering.TILES and "nothing was drawn" in why
    # Asking for the GPU outright tries it again regardless.
    assert rendering.page_mode(rendering.MapSettings(rendering.GPU, "x")) == (rendering.GPU, "")

    monkeypatch.setenv(rendering.ENV, "Tiles")
    assert rendering.forced() == rendering.TILES
    assert rendering.page_mode(rendering.MapSettings(rendering.GPU)) == (rendering.TILES, "")
    monkeypatch.setenv(rendering.ENV, "bogus")
    assert rendering.forced() is None
    # Software WebGL can only be asked for this way; to the page it is the GPU map.
    monkeypatch.setenv(rendering.ENV, rendering.SOFTWARE)
    assert rendering.page_mode(rendering.MapSettings()) == (rendering.GPU, "")


def test_software_webgl_adds_engine_flags_once(monkeypatch):
    monkeypatch.setattr(rendering.sys, "platform", "win32")
    monkeypatch.setenv(rendering.ENV, rendering.SOFTWARE)
    monkeypatch.setenv(rendering.CHROMIUM_FLAGS_ENV, "--some-flag")
    rendering.apply_startup_flags()
    rendering.apply_startup_flags()
    flags = os.environ[rendering.CHROMIUM_FLAGS_ENV].split()
    assert flags == ["--some-flag", *rendering.SOFTWARE_FLAGS]

    monkeypatch.setenv(rendering.ENV, rendering.AUTO)
    monkeypatch.setenv(rendering.CHROMIUM_FLAGS_ENV, "")
    rendering.apply_startup_flags()
    assert os.environ[rendering.CHROMIUM_FLAGS_ENV] == ""  # nothing added unless asked for


# --- Falling back --------------------------------------------------------------------------


@pytest.fixture
def session(tmp_path):
    gdf = synthetic.make_parcels(6)
    parcels = tmp_path / "parcels.parquet"
    gdf.to_parquet(parcels)
    return Session.new(build_dataset(parcel_only_config(inspect(parcels))))


@pytest.fixture
def view(qapp, monkeypatch):
    """A map view whose page loads are recorded instead of made."""
    from land_painter.map import MapView

    monkeypatch.delenv(rendering.ENV, raising=False)
    rendering.MapSettings().save()  # conftest points the settings at a temporary folder
    view = MapView()
    view.loads = []
    monkeypatch.setattr(view, "load", lambda url: view.loads.append(url.toString()))
    yield view
    view._watchdog.stop()


def test_gpu_map_that_never_draws_is_replaced_by_tiles_and_remembered(view):
    problems = []
    view.problem.connect(problems.append)
    view.start()
    assert "renderer=auto" in view.loads[-1]
    assert view._watchdog.isActive()  # a blank page says nothing: silence is what is watched for

    view.bridge.rendererStarted("gpu", "", json.dumps({"webgl2": True, "renderer": "Some GPU"}))
    view.bridge.mapFailed("no graphics context")
    assert "renderer=tiles" in view.loads[-1] and "no graphics context" in unquote(view.loads[-1])
    assert rendering.MapSettings.load().gpu_failed == "no graphics context"
    assert problems == []
    assert "no graphics context" in view.diagnostics()

    # The next start does not try the GPU again...
    view.start()
    assert "renderer=tiles" in view.loads[-1]
    # ...and when tiles cannot be drawn either, there is nothing left but to say so.
    view.bridge.rendererStarted("tiles", "", "{}")
    view.bridge.mapFailed("no canvas")
    assert problems == ["no canvas"]
    assert len(view.loads) == 3  # no further restart


def test_silence_counts_as_failure(view):
    view.start()
    view.bridge.jsReady()
    view.bridge.rendererStarted("gpu", "", "{}")
    view.bridge.reportTiming("fetch", 10.0)
    assert view._watchdog.isActive()
    view._watchdog.timeout.emit()  # nothing drawn in time
    assert "renderer=tiles" in view.loads[-1]


def test_gpu_lost_after_drawing_falls_back_for_this_run_only(view):
    """A remote desktop reconnect takes the GPU away from a map that was working. That says
    nothing about the next start, so it is not remembered."""
    view.start()
    view.bridge.rendererStarted("gpu", "", "{}")
    view.bridge.reportTiming("first_render", 500.0)
    assert not view._watchdog.isActive()
    view.bridge.mapFailed("WebGL context lost")
    assert "renderer=tiles" in view.loads[-1]
    assert rendering.MapSettings.load().gpu_failed == ""


def test_a_restarted_page_is_told_what_the_map_was_showing(qapp, session):
    """The page can be replaced at any time (fallback, or the user switching renderer), so the
    selection, focus and highlight travel in ``meta`` rather than living only in the old page."""
    from land_painter.app import MainWindow

    w = MainWindow(session)
    w._discard_on_close = True
    produce = w.map.scheme_handler._data
    meta = json.loads(produce["meta"]())
    assert meta["selected"] == 0 and meta["focus"] == 0 and meta["highlight"] == []

    child = w.lasso([[-180, -85], [180, -85], [180, 85], [-180, 85]])
    w._select(child)
    w.map_controller.focus_parcels(np.array([1, 2]))
    rings = session.layer.parcel_rings(3)
    w.map_controller.highlight_rings(json.dumps(rings))
    meta = json.loads(produce["meta"]())
    assert meta["selected"] == child and meta["focus"] > 0
    assert [tuple(r) for r in meta["highlight"]] == rings
    # The tile map has no parcel geometry of its own: the rings come as coordinates.
    coords = json.loads(produce["highlight"]())
    start, end = rings[0]
    assert coords[0] == session.layer.positions[2 * start:2 * end].tolist()

    w.map_controller.focus_parcels(None)
    assert json.loads(produce["meta"]())["focus"] == 0
    assert w.map.scheme_handler.tiles is w.map_controller.tiles  # tiles are on offer for this view
    w.close()


def test_renderer_menu_saves_the_choice_and_restarts_the_map(qapp, session, monkeypatch):
    from land_painter.app import MainWindow

    monkeypatch.delenv(rendering.ENV, raising=False)
    settings = rendering.MapSettings(rendering.AUTO, "failed before")
    settings.save()
    w = MainWindow(session)
    w._discard_on_close = True
    loads = []
    monkeypatch.setattr(w.map, "load", lambda url: loads.append(url.toString()))
    actions = {a.text(): a for a in w.map_renderer_group.actions()}
    assert actions["&Automatic"].isChecked()

    actions["&Compatibility (no GPU needed)"].trigger()
    assert rendering.MapSettings.load() == rendering.MapSettings(rendering.TILES, "")
    assert "renderer=tiles" in loads[-1]

    # Picking the GPU is also how to try it again after Automatic gave up on it.
    actions["&GPU"].trigger()
    assert "renderer=gpu" in loads[-1]

    assert rendering.MapSettings.load().renderer == rendering.GPU

    w._copy_map_diagnostics()
    assert "Map renderer in use" in qapp.clipboard().text()
    rendering.MapSettings().save()
    w.close()


def test_tile_map_draws_in_the_real_page(qapp, session):
    """End to end: asked for tiles, the page reports that renderer and draws a first picture
    from tiles fetched over app://, with no WebGL involved."""
    from land_painter.app import MainWindow

    w = MainWindow(session)
    w._discard_on_close = True
    w.resize(900, 600)
    w.show()
    timings, started, problems = [], [], []
    w.timing.connect(lambda name, ms: timings.append(name))
    w.map.rendererChanged.connect(lambda name, reason: started.append(name))
    w.map.problem.connect(problems.append)
    w.map.start(rendering.TILES)
    drawn = spin(qapp, lambda: started[-1:] == ["tiles"] and "first_render" in timings, seconds=60)
    assert problems == []
    assert drawn, f"the tile map did not draw: started={started} timings={timings}"
    assert w.map_controller.tiles._kept  # the page fetched parcel tiles

    # The picture has parcels in it: the canvas is not one flat color.
    result = []
    w.map.page().runJavaScript(
        "(() => { const c = document.getElementById('map2d'); "
        "const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; "
        "const seen = new Set(); "
        "for (let i = 0; i < d.length; i += 4 * 97) seen.add(d[i] << 16 | d[i + 1] << 8 | d[i + 2]); "
        "return seen.size; })()", result.append)
    assert spin(qapp, lambda: bool(result))
    assert result[0] > 1
    w.close()


# --- Fading the neighborhoods not selected ------------------------------------------------


def test_fading_is_remembered_and_kept_when_the_renderer_changes(tmp_path):
    path = tmp_path / "map.json"
    assert rendering.MapSettings.load(path).fade_others  # on unless turned off
    rendering.MapSettings(rendering.TILES, fade_others=False).save(path)
    assert not rendering.MapSettings.load(path).fade_others
    path.write_text('{"renderer": "tiles", "fade_others": "no"}')
    assert rendering.MapSettings.load(path).fade_others


def run_js(qapp, page, script):
    result = []
    page.runJavaScript(script, result.append)
    assert spin(qapp, lambda: bool(result)), script
    return result[0]


def test_other_neighborhoods_fade_in_the_real_page(qapp, session):
    """The selected neighborhood and those under it keep their colors; the rest go mostly grey,
    in both renderers (they share LP.neighborhoodColors). The View menu turns it off and on."""
    from land_painter.app import MainWindow

    w = MainWindow(session)
    w._discard_on_close = True
    w.resize(900, 600)
    w.show()
    timings = []
    w.timing.connect(lambda name, ms: timings.append(name))
    w.map.start(rendering.TILES)
    assert spin(qapp, lambda: "first_render" in timings, seconds=60)
    page = w.map.page()

    # Everything (0) > A (1) > A1 (2), and Everything > B (3): A selected.
    palette = json.dumps([{"parent": None, "color": [200, 200, 200]}, {"parent": 0, "color": [255, 0, 0]},
                          {"parent": 1, "color": [0, 0, 255]}, {"parent": 0, "color": [0, 160, 0]}])

    def colors(selected, fade):  # as JSON: an array does not come back from the page as a list
        flat = json.loads(run_js(qapp, page, "JSON.stringify(Array.from("
                                             f"LP.neighborhoodColors({palette}, {selected}, {str(fade).lower()})))"))
        return [tuple(flat[i:i + 4]) for i in range(0, len(flat), 4)]

    faded = colors(1, True)
    assert faded[1] == (255, 0, 0, 165) and faded[2] == (0, 0, 255, 165)  # A and what is under it
    r, g, b, a = faded[3]
    # B: mostly grey (its color less than half as strong as it was), a hint of green, and as visible.
    assert a == 75 and max(r, g, b) - min(r, g, b) < 160 / 2 and g > r
    assert colors(1, False) == [(200, 200, 200, 75), (255, 0, 0, 165), (0, 0, 255, 75), (0, 160, 0, 75)]
    assert colors(0, True) == [(200, 200, 200, 165), (255, 0, 0, 75), (0, 0, 255, 75), (0, 160, 0, 75)]

    # In the page: the menu switch reaches the map at once, and is remembered.
    # Two neighborhoods side by side, so that one is left to fade when the other is selected.
    x0, _, x1, _ = session.layer.bounds
    middle = (x0 + x1) / 2
    child = w.lasso([[-180, -85], [middle, -85], [middle, 85], [-180, 85]])
    w._select(0)
    assert w.lasso([[middle, -85], [180, -85], [180, 85], [middle, 85]]) is not None
    w._select(child)
    lut = "JSON.stringify(Array.from(LP.state.luts.plain))"
    assert spin(qapp, lambda: run_js(qapp, page, "LP.state.selected") == child)
    with_fade = run_js(qapp, page, lut)
    assert w.act_fade_others.isChecked()
    w.act_fade_others.setChecked(False)
    assert spin(qapp, lambda: run_js(qapp, page, "LP.state.fade") is False)
    assert run_js(qapp, page, lut) != with_fade
    assert not rendering.MapSettings.load().fade_others
    assert json.loads(w.map.scheme_handler._data["meta"]())["fade"] is False  # for a restarted page too
    w.act_fade_others.setChecked(True)
    assert spin(qapp, lambda: run_js(qapp, page, lut) == with_fade)
    w.close()
