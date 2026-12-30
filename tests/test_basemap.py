import json

from land_painter.map import basemap
from land_painter.map.basemap import BasemapSettings


def test_default_is_openstreetmap(tmp_path):
    config = BasemapSettings.load(tmp_path / "missing.json").page_config()
    assert config["urls"] == [basemap.OSM_URL]
    assert config["maxZoom"] == 19
    assert "OpenStreetMap" in config["attribution"]


def test_none_draws_no_basemap(tmp_path):
    path = tmp_path / "basemap.json"
    BasemapSettings(source=basemap.NONE).save(path)
    assert BasemapSettings.load(path).page_config() is None


def test_custom_round_trips_and_escapes_its_credit_line(tmp_path):
    path = tmp_path / "basemap.json"
    BasemapSettings(basemap.CUSTOM, "https://example.com/{z}/{x}/{y}.png?key=abc", 18,
                    "County <GIS> & Imagery").save(path)
    config = BasemapSettings.load(path).page_config()
    assert config == {"urls": ["https://example.com/{z}/{x}/{y}.png?key=abc"], "maxZoom": 18,
                      "attribution": "County &lt;GIS&gt; &amp; Imagery", "desaturate": basemap.DESATURATE}


def test_broken_custom_url_falls_back_to_openstreetmap(tmp_path):
    path = tmp_path / "basemap.json"
    path.write_text('{"source": "custom", "custom_url": "https://example.com/tiles.png"}', encoding="utf-8")
    assert BasemapSettings.load(path).source == basemap.OSM


def test_garbage_file_loads_defaults(tmp_path):
    path = tmp_path / "basemap.json"
    path.write_text("[1, 2", encoding="utf-8")
    assert BasemapSettings.load(path) == BasemapSettings()


def test_basemap_menu_saves_the_choice_and_restarts_the_map(tmp_path, monkeypatch):
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from test_core import synthetic

    from land_painter.app import MainWindow
    from land_painter.data.config import parcel_only_config
    from land_painter.data.dataset import build_dataset
    from land_painter.data.sources import inspect
    from land_painter.session import Session

    QApplication.instance() or QApplication([])
    parcels = tmp_path / "parcels.parquet"
    synthetic.make_parcels(6).to_parquet(parcels)
    w = MainWindow(Session.new(build_dataset(parcel_only_config(inspect(parcels)))))
    w._discard_on_close = True
    loads = []
    monkeypatch.setattr(w.map, "load", lambda url: loads.append(url.toString()))
    meta = lambda: json.loads(w.map.scheme_handler._data["meta"]())  # noqa: E731
    assert w.basemap_actions[basemap.NONE].isChecked()  # conftest turns the street map off
    assert meta()["basemap"] is None

    w.basemap_actions[basemap.OSM].trigger()
    assert BasemapSettings.load().source == basemap.OSM
    assert loads and meta()["basemap"]["urls"] == [basemap.OSM_URL]

    # Cancelling the custom source dialog keeps what was chosen before.
    monkeypatch.setattr(w, "_ask_custom_basemap", lambda settings: False)
    w.basemap_actions[basemap.CUSTOM].trigger()
    assert BasemapSettings.load().source == basemap.OSM
    assert w.basemap_actions[basemap.OSM].isChecked()

    BasemapSettings(source=basemap.NONE).save()
    w.close()


def test_url_problem():
    assert basemap.url_problem("https://example.com/{z}/{x}/{y}.png") == ""
    assert "https://" in basemap.url_problem("example.com/{z}/{x}/{y}.png")
    assert "{y}" in basemap.url_problem("https://example.com/{z}/{x}.png")
