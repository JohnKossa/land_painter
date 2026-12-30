"""Recent sessions and remembered folders: what is kept, the start window, and the menu."""

import time
from datetime import datetime
from pathlib import Path

import pytest
from test_app import qapp, session  # noqa: F401  (fixtures)

from land_painter.ui import recent


@pytest.fixture(autouse=True)
def settings(tmp_path, monkeypatch):
    path = tmp_path / "state" / "recent.json"
    monkeypatch.setattr(recent, "settings_path", lambda: path)
    return path


def files(tmp_path, *names):
    """Session files (empty: nothing reads them) used in this order, so the last is listed first."""
    paths = [tmp_path / f"{name}.lpsession" for name in names]
    for i, path in enumerate(paths):
        path.touch()
        recent.add(path, 1000 * (i + 1))
    return [str(p) for p in paths]


def test_latest_first_once_each_and_no_more_than_the_limit(tmp_path):
    a, b = files(tmp_path, "a", "b")
    assert [s.path for s in recent.load()] == [b, a] and recent.load()[1].parcels == 1000
    recent.add(tmp_path / "x" / ".." / "a.lpsession", 5)  # the same file, put another way
    assert [(s.path, s.parcels) for s in recent.load()] == [(a, 5), (b, 2000)]
    assert [s.path for s in recent.others(a)] == [b] and len(recent.others(None)) == 2
    recent.remove(a)
    assert [s.path for s in recent.load()] == [b] and Path(a).exists()
    files(tmp_path, *(f"n{i}" for i in range(recent.LIMIT + 3)))
    assert len(recent.load()) == recent.LIMIT
    recent.clear()
    assert recent.load() == [] and recent.folder(recent.SESSIONS) == str(tmp_path)  # the folder is kept


@pytest.mark.parametrize("text", ["", "nope", "[]", '{"sessions": 3, "folders": []}',
                                  '{"sessions": [1, {"path": "a"}, {"path": "a", "opened": "?", "parcels": 1}]}'])
def test_damaged_settings_mean_nothing_remembered(settings, text):
    settings.parent.mkdir()
    settings.write_text(text)
    assert recent.load() == [] and recent.folder(recent.DATA) == ""
    recent.remember_folder(recent.DATA, settings)
    assert recent.folder(recent.DATA) == str(settings.parent)


def test_folders_are_kept_apart_and_dropped_when_gone(tmp_path):
    (tmp_path / "in").mkdir()
    recent.remember_folder(recent.DATA, tmp_path / "in" / "p.parquet")
    recent.remember_folder(recent.EXPORTS, tmp_path / "out.csv")
    assert (recent.folder(recent.DATA), recent.folder(recent.EXPORTS)) == (str(tmp_path / "in"), str(tmp_path))
    (tmp_path / "in").rmdir()
    assert recent.folder(recent.DATA) == ""


def test_a_drive_that_does_not_answer_is_not_waited_for(tmp_path, monkeypatch):
    slow, here, gone = files(tmp_path, "slow", "here", "gone")
    Path(gone).unlink()
    there = recent.os.path.exists

    def exists(path):
        if path == slow:
            time.sleep(2)
        return there(path)

    monkeypatch.setattr(recent.os.path, "exists", exists)
    t0 = time.monotonic()
    assert recent.missing(recent.load(), wait=0.2) == {gone}
    assert time.monotonic() - t0 < 1.5


def test_when_text():
    now = datetime(2026, 1, 2, 9, 0)
    said = {"2026-01-02T00:05:00": "Today 12:05 AM", "2026-01-02T14:30:00": "Today 2:30 PM",
            "2026-01-01T23:59:00": "Yesterday", "2025-12-09T10:00:00": "Dec 9, 2025", "2026-01-05T08:00:00": "Jan 5"}
    assert {k: recent.when_text(k, now) for k in said} == said


def click(window, row, on_cross=False, double=False):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from land_painter.ui.start_window import cross_rect

    rect = window.list.visualItemRect(window.list.item(row))
    at = cross_rect(rect).center() if on_cross else rect.center()
    QTest.mouseClick(window.list.viewport(), Qt.MouseButton.LeftButton, pos=at)
    if double:
        QTest.mouseDClick(window.list.viewport(), Qt.MouseButton.LeftButton, pos=at)


def test_the_start_window(qapp, tmp_path):  # noqa: F811
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from land_painter.ui.start_window import StartWindow

    a, b, c, d = files(tmp_path, "a", "b", "c", "d")
    Path(c).unlink()
    window = StartWindow()
    window.show()
    qapp.processEvents()
    assert [window.list.item(i).text() for i in range(4)] == ["d", "c", "b", "a"]
    click(window, 1)  # gone: says so, and stays
    assert window.isVisible() and window.path is None and "isn't there" in window.note.text()
    window.list.setCurrentRow(1)
    QTest.keyClick(window.list, Qt.Key.Key_Return)  # nor does Enter start a new session instead
    assert window.isVisible()
    click(window, 1, on_cross=True, double=True)  # only one goes, though another moved up under the cursor
    assert [s.path for s in recent.load()] == [d, b, a] and window.list.count() == 3 and window.isVisible()
    window.list.setCurrentRow(2)
    QTest.keyClick(window.list, Qt.Key.Key_Delete)
    assert [s.path for s in recent.load()] == [d, b] and Path(a).exists()
    click(window, 1)
    assert not window.isVisible() and window.result() and window.path == b

    new = StartWindow()
    new.new_button.click()
    assert new.result() and new.path is None


@pytest.mark.parametrize("base, text, highlight", [
    ("#ffffff", "#000000", "#0078d7"), ("#ffffff", "#000000", "#308cc6"),  # Windows, Fusion
    ("#1e1e1e", "#ffffff", "#0078d7"), ("#000000", "#ffffff", "#308cc6")])
def test_rows_can_be_read_in_every_theme(qapp, base, text, highlight):  # noqa: F811
    from PySide6.QtGui import QColor, QPalette

    from land_painter.ui.start_window import row_colors

    def light(color):
        parts = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in color.getRgbF()[:3]]
        return 0.2126 * parts[0] + 0.7152 * parts[1] + 0.0722 * parts[2] + 0.05

    before, palette = qapp.palette(), QPalette()
    for role, color in ((QPalette.ColorRole.Base, base), (QPalette.ColorRole.Window, base),
                        (QPalette.ColorRole.Text, text), (QPalette.ColorRole.Highlight, highlight),
                        (QPalette.ColorRole.HighlightedText, "#ffffff")):
        palette.setColor(role, QColor(color))
    qapp.setPalette(palette)
    try:
        fills = set()
        for state in ((False, False), (False, True), (True, False)):
            fill, *inks = row_colors(palette, *state)
            fills.add(fill.name())
            for ink in inks:
                a, b = sorted((light(fill), light(ink)))
                assert b / a >= 4.5, (state, fill.name(), ink.name())
        assert len(fills) == 3  # each state shows
    finally:
        qapp.setPalette(before)


def test_starting_the_app(qapp, tmp_path, monkeypatch):  # noqa: F811
    from land_painter import app
    from land_painter.ui import start_window

    asked, answers = [], []

    class Window:
        def __init__(self):
            self.path = None

        def exec(self):
            accepted, self.path = answers.pop(0)
            return accepted

        def deleteLater(self):
            pass

    monkeypatch.setattr(start_window, "StartWindow", Window)
    monkeypatch.setattr(app, "new_session", lambda: asked.append("new"))
    monkeypatch.setattr(app, "open_session", lambda path: asked.append(path) or (path == "good" and "session") or None)
    assert app.start() is None and asked == ["new"]  # nothing recent: straight to the wizard
    files(tmp_path, "a")
    answers[:] = [(1, None), (1, "bad"), (1, "good")]  # a wizard cancelled, a file that fails, one that opens
    assert app.start() == "session" and asked == ["new", "new", "bad", "good"]
    answers[:] = [(0, None)]
    assert app.start() is None and len(asked) == 4


def test_saving_opening_and_the_menu(qapp, session, tmp_path, monkeypatch):  # noqa: F811
    from PySide6.QtWidgets import QFileDialog

    from land_painter.app import MainWindow, open_session

    other, gone = files(tmp_path, "R&D", "gone")
    Path(gone).unlink()
    window = MainWindow(session)
    window._discard_on_close = True
    dialogs = []
    mine = tmp_path / "work" / "mine.lpsession"
    mine.parent.mkdir()
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda _p, _t, at, _f: dialogs.append(at) or (str(mine), ""))
    assert window._save_as() and dialogs == [str(tmp_path)]
    assert recent.load()[0].path == str(mine) and recent.load()[0].parcels == session.layer.n_parcels
    assert recent.folder(recent.SESSIONS) == str(mine.parent)

    window.recent_menu.aboutToShow.emit()
    entries = [a for a in window.recent_menu.actions() if a.toolTip() in (other, gone, str(mine))]
    assert [(a.toolTip(), a.isEnabled()) for a in entries] == [(gone, False), (other, True)]  # not this one
    assert entries[1].text().startswith("R&&D\t") and entries[0].text() == "gone\tFile not found"
    opened = []
    monkeypatch.setattr(window, "_open_recent", opened.append)
    entries[1].trigger()
    assert opened == [other]
    window.recent_menu.actions()[-1].trigger()
    assert recent.load() == []
    window.recent_menu.aboutToShow.emit()
    assert window.recent_menu.actions()[0].text() == "No other recent sessions"
    window.close()

    assert open_session(str(mine)) is not None
    assert [s.path for s in recent.load()] == [str(mine)]
