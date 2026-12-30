"""The Land/building split check window: its order, checking off the UI thread, and its layout."""

import os
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from land_painter.split import APP, IMPORTED, GroupRow, SplitCheck, Variance
from land_painter.ui import section as sections


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def fresh(tmp_path, monkeypatch):
    monkeypatch.setattr(sections, "settings_path", lambda: tmp_path / "state" / "sections.json")


def result(unit="Area", omega2=0.2):
    rows = [GroupRow(name, 9, ratio, 2.5, None) for name, ratio in (("Mill", 10.5), ("Airport", 1.2), ("West", 0.9))]
    return SplitCheck(unit, 27, 1, 3, 1.1, Variance(27, 3, omega2, omega2, omega2), Variance(27, 3, .25, .25, .25),
                      groups=rows)


class Checks:
    """Stands in for ``split_check``: each check waits to be let go. ``units`` are those asked for."""

    def __init__(self):
        self.units, self.threads, self.held = [], [], False
        self.go = threading.Event()

    def __call__(self, _dataset, _land, _ids, _names, unit):
        self.units.append(unit)
        self.threads.append(threading.current_thread())
        if self.held:
            assert self.go.wait(10)
        return result(unit)


@pytest.fixture
def checks(monkeypatch):
    from land_painter.ui import split_check

    checks = Checks()
    monkeypatch.setattr(split_check, "split_check", checks)
    monkeypatch.setattr(split_check, "parcel_groups", lambda _session, _by: (np.zeros(3, dtype=int), {}))
    monkeypatch.setattr(split_check, "SHOW_AFTER", 0)
    yield checks
    checks.go.set()


def make():
    from land_painter.ui.split_check import SplitCheckDialog

    dataset = SimpleNamespace(neighborhood_codes=lambda: ["a"], unit_names=lambda: ["Lot", "Area", "Frontage"])
    return SplitCheckDialog(SimpleNamespace(dataset=dataset, land_values=np.ones(3)))


def until(app, true):
    end = time.monotonic() + 10
    while not true():
        assert time.monotonic() < end
        app.processEvents()
        time.sleep(0.002)


def faded(dialog):
    return dialog.reading.graphicsEffect().isEnabled()


def test_the_highest_ratio_comes_first_until_sorted_otherwise(qapp, checks):
    from PySide6.QtCore import Qt

    dialog = make()

    def names():
        dialog._show(result())
        return [dialog.groups.item(row, 0).text() for row in range(3)]

    assert names() == ["Mill", "Airport", "West"]
    dialog.groups.sortByColumn(0, Qt.SortOrder.AscendingOrder)
    assert names() == ["Airport", "Mill", "West"]  # a choice of order is kept on the next check
    dialog.close()


def test_checks_on_opening_and_on_a_change_without_blocking(qapp, checks):
    checks.held = True
    dialog = make()
    dialog.show()  # the window is up before there is a result
    assert dialog.groups.rowCount() == 0 and "Checking" in dialog.answer.text()
    until(qapp, lambda: dialog._notice.isVisible())
    assert dialog.stop_button.text() == "Cancel" and dialog.progress.isVisible()
    checks.go.set()
    until(qapp, lambda: dialog._shown == (IMPORTED, "Area"))
    assert dialog._notice.isHidden() and not faded(dialog) and dialog.groups.rowCount() == 3
    assert threading.main_thread() not in checks.threads

    checks.go.clear()
    dialog.unit.setCurrentText("Frontage")
    assert faded(dialog) and dialog.groups.rowCount() == 3  # the results so far stay up
    dialog.group_by.setCurrentIndex(dialog.group_by.findData(APP))
    dialog.unit.setCurrentText("Lot")
    checks.go.set()
    until(qapp, lambda: dialog._shown == (APP, "Lot"))
    assert checks.units == ["Area", "Frontage", "Lot"]  # one in between was never started
    assert not faded(dialog) and "per lot" in dialog.summary_table.item(1, 0).text()
    dialog.close()


def test_cancel_and_check_again(qapp, checks):
    dialog = make()
    dialog.show()
    until(qapp, lambda: dialog._shown is not None)
    checks.held = True
    dialog.unit.setCurrentText("Frontage")
    until(qapp, lambda: dialog._notice.isVisible())
    dialog.stop_button.click()
    assert "Cancelled" in dialog.status.text() and dialog.progress.isHidden() and faded(dialog)
    checks.go.set()
    until(qapp, lambda: not dialog._job.busy)
    assert dialog._shown == (IMPORTED, "Area") and "per area" in dialog.summary_table.item(1, 0).text()

    dialog.stop_button.click()  # Check again
    until(qapp, lambda: dialog._shown == (IMPORTED, "Frontage"))
    assert dialog._notice.isHidden() and not faded(dialog)

    checks.go.clear()
    dialog.unit.setCurrentText("Lot")
    until(qapp, lambda: dialog._notice.isVisible())
    dialog.stop_button.click()
    asked = len(checks.units)
    dialog.unit.setCurrentText("Frontage")  # back to the results that are up: nothing to check
    assert dialog._notice.isHidden() and not faded(dialog) and len(checks.units) == asked

    dialog.unit.setCurrentText("Area")
    dialog.close()  # while it checks: the result is dropped
    checks.go.set()
    until(qapp, lambda: not dialog._job.busy)
    assert dialog._shown == (IMPORTED, "Frontage")


def test_answers_and_title_bars(qapp, checks):
    dialog = make()
    title = dialog.variance_section.title
    dialog._show(result())
    assert title.warns and "booked as building" in title.summary and not dialog.where.isHidden()
    assert "0.80×" in dialog.reading.text() and "1 neighborhoods with fewer than 5" in dialog.reading.text()
    assert dialog.groups_section.title.summary == "3 · highest Mill 10.50"
    dialog._show(result(omega2=0.01))
    assert not title.warns and "barely" in title.summary and dialog.where.isHidden()
    dialog._show(SplitCheck("Area", problem="Needs depreciated cost mapped when the session is created."))
    assert title.warns and "Needs depreciated cost" in dialog.answer.text() and dialog.reading.isHidden()
    assert dialog.groups_section.title.summary == "none"
    dialog._show(SplitCheck("Area", 27, median_ratio=1.0))
    assert not title.warns and title.summary == "not enough data"
    assert dialog.settings_section.title.summary == "imported codes · land per area"
    dialog.close()


def test_beside_when_wide_and_above_when_narrow(qapp, checks):
    from PySide6.QtCore import QRect

    dialog = make()
    dialog.screen = lambda: SimpleNamespace(availableGeometry=lambda: QRect(0, 0, 2560, 1400))
    dialog.show()
    until(qapp, lambda: dialog._shown is not None)
    for _ in range(5):
        qapp.processEvents()
    body = dialog.body
    assert body.beside and body.second.sections == [dialog.groups_section]
    for table in (dialog.summary_table, dialog.groups):
        assert table.horizontalScrollBar().maximum() == 0 and table.verticalScrollBar().maximum() == 0
    dialog.resize(dialog.minimumWidth(), 640)
    for _ in range(5):
        qapp.processEvents()
    assert not body.beside and body.first.sections == [*body.settings, dialog.groups_section]
    assert body.first.width() <= body.first_scroll.viewport().width()
    assert dialog.summary_table.verticalScrollBar().maximum() == 0
    dialog.close()
