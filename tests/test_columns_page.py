"""The upload wizard's columns page: one scroll of sections, each checked off (offscreen)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import polars as pl
import pytest
from test_core import synthetic

N = 12


@pytest.fixture(scope="module")
def qapp():
    widgets = pytest.importorskip("PySide6.QtWidgets")
    return widgets.QApplication.instance() or widgets.QApplication([])


@pytest.fixture
def wizard(qapp, tmp_path):
    """The wizard at its columns page. ``key`` is what the parcel file calls its key."""
    from land_painter.app import dispose
    from land_painter.ui.upload import UploadWizard

    opened = []

    def make(key="key", indicator=("Y", "N"), sales=True):
        parcels = synthetic.make_parcels(N).rename(columns={"key": key})
        parcels.insert(0, "town", [f"T{i % 3}" for i in range(N)])
        parcels["area"] = [100.0 + i for i in range(N)]
        parcels.to_parquet(tmp_path / "parcels.parquet")
        files = [str(tmp_path / "parcels.parquet")]
        if sales:
            pl.DataFrame({"key": [f"P{i}" for i in range(N)], "sale_price": [1000.0 + i for i in range(N)],
                          "sale_date": ["2024-01-15"] * N, "vacant": [indicator[i % 2] for i in range(N)],
                          "is_vacant": [str(i % 2) for i in range(N)]}).write_csv(tmp_path / "sales.csv")
            files.append(str(tmp_path / "sales.csv"))
        w = UploadWizard(files)
        opened.append(w)
        w.resize(1000, 560)
        w.show()
        w.next()
        settle(qapp)
        return w, w.columns_page

    yield make
    for w in opened:
        w.close()
        dispose(w)


def settle(app, seconds=0.0):
    import time

    end = time.monotonic() + seconds
    for _ in range(6):
        app.processEvents()
    while time.monotonic() < end:
        app.processEvents()


def can_go_on(w):
    return w.button(w.WizardButton.NextButton).isEnabled()


def by_name(page):
    return {check.name: check for check in page.checks.checks}


def test_next_waits_for_every_section(qapp, wizard):
    w, page = wizard()
    assert list(by_name(page)) == ["Parcel keys", "Sales", "Improvement costs", "Current roll values",
                                   "Units of measure", "Existing neighborhoods"]
    assert not can_go_on(w) and "0 of 6 checked. Next to check: Parcel keys" in page.checks.status.text()
    for i, check in enumerate(page.checks.checks):
        assert not can_go_on(w) and check.section.title.status[0] == "not checked yet"
        check.button.click()
        assert check.section.title.status[0] == "✓ checked" and not check.button.isEnabled()
        assert check.section.title.summary.startswith("✓ ") and page.isComplete() == (i == 5)
    assert can_go_on(w) and "All 6 sections checked" in page.checks.status.text()

    w.next()
    w.back()
    assert can_go_on(w)  # nothing changed: still checked


def test_a_key_that_is_not_recognized_is_left_to_the_user(qapp, wizard):
    w, page = wizard(key="zzref")
    check = by_name(page)["Parcel keys"]
    assert page.parcel_key.ref() is None and page.parcel_key.currentText() == "Choose a column"
    assert page.parcel_key.needed and not check.button.isEnabled()
    assert check.section.title.warns and check.section.title.summary == "choose the key in parcels.parquet"
    assert "Before you go on: choose the key in parcels.parquet" in page.checks.status.text()

    for other in page.checks.checks[1:]:
        other.button.click()
    assert not can_go_on(w)
    page.parcel_key.setCurrentText("zzref")
    assert not page.parcel_key.needed and check.button.isEnabled() and not can_go_on(w)
    check.button.click()
    assert can_go_on(w) and page.build_config().parcel_key == "zzref"
    page.parcel_key.setCurrentIndex(0)  # taken back
    assert not can_go_on(w) and page.parcel_key.needed


def test_what_is_missing_can_be_gone_to(qapp, wizard):
    w, page = wizard(indicator=("A", "B"))
    w.activateWindow()
    sales = by_name(page)["Sales"]
    sales.section.set_collapsed(True)
    page.checks.status.linkActivated.emit("next")
    settle(qapp, 0.4)
    assert not sales.section.collapsed and page.vacant_value.needed
    assert page.focusWidget() in (page.vacant_value, page.vacant_value.lineEdit())
    assert page.checks.scroll.verticalScrollBar().value() == sales.section.y()


def test_a_new_indicator_must_be_checked_again(qapp, wizard):
    w, page = wizard()
    for check in page.checks.checks:
        check.button.click()
    assert can_go_on(w) and page.vacant_value.currentText() == "Y"
    page.sale_vacant.setCurrentText("is_vacant")
    assert page.vacant_value.currentText() == "1" and not can_go_on(w)  # a guess nobody has looked at
    by_name(page)["Sales"].button.click()
    assert can_go_on(w)


def test_blanks_are_said_on_the_button(qapp, wizard):
    _, page = wizard(sales=False)
    checks = by_name(page)
    assert "Sales" not in checks
    assert checks["Improvement costs"].button.text() == "Looks right, leave 2 blank"
    assert checks["Units of measure"].button.text() == "Looks right, leave 3 blank"
    page.unit_list.remove("Road frontage")
    assert checks["Units of measure"].button.text() == "Looks right, leave 2 blank"
    page.neighborhood.setCurrentText("town")
    assert checks["Existing neighborhoods"].button.text() == "Looks right"
    assert checks["Existing neighborhoods"].section.title.summary == "Not checked yet: town"


def test_changed_files_clear_the_checks_and_keep_the_choices(qapp, wizard):
    from PySide6.QtCore import Qt

    from land_painter.data.config import ROLE_ATTRIBUTES

    w, page = wizard(key="zzref")
    page.parcel_key.setCurrentText("zzref")
    page.sale_price.setCurrentText("sale_date")  # odd, but chosen
    for check in page.checks.checks:
        check.button.click()
    w.next()
    w.back()
    w.back()
    w.files_page.table.item(0, w.files_page.ROLE_COLUMNS[ROLE_ATTRIBUTES]).setCheckState(Qt.CheckState.Checked)
    w.next()
    assert page.parcel_key.currentText() == "zzref" and page.sale_price.currentText() == "sale_date"
    assert not can_go_on(w) and not any(check.checked for check in page.checks.checks)
    assert len(page.checks.checks) == 6


def test_the_bar_names_what_is_further_down(qapp, wizard):
    w, page = wizard()
    checks, bar = page.checks, page.checks.scroll.verticalScrollBar()
    assert bar.maximum() > 0 and checks.more.isVisible()
    # Wide enough for the names, measured in the font at hand (the offscreen one is about twice
    # as wide as Segoe UI, so a fixed width would test the machine rather than the bar).
    names = "4 more sections below: Improvement costs, Current roll values, Units of measure, Existing neighborhoods"
    w.resize(w.width() - checks.width() + checks.more.fontMetrics().horizontalAdvance(f"▼  {names}") + 60,
             w.height())
    settle(qapp)
    assert "Existing neighborhoods" in checks.more.text()
    w.resize(500, w.height())  # too narrow to name them: just how many
    settle(qapp)
    assert checks.more.isVisible() and checks.more.text().endswith("sections below")
    w.resize(1000, w.height())
    settle(qapp)
    for _ in range(8):
        if checks.more.isVisible():
            before = bar.value()
            checks.more.click()
            settle(qapp, 0.35)
            assert bar.value() > before
    assert not checks.more.isVisible() and bar.value() == bar.maximum()
    bar.setValue(0)
    settle(qapp)
    assert checks.more.isVisible()
    for check in checks.checks:
        check.section.set_collapsed(True)
    settle(qapp)
    assert not checks.more.isVisible()  # all of them fit


def test_the_wheel_never_changes_a_choice(qapp, wizard):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent

    _, page = wizard()
    page.window().activateWindow()
    for combo in (page.sale_price, page.vacant_value, page.unit_combos["Area"]):
        combo.setFocus()  # as just after choosing from it
        before = combo.currentIndex()
        for turn in (-120, 120):
            qapp.sendEvent(combo, QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPoint(), QPoint(0, turn),
                                              Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                                              Qt.ScrollPhase.NoScrollPhase, False))
            assert combo.currentIndex() == before
