"""Searchable drop-downs: typing narrows the list, and only a real entry is ever chosen (offscreen)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402
from test_app import qapp  # noqa: F401, E402 - fixture

FIELDS = ["Lake frontage", "Lot area", "Canal frontage", "Year built"]


@pytest.fixture
def box(qapp):  # noqa: F811
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QLineEdit, QVBoxLayout, QWidget

    from land_painter.ui.search_combo import SearchCombo

    window = QWidget()
    layout = QVBoxLayout(window)
    combo = SearchCombo(blank_none=True)
    combo.addItem("Choose…", None)
    combo.addItem("— Land —")
    combo.model().item(1).setEnabled(False)  # a heading
    for name in FIELDS:
        combo.addItem(name, name.lower())
    elsewhere = QLineEdit()
    layout.addWidget(combo)
    layout.addWidget(elsewhere)
    window.show()
    QTest.qWaitForWindowExposed(window)
    combo.elsewhere = elsewhere
    combo.changes = []
    combo.currentIndexChanged.connect(combo.changes.append)
    yield combo
    window.close()


def type_in(qapp, combo, text):  # noqa: F811
    from PySide6.QtTest import QTest

    combo.lineEdit().setFocus()
    combo.lineEdit().selectAll()
    QTest.keyClicks(combo.lineEdit(), text)
    qapp.processEvents()


def matches(combo):
    model = combo.completer().popup().model()
    return [model.index(r, 0).data() for r in range(model.rowCount())]


def test_none_shows_as_a_placeholder(box):
    assert box.currentText() == "Choose…" and box.lineEdit().text() == ""
    assert box.lineEdit().placeholderText() == "Choose…"


def test_typing_shows_what_contains_it_and_choosing_one_picks_it(qapp, box):  # noqa: F811
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    type_in(qapp, box, "FRONT")
    popup = box.completer().popup()
    assert popup.isVisible() and matches(box) == ["Lake frontage", "Canal frontage"]
    assert box.changes == []  # nothing is told about half-typed text
    QTest.keyClick(popup, Qt.Key.Key_Down)
    QTest.keyClick(popup, Qt.Key.Key_Down)
    QTest.keyClick(popup, Qt.Key.Key_Return)
    qapp.processEvents()
    assert box.currentText() == "Canal frontage" and box.currentData() == "canal frontage"
    assert box.changes == [4]


def test_headings_are_never_offered(qapp, box):  # noqa: F811
    type_in(qapp, box, "land")
    assert matches(box) == []


def test_text_that_names_nothing_is_put_back(qapp, box):  # noqa: F811
    box.setCurrentIndex(3)
    type_in(qapp, box, "zzz")
    box.elsewhere.setFocus()
    qapp.processEvents()
    assert box.currentText() == "Lot area" and box.lineEdit().text() == "Lot area" and box.changes == [3]


def test_a_name_typed_out_in_full_is_chosen(qapp, box):  # noqa: F811
    type_in(qapp, box, "year built")
    box.completer().popup().hide()
    box.elsewhere.setFocus()
    qapp.processEvents()
    assert box.currentText() == "Year built" and box.changes == [5]


def test_set_current_text_chooses_the_entry(box):
    box.setCurrentText("Lot area")
    assert box.currentIndex() == 3
    box.setCurrentText("nothing like it")
    assert box.currentIndex() == 3


def test_a_required_column_starts_blank(qapp):  # noqa: F811
    from land_painter.data.config import ColumnRef
    from land_painter.ui.upload import CHOOSE_LABEL, ColumnCombo

    refs = [(ColumnRef("p.parquet", c), c) for c in ("parcel_id", "zoning")]
    required = ColumnCombo(refs, required=True)
    assert required.ref() is None and required.lineEdit().text() == ""
    assert required.lineEdit().placeholderText() == CHOOSE_LABEL
    required.set_ref(refs[1][0])
    assert required.lineEdit().text() == "zoning"
    required.show()
    required.set_needed(True)  # the outline is laid over the text that can be typed in, not under it
    qapp.processEvents()
    image = required.grab().toImage()
    assert image.pixelColor(1, required.height() // 2) == image.pixelColor(required.width() // 2, 1) != "#ffffff"
    required.set_needed(False)
    assert not required._outline.isVisible()
    required.close()
    optional = ColumnCombo(refs, allow_none=True)
    assert optional.lineEdit().text() == optional.currentText() != ""  # "(none)" is a choice like any other
