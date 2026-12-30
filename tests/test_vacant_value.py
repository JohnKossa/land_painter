"""The upload wizard must not guess which value marks a vacant sale unless it is plain."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import polars as pl
import pytest

from land_painter.data.config import suggest_vacant_value


@pytest.mark.parametrize("column, values, expected", [
    ("vacant", ["N", "Y"], "Y"),
    ("vacant_sale", ["false", "true"], "true"),
    ("is_vacant", ["0", "1"], "1"),
    ("VacantFlag", ["No", "YES"], "YES"),
    ("sale_type", ["Improved", "Vacant"], "Vacant"),
    ("sale_type", ["IMPROVED LAND", "VACANT LAND"], "VACANT LAND"),
    ("vi_cd", ["I", "V"], "V"),
    ("vacant", ["N ", "Y "], "Y "),  # padded, and kept so
    ("improved", ["Y", "N"], "N"),
    ("is_improved", ["true", "false"], "false"),
    # Not plain
    ("sale_type", ["Y", "N"], None),
    ("vacant_or_improved", ["1", "0"], None),
    ("not_vacant", ["Y", "N"], None),
    ("vacant", ["A", "B"], None),
    ("vacant", ["Y", "yes", "N"], None),
    ("sale_type", ["Vacant land", "Vacant commercial", "Improved"], None),
    ("sale_type", ["Not vacant", "Vacated"], None),
    ("grade", ["V", "X"], None),
    ("vacant", [], None),
])
def test_suggestion(column, values, expected):
    assert suggest_vacant_value(column, values) == expected


@pytest.fixture(scope="module")
def qapp():
    widgets = pytest.importorskip("PySide6.QtWidgets")
    return widgets.QApplication.instance() or widgets.QApplication([])


@pytest.fixture
def wizard(qapp, tmp_path):
    """The wizard at its columns page, for a sales file with the given indicator column."""
    from land_painter.data.config import ROLE_PARCELS
    from land_painter.ui.upload import UploadWizard

    opened = []

    def make(column: str, values: list[str]):
        import geopandas as gpd
        from shapely.geometry import box

        n = len(values)
        parcels, sales = tmp_path / "parcels.parquet", tmp_path / "sales.csv"
        gpd.GeoDataFrame({"key": [f"P{i}" for i in range(n)]}, geometry=[box(i, 0, i + 1, 1) for i in range(n)],
                         crs="EPSG:4326").to_parquet(parcels)
        pl.DataFrame({"key": [f"P{i}" for i in range(n)], "sale_price": [1000.0 + i for i in range(n)],
                      "sale_date": ["2024-01-15"] * n, column: values}).write_csv(sales)
        w = UploadWizard([str(parcels), str(sales)])
        assert any(ROLE_PARCELS in s.roles for s in w.files_page.file_specs())
        w.show()
        w.next()
        opened.append(w)
        return w, w.currentPage()

    yield make
    from land_painter.app import dispose

    for w in opened:
        w.close()
        dispose(w)


def check_off(page):
    for check in page.checks.checks:
        check.button.click()


def test_a_plain_value_is_filled_in_even_when_it_is_not_the_most_common(wizard):
    _, page = wizard("vacant", ["N", "N", "Y"])
    check_off(page)
    assert page.vacant_value.currentText() == "Y" and page.isComplete()
    assert page.build_config().sales.vacant_values == ["Y"]


def test_the_user_must_choose_when_it_is_not_plain(wizard):
    from PySide6.QtWidgets import QWizard

    w, page = wizard("vacant", ["A", "A", "B"])
    next_button = w.button(QWizard.WizardButton.NextButton)
    assert page.vacant_value.currentText() == "" and not next_button.isEnabled()
    assert [page.vacant_value.itemText(i) for i in range(page.vacant_value.count())] == ["A", "B"]
    page.vacant_value.setCurrentIndex(1)
    check_off(page)
    assert next_button.isEnabled() and page.build_config().sales.vacant_values == ["B"]
    page.vacant_value.setEditText("  ")
    assert not next_button.isEnabled()


def test_padded_values_still_match_the_file(wizard):
    _, page = wizard("vacant", ["N ", "N ", "Y "])
    assert page.build_config().sales.vacant_values == ["Y "]


def test_the_choice_survives_a_change_of_files(wizard):
    from PySide6.QtCore import Qt

    from land_painter.data.config import ROLE_ATTRIBUTES

    w, page = wizard("vacant", ["N", "N", "Y"])
    page.vacant_value.setCurrentText("N")  # overrules the suggestion
    w.next()  # to the review, and back to the files
    w.back()
    w.back()
    geometry_file = w.files_page.table.item(0, w.files_page.ROLE_COLUMNS[ROLE_ATTRIBUTES])
    geometry_file.setCheckState(Qt.CheckState.Checked)
    w.next()
    assert page.vacant_value.currentText() == "N"
    assert page.build_config().files[0].roles.count(ROLE_ATTRIBUTES) == 1  # rebuilt for the change
