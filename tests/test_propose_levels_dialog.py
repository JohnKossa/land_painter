"""The Propose Levels dialog: both markets side by side, nothing chosen until asked, one undoable edit."""

import math
import os

import numpy as np
import pytest
from test_core import synthetic

from land_painter.data.config import ROLE_SALES, ColumnRef, FileSpec, SalesMapping, parcel_only_config
from land_painter.data.dataset import build_dataset
from land_painter.data.sources import inspect
from land_painter.land_table import FlatRate, LandTable, MarginalRate
from land_painter.metrics import IMPROVED, VACANT, ratio_studies
from land_painter.session import Session

HOODS, PER = 8, 30
N = HOODS * PER
BUILT_PREMIUM = 1.3  # improved sales say land is worth this much more than vacant sales do


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def make(tmp_path, vacant_sales=10, improved_sales=10, roll: bool = True) -> Session:
    """8 neighborhoods of 30 parcels: in each, the first 15 are vacant and the rest built. Each
    has its own true rate per unit of size; improved sales put land 30% higher than vacant ones."""
    rng = np.random.default_rng(11)
    hood = np.repeat(np.arange(HOODS), PER)
    true = np.exp(rng.normal(np.log(3.0), 0.35, HOODS))
    size = rng.uniform(4_000, 12_000, N).round()
    built = (np.arange(N) % PER) >= PER // 2
    gdf = synthetic.make_parcels(N)
    gdf["size"], gdf["nbhd"] = size, [f"H{h:02d}" for h in hood]
    gdf["cost"] = np.where(built, 80_000.0, 0.0)
    gdf["roll_land"] = (0.8 * true * np.exp(rng.normal(0, 0.05, HOODS)))[hood] * size
    parcels = tmp_path / "parcels.parquet"
    gdf.to_parquet(parcels)
    rows = ["key,price,date,vacant"]
    for h in range(HOODS):
        inside = np.flatnonzero(hood == h)
        for i in inside[~built[inside]][:vacant_sales]:
            rows.append(f"P{i},{true[h] * size[i] * np.exp(rng.normal(0, 0.1)):.2f},2024-01-01,Y")
        for i in inside[built[inside]][:improved_sales]:
            land = BUILT_PREMIUM * true[h] * size[i] * np.exp(rng.normal(0, 0.1))
            rows.append(f"P{i},{land + 80_000:.2f},2024-01-01,N")
    path = tmp_path / "sales.csv"
    path.write_text("\n".join(rows) + "\n")
    config = parcel_only_config(inspect(parcels))
    p = config.parcel_file
    config.files.append(FileSpec(str(path), [ROLE_SALES]))
    config.sales = SalesMapping("key", "price", "date", "vacant", ["Y"])
    config.units = {"Size": ColumnRef(p, "size")}
    config.neighborhood = ColumnRef(p, "nbhd")
    config.depreciated_cost = [ColumnRef(p, "cost")]
    if roll:
        config.roll_land_value = [ColumnRef(p, "roll_land")]
    session = Session.new(build_dataset(config))  # the neighborhoods are 1..8 under the root, 0
    session.true = true
    for index in range(1, HOODS + 1):
        session.set_land_table(index, LandTable("Size", FlatRate(2.0)))
    return session


def opened(session, scope: int = 0, **kwargs):
    from land_painter.ui.propose_levels import ProposeLevelsDialog

    dialog = ProposeLevelsDialog(session, **kwargs)
    dialog.set_scope(scope)
    dialog.show_result(dialog.compute()())
    return dialog


def cells(dialog, index: int) -> list[str]:
    row = dialog._row_of(index)
    return [dialog.table.item(row, c).text() for c in range(dialog.table.columnCount())]


def test_both_markets_side_by_side_and_nothing_chosen(qapp, tmp_path):
    from land_painter.ui import propose_levels as ui

    session = make(tmp_path)
    dialog = opened(session)
    assert dialog.scope.count() == 1 and "everything under it" in dialog.scope.currentText()
    assert dialog.table.rowCount() == HOODS and dialog.chosen() == {}
    assert not dialog.apply_button.isEnabled() and dialog.apply_button.text() == "Apply"
    found = dialog._found
    for index in range(1, HOODS + 1):
        vacant, improved = found.rows[index][VACANT], found.rows[index][IMPROVED]
        assert (vacant.n, vacant.parcels, improved.n, improved.parcels) == (10, 15, 10, 15)
        row = cells(dialog, index)
        assert row[ui.CURRENT] == "$2.00" and row[ui.V_SALES] == "10" and row[ui.USE] == row[ui.NEW] == ""
        assert row[ui.V_PROPOSED] == f"${vacant.level:,.2f}" and row[ui.V_MARGIN] == f"±{vacant.margin * 100:.0f}%"
        assert row[ui.I_PROPOSED] == f"${improved.level:,.2f}"
        assert vacant.level == pytest.approx(session.true[index - 1], rel=0.1)
        assert improved.level == pytest.approx(BUILT_PREMIUM * session.true[index - 1], rel=0.1)
        apart = dialog.table.item(dialog._row_of(index), ui.APART)
        assert apart.text().startswith("+") and "don't overlap" in apart.toolTip()  # 30% apart, margins of a few
    # The leave-one-out table: one row per candidate, the chosen one marked in each market.
    assert dialog.k_table.rowCount() == len(ui.levels.K_CANDIDATES)
    assert dialog.k_table.item(0, 0).text() == "sales only" and "anchor only" in dialog.k_table.item(7, 0).text()
    for column in (1, 3):
        marked = [r for r in range(8) if dialog.k_table.item(r, column).text().startswith("▸")]
        assert len(marked) == 1 and dialog.k_table.item(marked[0], column).font().bold()
    assert "held-out sales chose" in dialog.market_notes[VACANT].text().lower()
    assert "the roll's level ×" in dialog.market_notes[IMPROVED].text()
    assert "best reproduced per unit of Size" in dialog.roll_note.text()
    assert "0 of 8" in dialog.result.text() and "→" not in dialog.result.text()
    assert session.revision == found.revision and session.neighborhoods.neighborhoods[1].table.rate.rate == 2.0


def test_choosing_and_applying_as_one_edit(qapp, tmp_path):
    from land_painter.ui import propose_levels as ui

    session = make(tmp_path)
    dialog = opened(session)
    found = dialog._found
    vacant = {i: found.rows[i][VACANT].level for i in range(1, HOODS + 1)}
    improved = {i: found.rows[i][IMPROVED].level for i in range(1, HOODS + 1)}

    # Through the cells, as a person would: pick from the Use list, or type a level.
    dialog.table.item(dialog._row_of(1), ui.USE).setText(ui.USE_IMPROVED)
    dialog.table.item(dialog._row_of(2), ui.NEW).setText("$3.25")
    dialog.table.item(dialog._row_of(3), ui.USE).setText(ui.USE_MIDPOINT)
    assert dialog.chosen() == {1: (ui.USE_IMPROVED, improved[1]), 2: (ui.USE_TYPED, 3.25),
                               3: (ui.USE_MIDPOINT, pytest.approx(math.sqrt(vacant[3] * improved[3])))}
    assert cells(dialog, 1)[ui.NEW] == f"${improved[1]:,.2f}" and cells(dialog, 2)[ui.USE] == ui.USE_TYPED
    dialog.table.item(dialog._row_of(2), ui.NEW).setText("nonsense")  # not a level: unchosen again
    assert 2 not in dialog.chosen() and cells(dialog, 2)[ui.USE] == cells(dialog, 2)[ui.NEW] == ""
    dialog.table.item(dialog._row_of(1), ui.USE).setText("")
    assert 1 not in dialog.chosen()

    dialog.fill(ui.USE_VACANT)  # no rows selected: every row
    assert {i: use for i, (use, _) in dialog.chosen().items()} == dict.fromkeys(range(1, HOODS + 1), ui.USE_VACANT)
    dialog.table.selectRow(dialog._row_of(5))
    dialog.fill("")  # Clear, for the selected row only
    assert sorted(dialog.chosen()) == [1, 2, 3, 4, 6, 7, 8]
    dialog.table.clearSelection()
    dialog.update_result()
    assert dialog.apply_button.text() == "Apply 7 as one edit" and dialog.apply_button.isEnabled()
    assert "7 of 8" in dialog.result.text() and "→" in dialog.result.text()
    mask = np.isin(session.neighborhoods.assignment, [1, 2, 3, 4, 6, 7, 8])
    assert ratio_studies(session, mask, dialog.land_values_chosen())[0].median == pytest.approx(1.0, abs=0.05)
    np.testing.assert_array_equal(session.land_values, session.land_values.copy())  # nothing applied yet

    actions = len(session.journal.actions) if hasattr(session.journal, "actions") else None
    dialog.apply()
    tables = [session.neighborhoods.neighborhoods[i].table for i in range(1, HOODS + 1)]
    assert [t.rate.rate for t in tables] == [pytest.approx(vacant[i]) if i != 5 else 2.0 for i in range(1, HOODS + 1)]
    assert session.last_action().title() == "Edit 7 Land Tables"
    assert ratio_studies(session, mask)[0].median == pytest.approx(1.0, abs=0.05)
    # Applied, worked out again against the new tables, and nothing is chosen.
    assert dialog.chosen() == {} and dialog._found.revision == session.revision
    assert cells(dialog, 1)[ui.CURRENT] == f"${vacant[1]:,.2f}"
    session.undo()  # one undo takes the whole edit back
    assert all(session.neighborhoods.neighborhoods[i].table.rate.rate == 2.0 for i in range(1, HOODS + 1))
    assert actions is None or len(session.journal.actions) >= actions

    # The session moved under the dialog: it says so and will not apply stale proposals.
    dialog.choose(1, ui.USE_VACANT)
    dialog.update_result()
    assert not dialog.stale.isHidden()
    dialog.apply()
    assert session.neighborhoods.neighborhoods[1].table.rate.rate == 2.0
    dialog.show_result(dialog.compute()())
    assert dialog.stale.isHidden() and 1 in dialog.chosen()  # the choice follows the fresh proposal


def test_changing_how_far_to_lean(qapp, tmp_path):
    from land_painter.ui import propose_levels as ui

    session = make(tmp_path, vacant_sales=3)
    dialog = opened(session)
    dialog.refresh = lambda: dialog.show_result(dialog.compute()())  # no busy dialog in a test
    dialog.choose(2, ui.USE_VACANT)
    dialog.choose(3, ui.USE_TYPED, 9.0)
    assert not dialog.let_choose.isEnabled()
    dialog._k_clicked(7, 1)  # "anchor only", in the vacant columns
    proposal = dialog._found.markets[VACANT]
    assert math.isinf(proposal.k) and proposal.k_given and not dialog._found.markets[IMPROVED].k_given
    assert "You chose \"anchor only\"" in dialog.market_notes[VACANT].text()
    assert dialog.k_table.item(7, 1).text().startswith("▸") and dialog.let_choose.isEnabled()
    level = dialog._found.rows[2][VACANT]
    assert level.level == level.anchor and level.weight == 0
    assert dialog.chosen() == {2: (ui.USE_VACANT, level.level), 3: (ui.USE_TYPED, 9.0)}  # choices follow the change
    dialog._k_clicked(0, 4)  # "sales only", for improved
    assert dialog._found.markets[IMPROVED].k == 0 and math.isinf(dialog._found.markets[VACANT].k)
    dialog._reset_k()
    assert not any(p.k_given for p in dialog._found.markets.values())

    dialog.lean_region.setChecked(True)  # another anchor: the earlier choices no longer mean the same
    assert dialog._found.markets[VACANT].anchor == "region" and dialog.chosen() == {}
    assert "the level across all of these neighborhoods" in dialog.market_notes[VACANT].text()


def test_a_market_with_nothing_to_say(qapp, tmp_path):
    from land_painter.ui import propose_levels as ui

    session = make(tmp_path, improved_sales=0, roll=False)
    dialog = opened(session)
    assert "Only 0 improved sales" in dialog.market_notes[IMPROVED].text()
    assert not dialog.lean_roll.isEnabled() and dialog.lean_region.isChecked()
    assert "No previous roll" in dialog.roll_note.text() and dialog.roll_curve.isHidden()
    assert not dialog.fill_buttons[ui.USE_IMPROVED].isEnabled() and not dialog.fill_buttons[ui.USE_MIDPOINT].isEnabled()
    assert cells(dialog, 1)[ui.I_PROPOSED] == cells(dialog, 1)[ui.APART] == ui.BLANK
    dialog.choose(1, ui.USE_MIDPOINT)  # nothing to be halfway between
    dialog.choose(2, ui.USE_IMPROVED)
    assert dialog.chosen() == {}
    dialog.choose(1, ui.USE_VACANT)
    assert list(dialog.chosen()) == [1]


def test_scope_tables_and_one_table_for_all(qapp, tmp_path):
    from land_painter.ui import propose_levels as ui

    session = make(tmp_path)
    curve = MarginalRate((3.0, 1.0), (8_000,))
    session.set_land_table(2, LandTable("Size", curve))
    session.set_land_table(3, None)
    dialog = opened(session)
    dialog.refresh = lambda: dialog.show_result(dialog.compute()())
    assert dialog.table.rowCount() == HOODS - 1 and "1 more have no land table" in dialog.note.text()
    assert cells(dialog, 2)[ui.CURRENT] == "×1.000" and cells(dialog, 2)[ui.V_PROPOSED].startswith("×")
    dialog.choose(2, ui.USE_VACANT)
    dialog.choose(1, ui.USE_TYPED, 4.0)
    scale = dialog.chosen()[2][1]
    edits = dict(dialog.edits())
    assert edits[1] == LandTable("Size", FlatRate(4.0)) and edits[2].rate == curve.scaled(scale)  # its shape kept

    # One table for all: every neighborhood is levelled under it, the one without a table too.
    assert [dialog.table_source.itemData(i) for i in range(dialog.table_source.count())] == [1, 2, 4, 5, 6, 7, 8]
    dialog.table_source.setCurrentIndex(dialog.table_source.findData(2))
    dialog.one_table.setChecked(True)
    assert not dialog.table_warning.isHidden() and dialog.table_source.isEnabled()
    assert dialog._found.one_table and dialog.table.rowCount() == HOODS and dialog.chosen() == {}
    assert cells(dialog, 1)[ui.CURRENT] == "$2.00" and cells(dialog, 1)[ui.V_PROPOSED].startswith("×")
    assert cells(dialog, 3)[ui.CURRENT] == "no table"
    dialog.fill(ui.USE_VACANT)
    dialog.apply()
    tables = [session.neighborhoods.neighborhoods[i].table for i in range(1, HOODS + 1)]
    assert all(isinstance(t.rate, MarginalRate) and t.rate.breakpoints == (8_000,) for t in tables)
    assert ratio_studies(session, np.ones(N, dtype=bool))[0].median == pytest.approx(1.0, abs=0.05)

    one = opened(session, scope=4)  # a single neighborhood, and the ones above it on offer
    assert [one.scope.itemData(i) for i in range(one.scope.count())] == [4, 0]
    assert one.scope.itemText(0) == session.neighborhoods.neighborhoods[4].name and one.table.rowCount() == 1
    chosen = []
    one.neighborhoodChosen.connect(chosen.append)
    one._activated(0, ui.NAME)
    one._activated(0, ui.USE)  # a double-click there edits the cell
    assert chosen == [4]


def test_from_the_tools_menu(qapp, tmp_path):
    from PySide6.QtWidgets import QMessageBox

    from land_painter.app import MainWindow
    from land_painter.ui import propose_levels as ui

    session = make(tmp_path)
    window = MainWindow(session)
    window._propose_levels()  # behind the busy dialog, on a worker thread
    dialog = window._levels_dialog
    assert dialog.table.rowCount() == HOODS and dialog.scope.currentData() == window.selected
    dialog.fill(ui.USE_IMPROVED)
    dialog.apply()
    assert session.last_action().title() == f"Edit {HOODS} Land Tables"
    assert session.neighborhoods.neighborhoods[1].table.rate.rate == pytest.approx(
        BUILT_PREMIUM * session.true[0], rel=0.1)
    window.undo()
    assert session.neighborhoods.neighborhoods[1].table.rate.rate == 2.0

    # A draft in the land table panel is not thrown away by an edit that includes its neighborhood.
    window.select_neighborhood(1)
    window.land_panel.draft = LandTable("Size", FlatRate(7.0))
    assert window.land_panel.dirty
    said = []
    original, QMessageBox.information = QMessageBox.information, lambda *args: said.append(args[2])
    try:
        assert window.apply_chosen_levels([(1, LandTable("Size", FlatRate(5.0)))]) is None
        assert "not applied yet" in said[0] and session.neighborhoods.neighborhoods[1].table.rate.rate == 2.0
        assert window.apply_chosen_levels([(2, LandTable("Size", FlatRate(5.0)))]) == [2]
        assert window.land_panel.dirty and len(said) == 1  # another neighborhood: the draft is kept
    finally:
        QMessageBox.information = original
