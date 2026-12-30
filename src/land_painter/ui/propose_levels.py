"""Propose Levels: a level for every neighborhood under one, from its own sales and an anchor,
opened on demand from the Tools menu.

The numbers are ``levels.propose_levels``'s, the same a connected AI model reads. Vacant and
improved sales give separate proposals, side by side, and nothing is chosen for anyone: each
row's "Use" says which to take (or a point between, or a typed value), and Apply writes the
chosen rows as one undoable edit. Each proposal carries a margin, roughly how far off it could
be, so no line is drawn at a number of sales.

Computed when opened and on Refresh, not live. Double-clicking a row selects that neighborhood
on the map.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QRadioButton,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from .. import levels, size_fit
from ..format import money
from ..land_table import LandTable, MarginalRate
from ..metrics import IMPROVED, MIN_UNIT_COVERAGE, VACANT, improved_land_ratios, ratio_studies
from ..session import Session
from .colors import BAD, MUTED, span, themed
from .metrics_panel import fmt, stat_color
from .split_check import NumericItem
from .tasks import run_with_progress

USE_VACANT, USE_IMPROVED, USE_MIDPOINT, USE_TYPED = "Vacant", "Improved", "Midpoint", "Typed"
USES = ["", USE_VACANT, USE_IMPROVED, USE_MIDPOINT]  # what the Use column's list offers; typing gives Typed

HEADERS = ["Neighborhood", "Current", "Roll",
           "Vacant\nsales", "Vacant\nown", "Vacant\nproposed", "Vacant\n±",
           "Improved\nsales", "Improved\nown", "Improved\nproposed", "Improved\n±",
           "Improved\nvs vacant", "Use", "New level"]
(NAME, CURRENT, ROLL_LEVEL, V_SALES, V_OWN, V_PROPOSED, V_MARGIN, I_SALES, I_OWN, I_PROPOSED, I_MARGIN, APART, USE,
 NEW) = range(len(HEADERS))
MARKET_COLUMNS = {VACANT: (V_SALES, V_OWN, V_PROPOSED, V_MARGIN), IMPROVED: (I_SALES, I_OWN, I_PROPOSED, I_MARGIN)}

K_HEADERS = ["Lean on the anchor", "Vacant: held-out COD", "Vacant: in-sample", "Improved: held-out COD",
             "Improved: in-sample"]
K_MARKET = {1: VACANT, 2: VACANT, 3: IMPROVED, 4: IMPROVED}
WIDE_MARGIN = 0.5  # a margin this wide or wider is drawn fully faded; narrower ones in proportion
BLANK = "—"

EXPLAIN = (
    "One row per neighborhood under the one chosen, covering the parcels directly in it.\n\n"
    "A level is the neighborhood's rate (for a flat rate) or a scale on its curve (for a marginal rate table, "
    "shown as ×). Each proposal blends two estimates: the neighborhood's own sales, and an anchor, which is "
    "where the previous roll had it, moved by how far the market has shifted from the roll across all of "
    "these neighborhoods.\n\n"
    "How far to lean on the anchor is set by the table at the top. Each row of it was scored by predicting "
    "every sale from a level worked out without that sale (held-out); the row whose predictions scatter least "
    "is used. In-sample flatters, because each sale helped set its own level. Click another row, in the "
    "vacant or the improved columns, to use it for that market.\n\n"
    "± is roughly how far off a proposal could be. It narrows with more sales, with sales that agree, and "
    "when the sales are a large share of the neighborhood's parcels in that market. A neighborhood with no "
    "sales has only its anchor to go on. It is approximate, not a formal confidence interval. Fainter "
    "proposals have wider margins.\n\n"
    "Vacant and improved sales are separate markets and are never blended. \"Improved vs vacant\" is "
    "highlighted where the two proposals' ranges don't overlap.\n\n"
    "Nothing is chosen for you. In \"Use\", pick Vacant, Improved or Midpoint for a row (double-click it), or "
    "type a value under \"New level\". The buttons below fill the selected rows, or every row when none is "
    "selected. Apply writes the chosen rows as one edit, which Undo takes back whole.\n\n"
    "Double-click a neighborhood's name to select it on the map.")


@dataclass
class Proposals:
    """What one computation found, for the dialog to show."""
    scope: int
    indices: list[int]  # the neighborhoods levelled, in tree order
    sources: dict[int, LandTable]  # the table each one's level would be set on
    one_table: bool  # every neighborhood takes the same table, replacing its own
    markets: dict[str, levels.LevelProposal]
    not_levelled: int  # left out for having no land table
    roll: list  # size_fit.RollUnit, best first; empty without a roll
    revision: int  # the session's when this was computed
    rows: dict[int, dict] = field(default_factory=dict)  # neighborhood → {market: NeighborhoodLevel}


def level_text(table: LandTable, level: float | None) -> str:
    """A level as it reads for this table: a rate in dollars, or a scale on a curve."""
    if level is None:
        return BLANK
    return f"×{level:.3f}" if isinstance(table.rate, MarginalRate) else money(level, decimals=2)


def margin_text(margin: float | None) -> str:
    return BLANK if margin is None else f"±{margin * 100:.0f}%"


def k_text(k: float) -> str:
    return "sales only" if k == 0 else "anchor only" if math.isinf(k) else f"until {k:g} sales"


def parse_level(text: str) -> float | None:
    """A typed level, forgiving of $, × and thousands separators; None when it isn't one."""
    try:
        value = float(text.replace("$", "").replace("×", "").replace("x", "").replace(",", "").strip())
    except ValueError:
        return None
    return value if math.isfinite(value) and value > 0 else None


class _UseDelegate(QStyledItemDelegate):
    """The Use column is edited by picking from a list."""

    def createEditor(self, parent, _option, _index):
        box = QComboBox(parent)
        box.addItems(USES)
        return box

    def setEditorData(self, editor, index):
        editor.setCurrentIndex(max(0, editor.findText(index.data() or "")))

    def setModelData(self, editor, model, index):
        model.setData(index, editor.currentText())


class ProposeLevelsDialog(QDialog):
    neighborhoodChosen = Signal(int)

    def __init__(self, session: Session, parent=None, apply: Callable | None = None):
        """``apply(edits)`` sets the (neighborhood, table) pairs as one undoable action and
        returns the neighborhoods that changed, or None when it declined to."""
        super().__init__(parent)
        self.setWindowTitle("Propose levels")
        self.resize(1320, 760)
        self._session = session
        self._apply = apply if apply is not None else session.set_land_tables
        self._k: dict[str, float | None] = {VACANT: None, IMPROVED: None}  # None: leave-one-out chooses
        self._found: Proposals | None = None
        self._choices: dict[int, tuple[str, float]] = {}  # neighborhood → (how it was chosen, the level)
        self._values: dict[tuple[int, float], tuple[np.ndarray, np.ndarray]] = {}  # land values under a choice
        self._filling = False
        self._roll_cache: tuple | None = None

        self.scope = QComboBox()
        self.scope.currentIndexChanged.connect(self._settings_changed)
        refresh = QPushButton("Refresh")
        refresh.clicked.connect(self.refresh)
        top = QHBoxLayout()
        top.addWidget(QLabel("Propose levels for:"))
        top.addWidget(self.scope, 1)
        top.addWidget(refresh)

        self.own_tables = QRadioButton("Each neighborhood's own table")
        self.one_table = QRadioButton("This table for all:")
        self.own_tables.setChecked(True)
        self.table_source = QComboBox()
        self.table_source.setEnabled(False)
        self.table_warning = QLabel("Every neighborhood's unit, curve and adjustments will be replaced by this "
                                    "table's. Only the level stays its own.")
        self.table_warning.setStyleSheet(f"color: {themed(BAD)}")
        self.table_warning.setVisible(False)
        structure = QButtonGroup(self)
        structure.addButton(self.own_tables)
        structure.addButton(self.one_table)
        self.one_table.toggled.connect(self._structure_changed)
        self.table_source.currentIndexChanged.connect(self._settings_changed)

        self.lean_roll = QRadioButton("The roll, moved by the market")
        self.lean_region = QRadioButton("The region's own level")
        self.lean_roll.setChecked(True)
        anchor = QButtonGroup(self)
        anchor.addButton(self.lean_roll)
        anchor.addButton(self.lean_region)
        self.lean_region.toggled.connect(self._settings_changed)

        settings = QGridLayout()
        settings.addWidget(QLabel("Structure:"), 0, 0)
        settings.addWidget(self.own_tables, 0, 1)
        settings.addWidget(self.one_table, 0, 2)
        settings.addWidget(self.table_source, 0, 3)
        settings.addWidget(self.table_warning, 1, 1, 1, 4)
        settings.addWidget(QLabel("Thin neighborhoods lean on:"), 2, 0)
        settings.addWidget(self.lean_roll, 2, 1)
        settings.addWidget(self.lean_region, 2, 2)
        settings.setColumnStretch(4, 1)

        self.roll_note = QLabel()
        self.roll_note.setStyleSheet(f"color: {themed(MUTED)}")
        self.roll_curve = QPushButton("Show the roll's curve…")
        self.roll_curve.clicked.connect(self._show_roll_curve)
        roll = QHBoxLayout()
        roll.addWidget(self.roll_note, 1)
        roll.addWidget(self.roll_curve)

        self.k_table = QTableWidget(0, len(K_HEADERS))
        self.k_table.setHorizontalHeaderLabels(K_HEADERS)
        self.k_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.k_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.k_table.verticalHeader().setVisible(False)
        self.k_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.k_table.setToolTip("How far to lean on the anchor, scored by predicting each sale from a level worked "
                                "out without it. The marked row is in use. Click a row in a market's columns to "
                                "use it for that market.")
        self.k_table.cellClicked.connect(self._k_clicked)
        self.k_table.verticalHeader().setDefaultSectionSize(22)
        self.k_table.setFixedHeight(22 * (len(levels.K_CANDIDATES) + 1) + 12)
        self.market_notes = {VACANT: QLabel(), IMPROVED: QLabel()}
        for label in self.market_notes.values():
            label.setWordWrap(True)
            label.setStyleSheet(f"color: {themed(MUTED)}")
        self.let_choose = QPushButton("Let held-out sales choose")
        self.let_choose.setToolTip("Go back to the rows leave-one-out picked.")
        self.let_choose.clicked.connect(self._reset_k)
        notes = QVBoxLayout()
        notes.addWidget(self.market_notes[VACANT])
        notes.addWidget(self.market_notes[IMPROVED])
        notes.addStretch(1)
        notes.addWidget(self.let_choose, 0, Qt.AlignmentFlag.AlignLeft)
        lean = QHBoxLayout()
        lean.addWidget(self.k_table, 3)
        lean.addLayout(notes, 2)

        self.note = QLabel()
        self.note.setStyleSheet(f"color: {themed(MUTED)}")
        self.note.setWordWrap(True)
        self.table = QTableWidget(0, len(HEADERS))
        self.table.setHorizontalHeaderLabels(HEADERS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSortIndicator(NAME, Qt.SortOrder.AscendingOrder)
        self.table.setSortingEnabled(True)
        self.table.setItemDelegateForColumn(USE, _UseDelegate(self.table))
        self.table.cellDoubleClicked.connect(self._activated)
        self.table.itemChanged.connect(self._item_changed)

        fill = QHBoxLayout()
        self.fill_label = QLabel("For the selected rows (every row when none is selected):")
        fill.addWidget(self.fill_label)
        self.fill_buttons = {}
        for use, text in ((USE_VACANT, "Use vacant"), (USE_IMPROVED, "Use improved"), (USE_MIDPOINT, "Use midpoint"),
                          ("", "Clear")):
            button = self.fill_buttons[use] = QPushButton(text)
            button.clicked.connect(lambda _checked=False, use=use: self.fill(use))
            fill.addWidget(button)
        fill.addStretch(1)
        help_label = QLabel("ⓘ How to read this (hover)")
        help_label.setToolTip(EXPLAIN)
        help_label.setStyleSheet(f"color: {themed(MUTED)}")
        fill.addWidget(help_label)

        self.result = QLabel()
        self.result.setWordWrap(True)
        self.result.setTextFormat(Qt.TextFormat.RichText)
        self.stale = QLabel("The session has changed since this was computed. Refresh before applying.")
        self.stale.setStyleSheet(f"color: {themed(BAD)}")
        self.stale.setVisible(False)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.apply_button = QPushButton()
        self.apply_button.clicked.connect(self.apply)
        buttons.addButton(self.apply_button, QDialogButtonBox.ButtonRole.ActionRole)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addLayout(settings)
        layout.addLayout(roll)
        layout.addLayout(lean)
        layout.addWidget(self.note)
        layout.addWidget(self.table, 1)
        layout.addLayout(fill)
        layout.addWidget(self.result)
        layout.addWidget(self.stale)
        layout.addWidget(buttons)

        self._result_timer = QTimer(self)  # many rows change at once under the fill buttons: one recount
        self._result_timer.setSingleShot(True)
        self._result_timer.setInterval(0)
        self._result_timer.timeout.connect(self.update_result)
        self._show_apply()

    # --- What to propose for -----------------------------------------------------------------------

    def set_scope(self, neighborhood: int) -> None:
        """Offer ``neighborhood`` and each neighborhood above it, and choose ``neighborhood``.
        Does not compute: ``refresh`` does."""
        model = self._session.neighborhoods
        self._filling = True
        self.scope.clear()
        current: int | None = neighborhood
        while current is not None:
            hood = model.neighborhoods[current]
            under = " and everything under it" if model.children(current) else ""
            self.scope.addItem(f"{hood.name}{under}", current)
            current = hood.parent
        self.scope.setCurrentIndex(0)
        self._fill_table_sources()
        self.lean_roll.setEnabled(levels.ROLL_LAND in self._session.dataset.parcels.columns)
        if not self.lean_roll.isEnabled():
            self.lean_region.setChecked(True)
        self._filling = False
        self._k = {VACANT: None, IMPROVED: None}
        self._choices.clear()

    def open_on(self, neighborhood: int) -> None:
        self.set_scope(neighborhood)
        self.refresh()

    def _fill_table_sources(self) -> None:
        """The tables "This table for all" can take: those of the neighborhoods above and under the scope."""
        model = self._session.neighborhoods
        scope = self.scope.currentData()
        chosen = self.table_source.currentData()
        self.table_source.clear()
        if scope is None:
            return
        above, current = [], model.neighborhoods[scope].parent
        while current is not None:
            above.append(current)
            current = model.neighborhoods[current].parent
        for index in [*reversed(above), *(int(i) for i in np.flatnonzero(model.subtree_mask(scope)))]:
            hood = model.neighborhoods[index]
            if not hood.deleted and hood.table is not None:
                self.table_source.addItem(f"{model.path(index)}'s", index)
        at = self.table_source.findData(chosen)
        self.table_source.setCurrentIndex(max(0, at))
        self.one_table.setEnabled(self.table_source.count() > 0)
        if not self.one_table.isEnabled():
            self.own_tables.setChecked(True)

    def _structure_changed(self, one_table: bool) -> None:
        self.table_source.setEnabled(one_table)
        self.table_warning.setVisible(one_table)
        self._settings_changed()

    def _settings_changed(self, *_args) -> None:
        """The scope, the structure or the anchor changed: earlier choices no longer mean the same."""
        if self._filling:
            return
        if self.sender() is self.scope:
            self._filling = True
            self._fill_table_sources()
            self._filling = False
        self._k = {VACANT: None, IMPROVED: None}
        self._choices.clear()
        self.refresh()

    # --- Computing -----------------------------------------------------------------------------------

    def compute(self) -> Proposals:
        """Read the session (safe on a worker thread: the settings are read first, here)."""
        session, model = self._session, self._session.neighborhoods
        scope = self.scope.currentData()
        one_table = self.one_table.isChecked() and self.table_source.currentData() is not None
        given = model.neighborhoods[self.table_source.currentData()].table if one_table else None
        anchor = levels.REGION if self.lean_region.isChecked() else levels.ROLL
        k = dict(self._k)
        revision = session.revision
        roll_cache = self._roll_cache

        def work() -> Proposals:
            counts = np.bincount(model.assignment, minlength=len(model.neighborhoods))
            under = [int(i) for i in np.flatnonzero(model.subtree_mask(scope))
                     if not model.neighborhoods[i].deleted and counts[i] > 0]
            sources = {i: given if given is not None else model.neighborhoods[i].table for i in under}
            sources = {i: table for i, table in sources.items() if table is not None}
            indices = list(sources)
            markets = {market: levels.propose_levels(session, indices, market,
                                                     lambda g: levels.at_level_one(sources[g]), k[market], anchor)
                       for market in (VACANT, IMPROVED)}
            if roll_cache is not None and roll_cache[0] == (scope, revision):
                roll = roll_cache[1]
            else:
                roll = size_fit.replicate_roll(session, under)
            found = Proposals(scope, indices, sources, one_table, markets, len(under) - len(indices), roll, revision)
            for market, proposal in markets.items():
                for level in proposal.levels:
                    found.rows.setdefault(level.neighborhood, {})[market] = level
            return found

        return work

    def refresh(self) -> None:
        if self.scope.currentData() is None:
            return
        work = self.compute()
        self.show_result(run_with_progress(self, "Working out a level for every neighborhood…", work))

    # --- Showing -------------------------------------------------------------------------------------

    def show_result(self, found: Proposals) -> None:
        self._found = found
        self._roll_cache = ((found.scope, found.revision), found.roll)
        self._values.clear()
        # Choices carry over a change of k: a market's choice follows that market's new proposal.
        kept = {}
        for index, (use, value) in self._choices.items():
            if index in found.sources:
                value = value if use == USE_TYPED else self.proposed(index, use)
                if value is not None:
                    kept[index] = (use, value)
        self._choices = kept
        self._show_roll()
        self._show_k_table()
        self._show_rows()
        self.stale.setVisible(False)
        self.update_result()

    def _show_roll(self) -> None:
        roll = self._found.roll
        usable = [unit for unit in roll if unit.cod is not None]
        self.roll_curve.setVisible(bool(usable) and usable[0].fit is not None)
        if not usable:
            self.roll_note.setText("No previous roll land value is mapped, so there is no roll to lean on or describe."
                                   if not roll else "The previous roll could not be reproduced from any unit.")
            return
        best, others = usable[0], usable[1:]
        text = f"The roll is best reproduced per unit of {best.unit} (COD {best.cod:.1f} against the roll)"
        if others:
            text += "; " + ", ".join(f"per {unit.unit} {unit.cod:.1f}"
                                     + ("" if unit.covers else f" (on only {unit.coverage:.0%} of the parcels)")
                                     for unit in others)
        if not best.covers:
            text += (f". No unit on {MIN_UNIT_COVERAGE:.0%} of the parcels could reproduce the roll; this one is on "
                     f"only {best.coverage:.0%}, so a table on it would leave many without land value")
        self.roll_note.setText(text + ". Nothing is taken out of the roll first, so this says the unit and the "
                                      "size curve and no more.")

    def _show_k_table(self) -> None:
        markets = self._found.markets
        ks = sorted({score.k for proposal in markets.values() for score in proposal.scores}) or list(
            levels.K_CANDIDATES)
        table = self.k_table
        table.setRowCount(len(ks))
        for r, k in enumerate(ks):
            first = QTableWidgetItem(k_text(k))
            first.setData(Qt.ItemDataRole.UserRole, k)
            table.setItem(r, 0, first)
            for market, columns in ((VACANT, (1, 2)), (IMPROVED, (3, 4))):
                proposal = markets[market]
                score = next((s for s in proposal.scores if s.k == k), None)
                chosen = proposal.problem is None and proposal.k == k
                for column, value in zip(columns, (score.loo_cod, score.cod) if score else (None, None)):
                    item = QTableWidgetItem(("▸ " if chosen and column == columns[0] else "") + fmt(value, 1))
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                    font = item.font()
                    font.setBold(chosen)
                    item.setFont(font)
                    if score is None:
                        item.setForeground(QColor(themed(MUTED)))
                    table.setItem(r, column, item)
        for market, label in self.market_notes.items():
            label.setText(self._market_note(market))
        self.let_choose.setEnabled(any(k is not None for k in self._k.values()))

    def _market_note(self, market: str) -> str:
        proposal = self._found.markets[market]
        name = market.capitalize()
        if proposal.problem is not None:
            return f"{name}: {proposal.problem}"
        if proposal.anchor == levels.ROLL:
            leans = f"the roll's level × {proposal.shift:.3f}, how far this market has moved from the roll"
        else:
            leans = "the level across all of these neighborhoods"
        who = "you chose" if proposal.k_given else "held-out sales chose"
        text = f"{name}: {proposal.n:,} sales. Leaning on {leans}. {who.capitalize()} \"{k_text(proposal.k)}\"."
        if proposal.anchor_margin is not None:
            text += f" With no sales, a level is within about {margin_text(proposal.anchor_margin)}."
        chosen = proposal.score()
        if chosen is not None and chosen.loo_cod is not None and chosen.cod is not None \
                and chosen.loo_cod > 1.5 * chosen.cod + 2:
            text += " Held-out sales scatter much more than in-sample: the levels are weaker than they look."
        return text

    def _show_rows(self) -> None:
        found, model, table = self._found, self._session.neighborhoods, self.table
        faded = QColor(themed(MUTED))
        plain = self.palette().text().color()
        self._filling = True
        table.setSortingEnabled(False)
        table.setRowCount(len(found.indices))

        def number(text: str, value: float | None, color: QColor | str | None = None, tip: str = ""):
            item = NumericItem(text, float("-inf") if value is None else float(value))  # undefined sorts first
            item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            if color is not None:
                item.setForeground(QColor(themed(color) if isinstance(color, str) else color))
            if tip:
                item.setToolTip(tip)
            return item

        def by_margin(margin: float | None) -> QColor:
            """The text colour for a proposal: fainter as its margin widens, with no step."""
            if margin is None:
                return faded
            t = min(margin / WIDE_MARGIN, 1.0)
            return QColor(*(round(a + (b - a) * t) for a, b in zip(plain.getRgb()[:3], faded.getRgb()[:3])))

        for r, index in enumerate(found.indices):
            source, hood = found.sources[index], model.neighborhoods[index]
            name = QTableWidgetItem(hood.name)
            name.setData(Qt.ItemDataRole.UserRole, index)
            name.setToolTip(model.path(index))
            name.setFlags(name.flags() & ~Qt.ItemFlag.ItemIsEditable)
            table.setItem(r, NAME, name)
            table.setItem(r, CURRENT, number(*self._current(index)))
            by_market = found.rows.get(index, {})
            roll = next((level.roll for level in by_market.values() if level.roll is not None), None)
            table.setItem(r, ROLL_LEVEL, number(level_text(source, roll), roll))
            for market, (sales, own, proposed, margin) in MARKET_COLUMNS.items():
                level = by_market.get(market)
                if level is None:
                    for column in (sales, own, proposed, margin):
                        table.setItem(r, column, number(BLANK, None, faded))
                    continue
                color = by_margin(level.margin)
                tip = (f"{level.n:,} sales among {level.parcels:,} {market} parcels. Its own sales carry "
                       f"{level.weight:.0%} of this; the anchor, {level_text(source, level.anchor)}, the rest.")
                table.setItem(r, sales, number(f"{level.n:,}", level.n))
                table.setItem(r, own, number(level_text(source, level.own), level.own))
                table.setItem(r, proposed, number(level_text(source, level.level), level.level, color, tip))
                table.setItem(r, margin, number(margin_text(level.margin), level.margin, color, tip))
            table.setItem(r, APART, self._apart(by_market, number))
            table.setItem(r, USE, QTableWidgetItem())
            new = NumericItem("", float("-inf"))
            new.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            table.setItem(r, NEW, new)
            self._show_choice(r, index)
        table.setSortingEnabled(True)
        self._filling = False

        left_out = (f" {found.not_levelled:,} more have no land table and are left out."
                    if found.not_levelled else "")
        self.note.setText(f"{len(found.indices):,} neighborhoods.{left_out} Nothing is chosen until you say so "
                          "under \"Use\" or type a value under \"New level\".")
        both = all(p.problem is None for p in found.markets.values())
        self.fill_buttons[USE_VACANT].setEnabled(found.markets[VACANT].problem is None)
        self.fill_buttons[USE_IMPROVED].setEnabled(found.markets[IMPROVED].problem is None)
        self.fill_buttons[USE_MIDPOINT].setEnabled(both)

    def _current(self, index: int) -> tuple[str, float | None, str | None]:
        """How the neighborhood's applied table reads in the Current column."""
        applied = self._session.neighborhoods.neighborhoods[index].table
        if applied is None:
            return "no table", None, MUTED
        if isinstance(applied.rate, MarginalRate):
            return ("a curve" if self._found.one_table else "×1.000"), 1.0, MUTED if self._found.one_table else None
        return money(applied.rate.rate, decimals=2), applied.rate.rate, None

    @staticmethod
    def _apart(by_market: dict, number) -> QTableWidgetItem:
        vacant, improved = by_market.get(VACANT), by_market.get(IMPROVED)
        if vacant is None or improved is None:
            return number(BLANK, None, MUTED)
        gap = improved.level / vacant.level - 1
        apart = None
        if vacant.error is not None and improved.error is not None:
            reach = levels.MARGIN_ERRORS * (vacant.error + improved.error)
            apart = abs(math.log(improved.level / vacant.level)) > reach
        tip = ("The two proposals' ranges don't overlap: the markets disagree here by more than their margins."
               if apart else "The two proposals' ranges overlap." if apart is False else "")
        return number(f"{gap * 100:+.0f}%", gap, BAD if apart else None, tip)

    def _row_of(self, index: int) -> int | None:
        for r in range(self.table.rowCount()):
            if self.table.item(r, NAME).data(Qt.ItemDataRole.UserRole) == index:
                return r
        return None

    def _show_choice(self, row: int, index: int) -> None:
        was, self._filling = self._filling, True
        use, value = self._choices.get(index, ("", None))
        self.table.item(row, USE).setText(use)
        new = self.table.item(row, NEW)
        new.setText("" if value is None else level_text(self._found.sources[index], value))
        new._value = float("-inf") if value is None else value
        self._filling = was

    # --- Choosing ------------------------------------------------------------------------------------

    def proposed(self, index: int, use: str) -> float | None:
        """The level ``use`` gives a neighborhood; None where that market has no proposal for it."""
        by_market = self._found.rows.get(index, {})
        vacant, improved = by_market.get(VACANT), by_market.get(IMPROVED)
        if use == USE_VACANT:
            return None if vacant is None else vacant.level
        if use == USE_IMPROVED:
            return None if improved is None else improved.level
        if use == USE_MIDPOINT:  # halfway in proportion: as far above one as below the other
            return None if vacant is None or improved is None else math.sqrt(vacant.level * improved.level)
        return None

    def choose(self, index: int, use: str, value: float | None = None) -> None:
        """Choose a neighborhood's level: by market, a midpoint, or (``USE_TYPED``) ``value``.
        An empty ``use``, or one with nothing to give, leaves it unchosen."""
        level = value if use == USE_TYPED else self.proposed(index, use)
        if level is None or index not in self._found.sources:
            self._choices.pop(index, None)
        else:
            self._choices[index] = (use, float(level))
        row = self._row_of(index)
        if row is not None:
            self._show_choice(row, index)
        self._result_timer.start()

    def chosen(self) -> dict[int, tuple[str, float]]:
        return dict(self._choices)

    def fill(self, use: str) -> None:
        """Choose ``use`` for the selected rows, or for every row when none is selected."""
        rows = sorted({i.row() for i in self.table.selectedIndexes()}) or range(self.table.rowCount())
        for index in [self.table.item(r, NAME).data(Qt.ItemDataRole.UserRole) for r in rows]:
            self.choose(index, use)

    def _item_changed(self, item: QTableWidgetItem) -> None:
        if self._filling or item.column() not in (USE, NEW):
            return
        index = self.table.item(item.row(), NAME).data(Qt.ItemDataRole.UserRole)
        if item.column() == USE:
            self.choose(index, item.text())
        else:
            self.choose(index, USE_TYPED, parse_level(item.text()))

    def _k_clicked(self, row: int, column: int) -> None:
        market = K_MARKET.get(column)
        if market is None or self._found is None or self._found.markets[market].problem is not None:
            return
        self._k[market] = float(self.k_table.item(row, 0).data(Qt.ItemDataRole.UserRole))
        self.refresh()

    def _reset_k(self) -> None:
        self._k = {VACANT: None, IMPROVED: None}
        self.refresh()

    def _activated(self, row: int, column: int) -> None:
        if column in (USE, NEW):
            return  # those are edited by a double-click
        index = self.table.item(row, NAME).data(Qt.ItemDataRole.UserRole)
        model = self._session.neighborhoods
        if index < len(model.neighborhoods) and not model.neighborhoods[index].deleted:  # may be gone since opened
            self.neighborhoodChosen.emit(int(index))

    def _show_roll_curve(self) -> None:
        from .rate_curve import RateCurve

        best = next((unit for unit in self._found.roll if unit.fit is not None), None)
        if best is None:
            return
        rate = best.fit.rate
        edges = [*rate.breakpoints, None]
        steps = " · ".join(f"{money(r, decimals=2)} {'to ' + f'{edge:,.0f}' if edge is not None else 'beyond'}"
                           for r, edge in zip(rate.rates, edges))
        dialog = QDialog(self)
        dialog.setWindowTitle(f"The roll's curve per unit of {best.unit}")
        curve = RateCurve()
        curve.set_rate(rate)
        curve.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)  # to look at, not to edit
        note = QLabel(f"The one shape nearest the roll's land values over {best.n:,} parcels, with a level for each "
                      f"neighborhood. Shown at the middle neighborhood's level: {steps}. The roll follows it with "
                      f"a COD of {fmt(best.fit.cod, 1)}; one rate gives {fmt(best.flat_cod, 1)}.")
        note.setWordWrap(True)
        close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close.rejected.connect(dialog.reject)
        inner = QVBoxLayout(dialog)
        inner.addWidget(curve)
        inner.addWidget(note)
        inner.addWidget(close)
        dialog.resize(640, 380)
        dialog.exec()

    # --- The effect, and applying ----------------------------------------------------------------------

    def edits(self) -> list[tuple[int, LandTable]]:
        """The chosen rows as (neighborhood, its table at the chosen level)."""
        return [(index, levels.at_level(self._found.sources[index], value))
                for index, (_use, value) in sorted(self._choices.items())]

    def land_values_chosen(self) -> np.ndarray:
        """The session's land values with the chosen levels in place."""
        session = self._session
        after = session.land_values.copy()
        for index, table in self.edits():
            key = (index, self._choices[index][1])
            if key not in self._values:
                self._values[key] = session.values_for(index, table)
            parcels, values = self._values[key]
            after[parcels] = values
        return after

    def update_result(self) -> None:
        """Say what the choices do to the ratio studies over all of these neighborhoods."""
        self._show_apply()
        found, session = self._found, self._session
        if found is None:
            return
        if session.revision != found.revision:
            self.stale.setVisible(True)
            self.result.setText("")
            return
        mask = np.isin(session.neighborhoods.assignment, found.indices)
        now, after = session.land_values, self.land_values_chosen()

        def moved(name: str, before: float | None, to: float | None, digits: int) -> str:
            text = f"{name} {fmt(before, digits)}"
            if self._choices:
                text += f" → {span(fmt(to, digits), stat_color(name.lower(), to))}"
            return text

        was, will = ratio_studies(session, mask, now)[0], ratio_studies(session, mask, after)[0]
        parts = [f"<b>{len(self._choices):,} of {len(found.indices):,}</b> with a level chosen.",
                 f"Vacant sales ({was.n:,}): {moved('Median', was.median, will.median, 3)}, "
                 f"{moved('COD', was.cod, will.cod, 1)}."]
        before, under = improved_land_ratios(session, mask, now), improved_land_ratios(session, mask, after)
        if len(before) or len(under):
            def middle(ratios: np.ndarray) -> float | None:
                return float(np.median(ratios)) if len(ratios) else None

            parts.append(f"Improved sales ({len(under):,}), land ÷ (price − cost): "
                         f"{moved('Median', middle(before), middle(under), 3)}.")
        self.result.setText(" ".join(parts))

    def _show_apply(self) -> None:
        n = len(self._choices)
        self.apply_button.setText(f"Apply {n:,} as one edit" if n else "Apply")
        self.apply_button.setEnabled(n > 0)

    def apply(self) -> None:
        """Write the chosen rows as one undoable edit, then work the proposals out again."""
        if self._found is None or not self._choices:
            return
        if self._session.revision != self._found.revision:
            self.stale.setVisible(True)
            return
        if self._apply(self.edits()) is None:
            return  # declined (an unapplied draft is in the way): keep the choices
        self._choices.clear()
        self.refresh()
