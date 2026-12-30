"""Propose Levels: a level for every neighborhood under one, from its own sales and an anchor,
opened on demand from the Tools menu.

The numbers are ``levels.propose_levels``'s, the same a connected AI model reads. Vacant and
improved sales give separate proposals, side by side, and nothing is chosen for anyone: each
row's "Use" says which to take (or a point between, or a typed value), and Apply writes the
chosen rows as one undoable edit. Each proposal carries a margin, roughly how far off it could
be, so no line is drawn at a number of sales.

How the levels are worked out is set in the sections on the left (above the levels, when the window
is narrow); the levels have the rest. The effect of what is chosen, and Apply, are always in view.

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
    QBoxLayout,
    QButtonGroup,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import levels, size_fit
from ..format import money
from ..land_table import LandTable, MarginalRate
from ..metrics import IMPROVED, MIN_UNIT_COVERAGE, VACANT, improved_land_ratios, ratio_studies
from ..session import Session
from .colors import BAD, MUTED, span, themed
from .frozen_table import FrozenTable
from .metrics_panel import fmt, stat_color
from .section import Section, SectionStack, fit_rows
from .section_board import WheelGuard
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

K_HEADERS = ["Lean on\nthe anchor", "Vacant\nheld-out", "Vacant\nin-sample", "Improved\nheld-out",
             "Improved\nin-sample"]
K_MARKET = {1: VACANT, 2: VACANT, 3: IMPROVED, 4: IMPROVED}
WIDE_MARGIN = 0.5  # a margin this wide or wider is drawn fully faded; narrower ones in proportion
BLANK = "—"
ROW = 22  # px, a table row
SIZE = (1320, 760)  # px, until the contents say how wide
LEVELS_LEAST = 90  # characters: with less beside the settings than this, they go above the levels instead
LEVELS_HEIGHT = 330  # px, the least for the levels, the settings above scrolling away instead
LEAST_HEIGHT = 420  # px, for the window

EXPLAIN = (
    "One row per neighborhood under the one chosen, covering the parcels directly in it.\n\n"
    "A level is the neighborhood's rate (for a flat rate) or a scale on its curve (for a marginal rate table, "
    "shown as ×). Each proposal blends two estimates: the neighborhood's own sales, and an anchor, which is "
    "where the previous roll had it, moved by how far the market has shifted from the roll across all of "
    "these neighborhoods.\n\n"
    "How far to lean on the anchor is set by the table under \"Lean on the anchor\". Each row of it was scored "
    "by predicting every sale from a level worked out without that sale (held-out); the row whose predictions "
    "scatter least is used. In-sample flatters, because each sale helped set its own level. Click another row, in the "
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
        self.resize(*SIZE)
        self._session = session
        self._apply = apply if apply is not None else session.set_land_tables
        self._k: dict[str, float | None] = {VACANT: None, IMPROVED: None}  # None: leave-one-out chooses
        self._found: Proposals | None = None
        self._choices: dict[int, tuple[str, float]] = {}  # neighborhood → (how it was chosen, the level)
        self._values: dict[tuple[int, float], tuple[np.ndarray, np.ndarray]] = {}  # land values under a choice
        self._filling = False
        self._roll_cache: tuple | None = None

        self._fitted = self.width()  # the width last given to it here, not by the user
        self._side_by_side: bool | None = None  # not laid out yet
        self._wheel = WheelGuard(self)

        self.scope = QComboBox()
        self.scope.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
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
        self.table_source.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.table_source.setMinimumContentsLength(12)
        self.table_source.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._wheel.watch(self.table_source)
        self.table_warning = QLabel("Every neighborhood's unit, curve and adjustments will be replaced by this "
                                    "table's. Only the level stays its own.")
        self.table_warning.setWordWrap(True)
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

        one_table = QHBoxLayout()
        one_table.addWidget(self.one_table)
        one_table.addWidget(self.table_source, 1)
        self._rows = [QBoxLayout(QBoxLayout.Direction.TopToBottom) for _ in range(3)]  # in a line when there's room
        tables, leans, lean = self._rows
        tables.addWidget(self.own_tables)
        tables.addLayout(one_table, 1)
        leans.addWidget(self.lean_roll)
        leans.addWidget(self.lean_region)
        leans.addStretch(1)
        settings = QVBoxLayout()
        settings.setSpacing(4)
        settings.addWidget(QLabel("Structure:"))
        settings.addLayout(tables)
        settings.addWidget(self.table_warning)
        settings.addWidget(QLabel("Thin neighborhoods lean on:"))
        settings.addLayout(leans)
        self.settings_section = Section("Settings", "levels.settings", settings)

        self.roll_note = QLabel()
        self.roll_note.setWordWrap(True)
        self.roll_note.setStyleSheet(f"color: {themed(MUTED)}")
        self.roll_curve = QPushButton("Show the roll's curve…")
        self.roll_curve.clicked.connect(self._show_roll_curve)
        roll = QVBoxLayout()
        roll.addWidget(self.roll_note)
        roll.addWidget(self.roll_curve, 0, Qt.AlignmentFlag.AlignLeft)
        self.roll_section = Section("Roll fit", "levels.roll", roll, starts_collapsed=True)

        self.k_table = QTableWidget(0, len(K_HEADERS))
        self.k_table.setHorizontalHeaderLabels(K_HEADERS)
        self.k_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.k_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.k_table.verticalHeader().setVisible(False)
        self.k_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)  # it is given its width
        self.k_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.k_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.k_table.setToolTip("How far to lean on the anchor, scored by predicting each sale from a level worked "
                                "out without it. The marked row is in use. Click a row in a market's columns to "
                                "use it for that market.")
        self.k_table.cellClicked.connect(self._k_clicked)
        self.k_table.verticalHeader().setDefaultSectionSize(ROW)
        self.market_notes = {VACANT: QLabel(), IMPROVED: QLabel()}
        for label in self.market_notes.values():
            label.setWordWrap(True)
            label.setStyleSheet(f"color: {themed(MUTED)}")
        self.let_choose = QPushButton("Let held-out sales choose")
        self.let_choose.setToolTip("Go back to the rows leave-one-out picked.")
        self.let_choose.clicked.connect(self._reset_k)
        k_note = QLabel("COD for each choice: lower is better. Click one to use it.")
        k_note.setWordWrap(True)
        k_note.setStyleSheet(f"color: {themed(MUTED)}")
        scores = QVBoxLayout()
        scores.addWidget(k_note)
        scores.addWidget(self.k_table)
        scores.addStretch(1)
        notes = QVBoxLayout()
        notes.addWidget(self.market_notes[VACANT])
        notes.addWidget(self.market_notes[IMPROVED])
        notes.addWidget(self.let_choose, 0, Qt.AlignmentFlag.AlignLeft)
        notes.addStretch(1)
        lean.addLayout(scores, 1)
        lean.addLayout(notes, 1)
        self.lean_section = Section("Lean on the anchor", "levels.lean", lean)

        self.note = QLabel()
        self.note.setStyleSheet(f"color: {themed(MUTED)}")
        self.note.setWordWrap(True)
        self.table = FrozenTable(len(HEADERS))
        self.table.setHorizontalHeaderLabels(HEADERS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setMinimumSectionSize(ROW)
        self.table.verticalHeader().setDefaultSectionSize(ROW)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSortIndicator(NAME, Qt.SortOrder.AscendingOrder)
        self.table.horizontalHeader().setHighlightSections(False)
        self.table.setSortingEnabled(True)
        self.table.hold([NAME], [USE, NEW], {USE: _UseDelegate})
        self.table.cellDoubleClicked.connect(self._activated)
        self.table.itemChanged.connect(self._item_changed)
        self.table.itemSelectionChanged.connect(self._show_selected)

        fill = QHBoxLayout()
        self.fill_label = QLabel()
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

        content = QVBoxLayout()
        content.addWidget(self.note)
        content.addWidget(self.table, 1)
        content.addLayout(fill)
        self.levels_section = Section("Levels", "levels.levels", content)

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

        # The settings scroll if they must, beside the levels; in a narrow window all of it is one column.
        self._setup, self._beside = SectionStack(), SectionStack()
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setWidget(self._setup)
        body = QWidget()
        columns = QHBoxLayout(body)
        columns.setContentsMargins(0, 0, 0, 0)
        columns.addWidget(self._scroll)
        columns.addWidget(self._beside, 1)

        says = QVBoxLayout()
        says.addWidget(self.result)
        says.addWidget(self.stale)
        bottom = QHBoxLayout()
        bottom.addLayout(says, 1)
        bottom.addWidget(buttons)

        layout = QVBoxLayout(self)
        layout.setSizeConstraint(QVBoxLayout.SizeConstraint.SetNoConstraint)  # _arrange says how narrow it can get
        layout.addLayout(top)
        layout.addWidget(body, 1)
        layout.addLayout(bottom)

        self._result_timer = QTimer(self)  # many rows change at once under the fill buttons: one recount
        self._result_timer.setSingleShot(True)
        self._result_timer.setInterval(0)
        self._result_timer.timeout.connect(self.update_result)
        self._show_apply()
        self._show_selected()
        self._arrange()

    # --- Layout --------------------------------------------------------------------------------------

    def _setup_width(self) -> int:
        """What the settings need so that the whole table of leans shows, beside a scroll bar."""
        header, table = self.k_table.horizontalHeader(), self.k_table
        columns = sum(max(header.sectionSizeHint(c), table.sizeHintForColumn(c)) for c in range(table.columnCount()))
        table.setMinimumWidth(columns + 2 * table.frameWidth())
        # Reckoned from the widest rows, not asked of the sections: they lie differently above the levels.
        choose = self.one_table.sizeHint().width() + ROW + self.table_source.minimumSizeHint().width()
        needed = max(table.minimumWidth(), choose, self.own_tables.sizeHint().width(),
                     self.lean_roll.sizeHint().width(), self.lean_region.sizeHint().width())
        margins = self.settings_section.body.layout().contentsMargins()
        return needed + margins.left() + margins.right() + 2 + self._scroll.verticalScrollBar().sizeHint().width()

    def _sections(self) -> list[Section]:
        return [self.settings_section, self.lean_section, self.roll_section, self.levels_section]

    def _arrange(self) -> None:
        """The settings beside the levels when both fit, and above them when not."""
        setup = self._setup_width()
        margins, needed = self.layout().contentsMargins(), self.levels_section.open_width()
        bar = self._scroll.verticalScrollBar().sizeHint().width()
        self.setMinimumSize(max(setup, needed + bar) + margins.left() + margins.right(), LEAST_HEIGHT)
        beside = self.width() >= setup + max(LEVELS_LEAST * self.fontMetrics().averageCharWidth(), needed + 2 * bar)
        if beside != self._side_by_side:
            self._side_by_side = beside
            *settings, of_levels = self._sections()
            direction = QBoxLayout.Direction.TopToBottom if beside else QBoxLayout.Direction.LeftToRight
            for row in self._rows:
                row.setDirection(direction)
            self._setup.set_sections(settings if beside else [*settings, of_levels], None if beside else of_levels)
            self._beside.set_sections([of_levels] if beside else [], of_levels)
            self._beside.setVisible(beside)
            of_levels.body.setMinimumHeight(0 if beside else LEVELS_HEIGHT)
        self._scroll.setMinimumWidth(setup)
        self._scroll.setMaximumWidth(setup if beside else 16_777_215)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._arrange()

    def _fit_width(self) -> None:
        """Widen the window until every column shows, as far as the screen allows. Not once the
        user has given it a width."""
        if self.width() != self._fitted or self.isMaximized():
            return
        table, margins = self.table, self.layout().contentsMargins()
        inside = (table.horizontalHeader().length() + 2 * table.frameWidth()
                  + table.verticalScrollBar().sizeHint().width())
        body, outline = self.levels_section.body.layout().contentsMargins(), 2
        needed = (self._setup_width() + self._scroll.parentWidget().layout().spacing() + outline + body.left()
                  + body.right() + inside + margins.left() + margins.right())
        screen, frame = self.screen().availableGeometry(), self.frameGeometry()
        extra = frame.width() - self.width()
        width = max(self.width(), min(needed, screen.width() - extra))
        if width != self.width():
            left = frame.x() - (width - self.width()) // 2  # about the same middle
            self.resize(width, self.height())
            self.move(max(screen.left(), min(left, screen.right() + 1 - width - extra)), frame.y())
        self._fitted = self.width()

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
        self._fit_width()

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
        self._show_summaries()
        self._arrange()  # the settings' width follows what is in them
        self.stale.setVisible(False)
        self.update_result()

    def _show_summaries(self) -> None:
        """What the settings' title bars say while collapsed: what is in use, and any warning."""
        found = self._found
        if found.one_table:
            self.settings_section.set_summary(f"Replaces every table with {self.table_source.currentText()}", True)
        else:
            on = "the region's own level" if self.lean_region.isChecked() else "the roll, moved by the market"
            self.settings_section.set_summary(f"Own tables · lean on {on}")
        parts = [f"{market.capitalize()}: {'none' if p.problem is not None else k_text(p.k)}"
                 for market, p in found.markets.items()]
        weak = [market for market, p in found.markets.items() if self._weaker_than_it_looks(p)]
        if weak:
            parts.insert(0, f"{' and '.join(weak).capitalize()} levels weaker than they look")
        self.lean_section.set_summary(" · ".join(parts), bool(weak))
        best = next((unit for unit in found.roll if unit.cod is not None), None)
        self.roll_section.set_summary(
            "no roll" if not found.roll else "can't be reproduced" if best is None
            else f"per {best.unit}, COD {best.cod:.1f}" + ("" if best.covers else f", on only {best.coverage:.0%}"),
            best is not None and not best.covers)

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
        fit_rows(table)
        for market, label in self.market_notes.items():
            label.setText(self._market_note(market))
        self.let_choose.setEnabled(any(k is not None for k in self._k.values()))

    @staticmethod
    def _weaker_than_it_looks(proposal: levels.LevelProposal) -> bool:
        """Whether held-out sales scatter much more than in-sample ones do."""
        chosen = proposal.score() if proposal.problem is None else None
        return (chosen is not None and chosen.loo_cod is not None and chosen.cod is not None
                and chosen.loo_cod > 1.5 * chosen.cod + 2)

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
        if self._weaker_than_it_looks(proposal):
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

        self.note.setText(f"{found.not_levelled:,} more have no land table and are left out.")
        self.note.setVisible(found.not_levelled > 0)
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

    def _show_selected(self) -> None:
        n = len({i.row() for i in self.table.selectedIndexes()})
        self.fill_label.setText(f"{n:,} selected:" if n else "Every row (or select some):")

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
        if self._found is not None:
            self.levels_section.set_summary(f"{n:,} of {len(self._found.indices):,} chosen")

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
