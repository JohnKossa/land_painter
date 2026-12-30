"""Land table panel: view and edit the selected neighborhood's land table.

Edits are made to a draft, previewed live, and committed with Apply as one
undoable action (so typing a rate does not fill the undo history).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QCompleter,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .. import size_fit
from ..data.config import BUILDING, CONTINUOUS, OTHER
from ..format import money
from ..land_table import (
    ADD,
    IN,
    LOT,
    MULTIPLY,
    OPS,
    Adjustment,
    Condition,
    Filter,
    FlatRate,
    LandTable,
    MarginalRate,
    excess_quantity,
)
from ..metrics import (
    IMPROVED,
    KNOWN_GOOD_WEIGHT,
    SIGNAL_MIN_SALES,
    VACANT,
    PerUnitFit,
    ResidualSignal,
    base_value_evidence,
    describe_where,
    guess_addition,
    guess_multiplier,
    per_unit_fit,
    preview,
    residual_signal,
)
from ..session import Session
from .colors import AMBER, MUTED, span, themed
from .histogram_slider import HistogramSlider
from .metrics_panel import ratio_html, roll_change_html
from .number_box import NumberBox
from .rate_curve import TAIL, RateCurve
from .section import Section, fit_rows
from .section_board import WheelGuard

MAX_BREAKPOINTS = 12
ADJUSTMENT_ROWS = (2, 8)  # the fewest and most the adjustments table has room for


def curve_text(rate: MarginalRate) -> str:
    """The rates in words, e.g. "$2.38 to 11,000 · $1.74 beyond"."""
    edges = [*rate.breakpoints, None]
    text = " · ".join(f"{money(r, decimals=2)} {'to ' + f'{edge:,.0f}' if edge is not None else 'beyond'}"
                      for r, edge in zip(rate.rates, edges))
    return f"{money(rate.intercept)} to start, then {text}" if rate.intercept else text


def summarize(values: np.ndarray) -> str:
    valid = values[~np.isnan(values)]
    if not len(values):
        return "no parcels"
    if not len(valid):
        return f"{len(values):,} parcels, none valued"
    missing = len(values) - len(valid)
    negative = int((valid < 0).sum())
    text = f"median {money(float(np.median(valid)))} · total {money(float(valid.sum()))}"
    if missing:
        text += f" · {missing:,} without a value"
    if negative:
        text += f" · {negative:,} negative (check unit values for placeholders)"
    return text


# --- Neighborhood picker ------------------------------------------------------------------


class NeighborhoodPicker(QComboBox):
    """All neighborhoods, indented by depth; type to search."""

    chosen = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setEditable(True)
        self.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.setMaxVisibleItems(25)
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(18)  # a long name must not widen the window
        completer = QCompleter(self.model(), self)
        completer.setFilterMode(Qt.MatchFlag.MatchContains)
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        completer.activated[str].connect(self._completed)
        self.setCompleter(completer)
        self.activated.connect(lambda i: self.chosen.emit(self.itemData(i)))
        self._signature = None

    def set_neighborhoods(self, session: Session, current: int) -> None:
        model = session.neighborhoods
        signature = [(n.name, n.parent, n.deleted) for n in model.neighborhoods]
        if signature != self._signature:
            self.blockSignals(True)
            self.clear()
            for index in self._tree_order(model):
                self.addItem("    " * model.depth(index) + model.neighborhoods[index].name, index)
            self._signature = signature
            self.blockSignals(False)
        self.set_current(current)

    @staticmethod
    def _tree_order(model) -> list[int]:
        children: dict[int, list[int]] = {}
        for i, n in enumerate(model.neighborhoods):
            if n.parent is not None and not n.deleted:
                children.setdefault(n.parent, []).append(i)
        order, stack = [], [0]
        while stack:
            index = stack.pop()
            order.append(index)
            kids = sorted(children.get(index, []), key=lambda i: model.neighborhoods[i].name.lower())
            stack.extend(reversed(kids))
        return order

    def set_current(self, index: int) -> None:
        self.blockSignals(True)
        self.setCurrentIndex(self.findData(index))
        self.setEditText(self.currentText().strip())  # the indent is for the list
        self.blockSignals(False)

    def _completed(self, text: str) -> None:
        i = self.findText(text, Qt.MatchFlag.MatchExactly)
        if i >= 0:
            self.setCurrentIndex(i)
            self.chosen.emit(self.itemData(i))


# --- Condition picker --------------------------------------------------------------------------


PERCENTILE_PRESETS = (5, 10, 25, 50, 75, 90, 95)


class ConditionPicker(QWidget):
    """Choose a condition on a characteristic, with a live count of matching parcels.

    Used by the adjustment dialog and the split-by-filter dialog. ``changed``
    fires whenever the condition (and so the match count) changes.
    """

    changed = Signal()

    def __init__(self, session: Session, parcels: np.ndarray, parent=None, show_match_count: bool = True):
        super().__init__(parent)
        self._session = session
        self._parcels = parcels
        # Land fields first, then those nobody has categorised; building and other fields last
        # and marked, not hidden: the assessor may know better than the category does.
        self.fields = session.dataset.filter_fields_land_first()
        # When embedded as one term of a FilterEditor, the editor shows a single
        # combined count instead, so this picker hides its own.
        self._show_match_count = show_match_count

        self.field = QComboBox()
        for key, label, kind in self.fields:
            category = session.dataset.field_category(key)
            self.field.addItem(f"{label}  ({category})" if category in (BUILDING, OTHER) else label, (key, kind))
        self.op = QComboBox()
        self.op.addItems(OPS)
        self.value = QDoubleSpinBox()
        self.value.setRange(-1e12, 1e12)
        self.value.setDecimals(4)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Filter values…")
        self.values = QListWidget()
        self.matches = QLabel()
        self.matches.setWordWrap(True)

        self.histogram = HistogramSlider()
        self.continuous = QWidget()
        cont = QVBoxLayout(self.continuous)
        cont.setContentsMargins(0, 0, 0, 0)
        cont.addWidget(self.histogram)
        # Quick-select presets: set the cutoff to a percentile of the field in this neighborhood.
        presets = QHBoxLayout()
        presets.setSpacing(3)
        snap_label = QLabel("Snap to:")
        snap_label.setStyleSheet(f"color: {themed(MUTED)}")
        presets.addWidget(snap_label)
        for p in PERCENTILE_PRESETS:
            button = QToolButton()
            button.setText(f"{p:g}%")
            button.setToolTip(f"Set the cutoff to the {p:g}th percentile — the value below which "
                              f"{p:g}% of this neighborhood's parcels fall.")
            button.clicked.connect(lambda _=False, pct=p: self._set_percentile(pct))
            presets.addWidget(button)
        presets.addStretch()
        cont.addLayout(presets)
        row = QHBoxLayout()
        row.addWidget(self.op)
        row.addWidget(self.value, 1)
        cont.addLayout(row)
        cont.addStretch()
        self.categorical = QWidget()
        col = QVBoxLayout(self.categorical)
        col.setContentsMargins(0, 0, 0, 0)
        col.addWidget(self.search)
        col.addWidget(self.values)
        self.condition = QStackedWidget()
        self.condition.addWidget(self.continuous)
        self.condition.addWidget(self.categorical)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.field)
        layout.addWidget(self.condition, 1)
        if show_match_count:
            layout.addWidget(self.matches)

        self.field.currentIndexChanged.connect(self._field_changed)
        self.op.currentIndexChanged.connect(self._update_matches)
        self.op.currentIndexChanged.connect(lambda: self.histogram.set_op(self.op.currentText()))
        self.value.valueChanged.connect(self._update_matches)
        self.value.valueChanged.connect(self.histogram.set_threshold)
        self.values.itemChanged.connect(self._update_matches)
        self.search.textChanged.connect(self._filter_values)
        # Dragging the histogram line writes back to the value box (the source of truth).
        self.histogram.thresholdChanged.connect(self.value.setValue)

        if not self.fields:
            self.field.setEnabled(False)
            self.condition.setEnabled(False)
            self.matches.setText("No characteristics are available for filters. Mark some as Continuous or "
                                 "Categorical on the review screen when creating a session.")
        else:
            self._field_changed()

    @property
    def available(self) -> bool:
        return bool(self.fields)

    @property
    def complete(self) -> bool:
        """A usable condition: a field is available and, for a value list, at least one value is ticked."""
        if not self.fields:
            return False
        condition = self.condition_value()
        return condition.op != IN or bool(condition.values)

    def match_count(self) -> int:
        if not self.fields:
            return 0
        mask = Filter.of(self.condition_value()).mask(self._parcels, self._session.dataset.characteristic)
        return int(mask.sum())

    def set_field(self, key: str) -> None:
        """Select a field by its characteristic key (leaving the condition for the user to fill in)."""
        index = next((i for i, (k, _, _) in enumerate(self.fields) if k == key), None)
        if index is not None:
            self.field.setCurrentIndex(index)

    def load(self, c: Condition) -> None:
        index = next((i for i, (key, _, _) in enumerate(self.fields) if key == c.field), 0)
        self.field.setCurrentIndex(index)
        self._field_changed()
        if c.op == IN:
            for i in range(self.values.count()):
                item = self.values.item(i)
                item.setCheckState(Qt.CheckState.Checked if item.text() in c.values else Qt.CheckState.Unchecked)
        else:
            self.op.setCurrentText(c.op)
            self.value.setValue(c.value)
        self._update_matches()

    def _field_changed(self) -> None:
        key, kind = self.field.currentData()
        self.condition.setCurrentWidget(self.continuous if kind == CONTINUOUS else self.categorical)
        if kind == CONTINUOUS:
            self.histogram.set_values(self._session.dataset.characteristic(key)[self._parcels])
            self.histogram.set_op(self.op.currentText())
            # Seed a visible line when the current value sits outside the data (e.g. the
            # default 0). An explicit value from load() is applied after this and stands.
            median = self.histogram.median()
            in_range = self.histogram.vmin <= self.value.value() <= self.histogram.vmax
            if median is not None and not in_range:
                self.value.setValue(median)
            else:
                self.histogram.set_threshold(self.value.value())
        if kind != CONTINUOUS:
            self.values.blockSignals(True)
            self.values.clear()
            for value in self._session.dataset.distinct_values(key):
                item = QListWidgetItem(value)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Unchecked)
                self.values.addItem(item)
            self.values.blockSignals(False)
            self._filter_values()
        self._update_matches()

    def _set_percentile(self, p: float) -> None:
        value = self.histogram.percentile(p)
        if value is not None:
            self.value.setValue(value)  # moves the line and refreshes the match count

    def _filter_values(self) -> None:
        text = self.search.text().lower()
        for i in range(self.values.count()):
            item = self.values.item(i)
            item.setHidden(bool(text) and text not in item.text().lower())

    def condition_value(self) -> Condition:
        key, kind = self.field.currentData()
        if kind == CONTINUOUS:
            return Condition(key, self.op.currentText(), self.value.value())
        checked = tuple(self.values.item(i).text() for i in range(self.values.count())
                        if self.values.item(i).checkState() == Qt.CheckState.Checked)
        return Condition(key, IN, values=checked)

    def _update_matches(self) -> None:
        self.matches.setText(f"Matches {self.match_count():,} of {len(self._parcels):,} parcels in this neighborhood")
        self.changed.emit()


_CARD_STYLE = "QFrame#filterCard { border: 1px solid rgba(255,255,255,28); border-radius: 6px; }"


class FilterEditor(QWidget):
    """Edit a conjunction (AND) of conditions as a stack of condition cards.

    Each card is a :class:`ConditionPicker` term; a parcel matches only when it
    matches every term. One combined count is shown for the whole filter. ``changed``
    fires whenever any term, or the set of terms, changes.
    """

    changed = Signal()

    def __init__(self, session: Session, parcels: np.ndarray, parent=None):
        super().__init__(parent)
        self._session = session
        self._parcels = parcels
        self._terms: list[ConditionPicker] = []
        self._available = bool(session.dataset.filter_fields())

        self._cards = QVBoxLayout()
        self._cards.setContentsMargins(0, 0, 0, 0)
        self._cards.setSpacing(6)
        self.add_button = QPushButton("+ Add condition (AND)")
        self.add_button.clicked.connect(lambda: self._add_term())
        self.matches = QLabel()
        self.matches.setWordWrap(True)

        inner = QWidget()
        inner_layout = QVBoxLayout(inner)
        inner_layout.setContentsMargins(0, 0, 0, 0)
        inner_layout.addLayout(self._cards)
        inner_layout.addWidget(self.add_button, 0, Qt.AlignmentFlag.AlignLeft)
        inner_layout.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(inner)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(scroll, 1)
        layout.addWidget(self.matches)

        if not self._available:
            self.add_button.setEnabled(False)
            self.matches.setText("No characteristics are available for filters. Mark some as Continuous or "
                                 "Categorical on the review screen when creating a session.")
        self._add_term()  # always start with one term

    # --- Public surface --------------------------------------------------------

    @property
    def available(self) -> bool:
        return self._available

    @property
    def complete(self) -> bool:
        return self._available and bool(self._terms) and all(t.complete for t in self._terms)

    @property
    def terms(self) -> list[ConditionPicker]:
        return list(self._terms)

    def filter_value(self) -> Filter:
        return Filter(tuple(t.condition_value() for t in self._terms))

    def match_count(self) -> int:
        """Parcels matching every *complete* term (incomplete terms don't constrain yet)."""
        complete = [t.condition_value() for t in self._terms if t.complete]
        if not complete:
            return len(self._parcels)
        mask = Filter(tuple(complete)).mask(self._parcels, self._session.dataset.characteristic)
        return int(mask.sum())

    def set_field(self, key: str) -> None:
        """Point the first term at a field (used by the candidate-field ranker)."""
        if self._terms:
            self._terms[0].set_field(key)

    def load(self, filt: Filter) -> None:
        for picker in self._terms:  # clear unconditionally (even the last card)
            self._discard_card(picker.card)
        self._terms = []
        for term in filt.terms:
            self._add_term(term)
        if not self._terms:  # a Filter always has ≥1 term, but never leave the editor empty
            self._add_term()

    def _discard_card(self, card: QFrame) -> None:
        # removeWidget only drops it from the layout; it keeps its parent and stays
        # painted at its old spot until the deferred delete runs — a ghost behind the
        # new card. setParent(None) detaches it from the view now; deleteLater frees it.
        self._cards.removeWidget(card)
        card.setParent(None)
        card.deleteLater()

    # --- Term management -------------------------------------------------------

    def _add_term(self, condition: Condition | None = None) -> None:
        picker = ConditionPicker(self._session, self._parcels, show_match_count=False)
        if condition is not None:
            picker.load(condition)
        picker.changed.connect(self._term_changed)

        card = QFrame()
        card.setObjectName("filterCard")
        card.setStyleSheet(_CARD_STYLE)
        box = QVBoxLayout(card)
        box.setContentsMargins(8, 6, 8, 8)
        header = QHBoxLayout()
        picker.and_label = QLabel()
        picker.and_label.setStyleSheet(f"color: {themed(MUTED)}; font-weight: bold")
        header.addWidget(picker.and_label)
        header.addStretch()
        picker.remove_button = QToolButton()
        picker.remove_button.setText("✕")
        picker.remove_button.setToolTip("Remove this condition")
        picker.remove_button.clicked.connect(lambda _=False, p=picker: self._remove_term(p))
        header.addWidget(picker.remove_button)
        box.addLayout(header)
        box.addWidget(picker)
        picker.card = card

        self._terms.append(picker)
        self._cards.addWidget(card)
        self._relabel()
        self._term_changed()

    def _remove_term(self, picker: ConditionPicker) -> None:
        if picker not in self._terms or len(self._terms) <= 1:
            return
        self._terms.remove(picker)
        self._discard_card(picker.card)
        self._relabel()
        self._term_changed()

    def _relabel(self) -> None:
        # First card reads "Where"; the rest read "AND". A lone term can't be removed.
        for i, term in enumerate(self._terms):
            term.and_label.setText("Where" if i == 0 else "AND")
            term.remove_button.setEnabled(len(self._terms) > 1)

    def _term_changed(self) -> None:
        if self._available:
            n, total = self.match_count(), len(self._parcels)
            incomplete = any(not t.complete for t in self._terms)
            tail = " · finish every condition" if incomplete else ""
            self.matches.setText(f"Matches {n:,} of {total:,} parcels in this neighborhood{tail}")
        self.changed.emit()


# --- Adjustment dialog ------------------------------------------------------------------------


class _CandidatesDialog(QDialog):
    """Candidate fields ranked by how strongly they track the land table's residuals."""

    def __init__(self, signals: list[ResidualSignal], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Rank candidate fields")
        self.resize(760, 440)
        self.chosen: str | None = None

        basis = signals[0].basis if signals else VACANT
        sorted_by = "vacant sales" if basis == VACANT else \
            "improved sales (price less cost), because there are too few vacant sales here to rank on"
        note = QLabel(
            "Fields ranked by how strongly they track where the land table over- or under-values "
            "against this neighborhood's sales. A hint for what to adjust next — not proof. Vacant and "
            f"improved sales are measured apart, and the list is sorted by the {sorted_by}. Watch the "
            "sale count (n), and note it measures each field on its own, ignoring overlap between them.")
        note.setWordWrap(True)
        note.setStyleSheet(f"color: {themed(MUTED)}")

        self.table = QTableWidget(len(signals), 5)
        self.table.setHorizontalHeaderLabels(["Field", "Vacant", "Improved", "Where the effect is", "Sales (n)"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.setToolTip("Vacant, Improved: the strength of the pattern in each market's sales. |Spearman ρ| "
                              "for numeric fields, a rank-based group-difference effect (ε²) for categorical "
                              "ones — both 0–1, higher is stronger; blank where that market has too few sales.\n"
                              "Categories with fewer than 3 sales are left out. Numeric fields that track each "
                              "other almost exactly are shown once.")
        for r, s in enumerate(signals):
            label = s.label + (f"  (also {', '.join(s.also)})" if s.also else "")
            strengths = ["" if m is None else f"{m.strength:.2f}" for m in (s.vacant, s.improved)]
            for c, text in enumerate((label, *strengths, describe_where(s), f"{s.n:,}")):
                item = QTableWidgetItem(text)
                item.setData(Qt.ItemDataRole.UserRole, s.field)
                item.setToolTip(text)
                self.table.setItem(r, c, item)
        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.cellDoubleClicked.connect(lambda *_: self._use())
        if signals:
            self.table.selectRow(0)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Use this field")
        buttons.accepted.connect(self._use)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(note)
        layout.addWidget(self.table, 1)
        layout.addWidget(buttons)

    def _use(self) -> None:
        row = self.table.currentRow()
        if row >= 0:
            self.chosen = self.table.item(row, 0).data(Qt.ItemDataRole.UserRole)
            self.accept()


class AdjustmentDialog(QDialog):
    def __init__(self, session: Session, parcels: np.ndarray, adjustment: Adjustment | None = None,
                 base_table: LandTable | None = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Adjustment")
        self.resize(520, 560)
        self._session = session
        self._parcels = parcels
        # The land table without this adjustment, used by Guess to read the
        # matched parcels' and neighbours' current land values.
        self._base_table = base_table

        self.name = QLineEdit()
        self.name.setPlaceholderText("optional, e.g. \"Lake access\"")
        self.filters = FilterEditor(session, parcels)
        self.rank = QPushButton("Rank candidate fields…")
        self.rank.setToolTip("Rank every field by how strongly it tracks where the land table over- or\n"
                             "under-values against this neighborhood's sales — a hint for what to adjust next.")
        self.rank.clicked.connect(self._rank_candidates)
        self.rank.setEnabled(base_table is not None)
        self.multiply = QRadioButton("Multiply the unit-of-measure value by")
        self.add = QRadioButton("Add a fixed amount ($)")
        self.add_per = QRadioButton("Add an amount per unit ($)")
        kind_group = QButtonGroup(self)
        kind_group.addButton(self.multiply)
        kind_group.addButton(self.add)
        kind_group.addButton(self.add_per)
        self.multiply.setChecked(True)
        self.amount = NumberBox()
        self.amount.setRange(-1e12, 1e12)
        self.amount.setValue(1.0)
        # Per-unit additions: which numeric field to count, and an optional threshold.
        self._numeric = dict(session.dataset.numeric_fields())
        self.per_label = QLabel("per")
        self.per = QComboBox()
        for key, label in self._numeric.items():
            self.per.addItem(label, key)
        self.add_per.setEnabled(bool(self._numeric))
        if not self._numeric:
            self.add_per.setToolTip("Needs a mapped unit of measure or a Continuous characteristic.")
        self.use_above = QCheckBox()
        self.above = NumberBox()
        self.above.setRange(0, 1e12)
        self.above.setEnabled(False)
        self.per_info = QLabel()
        self.per_info.setWordWrap(True)
        self.guess = QPushButton("Guess")
        self.guess.setToolTip("Suggest the amount from the data:\n"
                              "- multiply: calibrate the matched parcels' per-unit value to their sales\n"
                              "- fixed amount: align the matched parcels' median with the rest\n"
                              "- per unit: best-fit slope of the table's residual on the counted quantity\n"
                              f"  (known-good sales weigh {KNOWN_GOOD_WEIGHT:g}x)\n"
                              "Where it rests on sales, vacant and improved sales each give their own figure:\n"
                              "they are often different markets, and which to follow is your call.")
        self.guess.clicked.connect(self._guess)
        self.guess.setEnabled(base_table is not None)
        self.guess_info = QLabel()
        self.guess_info.setWordWrap(True)
        self.guess_info.setStyleSheet(f"color: {themed(MUTED)}")
        # A figure for each market, each with its own Use button; nothing is filled in until one is chosen.
        self._guesses: dict[str, float | None] = {VACANT: None, IMPROVED: None}
        self.guess_labels: dict[str, QLabel] = {}
        self.guess_buttons: dict[str, QPushButton] = {}
        self.guess_box = QWidget()
        box_layout = QVBoxLayout(self.guess_box)
        box_layout.setContentsMargins(0, 0, 0, 0)
        for market in (VACANT, IMPROVED):
            label = QLabel()
            label.setWordWrap(True)
            button = QPushButton("Use")
            button.clicked.connect(lambda _checked=False, market=market: self._use_guess(market))
            row = QHBoxLayout()
            row.addWidget(label, 1)
            row.addWidget(button)
            box_layout.addLayout(row)
            self.guess_labels[market], self.guess_buttons[market] = label, button
        self.guess_box.hide()

        form = QFormLayout()
        form.addRow("Name:", self.name)
        form.addRow("Applies where:", self.filters)
        form.addRow("", self.rank)
        form.addRow("Effect:", self.multiply)
        form.addRow("", self.add)
        form.addRow("", self.add_per)
        amount_row = QHBoxLayout()
        amount_row.addWidget(self.amount, 1)
        amount_row.addWidget(self.per_label)
        amount_row.addWidget(self.per, 1)
        amount_row.addWidget(self.guess)
        form.addRow("Amount:", amount_row)
        self.above_row = QWidget()
        above_layout = QHBoxLayout(self.above_row)
        above_layout.setContentsMargins(0, 0, 0, 0)
        above_layout.addWidget(self.use_above)
        above_layout.addWidget(self.above, 1)
        form.addRow("", self.above_row)
        form.addRow("", self.per_info)
        form.addRow("", self.guess_box)
        form.addRow("", self.guess_info)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        self._ok = buttons.button(QDialogButtonBox.StandardButton.Ok)
        layout = QVBoxLayout(self)
        layout.addLayout(form, 1)
        layout.addWidget(buttons)

        self.filters.changed.connect(self._condition_changed)
        self.multiply.toggled.connect(self._kind_changed)
        self.add_per.toggled.connect(self._kind_changed)
        self.per.currentIndexChanged.connect(self._per_changed)
        self.use_above.toggled.connect(self._per_changed)
        self.above.valueChanged.connect(self._update_per_info)
        self.amount.valueChanged.connect(self._update_per_info)

        if adjustment is not None and self.filters.available:
            self.filters.load(adjustment.condition)
            if adjustment.kind == MULTIPLY:
                self.multiply.setChecked(True)
            elif adjustment.per is not None and adjustment.per in self._numeric:
                self.add_per.setChecked(True)
                self.per.setCurrentIndex(self.per.findData(adjustment.per))
                self.use_above.setChecked(adjustment.above > 0)
                self.above.setValue(adjustment.above)
            else:
                self.add.setChecked(True)
            self.amount.setValue(adjustment.amount)
            self.name.setText(adjustment.name)
        self._per_changed()
        self._kind_changed()
        self._condition_changed()

    def _kind_changed(self) -> None:
        if self.multiply.isChecked() and self.amount.value() == 0:
            self.amount.setValue(1.0)
        per_unit = self.add_per.isChecked()
        for w in (self.per_label, self.per, self.above_row, self.per_info):
            w.setVisible(per_unit)
        self._clear_guess()  # an earlier guess was for another kind
        self._update_per_info()

    # --- Per-unit additions ------------------------------------------------------------------

    def _per_key(self) -> str | None:
        return self.per.currentData() if self.add_per.isChecked() else None

    def _per_name(self) -> str:
        return self.per.currentText().lower()

    def _threshold(self) -> float:
        return self.above.value() if self.use_above.isChecked() else 0.0

    def _per_changed(self) -> None:
        self.use_above.setText(f"Only count {self._per_name()} above")
        self.above.setEnabled(self.use_above.isChecked())
        self._clear_guess()
        self._update_per_info()

    def _update_per_info(self) -> None:
        """Spell out what the per-unit addition does, with worked examples from the matched parcels."""
        if not self.add_per.isChecked() or self._per_key() is None:
            return
        name, amount, above = self._per_name(), self.amount.value(), self._threshold()
        rule = (f"Adds {money(amount)} for each unit of {name} over {above:g}." if above
                else f"Adds {money(amount)} for each unit of {name}.")
        lines = [rule]
        if self.filters.complete:
            matched = self.filter_value().mask(self._parcels, self._session.dataset.characteristic)
            values = self._session.dataset.characteristic(self._per_key())[self._parcels[matched]].astype(float)
            present = np.sort(values[~np.isnan(values)])
            examples = []
            if above:
                over, under = present[present > above], present[present <= above]
                if len(over):
                    examples.append(over[len(over) // 2])  # a typical parcel that gets the add-on
                if len(under):
                    examples.append(under[-1])  # the closest one that doesn't
            elif len(present):
                examples.append(present[len(present) // 2])
            if examples:
                parts = [f"{v:,.4g} {name} gets {money(float(amount * excess_quantity(v, above)))}"
                         for v in examples]
                lines.append("e.g. a parcel with " + "; one with ".join(parts) + ".")
            missing = len(values) - len(present)
            if missing:
                lines.append(f"{missing:,} matched parcel{'s have' if missing != 1 else ' has'} no {name} "
                             "and get no add-on.")
            if self._per_key() in self.filter_value().fields and not above:
                lines.append(f"Tip: the filter already limits this by {name}, but every unit of it counts. "
                             "If only the part above a level should count, use the threshold instead.")
        self.per_info.setText("<br>".join(lines))

    def filter_value(self) -> Filter:
        return self.filters.filter_value()

    def _condition_changed(self) -> None:
        self._ok.setEnabled(self.filters.complete)
        self.guess.setEnabled(self._base_table is not None and self.filters.complete)
        self._clear_guess()  # any earlier guess no longer matches this condition
        self._update_per_info()

    def _clear_guess(self) -> None:
        self.guess_info.clear()
        self.guess_box.hide()
        self._guesses = {VACANT: None, IMPROVED: None}

    def _show_market_guesses(self, lines: dict[str, tuple[str, float | None, int]]) -> None:
        """A line and a Use button for each market: (what it says, the amount or None, sales)."""
        for market, name in ((VACANT, "Vacant sales"), (IMPROVED, "Improved sales")):
            text, amount, n = lines[market]
            usable = amount is not None and n >= SIGNAL_MIN_SALES
            self._guesses[market] = amount if usable else None
            self.guess_labels[market].setText(f"<b>{name}:</b> {text}")
            self.guess_labels[market].setEnabled(usable)
            self.guess_buttons[market].setEnabled(usable)
        self.guess_box.show()
        both = all(amount is not None for _, amount, _ in lines.values())
        self.guess_info.setText("Two markets, two answers. Use the one that represents these parcels."
                                if both else "")

    def _use_guess(self, market: str) -> None:
        if self._guesses[market] is not None:
            self.amount.setValue(self._guesses[market])

    def _rank_candidates(self) -> None:
        """Screen every field by how strongly it tracks the table's residuals, and let the
        user jump to the strongest. A pointer to where to look, not an adjustment."""
        signals = residual_signal(self._session, self._parcels, self._base_table,
                                  self._session.dataset.not_land_fields())
        if not signals:
            QMessageBox.information(
                self, "Rank candidate fields",
                "Nothing to rank yet — this needs a land table plus enough of the neighborhood's "
                "sales (with prices) to measure residuals against.")
            return
        dialog = _CandidatesDialog(signals, self)
        try:
            if dialog.exec() and dialog.chosen is not None:
                self.filters.set_field(dialog.chosen)
        finally:
            dialog.deleteLater()

    def _guess(self) -> None:
        """Suggest the amount from the data.

        Additive: a flat shift so the matched parcels' median land value equals
        the rest of the neighborhood's (exact, since additions are flat).

        Multiplicative: calibrate the matched parcels' per-unit table value to
        their market per-unit value, so the multiplier reflects proportional,
        size-normalised evidence rather than raw land values. Once on the vacant
        sales (price ÷ units) and once on the improved (price less cost, ÷ units).

        Per unit: the weighted best-fit slope of the matched sales' dollar
        residual on the counted quantity (see ``metrics.per_unit_fit``), again
        once for each market.
        """
        if self._base_table is None:
            return
        self._clear_guess()
        if not self.filters.complete:
            self.guess_info.setText("Finish the condition(s) first.")
            return
        matched = self.filter_value().mask(self._parcels, self._session.dataset.characteristic)
        if self.multiply.isChecked():
            self._guess_multiplier(matched)
        elif self.add_per.isChecked():
            self._guess_per_unit(matched)
        else:
            self._guess_addition(matched)

    def _guess_per_unit(self, matched: np.ndarray) -> None:
        lines = {}
        for market in (VACANT, IMPROVED):
            fit = per_unit_fit(self._session, self._parcels[matched], self._base_table, self._per_key(),
                               self._threshold(), market)
            if not isinstance(fit, PerUnitFit):
                lines[market] = (fit, None, 0)
                continue
            good = f", {fit.n_known_good:,} known good" if fit.n_known_good else ""
            text = (f"{money(fit.slope, decimals=2)} per unit of {self._per_name()} — best-fit slope of the "
                    f"table's residual, {fit.n:,} sales{good} · R² {fit.r2:.2f}")
            if fit.large_intercept:
                text += (f"<br>These parcels also run about {money(abs(fit.intercept))} "
                         f"{'low' if fit.intercept > 0 else 'high'} overall, apart from {self._per_name()} — "
                         "consider a flat adjustment too.")
            lines[market] = (text, fit.slope, fit.n)
        self._show_market_guesses(lines)

    def _guess_addition(self, matched: np.ndarray) -> None:
        guess = guess_addition(self._session, self._parcels, self._base_table, matched)
        if isinstance(guess, str):
            self.guess_info.setText(guess)
            return
        self.amount.setValue(guess.amount)
        self.guess_info.setText(f"Aligns medians — matched {money(guess.matched_median)} → rest "
                                f"{money(guess.rest_median)} ({guess.n_matched:,} vs {guess.n_rest:,} "
                                "valued parcels)")

    def _guess_multiplier(self, matched: np.ndarray) -> None:
        guess = guess_multiplier(self._session, self._parcels, self._base_table, matched)
        if isinstance(guess, str):
            self.guess_info.setText(guess)
            return
        lines = {}
        for market, found in ((VACANT, guess.vacant), (IMPROVED, guess.improved)):
            if found.amount is None:
                lines[market] = (found.problem or "", None, found.n)
                continue
            text = (f"× {found.amount:.3f} — {found.n:,} sale{'s' if found.n != 1 else ''} at "
                    f"{money(found.market_per_unit, decimals=2)}/unit, against the table's "
                    f"{money(guess.table_per_unit, decimals=2)}")
            if found.ratio_before is not None:
                text += f"<br>Their median ratio: {found.ratio_before:.2f} now, {found.ratio_after:.2f} with it"
            if found.n < SIGNAL_MIN_SALES:
                text += f"<br>Too few sales to use (it needs {SIGNAL_MIN_SALES})."
            lines[market] = (text, found.amount, found.n)
        self._show_market_guesses(lines)

    def _accept(self) -> None:
        self.accept()

    def result_adjustment(self) -> Adjustment:
        per = self._per_key()
        return Adjustment(self.filter_value(), MULTIPLY if self.multiply.isChecked() else ADD,
                          self.amount.value(), self.name.text().strip(),
                          per, self._threshold() if per is not None else 0.0)


# --- Split by filter ---------------------------------------------------------------------------


SNAPSHOT_NOTE = ("Membership is fixed when the neighborhood is created: changing a condition or "
                 "characteristic later won't move parcels in or out.")


class SplitDialog(QDialog):
    """Split the parcels directly in a neighborhood that match a filter into a new child."""

    def __init__(self, session: Session, neighborhood: int, parent=None):
        super().__init__(parent)
        model = session.neighborhoods
        parent_name = model.neighborhoods[neighborhood].name
        self.setWindowTitle(f"Split {parent_name} by filter")
        self.resize(520, 560)
        self._session = session
        self.filters = FilterEditor(session, np.flatnonzero(model.assignment == neighborhood))
        self.name = QLineEdit()
        self._name_edited = False
        self.name.textEdited.connect(lambda _: setattr(self, "_name_edited", True))
        intro = QLabel(f"Matching parcels directly in {parent_name} (not in its child neighborhoods) move into a "
                       f"new child, which starts with a copy of {parent_name}'s land table.")
        intro.setWordWrap(True)
        note = QLabel(SNAPSHOT_NOTE)
        note.setWordWrap(True)
        note.setStyleSheet(f"color: {themed(MUTED)}")

        form = QFormLayout()
        form.addRow("Parcels where:", self.filters)
        form.addRow("New name:", self.name)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Split")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self._ok = buttons.button(QDialogButtonBox.StandardButton.Ok)
        layout = QVBoxLayout(self)
        layout.addWidget(intro)
        layout.addLayout(form, 1)
        layout.addWidget(note)
        layout.addWidget(buttons)

        self.filters.changed.connect(self._condition_changed)
        self._condition_changed()

    def _condition_changed(self) -> None:
        self._ok.setEnabled(self.filters.complete and self.filters.match_count() > 0)
        if self.filters.complete and not self._name_edited:
            self.name.setText(self._session.describe_condition(self.filter_value()))

    def filter_value(self) -> Filter:
        return self.filters.filter_value()

    def name_value(self) -> str:
        return self.name.text().strip()


# --- Panel -------------------------------------------------------------------------------------


PREVIEW_DELAY_MS = 150  # settle time before an inline amount edit recomputes the draft preview


def effect_text(adjustment: Adjustment, label_for) -> str:
    """The Effect column beside an inline amount: the operator and, for per-unit
    additions, what the amount is per (e.g. "+ $ / front foot over 50")."""
    if adjustment.kind == MULTIPLY:
        return "×"
    if adjustment.per is None:
        return "+ $"
    text = f"+ $ / {label_for(adjustment.per).lower()}"
    return text + (f" over {adjustment.above:g}" if adjustment.above else "")


class AmountSpinBox(NumberBox):
    """An adjustment amount edited in place in the adjustments table.

    With no digit chosen, multipliers step by 0.01 and dollar amounts step adaptively (about
    a tenth of the value's leading digit), so arrows nudge $10 and $25,000 alike.
    """

    focused = Signal()

    def __init__(self, adjustment: Adjustment, parent=None):
        super().__init__(parent=parent)
        self.setFrame(False)
        self.setRange(-1e12, 1e12)
        self.setAlignment(Qt.AlignmentFlag.AlignRight)
        if adjustment.kind == MULTIPLY:
            self.setSingleStep(0.01)
        else:
            self.setStepType(QAbstractSpinBox.StepType.AdaptiveDecimalStepType)
        self.setValue(adjustment.amount)

    def focusInEvent(self, event) -> None:
        super().focusInEvent(event)
        self.focused.emit()


class LandTablePanel(QWidget):
    """The land table editor. Its own widget is the row of buttons (Apply, Revert, …); its
    sections, the picker and the counts are placed by the pop-up it is part of."""

    neighborhoodChosen = Signal(int)
    applyRequested = Signal(int, object)  # neighborhood, LandTable | None
    applyToChildrenRequested = Signal(int)
    convertRequested = Signal(int, int)  # neighborhood, adjustment position

    def __init__(self, session: Session, parent=None):
        super().__init__(parent)
        self.session = session
        self.neighborhood = 0
        self.draft: LandTable | None = None
        self._parcels = np.zeros(0, dtype=np.int64)

        self.picker = NeighborhoodPicker()
        self.picker.chosen.connect(self.neighborhoodChosen)
        self.info = QLabel()
        self.info.setToolTip("Parcels directly in this neighborhood, and the neighborhoods under it")

        # Shown in place of the editor when there is no table
        self.no_table = QWidget()
        e_layout = QVBoxLayout(self.no_table)
        e_layout.setContentsMargins(0, 0, 0, 0)
        e_layout.addWidget(QLabel("This neighborhood has no land table."))
        create = QPushButton("Create land table")
        create.clicked.connect(self._create)
        e_layout.addWidget(create)

        self.editor = QWidget()
        self.unit = QComboBox()
        for name in session.dataset.unit_names():
            self.unit.addItem(name)
        self.rate = NumberBox("$ ")
        self.rate.setRange(0, 1e12)
        self.rate.setToolTip("Up and Down change the digit beside the cursor; the draft below follows as you go.")
        self.per_unit = QLabel()
        rate_row = QHBoxLayout()
        rate_row.addWidget(self.rate, 1)
        rate_row.addWidget(self.per_unit)
        self.rate_model = QComboBox()
        self.rate_model.addItem("Flat rate", FlatRate.type)
        self.rate_model.addItem("Marginal rate", MarginalRate.type)
        self.rate_model.setItemData(0, "One rate for every unit.", Qt.ItemDataRole.ToolTipRole)
        self.rate_model.setItemData(1, "A rate for each stretch of size between breakpoints, applied only to the "
                                       "units in that stretch.\nNot for the Lot unit, where every parcel is 1.",
                                    Qt.ItemDataRole.ToolTipRole)
        form = QFormLayout()
        form.addRow("Unit of measure:", self.unit)
        form.addRow("Rate model:", self.rate_model)
        form.addRow("Rate:", rate_row)
        self._form, self._rate_row = form, form.rowCount() - 1
        self.curve_box = self._build_curve_box()

        self.adjustments = QTableWidget(0, 4)
        self.adjustments.setHorizontalHeaderLabels(["Applies where", "Effect", "Amount", "Parcels"])
        self.adjustments.horizontalHeader().setStretchLastSection(False)
        header = self.adjustments.horizontalHeader()
        header.setSectionResizeMode(0, header.ResizeMode.Stretch)
        self.adjustments.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.adjustments.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.adjustments.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.adjustments.verticalHeader().setVisible(False)
        self.adjustments.doubleClicked.connect(self._edit_adjustment)
        self.adjustments.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.adjustments.customContextMenuRequested.connect(self._adjustment_menu)
        add = QPushButton("Add…")
        add.clicked.connect(self._add_adjustment)
        edit = QPushButton("Edit…")
        edit.clicked.connect(self._edit_adjustment)
        remove = QPushButton("Remove")
        remove.clicked.connect(self._remove_adjustment)
        check = QPushButton("Check market…")
        check.setToolTip("Check against market: is the selected adjustment's amenity premium booked as land or as\n"
                         "building, and does it match what the market pays? (Land/building allocation test.)")
        check.clicked.connect(self._check_adjustment)
        adj_buttons = QHBoxLayout()
        for b in (add, edit, remove, check):
            adj_buttons.addWidget(b)
        adj_buttons.addStretch()
        note = QLabel("Multipliers apply first, then additions")
        note.setStyleSheet(f"color: {themed(MUTED)}")
        a_layout = QVBoxLayout()
        a_layout.addWidget(note)
        a_layout.addWidget(self.adjustments)
        a_layout.addLayout(adj_buttons)

        self.adjustments_section = Section("Adjustments", "neighborhood.adjustments", a_layout, self)

        ed_layout = QVBoxLayout(self.editor)
        ed_layout.setContentsMargins(0, 0, 0, 0)
        ed_layout.addLayout(form)
        ed_layout.addWidget(self.curve_box)
        rate_layout = QVBoxLayout()
        rate_layout.addWidget(self.no_table)
        rate_layout.addWidget(self.editor)
        self.rate_section = Section("Land rate", "neighborhood.land_rate", rate_layout, self)

        self.applied_summary = QLabel()
        self.applied_summary.setWordWrap(True)
        self.draft_summary = QLabel()
        self.draft_summary.setWordWrap(True)
        self.draft_summary.setStyleSheet(f"color: {themed(AMBER)}")
        s_layout = QFormLayout()
        s_layout.addRow("Applied:", self.applied_summary)
        s_layout.addRow("Draft:", self.draft_summary)
        self.values_section = Section("Land values", "neighborhood.land_values", s_layout, self)

        # Outside the sections, so that collapsing them never hides unapplied changes.
        self.apply_button = QPushButton("Apply")
        self.apply_button.setDefault(True)
        self.apply_button.clicked.connect(self._apply)
        self.revert_button = QPushButton("Revert")
        self.revert_button.clicked.connect(self._revert)
        self.children_button = QPushButton()
        self.children_button.clicked.connect(lambda: self.applyToChildrenRequested.emit(self.neighborhood))
        self.remove_table_button = QPushButton("Remove land table")
        self.remove_table_button.clicked.connect(self._remove_table)
        actions = QHBoxLayout()
        actions.addWidget(self.apply_button)
        actions.addWidget(self.revert_button)
        actions.addStretch()
        actions.addWidget(self.remove_table_button)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(actions)
        layout.addWidget(self.children_button)

        WheelGuard(self).watch(self.unit, self.rate_model, self.breakpoints)
        self.unit.currentIndexChanged.connect(self._edited)
        self.rate.valueChanged.connect(self._rate_edited)
        self.rate_model.currentIndexChanged.connect(self._model_changed)
        # Rate and inline amount edits update the draft at once but recompute the (costly) preview
        # only once the value settles, so holding an arrow key stays responsive.
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(PREVIEW_DELAY_MS)
        self._preview_timer.timeout.connect(self._update_state)
        self.show_neighborhood(0)

    # --- State ---------------------------------------------------------------------------------

    @property
    def applied(self) -> LandTable | None:
        return self.session.neighborhoods.neighborhoods[self.neighborhood].table

    @property
    def dirty(self) -> bool:
        return self.draft != self.applied

    def show_neighborhood(self, index: int) -> None:
        """Switch to a neighborhood, offering to apply unapplied edits first."""
        # The neighborhood shown may be gone (its creation undone): then there is no draft to keep.
        gone = self.neighborhood >= len(self.session.neighborhoods.neighborhoods)
        if index != self.neighborhood and not gone and self.dirty and self.isVisible():
            name = self.session.neighborhoods.neighborhoods[self.neighborhood].name
            answer = QMessageBox.question(self, "Unapplied changes", f"Apply your land table changes to {name}?",
                                          QMessageBox.StandardButton.Apply | QMessageBox.StandardButton.Discard)
            if answer == QMessageBox.StandardButton.Apply:
                self._apply()
        self.neighborhood = index
        self.reload()

    def reload(self) -> None:
        """Re-read the applied table from the session (after apply, undo, redo, or reassignment)."""
        model = self.session.neighborhoods
        if self.neighborhood >= len(model.neighborhoods):
            self.neighborhood = 0
        self.picker.set_neighborhoods(self.session, self.neighborhood)
        self._parcels = np.flatnonzero(model.assignment == self.neighborhood)
        n_children = len(model.children(self.neighborhood))
        children = f" · {n_children:,} {'child' if n_children == 1 else 'children'}" if n_children else ""
        self.info.setText(f"{len(self._parcels):,} parcels{children}")
        self.children_button.setText("Apply this land table to the child neighborhood" if n_children == 1
                                     else f"Apply this land table to all {n_children:,} child neighborhoods")
        self.children_button.setVisible(n_children > 0)
        self.draft = self.applied
        self.fit_note.hide()  # it described a fit to what was shown before
        self._show_draft()

    def _show_draft(self) -> None:
        table = self.draft
        self.no_table.setVisible(table is None)
        for w in (self.editor, self.adjustments_section, self.remove_table_button):
            w.setVisible(table is not None)
        if table is not None:
            self.unit.blockSignals(True)
            self.unit.setCurrentText(table.unit)
            self.unit.blockSignals(False)
            self._show_rate()
            self._show_adjustments()
        self._update_state()

    def _show_rate(self) -> None:
        """Put the draft's rate model into the controls: the rate box for a flat rate, the
        figure and its boxes for a marginal rate table."""
        rate = self.draft.rate
        marginal = isinstance(rate, MarginalRate)
        for w in (self.rate_model, self.rate, self.breakpoints):
            w.blockSignals(True)
        self.rate_model.setCurrentIndex(1 if marginal else 0)
        if marginal:
            self.breakpoints.setValue(len(rate.breakpoints))
            self.curve.set_rate(rate)
        else:
            self.rate.setValue(rate.rate)
        for w in (self.rate_model, self.rate, self.breakpoints):
            w.blockSignals(False)
        self._form.setRowVisible(self._rate_row, not marginal)
        self.curve_box.setVisible(marginal)
        # A curve means nothing where every parcel is 1 lot: each choice rules out the other.
        self.rate_model.model().item(1).setEnabled(self.draft.unit != LOT)
        lot = self.unit.findText(LOT)
        if lot >= 0:
            self.unit.model().item(lot).setEnabled(not marginal)
        if marginal:
            self._refresh_curve_data()
            self._show_point(self.curve.selected)
            self._describe_curve()

    def _show_adjustments(self) -> None:
        table = self.draft
        labels = {key: label for key, label, _ in self.session.dataset.filter_fields()}

        def label_for(key: str) -> str:
            return labels.get(self.session.dataset.config.resolve_field(key), key.split("::", 1)[-1])

        self.adjustments.setRowCount(len(table.adjustments))
        for r, adj in enumerate(table.adjustments):
            where = adj.condition.describe(label_for)
            n = int(adj.condition.mask(self._parcels, self.session.dataset.characteristic).sum())
            effect = effect_text(adj, self.session.dataset.field_label)
            for c, text in ((0, f"{adj.name}: {where}" if adj.name else where), (1, effect), (2, ""),
                            (3, f"{n:,}")):
                item = QTableWidgetItem(text)
                item.setToolTip(where)
                self.adjustments.setItem(r, c, item)
            spin = AmountSpinBox(adj)
            spin.setToolTip("Type or use the arrow keys to tweak; the draft preview below updates as you go.")
            spin.valueChanged.connect(lambda value, row=r: self._amount_edited(row, value))
            spin.focused.connect(lambda row=r: self.adjustments.selectRow(row))
            self.adjustments.setCellWidget(r, 2, spin)
        for c in (1, 2, 3):
            self.adjustments.resizeColumnToContents(c)
        self.adjustments.setColumnWidth(2, max(self.adjustments.columnWidth(2), 110))
        fit_rows(self.adjustments, *ADJUSTMENT_ROWS)

    def _update_state(self) -> None:
        self._preview_timer.stop()  # whatever was pending is covered by this refresh
        table = self.draft
        if table is not None:
            self.per_unit.setText("per lot" if table.unit == LOT else f"per unit of {table.unit.lower()}")
        applied = self.session.land_values[self._parcels]
        self.applied_summary.setText(summarize(applied))
        if self.dirty:
            draft = preview(self.session, self.neighborhood, table)
            m = draft.metrics
            text = summarize(draft.values) + "<br>Ratio study: " + ratio_html(m.ratio)
            if m.roll is not None:
                text += "<br>Change from previous roll: " + roll_change_html(m.roll)
            self.draft_summary.setText(text)
        else:
            self.draft_summary.setText("(no unapplied changes)")
        self._show_dirty()

    def _show_dirty(self) -> None:
        """What follows the draft at once: the buttons, and the collapsed sections' summaries."""
        dirty, table = self.dirty, self.draft
        self.apply_button.setEnabled(dirty)
        self.revert_button.setEnabled(dirty)
        self.children_button.setEnabled(not dirty)
        if table is None:
            self.rate_section.set_summary("No land table")
        else:
            rate = (curve_text(table.rate) if isinstance(table.rate, MarginalRate)
                    else money(table.rate.rate, decimals=2))
            self.rate_section.set_summary(f"{table.unit} · {rate}")
            n = len(table.adjustments)
            self.adjustments_section.set_summary(f"{n:,} adjustment{'s' if n != 1 else ''}" if n else "None")
        self.values_section.set_summary("Unapplied changes" if dirty else self.applied_summary.text())

    # --- Editing -------------------------------------------------------------------------------

    def _edited(self) -> None:
        if self.draft is None:
            return
        self.draft = LandTable(self.unit.currentText(), self.draft.rate, self.draft.adjustments)
        self._show_rate()  # the unit decides which rate models are on offer, and the figure's size axis
        self._update_state()

    def _rate_edited(self, value: float) -> None:
        """The flat rate is being typed or stepped: the draft follows now, the preview after a pause."""
        if self.draft is None or isinstance(self.draft.rate, MarginalRate):
            return
        self.draft = LandTable(self.draft.unit, FlatRate(value), self.draft.adjustments)
        self._preview_soon()

    def _preview_soon(self) -> None:
        self._show_dirty()
        self._preview_timer.start()

    # --- Marginal rate table -------------------------------------------------------------------

    def _build_curve_box(self) -> QWidget:
        self.curve = RateCurve()
        self.curve.setToolTip("Sales, each as the base value it implies (the table's adjustments taken out), "
                              "with the rate curve over them.\nDrag a corner to move a breakpoint; drag the "
                              "diamond at the right edge to set the last rate.\nThe strip under the axis shows "
                              "where this neighborhood's parcels fall.")
        self.breakpoints = QSpinBox()
        self.breakpoints.setRange(0, MAX_BREAKPOINTS)
        self.breakpoints.setToolTip("A breakpoint that is added lands on the curve, so nothing changes until you "
                                    "move it.\nRemoving takes out the selected breakpoint, or the last.")
        self.show_vacant = QCheckBox("Vacant")
        self.show_vacant.setToolTip("Show vacant sales")
        self.show_improved = QCheckBox("Improved")
        self.show_improved.setToolTip("Show improved sales: sale price less depreciated cost")
        self.log_size = QCheckBox("Log size")
        for box in (self.show_vacant, self.show_improved):
            box.setChecked(True)
        top = QHBoxLayout()
        top.addWidget(QLabel("Breakpoints:"))
        top.addWidget(self.breakpoints)
        top.addStretch()
        for box in (self.show_vacant, self.show_improved, self.log_size):
            top.addWidget(box)

        self.point_label = QLabel()
        self.point_size = NumberBox(decimals=2)
        self.point_value = NumberBox("$ ", decimals=2)
        self.point_rate = NumberBox("$ ")
        for spin in (self.point_size, self.point_value, self.point_rate):
            spin.setRange(0, 1e12)
            spin.setKeyboardTracking(False)  # a value takes effect when it is finished, not per keystroke
            spin.setMinimumWidth(72)  # three in a row must not widen the panel
        self.point_size.setToolTip("The breakpoint's size")
        self.point_value.setToolTip("The base value of a parcel of exactly that size")
        self.point_rate.setToolTip("The rate on the stretch leading up to this point")
        point = QHBoxLayout()
        for text, spin in (("Size:", self.point_size), ("Value:", self.point_value), ("Rate:", self.point_rate)):
            point.addWidget(QLabel(text))
            point.addWidget(spin, 1)

        self.scale = NumberBox("× ")
        self.scale.setRange(0.01, 100)
        self.scale.setSingleStep(0.01)
        self.scale.setValue(1.0)
        self.scale_button = QPushButton("Scale all rates")
        self.scale_button.setToolTip("Multiply every rate and the intercept by this factor: the same shape at "
                                     "another level.")
        self.scale_button.clicked.connect(self._scale_rates)
        self.fit_button = QPushButton("Fit curve to…")
        self.fit_button.setToolTip(
            "Fit the curve to this neighborhood's evidence, with the number of breakpoints above "
            f"(at most {size_fit.MAX_BREAKPOINTS}).\nRates in a fitted curve never rise with size, breakpoints "
            "land on round sizes, and outliers are left out.\nThe adjustments are taken out of the evidence "
            "first, as they are in the figure.")
        fit_menu = QMenu(self.fit_button)
        for market, text in (("vacant", "Vacant sales"), ("improved", "Improved sales (price less cost)"),
                             ("roll", "The previous roll")):
            fit_menu.addAction(text, lambda market=market: self._fit_curve(market))
        self.fit_button.setMenu(fit_menu)
        level = QHBoxLayout()
        level.addWidget(self.scale)
        level.addWidget(self.scale_button)
        level.addStretch()
        level.addWidget(self.fit_button)
        self.fit_note = QLabel()
        self.fit_note.setWordWrap(True)
        self.fit_note.setStyleSheet(f"color: {themed(MUTED)}")
        self.fit_note.hide()

        self.curve_note = QLabel()
        self.curve_note.setWordWrap(True)
        self.curve_note.setTextFormat(Qt.TextFormat.RichText)

        box = QWidget()
        layout = QVBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(top)
        layout.addWidget(self.curve)
        layout.addWidget(self.point_label)
        layout.addLayout(point)
        layout.addWidget(self.curve_note)
        layout.addLayout(level)
        layout.addWidget(self.fit_note)

        self.curve.edited.connect(self._curve_edited)
        self.curve.picked.connect(self._show_point)
        self.breakpoints.valueChanged.connect(self._breakpoints_changed)
        self.point_size.valueChanged.connect(self._point_moved)
        self.point_value.valueChanged.connect(self._point_moved)
        self.point_rate.valueChanged.connect(self._point_rate_typed)
        for check in (self.show_vacant, self.show_improved):
            check.toggled.connect(lambda _on: self.curve.set_markets(self.show_vacant.isChecked(),
                                                                     self.show_improved.isChecked()))
        self.log_size.toggled.connect(self.curve.set_log)
        return box

    def _model_changed(self) -> None:
        """Flat to marginal starts as one stretch at the flat rate, so no value changes until
        the curve is edited. Marginal to flat keeps one rate: the one from the curve's low
        point to its last corner."""
        if self.draft is None:
            return
        marginal = self.rate_model.currentData() == MarginalRate.type
        rate = self.draft.rate
        if marginal and isinstance(rate, FlatRate):
            rate = MarginalRate((rate.rate,))
            self.curve.select(None)
        elif not marginal and isinstance(rate, MarginalRate):
            rate = FlatRate(rate.average_rate())
        self.draft = LandTable(self.draft.unit, rate, self.draft.adjustments)
        self._show_rate()
        self._update_state()

    def _set_curve(self, rate: MarginalRate) -> None:
        self.draft = LandTable(self.draft.unit, rate, self.draft.adjustments)
        self._show_rate()
        self._update_state()

    def _refresh_curve_data(self) -> None:
        """The figure's sales and parcels, for the draft's unit and adjustments."""
        evidence = base_value_evidence(self.session, self.neighborhood, self.draft)
        self.curve.set_sales(evidence.units, evidence.value, evidence.vacant)
        self.curve.set_parcel_units(self.session.dataset.unit_values(self.draft.unit)[self._parcels])

    def _curve_edited(self) -> None:
        """A handle was dragged: take the curve as the draft's rate now, and preview after a pause."""
        self.draft = LandTable(self.draft.unit, self.curve.rate(), self.draft.adjustments)
        self._show_point(self.curve.selected)
        self._describe_curve()
        self._preview_soon()

    def _breakpoints_changed(self, count: int) -> None:
        rate = self.draft.rate
        chosen = self.curve.selected
        while len(rate.breakpoints) < count:
            self.curve.set_rate(rate)  # so the suggestion sees the breakpoints added so far
            rate = rate.with_breakpoint(self.curve.suggest_breakpoint())
        while len(rate.breakpoints) > count:
            last = len(rate.breakpoints) - 1
            position = chosen - 1 if chosen is not None and 1 <= chosen <= last + 1 else last
            rate = rate.without_breakpoint(position)
            chosen = None
            self.curve.select(None)
        self._set_curve(rate)

    def _show_point(self, index) -> None:
        """Put the touched handle's size, value and rate into the boxes, to be typed over."""
        points = self.curve.points()
        boxes = (self.point_size, self.point_value, self.point_rate)
        for box in boxes:
            box.blockSignals(True)
        if index is None:
            self.point_label.setText("Touch a point on the curve to type its size and value.")
            for box in boxes:
                box.setEnabled(False)
        elif index == TAIL:
            self.point_label.setText("Beyond the last breakpoint: the rate on every unit above it.")
            self.point_rate.setValue(self.curve.last_rate)
            for box in boxes:
                box.setEnabled(box is self.point_rate)
        else:
            size, value = points[index]
            self.point_size.setValue(size)
            self.point_value.setValue(value)
            if index == 0:
                self.point_label.setText("The intercept: the value every parcel starts from, before any units.")
            else:
                below = points[index - 1]
                self.point_label.setText(f"Breakpoint {index} of {len(points) - 1}.")
                self.point_rate.setValue((value - below[1]) / (size - below[0]))
            self.point_size.setEnabled(index > 0)
            self.point_value.setEnabled(True)
            self.point_rate.setEnabled(index > 0)
        for box in boxes:
            box.blockSignals(False)

    def _point_moved(self) -> None:
        """A size or value was typed: move the point there, as far as its neighbours allow."""
        index = self.curve.selected
        if index is None or index == TAIL:
            return
        self.curve.move_point(index, self.point_size.value(), self.point_value.value())
        self._set_curve(self.curve.rate())

    def _point_rate_typed(self) -> None:
        """A rate was typed: for a breakpoint, its value moves to give the stretch below it that rate."""
        index = self.curve.selected
        if index == TAIL:
            self.curve.set_last_rate(self.point_rate.value())
        elif index:
            points = self.curve.points()
            size, below = points[index][0], points[index - 1]
            self.curve.move_point(index, size, below[1] + self.point_rate.value() * (size - below[0]))
        else:
            return
        self._set_curve(self.curve.rate())

    def _fit_curve(self, market: str) -> None:
        """Replace the curve with the one fitted to a market's evidence in this neighborhood,
        with the draft's adjustments taken out. A draft like any other edit: nothing is applied."""
        breakpoints = min(self.breakpoints.value(), size_fit.MAX_BREAKPOINTS)
        fit = size_fit.fit_market(self.session, [self.neighborhood], self.draft.unit, market, breakpoints,
                                  intercept=self.draft.rate.intercept > 0, table=self.draft)
        what = {"vacant": "vacant sales", "improved": "improved sales", "roll": "parcels' roll values"}[market]
        if isinstance(fit, str):
            self.fit_note.setText(f"No fit to the {what}: {fit}")
        else:
            left = f", {fit.left_out:,} left out as outliers" if fit.left_out else ""
            self.fit_note.setText(
                f"Fitted to {fit.n:,} {what}{left}. They follow the curve with a COD of {fit.cod:.1f}; one rate "
                f"of {money(fit.flat_rate, decimals=2)} would give {fit.flat_cod:.1f}.")
            self._set_curve(fit.rate)
        self.fit_note.show()

    def _scale_rates(self) -> None:
        factor = self.scale.value()
        self.scale.setValue(1.0)
        if factor != 1.0:
            self._set_curve(self.draft.rate.scaled(factor))

    def _describe_curve(self) -> None:
        """The table in words under the figure, and a flag where a rate rises with size."""
        rate = self.draft.rate
        text = curve_text(rate)
        rising = [edge for edge, low, high in zip(rate.breakpoints, rate.rates, rate.rates[1:]) if high > low]
        if rising:
            text += "<br>" + span("The rate rises with size after "
                                  + ", ".join(f"{edge:,.0f}" for edge in rising) + ".", AMBER)
        self.curve_note.setText(text)

    def _amount_edited(self, row: int, value: float) -> None:
        """An inline amount edit: change the draft in place, without rebuilding the table
        (which would destroy the spin box being typed in), then preview after a pause."""
        if self.draft is None or not 0 <= row < len(self.draft.adjustments):
            return
        adjustments = list(self.draft.adjustments)
        adjustments[row] = replace(adjustments[row], amount=value)
        self.draft = LandTable(self.draft.unit, self.draft.rate, tuple(adjustments))
        self._preview_soon()

    def _set_adjustments(self, adjustments: list[Adjustment]) -> None:
        self.draft = LandTable(self.draft.unit, self.draft.rate, tuple(adjustments))
        self._show_adjustments()
        if isinstance(self.draft.rate, MarginalRate):
            self._refresh_curve_data()  # the sales are drawn with the adjustments taken out
        self._update_state()

    def _create(self) -> None:
        units = self.session.dataset.unit_names()
        self.draft = LandTable(units[1] if len(units) > 1 else LOT, FlatRate(0.0))
        self._show_draft()

    def _remove_table(self) -> None:
        self.draft = None
        self._show_draft()

    def _add_adjustment(self) -> None:
        # The draft has no new adjustment yet, so it is the base for Guess.
        dialog = AdjustmentDialog(self.session, self._parcels, base_table=self.draft, parent=self)
        try:
            if dialog.exec():
                self._set_adjustments([*self.draft.adjustments, dialog.result_adjustment()])
        finally:
            # Parented to a long-lived panel, so it would otherwise linger (with its
            # FilterEditor and per-term histograms) until the main window closed.
            dialog.deleteLater()

    def _edit_adjustment(self) -> None:
        row = self.adjustments.currentRow()
        if row < 0:
            return
        # Guess compares against the table without the adjustment being edited.
        others = tuple(a for i, a in enumerate(self.draft.adjustments) if i != row)
        base = LandTable(self.draft.unit, self.draft.rate, others)
        dialog = AdjustmentDialog(self.session, self._parcels, self.draft.adjustments[row],
                                  base_table=base, parent=self)
        try:
            if dialog.exec():
                adjustments = list(self.draft.adjustments)
                adjustments[row] = dialog.result_adjustment()
                self._set_adjustments(adjustments)
        finally:
            dialog.deleteLater()

    def _adjustment_menu(self, pos) -> None:
        row = self.adjustments.rowAt(pos.y())
        if row < 0 or self.draft is None:
            return
        self.adjustments.selectRow(row)
        menu = QMenu(self)
        menu.addAction("Edit…", self._edit_adjustment)
        menu.addAction("Remove", self._remove_adjustment)
        menu.addAction("Check against market…", self._check_adjustment)
        menu.addSeparator()
        condition = self.draft.adjustments[row].condition
        n = len(self.session.matching_parcels(self.neighborhood, condition))
        if self.dirty:
            convert = menu.addAction("Convert to child neighborhood (apply or revert changes first)")
            convert.setEnabled(False)
        elif n == 0:
            convert = menu.addAction("Convert to child neighborhood (no matching parcels)")
            convert.setEnabled(False)
        else:
            menu.addAction(f"Convert to child neighborhood ({n:,} parcels)…",
                           lambda: self.convertRequested.emit(self.neighborhood, row))
        menu.exec(self.adjustments.viewport().mapToGlobal(pos))

    def _check_adjustment(self) -> None:
        from .amenity_check import AmenityCheckDialog

        row = self.adjustments.currentRow()
        if row < 0 or self.draft is None:
            return
        adjustment = self.draft.adjustments[row]
        dialog = AmenityCheckDialog(self.session, self.neighborhood, self.draft, adjustment,
                                    self.adjustments.item(row, 0).text(), parent=self)
        try:
            dialog.check()
        finally:
            dialog.deleteLater()

    def _remove_adjustment(self) -> None:
        row = self.adjustments.currentRow()
        if row >= 0:
            adjustments = list(self.draft.adjustments)
            del adjustments[row]
            self._set_adjustments(adjustments)

    def _apply(self) -> None:
        if self.dirty:
            self.applyRequested.emit(self.neighborhood, self.draft)

    def _revert(self) -> None:
        self.draft = self.applied
        self.fit_note.hide()  # it described a fit to what was shown before
        self._show_draft()
