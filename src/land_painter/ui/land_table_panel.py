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
    QGroupBox,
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
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..data.config import CONTINUOUS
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
    evaluate,
    excess_quantity,
)
from ..metrics import (
    KNOWN_GOOD_WEIGHT,
    PerUnitFit,
    ResidualSignal,
    compute,
    per_unit_fit,
    per_unit_land_evidence,
    residual_signal,
)
from ..session import Session
from .colors import MUTED
from .histogram_slider import HistogramSlider
from .metrics_panel import ratio_html, roll_change_html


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
        self.fields = session.dataset.filter_fields()
        # When embedded as one term of a FilterEditor, the editor shows a single
        # combined count instead, so this picker hides its own.
        self._show_match_count = show_match_count

        self.field = QComboBox()
        for key, label, kind in self.fields:
            self.field.addItem(label, (key, kind))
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
        snap_label.setStyleSheet(f"color: {MUTED}")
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
        condition = self.condition_value()
        data = self._session.dataset.characteristic(condition.field)[self._parcels]
        return int(condition.mask(data).sum())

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
        picker.and_label.setStyleSheet(f"color: {MUTED}; font-weight: bold")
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
        self.resize(500, 440)
        self.chosen: str | None = None

        note = QLabel(
            "Fields ranked by how strongly they track where the land table over- or under-values "
            "against this neighborhood's sales. A hint for what to adjust next — not proof. Watch the "
            "sale count (n), and note it measures each field on its own, ignoring overlap between them.")
        note.setWordWrap(True)
        note.setStyleSheet(f"color: {MUTED}")

        self.table = QTableWidget(len(signals), 4)
        self.table.setHorizontalHeaderLabels(["Field", "Signal", "Trend", "Sales (n)"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.setToolTip("Signal: |Spearman ρ| for numeric fields, a rank-based group-difference effect "
                              "(ε²) for categorical ones — both 0–1, higher means a stronger pattern.")
        for r, s in enumerate(signals):
            trend = ("higher → over-valued" if s.direction > 0 else "higher → under-valued") \
                if s.kind == CONTINUOUS else "varies by group"
            for c, text in enumerate((s.label, f"{s.strength:.2f}", trend, f"{s.n:,}")):
                item = QTableWidgetItem(text)
                item.setData(Qt.ItemDataRole.UserRole, s.field)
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
        self.amount = QDoubleSpinBox()
        self.amount.setRange(-1e12, 1e12)
        self.amount.setDecimals(4)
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
        self.above = QDoubleSpinBox()
        self.above.setRange(0, 1e12)
        self.above.setDecimals(4)
        self.above.setEnabled(False)
        self.per_info = QLabel()
        self.per_info.setWordWrap(True)
        self.guess = QPushButton("Guess")
        self.guess.setToolTip("Suggest the amount from the data:\n"
                              "- multiply: calibrate the matched parcels' per-unit value to their sales\n"
                              "- fixed amount: align the matched parcels' median with the rest\n"
                              "- per unit: best-fit slope of the table's residual on the counted quantity\n"
                              f"  (known-good sales weigh {KNOWN_GOOD_WEIGHT:g}x)")
        self.guess.clicked.connect(self._guess)
        self.guess.setEnabled(base_table is not None)
        self.guess_info = QLabel()
        self.guess_info.setWordWrap(True)
        self.guess_info.setStyleSheet(f"color: {MUTED}")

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
        self.guess_info.clear()  # an earlier guess was for another kind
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
        self.guess_info.clear()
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
        self.guess_info.clear()  # any earlier guess no longer matches this condition
        self._update_per_info()

    def _rank_candidates(self) -> None:
        """Screen every field by how strongly it tracks the table's residuals, and let the
        user jump to the strongest. A pointer to where to look, not an adjustment."""
        signals = residual_signal(self._session, self._parcels, self._base_table)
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
        their market per-unit value (vacant price/units and improved land
        residuals), so the multiplier reflects proportional, size-normalised
        evidence rather than raw land values.

        Per unit: the weighted best-fit slope of the matched sales' dollar
        residual on the counted quantity (see ``metrics.per_unit_fit``).
        """
        if self._base_table is None:
            return
        dataset = self._session.dataset
        if not self.filters.complete:
            self.guess_info.setText("Finish the condition(s) first.")
            return
        units = dataset.unit_values(self._base_table.unit)[self._parcels]
        land = evaluate(self._base_table, units, dataset.characteristic, self._parcels)
        matched = self.filter_value().mask(self._parcels, dataset.characteristic)

        if self.multiply.isChecked():
            self._guess_multiplier(land, units, matched)
        elif self.add_per.isChecked():
            self._guess_per_unit(matched)
        else:
            self._guess_addition(land, matched)

    def _guess_per_unit(self, matched: np.ndarray) -> None:
        fit = per_unit_fit(self._session, self._parcels[matched], self._base_table, self._per_key(),
                           self._threshold())
        if not isinstance(fit, PerUnitFit):
            self.guess_info.setText(fit)
            return
        self.amount.setValue(fit.slope)
        good = f", {fit.n_known_good:,} known good" if fit.n_known_good else ""
        text = (f"Best-fit slope of the table's residual on {self._per_name()} — "
                f"{fit.n:,} sales{good} · R² {fit.r2:.2f}")
        if fit.large_intercept:
            text += (f"<br>The matched parcels also run about {money(abs(fit.intercept))} "
                     f"{'low' if fit.intercept > 0 else 'high'} overall, apart from {self._per_name()} — "
                     "consider a flat adjustment too.")
        self.guess_info.setText(text)

    def _guess_addition(self, land: np.ndarray, matched: np.ndarray) -> None:
        matched_lv = land[matched][~np.isnan(land[matched])]
        rest_lv = land[~matched][~np.isnan(land[~matched])]
        if not len(matched_lv) or not len(rest_lv):
            self.guess_info.setText("Need parcels with a land value in both the matched group "
                                    "and the rest of the neighborhood.")
            return
        m_med, r_med = float(np.median(matched_lv)), float(np.median(rest_lv))
        self.amount.setValue(r_med - m_med)
        self.guess_info.setText(f"Aligns medians — matched {money(m_med)} → rest {money(r_med)} "
                                f"({len(matched_lv):,} vs {len(rest_lv):,} valued parcels)")

    def _guess_multiplier(self, land: np.ndarray, units: np.ndarray, matched: np.ndarray) -> None:
        # Matched parcels' current per-unit table value.
        table_ok = matched & ~np.isnan(land) & (units > 0)
        if not table_ok.any():
            self.guess_info.setText("No matched parcels with a land value and positive units.")
            return
        table_pu = float(np.median(land[table_ok] / units[table_ok]))
        if table_pu == 0:
            self.guess_info.setText("Matched parcels' per-unit table value is $0 — can't compute a multiplier.")
            return
        # Matched parcels' market per-unit value (vacant + improved residuals).
        mask = np.zeros(len(self._session.land_values), dtype=bool)
        mask[self._parcels[matched]] = True
        market = per_unit_land_evidence(self._session, mask, self._base_table.unit)
        market = market[np.isfinite(market)]
        if not len(market):
            self.guess_info.setText("No usable sales on the matched parcels to calibrate against.")
            return
        market_pu = float(np.median(market))
        if market_pu <= 0:
            self.guess_info.setText("Market evidence gives a non-positive per-unit value — can't form a multiplier.")
            return
        self.amount.setValue(market_pu / table_pu)
        self.guess_info.setText(f"Calibrates to market — table {money(table_pu)}/unit → "
                                f"market {money(market_pu)}/unit ({len(market):,} sale observations)")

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
        note.setStyleSheet(f"color: {MUTED}")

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


class AmountSpinBox(QDoubleSpinBox):
    """An adjustment amount edited in place in the adjustments table.

    Multipliers step by 0.01; dollar amounts step adaptively (about a tenth of the
    value's leading digit), so arrows nudge $10 and $25,000 alike. The mouse wheel
    only acts once the box has focus, so scrolling the panel never changes an amount.
    """

    focused = Signal()

    def __init__(self, adjustment: Adjustment, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setFrame(False)
        self.setRange(-1e12, 1e12)
        self.setGroupSeparatorShown(True)
        self.setAlignment(Qt.AlignmentFlag.AlignRight)
        if adjustment.kind == MULTIPLY:
            self.setDecimals(4)
            self.setSingleStep(0.01)
        else:
            self.setDecimals(2)
            self.setStepType(QAbstractSpinBox.StepType.AdaptiveDecimalStepType)
        self.setValue(adjustment.amount)

    def wheelEvent(self, event) -> None:
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()  # let the table / panel scroll instead

    def focusInEvent(self, event) -> None:
        super().focusInEvent(event)
        self.focused.emit()


class LandTablePanel(QWidget):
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

        # No-table page
        empty = QWidget()
        e_layout = QVBoxLayout(empty)
        e_layout.addWidget(QLabel("This neighborhood has no land table."))
        create = QPushButton("Create land table")
        create.clicked.connect(self._create)
        e_layout.addWidget(create)
        e_layout.addStretch()

        # Editor page
        editor = QWidget()
        self.unit = QComboBox()
        for name in session.dataset.unit_names():
            self.unit.addItem(name)
        self.rate = QDoubleSpinBox()
        self.rate.setRange(0, 1e12)
        self.rate.setDecimals(4)
        self.rate.setPrefix("$ ")
        self.rate.setGroupSeparatorShown(True)
        self.per_unit = QLabel()
        rate_row = QHBoxLayout()
        rate_row.addWidget(self.rate, 1)
        rate_row.addWidget(self.per_unit)
        form = QFormLayout()
        form.addRow("Unit of measure:", self.unit)
        form.addRow("Rate model:", QLabel("Flat rate"))
        form.addRow("Rate:", rate_row)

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
        check = QPushButton("Check against market…")
        check.setToolTip("Is the selected adjustment's amenity premium booked as land or as building, and does it\n"
                         "match what the market pays? (Land/building allocation test.)")
        check.clicked.connect(self._check_adjustment)
        adj_buttons = QHBoxLayout()
        for b in (add, edit, remove, check):
            adj_buttons.addWidget(b)
        adj_buttons.addStretch()
        adj_box = QGroupBox("Adjustments (multipliers apply first, then additions)")
        a_layout = QVBoxLayout(adj_box)
        a_layout.addWidget(self.adjustments)
        a_layout.addLayout(adj_buttons)

        remove_table = QPushButton("Remove land table")
        remove_table.clicked.connect(self._remove_table)
        ed_layout = QVBoxLayout(editor)
        ed_layout.setContentsMargins(0, 0, 0, 0)
        ed_layout.addLayout(form)
        ed_layout.addWidget(adj_box, 1)
        ed_layout.addWidget(remove_table, 0, Qt.AlignmentFlag.AlignLeft)

        self.pages = QStackedWidget()
        self.pages.addWidget(empty)
        self.pages.addWidget(editor)

        self.applied_summary = QLabel()
        self.applied_summary.setWordWrap(True)
        self.draft_summary = QLabel()
        self.draft_summary.setWordWrap(True)
        self.draft_summary.setStyleSheet("color: #e5c07b")
        summary_box = QGroupBox("Land values in this neighborhood")
        s_layout = QFormLayout(summary_box)
        s_layout.addRow("Applied:", self.applied_summary)
        s_layout.addRow("Draft:", self.draft_summary)

        self.apply_button = QPushButton("Apply")
        self.apply_button.setDefault(True)
        self.apply_button.clicked.connect(self._apply)
        self.revert_button = QPushButton("Revert")
        self.revert_button.clicked.connect(self._revert)
        self.children_button = QPushButton()
        self.children_button.clicked.connect(lambda: self.applyToChildrenRequested.emit(self.neighborhood))
        actions = QHBoxLayout()
        actions.addWidget(self.apply_button)
        actions.addWidget(self.revert_button)
        actions.addStretch()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(self.picker)
        layout.addWidget(self.info)
        layout.addWidget(self.pages, 1)
        layout.addWidget(summary_box)
        layout.addLayout(actions)
        layout.addWidget(self.children_button)

        self.unit.currentIndexChanged.connect(self._edited)
        self.rate.valueChanged.connect(self._edited)
        # Inline amount edits update the draft at once but recompute the (costly) preview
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
        if index != self.neighborhood and self.dirty and self.isVisible():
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
        self.info.setText(f"{len(self._parcels):,} parcels directly in this neighborhood · "
                          f"{n_children:,} child neighborhood{'s' if n_children != 1 else ''}")
        self.children_button.setText("Apply this land table to the child neighborhood" if n_children == 1
                                     else f"Apply this land table to all {n_children:,} child neighborhoods")
        self.children_button.setVisible(n_children > 0)
        self.draft = self.applied
        self._show_draft()

    def _show_draft(self) -> None:
        table = self.draft
        self.pages.setCurrentIndex(0 if table is None else 1)
        if table is not None:
            for w in (self.unit, self.rate):
                w.blockSignals(True)
            self.unit.setCurrentText(table.unit)
            self.rate.setValue(table.rate.rate)
            for w in (self.unit, self.rate):
                w.blockSignals(False)
            self._show_adjustments()
        self._update_state()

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

    def _update_state(self) -> None:
        self._preview_timer.stop()  # whatever was pending is covered by this refresh
        table = self.draft
        if table is not None:
            self.per_unit.setText("per lot" if table.unit == LOT else f"per unit of {table.unit.lower()}")
        applied = self.session.land_values[self._parcels]
        self.applied_summary.setText(summarize(applied))
        if self.dirty:
            parcels, preview = self.session.values_for(self.neighborhood, table)
            land = self.session.land_values.copy()
            land[parcels] = preview
            mask = np.zeros(len(land), dtype=bool)
            mask[parcels] = True
            m = compute(self.session, mask, table.unit if table else None, land)
            text = summarize(preview) + "<br>Ratio study: " + ratio_html(m.ratio)
            if m.roll is not None:
                text += "<br>Change from previous roll: " + roll_change_html(m.roll)
            self.draft_summary.setText(text)
        else:
            self.draft_summary.setText("(no unapplied changes)")
        self.apply_button.setEnabled(self.dirty)
        self.revert_button.setEnabled(self.dirty)
        self.children_button.setEnabled(not self.dirty)

    # --- Editing -------------------------------------------------------------------------------

    def _edited(self) -> None:
        if self.draft is None:
            return
        self.draft = LandTable(self.unit.currentText(), FlatRate(self.rate.value()), self.draft.adjustments)
        self._update_state()

    def _amount_edited(self, row: int, value: float) -> None:
        """An inline amount edit: change the draft in place, without rebuilding the table
        (which would destroy the spin box being typed in), then preview after a pause."""
        if self.draft is None or not 0 <= row < len(self.draft.adjustments):
            return
        adjustments = list(self.draft.adjustments)
        adjustments[row] = replace(adjustments[row], amount=value)
        self.draft = LandTable(self.draft.unit, self.draft.rate, tuple(adjustments))
        self.apply_button.setEnabled(self.dirty)
        self.revert_button.setEnabled(self.dirty)
        self.children_button.setEnabled(not self.dirty)
        self._preview_timer.start()

    def _set_adjustments(self, adjustments: list[Adjustment]) -> None:
        self.draft = LandTable(self.draft.unit, self.draft.rate, tuple(adjustments))
        self._show_adjustments()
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
            dialog.exec()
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
        self._show_draft()
