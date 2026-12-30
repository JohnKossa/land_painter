"""Sales pane: browse, filter and flag sales.

The table model keeps the visible rows as an index array into
``Dataset.sales`` and sorts/filters with numpy, so it stays fast with tens
of thousands of sales.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import polars as pl
from PySide6.QtCore import QAbstractTableModel, QItemSelectionModel, QModelIndex, Qt, Signal
from PySide6.QtGui import QAction, QBrush, QColor, QFont, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView,
    QBoxLayout,
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMenu,
    QPushButton,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from ..format import money, number, ratio
from ..sales import DISQUALIFIED, FLAG_LABELS, KNOWN_GOOD, UNFLAGGED
from .colors import (
    GREEN,
    GREY,
    MUTED,
    RATIO_MID,
    RATIO_MIN_BOUND,
    RATIO_OVER,
    RATIO_SCALE_PERCENTILE,
    RATIO_UNDER,
    RED,
    RatioOverlay,
    css_hex,
    themed,
)

FLAG_COLORS = {UNFLAGGED: GREY, KNOWN_GOOD: GREEN, DISQUALIFIED: RED}
TYPE_VACANT, TYPE_IMPROVED, TYPE_ALL = "vacant", "improved", "all"
FLAG_ANY = -1
COLOR_BY_FLAG, COLOR_BY_RATIO, COLOR_BY_RATIO_REL = "flag", "ratio", "ratio_rel"
RATIO_MODES = (COLOR_BY_RATIO, COLOR_BY_RATIO_REL)


class RatioLegend(QWidget):
    """Legend for the sale-ratio map overlay: a diverging bar centred on 1.00 with the
    current bounds at its ends, and the median of the shown sales below."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.bar = QLabel()
        self.bar.setFixedHeight(10)
        self.bar.setStyleSheet(
            "border: 1px solid #555; border-radius: 2px; "
            f"background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {css_hex(RATIO_UNDER)}, "
            f"stop:0.5 {css_hex(RATIO_MID)}, stop:1 {css_hex(RATIO_OVER)});")
        self.under = QLabel("…")
        self.center = QLabel("…")
        self.over = QLabel("…")
        self.summary = QLabel("…")
        self.center.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.over.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.summary.setAlignment(Qt.AlignmentFlag.AlignCenter)
        for label in (self.under, self.center, self.over, self.summary):
            label.setStyleSheet(f"color: {themed(MUTED)};")
        labels = QHBoxLayout()
        labels.setContentsMargins(0, 0, 0, 0)
        labels.addWidget(self.under)
        labels.addWidget(self.center, 1)
        labels.addWidget(self.over)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 0, 4, 2)
        layout.setSpacing(1)
        layout.addWidget(self.bar)
        layout.addLayout(labels)
        layout.addWidget(self.summary)

    def set_values(self, overlay: RatioOverlay) -> None:
        if overlay.relative:
            self.under.setText(f"{overlay.low:.2f} low")
            self.center.setText(f"{overlay.center:.2f} (median)")
            self.over.setText(f"high {overlay.high:.2f}")
            centre = f"the shown sales' median ({overlay.center:.2f}): blue is low and red high relative to it"
        else:
            self.under.setText(f"{overlay.low:.2f} under")
            self.center.setText(f"{overlay.center:.2f}")
            self.over.setText(f"over {overlay.high:.2f}")
            centre = f"{overlay.center:.2f}: blue is under-valued and red over-valued"
        self.summary.setText(f"median ratio {overlay.median:.2f} · n={overlay.n:,}" if overlay.median is not None
                             else "no sales with a usable land ratio")
        self.setToolTip(
            f"Sale points are coloured by land ratio on a scale centred on {centre}. The ends of the bar "
            f"flex to the {RATIO_SCALE_PERCENTILE}th percentile of the shown sales' distance from the centre "
            f"(anything further is full colour), but are never closer to it than ×/÷ {RATIO_MIN_BOUND:.2f}.")


@dataclass
class Column:
    header: str
    text: Callable[[int], str]  # sale index -> display text
    key: Callable[[], np.ndarray]  # sort key for every sale (read live, so it reflects current state)
    numeric: bool = False  # right-aligned


class SalesTableModel(QAbstractTableModel):
    def __init__(self, sales: pl.DataFrame, flags: np.ndarray, land_values: np.ndarray, units: dict[str, np.ndarray],
                 neighborhood_of: Callable[[np.ndarray], np.ndarray]):
        """``flags`` (per sale) and ``land_values`` (per parcel) are the session's arrays, read live.
        ``units`` maps unit name -> quantity per sale; ``neighborhood_of`` maps parcels -> names."""
        super().__init__()
        self.sale_flags = flags
        self.land_values = land_values
        self.parcel = sales["parcel"].to_numpy()
        self.keys = sales["key"].to_numpy()
        self.price = sales["price"].to_numpy().astype(float)  # NaN where missing
        self.dates = sales["date"].to_numpy()
        self.date_text = sales["date"].dt.strftime("%Y-%m-%d").fill_null("").to_numpy()
        vacant = sales["vacant"]
        self.vacant = vacant.fill_null(False).to_numpy()
        self.type_known = vacant.is_not_null().to_numpy()
        self._neighborhood_of = neighborhood_of
        self.neighborhood = neighborhood_of(self.parcel)
        # Full-length (per-sale) caches, indexed by absolute sale index so they
        # survive filtering/sorting; cleared by refresh() when land values change.
        self._sale_land_values: np.ndarray | None = None
        self._ratios: np.ndarray | None = None

        self.columns = [
            Column("Flag", lambda s: FLAG_LABELS[int(self.sale_flags[s])], lambda: self.sale_flags),
            Column("Key", lambda s: str(self.keys[s]), lambda: self.keys),
            Column("Date", lambda s: self.date_text[s], lambda: self.dates),
            Column("Price", lambda s: money(self.price[s], blank=""), lambda: self.price, True),
            Column("Land value", lambda s: money(self.sale_land_values()[s], blank=""), self.sale_land_values, True),
            Column("Ratio", lambda s: ratio(self.ratios()[s]), self.ratios, True),
            Column("Type", self._type_text, lambda: self.vacant),
            Column("Neighborhood", lambda s: self.neighborhood[s], lambda: self.neighborhood),
        ]
        for name, quantity in units.items():
            q = np.asarray(quantity, dtype=float)
            per_unit = np.where(self.vacant & (q > 0), self.price / np.where(q > 0, q, 1), np.nan)
            self.columns += [
                Column(name, lambda s, q=q: number(q[s]), lambda q=q: q, True),
                Column(f"$ / {name.lower()}", lambda s, p=per_unit: money(p[s], decimals=2, blank=""),
                       lambda p=per_unit: p, True),
            ]
        self.flag_column = 0
        self.neighborhood_column = next(i for i, c in enumerate(self.columns) if c.header == "Neighborhood")
        self.rows = np.arange(len(self.parcel))
        self._sort: tuple[int, Qt.SortOrder] | None = None

    def sale_land_values(self) -> np.ndarray:
        """Land value of each sale's parcel (cached; cleared by refresh)."""
        if self._sale_land_values is None:
            self._sale_land_values = self.land_values[self.parcel]
        return self._sale_land_values

    def ratios(self) -> np.ndarray:
        """Land value ÷ price per sale (cached; cleared by refresh)."""
        if self._ratios is None:
            with np.errstate(divide="ignore", invalid="ignore"):
                self._ratios = self.sale_land_values() / self.price
        return self._ratios

    def _type_text(self, sale: int) -> str:
        return ("Vacant" if self.vacant[sale] else "Improved") if self.type_known[sale] else "Unknown"

    # Qt model interface ---------------------------------------------------------------------

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.columns)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return self.columns[section].header
        return None

    def data(self, index: QModelIndex, role=Qt.ItemDataRole.DisplayRole):
        sale = self.rows[index.row()]
        column = self.columns[index.column()]
        flag = int(self.sale_flags[sale])
        if role == Qt.ItemDataRole.DisplayRole:
            return column.text(sale)
        if role == Qt.ItemDataRole.ForegroundRole:
            if index.column() == self.flag_column:
                return QBrush(QColor(themed(FLAG_COLORS[flag])))
            if flag == DISQUALIFIED:
                return QBrush(QColor("#808080"))
        if role == Qt.ItemDataRole.FontRole and flag == DISQUALIFIED and index.column() != self.flag_column:
            font = QFont()
            font.setStrikeOut(True)
            return font
        if role == Qt.ItemDataRole.TextAlignmentRole and column.numeric:
            return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return None

    # Filtering and sorting -------------------------------------------------------------------

    def set_mask(self, mask: np.ndarray) -> None:
        self.beginResetModel()
        self.rows = np.flatnonzero(mask)
        if self._sort is not None:
            self._apply_sort(*self._sort)
        self.endResetModel()

    def sort(self, column: int, order: Qt.SortOrder = Qt.SortOrder.AscendingOrder) -> None:
        self.layoutAboutToBeChanged.emit()
        self._sort = (column, order)
        self._apply_sort(column, order)
        self.layoutChanged.emit()

    def _apply_sort(self, column: int, order: Qt.SortOrder) -> None:
        values = self.columns[column].key()[self.rows]
        if values.dtype.kind == "O":
            values = values.astype(str)
        if values.dtype.kind == "f":  # missing values last either way
            missing = np.isnan(values)
            order_idx = np.argsort(np.where(missing, np.inf, values), kind="stable")
            if order == Qt.SortOrder.DescendingOrder:
                order_idx = order_idx[::-1]
                order_idx = np.concatenate([order_idx[~missing[order_idx]], order_idx[missing[order_idx]]])
        else:
            order_idx = np.argsort(values, kind="stable")
            if order == Qt.SortOrder.DescendingOrder:
                order_idx = order_idx[::-1]
        self.rows = self.rows[order_idx]

    # Updates ---------------------------------------------------------------------------------

    def refresh(self) -> None:
        """Repaint every cell (after flags or land values change)."""
        self._sale_land_values = None  # land values may have changed; recompute lazily
        self._ratios = None
        if len(self.rows):
            self.dataChanged.emit(self.index(0, 0), self.index(len(self.rows) - 1, self.columnCount() - 1))

    refresh_flags = refresh

    def refresh_neighborhoods(self) -> None:
        self.neighborhood = self._neighborhood_of(self.parcel)
        self.refresh()


class SalesPane(QWidget):
    flagRequested = Signal(object, int)  # sale indices, flag
    saleSelected = Signal(int)  # sale index (the current row)
    saleActivated = Signal(int)  # sale index (double-click: zoom to it)
    detailsRequested = Signal(int)  # sale index (show its parcel's details)
    visibleChanged = Signal()  # filter changed: the set of visible sales is different
    colorModeChanged = Signal()  # the map colour mode (flag vs ratio) changed; recolour the points

    def __init__(self, model: SalesTableModel, parent=None):
        super().__init__(parent)
        self.model = model
        self._neighborhood_mask: np.ndarray | None = None  # per sale; None = no neighborhood filter

        self.type_filter = QComboBox()
        self.type_filter.addItem("Vacant sales", TYPE_VACANT)
        self.type_filter.addItem("Improved sales", TYPE_IMPROVED)
        self.type_filter.addItem("All sales", TYPE_ALL)
        self.flag_filter = QComboBox()
        self.flag_filter.addItem("Any flag", FLAG_ANY)
        for flag, label in FLAG_LABELS.items():
            self.flag_filter.addItem(label, flag)
        self.in_neighborhood = QCheckBox("Selected neighborhood only")
        self.color_by = QComboBox()
        self.color_by.addItem("Flag", COLOR_BY_FLAG)
        self.color_by.addItem("Ratio (abs)", COLOR_BY_RATIO)
        self.color_by.addItem("Ratio (rel)", COLOR_BY_RATIO_REL)
        self.color_by.setToolTip(
            "Colour the sale points on the map by flag, or by land ratio (land value ÷ market):\n"
            "Ratio (abs): centred on 1.00, blue under-valued and red over-valued. Best for vacant sales, "
            "to see whether the land table meets the market.\n"
            "Ratio (rel): centred on the shown sales' median, blue low and red high relative to it. Best "
            "for improved sales, whose ratios sit near the allocation, to see high and low clusters.")
        self.show_on_map = QCheckBox("Show on map")
        self.show_on_map.setChecked(True)
        self.legend = RatioLegend()
        self.legend.setVisible(False)
        self.shape_key = QLabel("On the map:  ● vacant   ■ improved   ▲ sale type unknown")
        self.shape_key.setStyleSheet(f"color: {themed(MUTED)}; padding-left: 4px;")
        self.shape_key.setToolTip("The shape of a sale's marker on the map shows its type; "
                                  "its colour shows its flag or land ratio")
        self.show_on_map.toggled.connect(self.shape_key.setVisible)
        for widget in (self.type_filter, self.flag_filter):
            widget.currentIndexChanged.connect(self.apply_filters)
        self.in_neighborhood.toggled.connect(self.apply_filters)
        self.color_by.currentIndexChanged.connect(self._color_mode_changed)

        self.table = QTableView()
        self.table.setModel(model)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(2, Qt.SortOrder.DescendingOrder)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._context_menu)
        self.table.selectionModel().currentRowChanged.connect(self._current_changed)
        self.table.doubleClicked.connect(lambda index: self.saleActivated.emit(int(model.rows[index.row()])))

        buttons = QHBoxLayout()
        self._flag_actions = []
        for flag, shortcut in ((KNOWN_GOOD, "G"), (UNFLAGGED, "U"), (DISQUALIFIED, "D")):
            button = QPushButton(f"{FLAG_LABELS[flag]} ({shortcut})")
            button.clicked.connect(lambda _=False, f=flag: self._flag_selected(f))
            buttons.addWidget(button)
            action = QAction(FLAG_LABELS[flag], self.table)
            action.setShortcut(QKeySequence(shortcut))
            action.setShortcutContext(Qt.ShortcutContext.WidgetShortcut)
            action.triggered.connect(lambda _=False, f=flag: self._flag_selected(f))
            self.table.addAction(action)
            self._flag_actions.append(action)

        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.shape_key.setWordWrap(True)
        which = QHBoxLayout()
        which.addWidget(self.type_filter)
        which.addWidget(self.flag_filter)
        which.addWidget(self.in_neighborhood)
        which.addStretch()
        on_map = QHBoxLayout()
        on_map.addWidget(QLabel("Color:"))
        on_map.addWidget(self.color_by)
        on_map.addWidget(self.show_on_map)
        on_map.addStretch()
        # One row, or two when the panel is too narrow for it: see resizeEvent.
        self.filters = filters = QBoxLayout(QBoxLayout.Direction.LeftToRight)
        filters.addLayout(which, 1)
        filters.addLayout(on_map)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addLayout(filters)
        layout.addWidget(self.legend)
        layout.addWidget(self.shape_key)
        layout.addWidget(self.table, 1)
        layout.addLayout(buttons)
        layout.addWidget(self.summary)
        # Set outright, since the filters in one row must not keep the panel from being made
        # narrow enough for two. Compare shares the dock, so this limits how narrow that gets too.
        self._one_row = filters.minimumSize().width() + 8
        filters.setDirection(QBoxLayout.Direction.TopToBottom)
        self.setMinimumWidth(layout.minimumSize().width())

        self.apply_filters()
        self.table.resizeColumnsToContents()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.filters.setDirection(QBoxLayout.Direction.LeftToRight if self.width() >= self._one_row
                                  else QBoxLayout.Direction.TopToBottom)

    # Filtering ------------------------------------------------------------------------------------

    def set_neighborhood_mask(self, mask: np.ndarray | None) -> None:
        """Per-sale mask of sales on parcels directly in the selected neighborhood."""
        self._neighborhood_mask = mask
        if self.in_neighborhood.isChecked():
            self.apply_filters()
        else:
            self._update_summary()

    def apply_filters(self) -> None:
        m = self.model
        kind = self.type_filter.currentData()
        mask = np.ones(len(m.parcel), dtype=bool)
        if kind == TYPE_VACANT:
            mask &= m.vacant & m.type_known
        elif kind == TYPE_IMPROVED:
            mask &= ~m.vacant & m.type_known
        flag = self.flag_filter.currentData()
        if flag != FLAG_ANY:
            mask &= m.sale_flags == flag
        if self.in_neighborhood.isChecked() and self._neighborhood_mask is not None:
            mask &= self._neighborhood_mask
        m.set_mask(mask)
        self._update_summary()
        self.visibleChanged.emit()

    def visible_sales(self) -> np.ndarray:
        return self.model.rows

    # Map colour mode --------------------------------------------------------------------------

    def color_mode(self) -> str:
        """COLOR_BY_FLAG, COLOR_BY_RATIO or COLOR_BY_RATIO_REL: how the map colours the sale points."""
        return self.color_by.currentData()

    def set_ratio_legend(self, overlay: RatioOverlay) -> None:
        """Update the ratio legend with the overlay's current bounds and median."""
        self.legend.set_values(overlay)

    def _color_mode_changed(self) -> None:
        self.legend.setVisible(self.color_mode() in RATIO_MODES)
        self.colorModeChanged.emit()

    def _update_summary(self) -> None:
        rows = self.model.rows
        flags = self.model.sale_flags[rows]
        self.summary.setText(f"{len(rows):,} shown · {int((flags == KNOWN_GOOD).sum()):,} known good · "
                             f"{int((flags == DISQUALIFIED).sum()):,} disqualified")

    # Flagging ---------------------------------------------------------------------------------------

    def selected_sales(self) -> np.ndarray:
        rows = sorted({i.row() for i in self.table.selectionModel().selectedRows()})
        return self.model.rows[rows] if rows else np.zeros(0, dtype=np.int64)

    def _flag_selected(self, flag: int) -> None:
        sales = self.selected_sales()
        if sales.size:
            self.flagRequested.emit(sales, flag)

    def current_sale(self) -> int:
        """The sale under the current row, or -1 if none."""
        current = self.table.selectionModel().currentIndex()
        return int(self.model.rows[current.row()]) if current.isValid() else -1

    def _context_menu(self, pos) -> None:
        sale = self.current_sale()
        if not self.selected_sales().size and sale < 0:
            return
        menu = QMenu(self)
        for action in self._flag_actions:
            menu.addAction(action)
        if sale >= 0:
            menu.addSeparator()
            menu.addAction("View parcel details", lambda: self.detailsRequested.emit(sale))
        menu.exec(self.table.viewport().mapToGlobal(pos))

    def flags_changed(self) -> None:
        """Call after flags change (flagging, undo, redo)."""
        if self.flag_filter.currentData() != FLAG_ANY:
            self.apply_filters()
        else:
            self.model.refresh_flags()
            self._update_summary()

    # Selection ----------------------------------------------------------------------------------------

    def _current_changed(self, current: QModelIndex, _previous) -> None:
        if current.isValid():
            self.saleSelected.emit(int(self.model.rows[current.row()]))

    def select_sale(self, sale: int) -> None:
        """Select a sale's row (e.g. after clicking it on the map), if it is visible."""
        where = np.flatnonzero(self.model.rows == sale)
        if not where.size:
            return
        index = self.model.index(int(where[0]), 0)
        self.table.selectionModel().setCurrentIndex(
            index, QItemSelectionModel.SelectionFlag.ClearAndSelect | QItemSelectionModel.SelectionFlag.Rows)
        self.table.scrollTo(index, QAbstractItemView.ScrollHint.PositionAtCenter)
