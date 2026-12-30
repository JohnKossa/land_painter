"""Neighborhood Metrics: the headline metrics of every neighborhood in one sortable table,
opened on demand from the Tools menu, to find where to look.

Computed when opened (and on Refresh), not updated live. Double-clicking a row selects that
neighborhood on the map.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from ..format import money, percent
from ..metrics import CHD_MIN_PARCELS, CHD_TARGET, NeighborhoodRow, neighborhood_table
from ..session import Session
from .colors import BAD, MUTED, themed
from .metrics_panel import UNDEFINED, fmt, stat_color
from .split_check import NumericItem
from .tasks import run_with_progress

NO_TABLE = "no land table"
HEADERS = ["Neighborhood", "Path", "Parcels", "Unit", "Rate", "Vacant sales", "Median", "COD", "PRD", "PRB",
           "CHD", "Land value > price", "Change from roll"]
ROLL_COLUMN = len(HEADERS) - 1
RATIO_COLUMNS = [("median", 3), ("cod", 1), ("prd", 3), ("prb", 3)]  # RatioStudy attribute, decimals
EXPLAIN = (
    "One row per neighborhood, covering the parcels directly in it (not its sub-neighborhoods).\n\n"
    "Median, COD, PRD and PRB are the land ratio study on the neighborhood's usable vacant sales, highlighted "
    "outside IAAO ranges: median 0.90–1.10, COD ≤ 25, PRD 0.98–1.03, PRB −0.05 to 0.05.\n"
    f"CHD is the COD of land value per unit across the parcels (rule of thumb: ≤ {CHD_TARGET:g}, with "
    f"{CHD_MIN_PARCELS}+ parcels).\n"
    "Land value > price counts usable sales whose land value exceeds the sale price.\n"
    "Change from roll is the median change from the previous roll's land values, when those are mapped.\n\n"
    "\"Undefined\" means too few sales (or parcels) to compute. Spatial clustering and the per-unit evidence "
    "are in each neighborhood's own panel.\n\n"
    "Double-click a row to select that neighborhood on the map. The table is computed when opened; use "
    "Refresh after making changes.")


class NeighborhoodMetricsDialog(QDialog):
    neighborhoodChosen = Signal(int)

    def __init__(self, session: Session, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Neighborhood metrics")
        self.resize(1180, 640)
        self._session = session

        self.note = QLabel()
        self.note.setStyleSheet(f"color: {themed(MUTED)}")
        self.note.setWordWrap(True)
        self.table = QTableWidget(0, len(HEADERS))
        self.table.setHorizontalHeaderLabels(HEADERS)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.setSortingEnabled(True)
        self.table.setToolTip(EXPLAIN)
        self.table.cellDoubleClicked.connect(self._activated)
        help_label = QLabel("ⓘ How to read this (hover)")
        help_label.setToolTip(EXPLAIN)
        help_label.setStyleSheet(f"color: {themed(MUTED)}")

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        refresh = QPushButton("Refresh")
        refresh.clicked.connect(self.refresh)
        buttons.addButton(refresh, QDialogButtonBox.ButtonRole.ActionRole)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(self.note)
        layout.addWidget(self.table, 1)
        layout.addWidget(help_label)
        layout.addWidget(buttons)

    def refresh(self) -> None:
        """Recompute every row. Reads the session on a worker thread behind a modal busy dialog."""
        rows = run_with_progress(self, "Computing metrics for every neighborhood…",
                                 lambda: neighborhood_table(self._session))
        self.show_rows(rows)

    def show_rows(self, rows: list[NeighborhoodRow]) -> None:
        table = self.table
        table.setSortingEnabled(False)
        table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, item in enumerate(self._items(row)):
                table.setItem(r, c, item)
        table.setSortingEnabled(True)
        has_roll = any(row.roll_change is not None for row in rows)
        table.setColumnHidden(ROLL_COLUMN, not has_roll)
        with_table = sum(row.unit is not None for row in rows)
        self.note.setText(f"{len(rows):,} neighborhoods, {with_table:,} with a land table. Each row covers the "
                          "parcels directly in that neighborhood. Double-click a row to select it on the map.")

    @staticmethod
    def _items(row: NeighborhoodRow) -> list[QTableWidgetItem]:
        def number(text: str, value: float | None, stat: str | None = None, color: str | None = None):
            item = NumericItem(text, float("-inf") if value is None else float(value))  # undefined sorts first
            item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            if stat is not None:
                color = stat_color(stat, value)
            if color is not None:
                item.setForeground(QColor(themed(color)))
            return item

        name = QTableWidgetItem(row.name)
        name.setData(Qt.ItemDataRole.UserRole, row.index)
        items = [name, QTableWidgetItem(row.path), number(f"{row.n_parcels:,}", row.n_parcels)]
        unit = QTableWidgetItem(row.unit if row.unit is not None else NO_TABLE)
        if row.unit is None:
            unit.setForeground(QColor(themed(MUTED)))
        adjustments = f"  (+{row.n_adjustments} adj.)" if row.n_adjustments else ""
        items += [unit, number(money(row.rate, decimals=2, blank="") + adjustments if row.rate is not None else "",
                               row.rate),
                  number(f"{row.n_vacant:,}", row.n_vacant)]
        items += [number(fmt(getattr(row.ratio, stat), digits), getattr(row.ratio, stat), stat)
                  for stat, digits in RATIO_COLUMNS]
        chd = number(fmt(row.chd, 1), row.chd, "chd")
        if row.chd is not None and row.chd_n < CHD_MIN_PARCELS:
            chd.setText(f"{fmt(row.chd, 1)} (n={row.chd_n})")
            chd.setToolTip(f"Under {CHD_MIN_PARCELS} parcels, so unreliable.")
        items.append(chd)
        if row.over_price_checked:
            items.append(number(f"{row.over_price:,} of {row.over_price_checked:,}", row.over_price,
                                color=BAD if row.over_price else None))
        else:
            items.append(number(UNDEFINED, None, color=MUTED))
        items.append(number(percent(row.roll_change, signed=True, blank=UNDEFINED), row.roll_change,
                            color=MUTED if row.roll_change is None else None))
        return items

    def _activated(self, row: int, _column: int) -> None:
        index = self.table.item(row, 0).data(Qt.ItemDataRole.UserRole)
        model = self._session.neighborhoods
        if index < len(model.neighborhoods) and not model.neighborhoods[index].deleted:  # may be gone since opened
            self.neighborhoodChosen.emit(int(index))
