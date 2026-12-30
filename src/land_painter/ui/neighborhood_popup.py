"""Neighborhood pop-up: a header (name, counts, rename/delete) over a board of sections, those of
the land table editor and of the metrics, with the editor's Apply and Revert below."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..neighborhoods import ROOT
from ..session import Session
from .land_table_panel import LandTablePanel
from .metrics_panel import MetricsPanel
from .section_board import SectionBoard

MERGE_TOOLTIP = ("Join this neighborhood into another: its parcels and sub-neighborhoods move there "
                 "and it is removed")


class NeighborhoodPopup(QWidget):
    renameRequested = Signal(int)
    deleteRequested = Signal(int)
    splitRequested = Signal(int)
    mergeRequested = Signal(int)

    def __init__(self, session: Session, land_panel: LandTablePanel, metrics_panel: MetricsPanel, parent=None):
        super().__init__(parent)
        self.session = session
        self.index = ROOT
        # The picker doubles as the window's heading: it shows the neighborhood's name.
        font = land_panel.picker.font()
        land_panel.picker.view().setFont(font)  # the list stays plain
        font.setBold(True)
        font.setPixelSize(15)
        land_panel.picker.setFont(font)
        land_panel.picker.setToolTip("The neighborhood shown. Pick another from the list, or type to search.")
        rename = QPushButton("Rename…")
        rename.clicked.connect(lambda: self.renameRequested.emit(self.index))
        split = QPushButton("Split by filter…")
        split.setToolTip("Move the parcels in this neighborhood that match a filter into a new child neighborhood")
        split.clicked.connect(lambda: self.splitRequested.emit(self.index))
        self.merge = QPushButton("Merge into…")
        self.merge.setToolTip(MERGE_TOOLTIP)
        self.merge.clicked.connect(lambda: self.mergeRequested.emit(self.index))
        self.delete = QPushButton("Delete…")
        self.delete.clicked.connect(lambda: self.deleteRequested.emit(self.index))
        # In a narrow panel the buttons move into this menu.
        self._buttons = (rename, split, self.merge, self.delete)
        self.more = QToolButton()
        self.more.setText("⋯")
        self.more.setToolTip("Rename, split, merge or delete this neighborhood")
        self.more.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.more.setStyleSheet("QToolButton::menu-indicator { image: none; }")
        menu = QMenu(self.more)
        menu.aboutToShow.connect(self._fill_menu)
        self.more.setMenu(menu)
        header = QHBoxLayout()
        header.addWidget(land_panel.picker, 1)
        header.addWidget(rename)
        header.addWidget(split)
        header.addWidget(self.merge)
        header.addWidget(self.delete)
        header.addWidget(self.more)
        counts = QHBoxLayout()
        counts.setSpacing(4)
        dot = QLabel("·")
        for label in (land_panel.info, dot, metrics_panel.sales_info):
            counts.addWidget(label)
        counts.addStretch()

        # In the order for one column: the score, then what is tuned against it, then the rest.
        land = [land_panel.rate_section, land_panel.adjustments_section, land_panel.values_section]
        rest = [metrics_panel.uniformity_section, metrics_panel.allocation_section, metrics_panel.roll_section,
                metrics_panel.evidence_section]
        self.board = SectionBoard("neighborhood", [metrics_panel.ratio_section, *land, *rest],
                                  right=[metrics_panel.ratio_section, *rest])
        self.board.columnsChanged.connect(self._columns_changed)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)
        layout.addLayout(header)
        layout.addLayout(counts)
        layout.addWidget(self.board, 1)
        layout.addWidget(land_panel)
        # Set outright: the header's buttons, which go away when there isn't room, must not
        # keep the panel from being made narrow enough for them to.
        self.setMinimumWidth(self.board.column_width + 12)
        self._columns_changed(self.board.columns)
        # After the buttons, so that it isn't focused (and typed into) when the window opens.
        QWidget.setTabOrder(self.delete, self.more)
        QWidget.setTabOrder(self.more, land_panel.picker)

    def _columns_changed(self, columns: int) -> None:
        narrow = columns == 1
        going, coming = (self._buttons, (self.more,)) if narrow else ((self.more,), self._buttons)
        focused = any(b.hasFocus() for b in going)
        for button in coming:
            button.show()
        if focused:  # hand it over, or it would pass to the name, to be typed into
            coming[0].setFocus()
        for button in going:
            button.hide()

    def _fill_menu(self) -> None:
        menu = self.more.menu()
        menu.clear()
        for button in self._buttons:
            action = menu.addAction(button.text(), button.click)
            action.setEnabled(button.isEnabled())
            action.setToolTip(button.toolTip())

    def show_neighborhood(self, index: int) -> None:
        self.index = index
        self.delete.setEnabled(index != ROOT)
        self.delete.setToolTip("" if index != ROOT else "\"Everything\" cannot be deleted")
        self.merge.setEnabled(index != ROOT)
        self.merge.setToolTip(MERGE_TOOLTIP if index != ROOT
                              else "\"Everything\" cannot be merged into another neighborhood")


class DeleteDialog(QDialog):
    """Choose which neighborhood receives a deleted neighborhood's parcels."""

    def __init__(self, session: Session, index: int, parent=None):
        super().__init__(parent)
        model = session.neighborhoods
        self.setWindowTitle("Delete neighborhood")
        name = model.neighborhoods[index].name
        n_parcels = int((model.assignment == index).sum())
        n_children = len(model.children(index))

        # Adjacent neighborhoods, closest first; the parent is always offered as a fallback.
        candidates = session.adjacent_neighborhoods(index)
        parent_index = model.neighborhoods[index].parent
        if parent_index not in candidates:
            candidates.append(parent_index)
        counts = np.bincount(model.assignment, minlength=len(model.neighborhoods))
        self.recipient = QComboBox()
        for c in candidates:
            note = " (parent)" if c == parent_index else ""
            self.recipient.addItem(f"{model.neighborhoods[c].name}{note} — {counts[c]:,} parcels", c)

        text = f"Delete <b>{name}</b>? Its {n_parcels:,} parcels will move to the neighborhood you choose " \
               "and be valued with its land table."
        if n_children:
            text += f"<br>Its {n_children:,} child neighborhood{'s' if n_children != 1 else ''} will move up " \
                    f"to {model.neighborhoods[parent_index].name}."
        message = QLabel(text)
        message.setWordWrap(True)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Delete")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(message)
        layout.addWidget(QLabel("Move its parcels to (adjacent neighborhoods, closest first):"))
        layout.addWidget(self.recipient)
        layout.addWidget(buttons)
        self.resize(480, 200)

    def chosen(self) -> int:
        return self.recipient.currentData()


class MergeDialog(QDialog):
    """Choose which neighborhood a neighborhood is joined (merged) into."""

    def __init__(self, session: Session, index: int, parent=None):
        super().__init__(parent)
        model = session.neighborhoods
        self.setWindowTitle("Merge neighborhood")
        name = model.neighborhoods[index].name
        n_parcels = int((model.assignment == index).sum())
        n_children = len(model.children(index))

        # Adjacent neighborhoods, closest first; the parent is always offered as a fallback.
        # A neighborhood can't merge into one of its own descendants.
        subtree = model.subtree_mask(index)
        candidates = [c for c in session.adjacent_neighborhoods(index) if not subtree[c]]
        parent_index = model.neighborhoods[index].parent
        if parent_index is not None and not subtree[parent_index] and parent_index not in candidates:
            candidates.append(parent_index)
        counts = np.bincount(model.assignment, minlength=len(model.neighborhoods))
        self.destination = QComboBox()
        for c in candidates:
            note = " (parent)" if c == parent_index else ""
            self.destination.addItem(f"{model.neighborhoods[c].name}{note} — {counts[c]:,} parcels", c)

        text = f"Merge <b>{name}</b> into the neighborhood you choose? Its {n_parcels:,} parcels will move there " \
               f"and be valued with its land table. <b>{name}</b> and its land table will be removed."
        if n_children:
            text += f"<br>Its {n_children:,} sub-neighborhood{'s' if n_children != 1 else ''} will move under " \
                    "the chosen neighborhood."
        message = QLabel(text)
        message.setWordWrap(True)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Merge")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(message)
        layout.addWidget(QLabel("Merge into (adjacent neighborhoods, closest first):"))
        layout.addWidget(self.destination)
        layout.addWidget(buttons)
        self.resize(480, 200)

    def chosen(self) -> int:
        return self.destination.currentData()
