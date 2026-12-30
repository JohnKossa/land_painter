"""A table that holds some columns in view while the rest scroll sideways, as a spreadsheet does.

The held columns are drawn a second time, by small views laid over the table's left and right
edges. They share the table's model and selection, so they are the same cells; they show only
while there is something to scroll.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QEvent, QModelIndex, QRect, Qt
from PySide6.QtWidgets import (
    QAbstractItemDelegate,
    QAbstractItemView,
    QFrame,
    QHeaderView,
    QTableView,
    QTableWidget,
    QWidget,
)

from .section import edge_color

LEAST_BETWEEN = 120  # px: with less than this left to scroll in, nothing is held


class _Held(QTableView):
    """The view of ``columns`` over one edge of ``table``."""

    def __init__(self, table: FrozenTable, columns: list[int]):
        super().__init__(table)
        self.columns = columns
        self.setModel(table.model())
        own = self.selectionModel()
        self.setSelectionModel(table.selectionModel())
        own.deleteLater()
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(table.verticalScrollMode())
        self.setSelectionBehavior(table.selectionBehavior())
        self.setSelectionMode(table.selectionMode())
        self.setAutoScroll(False)
        self.verticalHeader().setVisible(False)
        self.verticalHeader().setMinimumSectionSize(table.verticalHeader().minimumSectionSize())
        self.verticalHeader().setDefaultSectionSize(table.verticalHeader().defaultSectionSize())
        header = self.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        header.setMinimumSectionSize(table.horizontalHeader().minimumSectionSize())
        header.setSectionsClickable(True)
        header.setHighlightSections(table.horizontalHeader().highlightSections())
        header.setSortIndicatorShown(True)
        for column in range(table.columnCount()):
            self.setColumnHidden(column, column not in columns)
        self.edge = QWidget(table)  # the line between what is held and what scrolls
        self.edge.setAutoFillBackground(True)
        self.hide()
        self.edge.hide()

    def focusInEvent(self, event) -> None:
        """The table keeps the focus, so that the arrow keys go on moving through every column.
        (A focus proxy would do, but Qt hangs when a view whose proxy is its parent is hidden.)"""
        super().focusInEvent(event)
        self.parentWidget().setFocus(event.reason())

    def width_needed(self, table: FrozenTable) -> int:
        return sum(table.columnWidth(c) for c in self.columns)


class FrozenTable(QTableWidget):
    """``left`` and ``right`` are the first and the last columns, to be held in view.
    ``delegates`` makes the editor for a column: each view that shows it needs its own. Set the
    selection behaviour, row height and headers through here before ``hold``."""

    def __init__(self, columns: int, parent=None):
        super().__init__(0, columns, parent)
        self._held: list[_Held] = []  # left, right
        self.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)

    def hold(self, left: list[int], right: list[int],
             delegates: dict[int, Callable[[QWidget], QAbstractItemDelegate]]) -> None:
        self._held = [_Held(self, left), _Held(self, right)]
        for view in (self, *self._held):
            for column, make in delegates.items():
                view.setItemDelegateForColumn(column, make(view))
        header, down = self.horizontalHeader(), self.verticalScrollBar()
        for view in self._held:
            down.valueChanged.connect(view.verticalScrollBar().setValue)
            view.verticalScrollBar().valueChanged.connect(down.setValue)
            view.verticalScrollBar().rangeChanged.connect(
                lambda _low, _high, view=view: view.verticalScrollBar().setValue(down.value()))
            view.doubleClicked.connect(lambda at: self.cellDoubleClicked.emit(at.row(), at.column()))
            header.sortIndicatorChanged.connect(
                lambda column, order, view=view: view.horizontalHeader().setSortIndicator(column, order))
            view.horizontalHeader().setSortIndicator(header.sortIndicatorSection(), header.sortIndicatorOrder())
            view.horizontalHeader().sortIndicatorChanged.connect(
                lambda column, order: self.horizontalHeader().setSortIndicator(column, order))
        header.sectionResized.connect(lambda *_: self._place())
        header.geometriesChanged.connect(self._place)
        self.horizontalScrollBar().rangeChanged.connect(lambda *_: self._place())
        self._place()

    @property
    def holding(self) -> bool:
        return any(not view.isHidden() for view in self._held)

    def _place(self) -> None:
        """Lay the held columns over the edges, or put them away when every column fits."""
        if not self._held:
            return
        space, header = self.viewport().geometry(), self.horizontalHeader()
        left, right = self._held
        widths = [view.width_needed(self) for view in self._held]
        show = self.horizontalScrollBar().maximum() > 0 and space.width() - sum(widths) >= LEAST_BETWEEN
        for view, width, x in ((left, widths[0], space.left()), (right, widths[1], space.right() + 1 - widths[1])):
            if show:
                for column in view.columns:
                    view.setColumnWidth(column, self.columnWidth(column))
                view.horizontalHeader().setFixedHeight(header.height())
                view.setGeometry(x, header.y(), width, header.height() + space.height())
                palette = view.edge.palette()
                palette.setColor(view.edge.backgroundRole(), edge_color(self.palette()))
                view.edge.setPalette(palette)
                view.edge.setGeometry(QRect(x + width - 1 if view is left else x - 1, header.y(), 1, view.height()))
                view.raise_()
                view.edge.raise_()
                view.verticalScrollBar().setValue(self.verticalScrollBar().value())
            view.setVisible(show)
            view.edge.setVisible(show)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._place()

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() in (QEvent.Type.PaletteChange, QEvent.Type.StyleChange):
            self._place()

    def _holder(self, index: QModelIndex) -> _Held | None:
        return next((view for view in self._held if not view.isHidden() and index.column() in view.columns), None)

    def edit(self, index, *args):
        """An edit begun from the keyboard opens where the cell is seen."""
        holder = self._holder(index)
        if holder is None or not args:
            return super().edit(index, *args)
        return holder.edit(index, *args)

    def scrollTo(self, index, hint=QAbstractItemView.ScrollHint.EnsureVisible) -> None:
        """Bring a cell into the space between the held columns, not underneath them."""
        across = self.horizontalScrollBar()
        before = across.value()
        super().scrollTo(index, hint)
        if not self.holding:
            return
        across.setValue(before)
        if self._holder(index) is None:
            start = self.columnViewportPosition(index.column())
            low = self._held[0].width()
            high = self.viewport().width() - self._held[1].width() - self.columnWidth(index.column())
            if start < low or high < low:
                across.setValue(before + start - low)
            elif start > high:
                across.setValue(before + start - high)
