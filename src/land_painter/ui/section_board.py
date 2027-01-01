"""A board: a panel's sections in one column or two, in the order the user likes.

How many columns there are follows the board's width and nothing else, so that collapsing or
moving a section never changes the panel's size or the number of columns; the user widens or
narrows the panel for that. Sections are dragged by their title bars, or moved from the title
bar's context menu. The arrangement is one order plus which sections go in the right column
when there are two, so it carries over between a narrow panel and a wide one.

There is never an empty column. When the arrangement would leave one, the sections flow from
the left column into the right one in their order, divided where the two come out most even.
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, Qt, QTimer, Signal
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QFrame, QHBoxLayout, QMenu, QScrollArea, QSplitter, QWidget

from .section import Section, SectionStack, load_layout, save_collapsed, save_layout

COLUMN_CHARS = 63  # a column's least width, in average characters: what the widest section needs
SCROLL_EDGE = 28  # px from a column's top or bottom where dragging scrolls it
SCROLL_STEP = 12  # px, per tick
SCROLL_TICK_MS = 25


class WheelGuard(QObject):
    """Keeps the wheel from changing the inputs it watches unless they have focus, so that
    scrolling a column with the cursor over one scrolls the column instead. ``always`` is for
    where that would go unnoticed: the wheel then never changes them, focus or not."""

    def __init__(self, parent=None, always: bool = False):
        super().__init__(parent)
        self._always = always

    def watch(self, *inputs: QWidget) -> None:
        for w in inputs:
            w.setFocusPolicy(Qt.FocusPolicy.StrongFocus)  # not by the wheel
            w.installEventFilter(self)

    def eventFilter(self, watched, event) -> bool:
        if event.type() == QEvent.Type.Wheel and (self._always or not watched.hasFocus()):
            event.ignore()  # goes on to the parent
            return True
        return super().eventFilter(watched, event)


class SectionBoard(QWidget):
    """``sections`` in their default order; those in ``right`` go in the second column when
    there is one. ``key`` names the board in the saved settings."""

    columnsChanged = Signal(int)

    def __init__(self, key: str, sections: list[Section], right: list[Section], parent=None):
        super().__init__(parent)
        self.key = key
        self.columns = 0  # not laid out yet
        self._default = ([s.key for s in sections], [s.key for s in right])
        self._sections = {s.key: s for s in sections}
        self.order, self.right = self._restored(load_layout(key))

        self.stacks: list[SectionStack] = []
        self._scrolls: list[QScrollArea] = []
        self._splitter = QSplitter(Qt.Orientation.Horizontal)
        self._splitter.setChildrenCollapsible(False)
        for _ in range(2):
            stack = SectionStack()
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)  # the sections have their own outline
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)  # wrap text instead
            scroll.setWidget(stack)
            self._splitter.addWidget(scroll)
            self.stacks.append(stack)
            self._scrolls.append(scroll)
        self._splitter.setSizes([1000, 1000])  # in proportion: equal
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._splitter)

        self._marker = QWidget(self)  # the line where a dragged section would land
        self._marker.setAutoFillBackground(True)
        self._marker.setBackgroundRole(QPalette.ColorRole.Highlight)
        self._marker.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._marker.hide()
        self._cursor = QPoint()  # of the drag under way, on the screen
        self._scroller = QTimer(self)
        self._scroller.setInterval(SCROLL_TICK_MS)
        self._scroller.timeout.connect(self._scroll_at_edge)

        for section in sections:
            section.installEventFilter(self)
            title = section.title
            title.movable = True
            title.setToolTip("Click to open or collapse. Drag to move. Right-click for more.")
            title.dragged.connect(self._drag)
            title.dropped.connect(lambda section=section: self._drop(section))
            title.dragCancelled.connect(self._end_drag)
            title.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            title.customContextMenuRequested.connect(
                lambda pos, section=section: self.menu(section).exec(section.title.mapToGlobal(pos)))
        self.setMinimumWidth(self.column_width)
        self._set_columns(1)

    # --- Columns -------------------------------------------------------------------------------

    @property
    def column_width(self) -> int:
        """The least a column can be: room for the widest section, and for a scroll bar."""
        return COLUMN_CHARS * self.fontMetrics().averageCharWidth() + self._bar_width()

    def _bar_width(self) -> int:
        return self._scrolls[0].verticalScrollBar().sizeHint().width()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._set_columns(2 if self.width() >= 2 * self.column_width + self._splitter.handleWidth() else 1)

    def _set_columns(self, columns: int) -> None:
        if columns != self.columns:
            self.columns = columns
            self._arrange()
            self.columnsChanged.emit(columns)

    def _arrange(self) -> None:
        side = [] if self.columns == 1 else self.right if self._fills_both(self.right) else self._flowed()
        for i, stack in enumerate(self.stacks):
            stack.set_sections([self._sections[k] for k in self.order if (k in side) == bool(i)])
        self._scrolls[1].setVisible(bool(self.stacks[1].shown()))

    def _shown(self) -> list[str]:
        return [k for k in self.order if not self._sections[k].isHidden()]

    def _fills_both(self, side: list[str]) -> bool:
        """Whether both columns have something to see with ``side`` in the right one."""
        return len({k in side for k in self._shown()}) == 2

    def _flowed(self) -> list[str]:
        """The sections for the right column when they flow: the last ones in the order, from
        where the taller column is the shortest. None if there is only one to see."""
        shown = self._shown()
        if len(shown) < 2:
            return []
        width = (self.width() - self._splitter.handleWidth()) // 2 - self._bar_width()
        heights = [s.heightForWidth(width) if s.hasHeightForWidth() else s.sizeHint().height()
                   for s in (self._sections[k] for k in shown)]
        cut = min(range(1, len(shown)), key=lambda i: max(sum(heights[:i]), sum(heights[i:])))
        return self.order[self.order.index(shown[cut]):]

    def eventFilter(self, watched, event) -> bool:
        # A section shown or hidden by its panel: a column may have become empty, or the user's
        # own arrangement may fill both again. Otherwise what has flowed stays where it is.
        if self.columns == 2 and event.type() in (QEvent.Type.ShowToParent, QEvent.Type.HideToParent):
            placed = self._placed()
            if not self._fills_both(placed) or (self._fills_both(self.right) and set(placed) != set(self.right)):
                self._arrange()
        return super().eventFilter(watched, event)

    def _placed(self) -> list[str]:
        """The sections in the right column: as they are on screen, or in one column would be."""
        return [s.key for s in self.stacks[1].sections] if self.columns == 2 else self.right

    # --- The arrangement -----------------------------------------------------------------------

    def _restored(self, saved: tuple[list[str], list[str]] | None) -> tuple[list[str], list[str]]:
        """A saved arrangement made to fit the sections there are now: one that is gone is
        dropped, and one that is new goes after the section it follows by default."""
        default, right = self._default
        if saved is None:
            return list(default), list(right)
        order = [k for k in dict.fromkeys(saved[0]) if k in self._sections]
        side = [k for k in order if k in saved[1]]
        for i, k in enumerate(default):
            if k not in order:
                order.insert(order.index(default[i - 1]) + 1 if i else 0, k)
                if k in right:
                    side.append(k)
        return order, side

    def move(self, section: Section, before: Section | None, column: int | None = None) -> None:
        """Put ``section`` just above ``before``, or last (in its column, when there are two)
        if None. ``column``, 0 or 1, moves it there; None leaves it on the side it is on."""
        if before is section:
            return
        key = section.key
        placed = self._placed()  # moved from where the user sees them, flowed or not
        side = [k for k in placed if k != key]
        if column == 1 or (column is None and key in placed):
            side.append(key)
        order = [k for k in self.order if k != key]
        if before is not None:
            order.insert(order.index(before.key), key)
        else:
            beside = [k for k in order if self.columns == 1 or (k in side) == (key in side)]
            order.insert(order.index(beside[-1]) + 1 if beside else len(order), key)
        if (order, set(side)) != (self.order, set(self.right)):
            self.order, self.right = order, side
            save_layout(self.key, (order, side))
            self._arrange()

    def reset(self) -> None:
        """Back to the default arrangement. What is collapsed stays so."""
        save_layout(self.key, None)
        self.order, self.right = self._restored(None)
        self._arrange()

    def set_all_collapsed(self, collapsed: bool) -> None:
        for section in self._sections.values():
            if section.collapsed != collapsed:
                section.set_collapsed(collapsed)
                save_collapsed(section.key, collapsed)

    def menu(self, section: Section) -> QMenu:
        """What can be done from a title bar, for the keyboard and for whoever doesn't drag."""
        column = next(i for i, stack in enumerate(self.stacks) if section in stack.sections)
        shown = self.stacks[column].shown()
        at = shown.index(section)
        menu = QMenu(self)
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        up = menu.addAction("Move up", lambda: self.move(section, shown[at - 1]))
        up.setEnabled(at > 0)
        down = menu.addAction("Move down", lambda: self.move(section, shown[at + 2] if at + 2 < len(shown) else None))
        down.setEnabled(at + 1 < len(shown))
        if self.columns == 2:
            menu.addAction("Move to the left column" if column else "Move to the right column",
                           lambda: self.move(section, None, 1 - column))
        menu.addSeparator()
        menu.addAction("Collapse all", lambda: self.set_all_collapsed(True))
        menu.addAction("Expand all", lambda: self.set_all_collapsed(False))
        menu.addSeparator()
        reset = menu.addAction("Reset section order", self.reset)
        reset.setEnabled((self.order, set(self.right)) != (self._default[0], set(self._default[1])))
        return menu

    # --- Dragging ------------------------------------------------------------------------------

    def _target(self) -> tuple[int, Section | None]:
        """The column under the cursor, and the section there that a drop would go above."""
        column = int(not self._scrolls[1].isHidden() and self.mapFromGlobal(self._cursor).x() >= self._scrolls[1].x())
        y = self.stacks[column].mapFromGlobal(self._cursor).y()
        return column, next((s for s in self.stacks[column].shown() if y < s.y() + s.height() / 2), None)

    def _drag(self, cursor: QPoint) -> None:
        self._cursor = cursor
        self._show_marker()
        if not self._scroller.isActive():
            self._scroller.start()

    def _show_marker(self) -> None:
        column, before = self._target()
        stack, viewport = self.stacks[column], self._scrolls[column].viewport()
        shown = stack.shown()
        y = before.y() if before is not None else shown[-1].geometry().bottom() + 1 if shown else 0
        y = min(max(stack.mapTo(viewport, QPoint(0, y)).y(), 2), viewport.height() - 2)
        self._marker.setGeometry(QRect(viewport.mapTo(self, QPoint(0, y - 2)), viewport.size()))
        self._marker.setFixedHeight(4)
        self._marker.show()
        self._marker.raise_()

    def _scroll_at_edge(self) -> None:
        scroll = self._scrolls[self._target()[0]]
        y, bar = scroll.viewport().mapFromGlobal(self._cursor).y(), scroll.verticalScrollBar()
        step = -SCROLL_STEP if y < SCROLL_EDGE else SCROLL_STEP if y > scroll.viewport().height() - SCROLL_EDGE else 0
        if step:
            bar.setValue(bar.value() + step)
            self._show_marker()

    def _drop(self, section: Section) -> None:
        column, before = self._target()
        self._end_drag()
        self.move(section, before, column if self.columns == 2 else None)

    def _end_drag(self) -> None:
        self._scroller.stop()
        self._marker.hide()
