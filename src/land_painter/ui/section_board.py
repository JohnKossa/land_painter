"""A board: a panel's sections in the order the user likes, in as few columns as they fit in.

The sections fill the first column from the top, and the last ones go on in a second only when
they don't all fit in the height there is and the board is wide enough for two. So what is
collapsed or moved can change which column a section is in, but never the panel's size. Sections
are dragged by their title bars, or moved from the title bar's context menu; the order is all
there is to remember.
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, Qt, QTimer, Signal
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QApplication, QFrame, QHBoxLayout, QMenu, QScrollArea, QSplitter, QWidget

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
    """``sections`` in their default order. ``key`` names the board in the saved settings.
    ``columns`` is how many there is room for, which follows the width alone."""

    columnsChanged = Signal(int)

    def __init__(self, key: str, sections: list[Section], parent=None):
        super().__init__(parent)
        self.key = key
        self.columns = 0  # not laid out yet
        self._default = [s.key for s in sections]
        self._sections = {s.key: s for s in sections}
        self.order = self._restored(load_layout(key))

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

        self._flow_soon = QTimer(self)  # once for all that changes together
        self._flow_soon.setSingleShot(True)
        self._flow_soon.setInterval(0)
        self._flow_soon.timeout.connect(self._arrange)
        for stack in self.stacks:
            stack.installEventFilter(self)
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
        self._arrange()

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
        self._flow_soon.start()  # not now: Qt may be going through the sections, to show them

    def _set_columns(self, columns: int) -> None:
        if columns != self.columns:
            self.columns = columns
            self.columnsChanged.emit(columns)

    def _arrange(self) -> None:
        """Flow the sections. Where each goes depends only on the order, the size of the board
        and the sections' heights, never on where they are now, so this settles at once."""
        at = self._break()
        if [[s.key for s in stack.sections] for stack in self.stacks] != [self.order[:at], self.order[at:]]:
            focused = QApplication.focusWidget()  # a section that changes column would lose it
            for stack, keys in zip(self.stacks, (self.order[:at], self.order[at:])):
                stack.set_sections([self._sections[k] for k in keys])
            if focused is not None and self.isAncestorOf(focused) and not focused.hasFocus():
                focused.setFocus()
        self._scrolls[1].setVisible(at < len(self.order))

    def _break(self) -> int:
        """Where in the order the second column starts: the end of it when one column will do."""
        shown = [k for k in self.order if not self._sections[k].isHidden()]
        room = self.height() - 1  # the line along the top
        if self.columns == 1 or len(shown) < 2 or sum(self._heights(shown, self.width())) <= room:
            return len(self.order)
        heights = self._heights(shown, (self.width() - self._splitter.handleWidth()) // 2)
        parts = {i: (sum(heights[:i]), sum(heights[i:])) for i in range(1, len(shown))}
        fitting = [i for i, part in parts.items() if max(part) <= room]
        # As much as fits in the first; if one has to scroll anyway, as even as can be.
        return self.order.index(shown[max(fitting) if fitting else min(parts, key=lambda i: max(parts[i]))])

    def _heights(self, keys: list[str], width: int) -> list[int]:
        return [s.heightForWidth(width) if s.hasHeightForWidth() else s.sizeHint().height()
                for s in (self._sections[k] for k in keys)]

    def eventFilter(self, watched, event) -> bool:
        # A section was shown or hidden by its panel, or is taller or shorter than it was.
        if event.type() in (QEvent.Type.ShowToParent, QEvent.Type.HideToParent, QEvent.Type.LayoutRequest):
            self._flow_soon.start()
        return super().eventFilter(watched, event)

    # --- The arrangement -----------------------------------------------------------------------

    def _restored(self, saved: list[str] | None) -> list[str]:
        """A saved order made to fit the sections there are now: one that is gone is dropped,
        and one that is new goes after the section it follows by default."""
        if saved is None:
            return list(self._default)
        order = [k for k in dict.fromkeys(saved) if k in self._sections]
        for i, k in enumerate(self._default):
            if k not in order:
                order.insert(order.index(self._default[i - 1]) + 1 if i else 0, k)
        return order

    def move(self, section: Section, before: Section | None) -> None:
        """Put ``section`` just above ``before``, or last if None."""
        if before is section:
            return
        order = [k for k in self.order if k != section.key]
        order.insert(order.index(before.key) if before is not None else len(order), section.key)
        if order != self.order:
            self.order = order
            save_layout(self.key, order)
            self._arrange()

    def reset(self) -> None:
        """Back to the default order. What is collapsed stays so."""
        save_layout(self.key, None)
        self.order = self._restored(None)
        self._arrange()

    def set_all_collapsed(self, collapsed: bool) -> None:
        for section in self._sections.values():
            if section.collapsed != collapsed:
                section.set_collapsed(collapsed)
                save_collapsed(section.key, collapsed)

    def menu(self, section: Section) -> QMenu:
        """What can be done from a title bar, for the keyboard and for whoever doesn't drag."""
        shown = [s for stack in self.stacks for s in stack.shown()]
        at = shown.index(section)
        menu = QMenu(self)
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        up = menu.addAction("Move up", lambda: self.move(section, shown[at - 1]))
        up.setEnabled(at > 0)
        down = menu.addAction("Move down", lambda: self.move(section, shown[at + 2] if at + 2 < len(shown) else None))
        down.setEnabled(at + 1 < len(shown))
        menu.addSeparator()
        menu.addAction("Collapse all", lambda: self.set_all_collapsed(True))
        menu.addAction("Expand all", lambda: self.set_all_collapsed(False))
        menu.addSeparator()
        reset = menu.addAction("Reset section order", self.reset)
        reset.setEnabled(self.order != self._default)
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
        if before is None and column == 0:  # below the first column: above what the second starts with
            before = next(iter(self.stacks[1].shown()), None)
        self.move(section, before)

    def _end_drag(self) -> None:
        self._scroller.stop()
        self._marker.hide()
