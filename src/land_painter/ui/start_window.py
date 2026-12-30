"""The window the app starts with: the sessions last used, or a new one, or one from a file.

It is skipped when there are no recent sessions; the upload wizard then comes first.
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QPoint, QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QToolTip,
    QVBoxLayout,
)

from . import recent
from .colors import BAD, MUTED, themed
from .section import blend
from .session_files import SESSION_FILTER

PATH, FOLDER, GONE, RIGHT = (Qt.ItemDataRole.UserRole + i for i in range(4))
PAD = 8  # px
CROSS = 26  # px, the place of the ✕ at the end of a row


def cross_rect(row: QRect) -> QRect:
    return QRect(row.right() + 1 - CROSS, row.top(), CROSS, row.height())


def row_colors(palette: QPalette, selected: bool, hovered: bool) -> tuple[QColor, QColor, QColor, QColor]:
    """A row's background, and its text: plain, faint and warning. The background is tinted here
    rather than drawn by the style: some draw a dark selection and some (Windows) a pale one,
    whatever the palette says, and text that suits the one can't be read on the other."""
    base, ink = palette.color(QPalette.ColorRole.Base), palette.color(QPalette.ColorRole.Text)
    strong, weak = (0.4, 0.18) if base.lightness() < 128 else (0.17, 0.07)  # a tint shows less on black
    tint = strong if selected else weak if hovered else 0.0
    fill = blend(base, palette.color(QPalette.ColorRole.Highlight), tint)
    return fill, ink, blend(ink, fill, 0.3), QColor(themed(BAD))


class _Row(QStyledItemDelegate):
    """Two lines: the name and when it was opened, over the folder and how large it is."""

    def sizeHint(self, option, _index) -> QSize:
        return QSize(200, 2 * option.fontMetrics.height() + 2 * PAD)

    def paint(self, painter, option, index) -> None:
        option = QStyleOptionViewItem(option)
        self.initStyleOption(option, index)
        name, gone = option.text, index.data(GONE)
        fill, ink, faint, warning = row_colors(option.palette, bool(option.state & QStyle.StateFlag.State_Selected),
                                               bool(option.state & QStyle.StateFlag.State_MouseOver))
        painter.fillRect(option.rect, fill)
        when, size = index.data(RIGHT)
        inside = option.rect.adjusted(PAD, PAD, -PAD - CROSS, -PAD)
        top, bottom = QRect(inside), QRect(inside)
        top.setHeight(option.fontMetrics.height())
        bottom.setTop(top.bottom() + 1)
        painter.save()
        for line, left, right, colors, bold in (
                (top, name, when, (faint if gone else ink, faint), not gone),
                (bottom, index.data(FOLDER), size,
                 (faint, warning if gone else faint), False)):
            painter.setFont(option.font)
            metrics = painter.fontMetrics()
            painter.setPen(colors[1])
            painter.drawText(line, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, right)
            space = line.adjusted(0, 0, -metrics.horizontalAdvance(right) - 2 * PAD, 0)
            font = painter.font()
            font.setBold(bold)
            painter.setFont(font)
            painter.setPen(colors[0])
            painter.drawText(space, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                             painter.fontMetrics().elidedText(left, Qt.TextElideMode.ElideMiddle, space.width()))
        painter.setFont(option.font)
        painter.setPen(faint)
        painter.drawText(cross_rect(option.rect), Qt.AlignmentFlag.AlignCenter, "✕")
        painter.restore()

    def helpEvent(self, event, view, option, index) -> bool:
        if event.type() == QEvent.Type.ToolTip and cross_rect(option.rect).contains(event.pos()):
            QToolTip.showText(event.globalPos(), "Remove from this list. The file is not deleted.", view)
            return True
        return super().helpEvent(event, view, option, index)


class _Sessions(QListWidget):
    """One click opens a row (``chosen``), or on its ✕ takes it off the list (``unwanted``). So do
    Enter and Delete."""

    chosen = Signal(QListWidgetItem)
    unwanted = Signal(QListWidgetItem)

    def __init__(self):
        super().__init__()
        self._on_cross = False
        self.setItemDelegate(_Row(self))
        self.setMouseTracking(True)  # so the row under the cursor shows
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.itemClicked.connect(lambda item: (self.unwanted if self._on_cross else self.chosen).emit(item))

    def mousePressEvent(self, event) -> None:
        at = event.position().toPoint()
        item = self.itemAt(at)
        self._on_cross = item is not None and cross_rect(self.visualItemRect(item)).contains(at)
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        event.accept()  # the first click did it; the second must not act on the row that moved up

    def keyPressEvent(self, event) -> None:
        item = self.currentItem()
        if item is not None and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.chosen.emit(item)
        elif item is not None and event.key() == Qt.Key.Key_Delete:
            self.unwanted.emit(item)
        else:
            super().keyPressEvent(event)


class StartWindow(QDialog):
    """After it is accepted, ``path`` is the session to open, or None for a new one."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Land Painter")
        self.resize(600, 420)
        self.path: str | None = None

        title = QLabel("Recent sessions")
        font = title.font()
        font.setBold(True)
        title.setFont(font)
        self.list = _Sessions()
        self.list.setAccessibleName("Recent sessions")
        self.list.chosen.connect(self._open)
        self.list.unwanted.connect(self.remove)
        self.list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._menu)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setStyleSheet(f"color: {themed(MUTED)}")
        self.new_button = QPushButton("New session…")
        self.new_button.clicked.connect(self.accept)
        self.browse_button = QPushButton("Browse…")
        self.browse_button.clicked.connect(self._browse)
        buttons = QHBoxLayout()
        for button in (self.new_button, self.browse_button):
            button.setAutoDefault(False)  # Enter is for the list
            buttons.addWidget(button)
        buttons.addWidget(self.note, 1)
        layout = QVBoxLayout(self)
        layout.addWidget(title)
        layout.addWidget(self.list, 1)
        layout.addLayout(buttons)
        self._fill()
        self.list.setCurrentRow(0)
        self.list.setFocus()

    def _fill(self) -> None:
        sessions = recent.load()
        gone = recent.missing(sessions)
        self.list.clear()
        for session in sessions:
            item = QListWidgetItem(session.name)
            away = session.path in gone
            when, size = recent.when_text(session.opened), f"{session.parcels:,} parcels"
            item.setData(PATH, session.path)
            item.setData(GONE, away)
            item.setData(RIGHT, (when, "File not found" if away else size))
            item.setData(FOLDER, session.folder)
            item.setToolTip(session.path)
            item.setData(Qt.ItemDataRole.AccessibleTextRole,
                         f"{session.name}, {when}, {'file not found' if away else size}, in {session.folder}")
            self.list.addItem(item)
        if not sessions:
            self.note.setText("No recent sessions.")

    def _open(self, item: QListWidgetItem) -> None:
        if item.data(GONE):
            self.note.setText("That file isn't there any more. Use Browse… to find it, or ✕ to take it off the list.")
            return
        self.path = item.data(PATH)
        self.accept()

    def remove(self, item: QListWidgetItem) -> None:
        recent.remove(item.data(PATH))
        self.list.takeItem(self.list.row(item))
        self.note.setText("Taken off the list. The file was not deleted.")

    def _menu(self, at: QPoint) -> None:
        item = self.list.itemAt(at)
        if item is not None:
            menu = QMenu(self)
            menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            menu.addAction("Remove from this list", lambda: self.remove(item))
            menu.exec(self.list.viewport().mapToGlobal(at))

    def _browse(self) -> None:
        path = QFileDialog.getOpenFileName(self, "Open session", recent.folder(recent.SESSIONS), SESSION_FILTER)[0]
        if path:
            self.path = path
            self.accept()
