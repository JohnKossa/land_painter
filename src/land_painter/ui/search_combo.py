"""A drop-down that can be searched: type part of a name to narrow a long list of fields."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QModelIndex, QObject, QSortFilterProxyModel, Qt, QTimer
from PySide6.QtWidgets import QComboBox, QCompleter


class _Choosable(QSortFilterProxyModel):
    """The rows that can be chosen: not the greyed-out headings some lists are divided by."""

    def filterAcceptsRow(self, row: int, parent: QModelIndex) -> bool:
        index = self.sourceModel().index(row, 0, parent)
        return bool(self.sourceModel().flags(index) & Qt.ItemFlag.ItemIsEnabled)


class SearchCombo(QComboBox):
    """A drop-down list to type in: what is typed shows the entries containing it, in any case.

    Only a real entry is ever chosen. Text that names none is put back to the current choice when
    the box is left, and nothing is told about half-typed text: ``currentIndexChanged`` fires for
    a choice, as with any drop-down. ``currentText()`` is the chosen entry's text, never the typing.

    With ``blank_none``, an entry whose data is None (such as "Choose…") is shown as the box's
    grey placeholder, so that it does not read like a choice somebody made.
    """

    def __init__(self, parent=None, blank_none: bool = False):
        super().__init__(parent)
        self._blank_none = blank_none
        self.setEditable(True)
        self.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.setMaxVisibleItems(25)
        choosable = _Choosable(self)
        choosable.setSourceModel(self.model())
        completer = QCompleter(choosable, self)
        completer.setFilterMode(Qt.MatchFlag.MatchContains)
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        completer.setMaxVisibleItems(20)
        completer.activated[QModelIndex].connect(self._completed)
        self.setCompleter(completer)
        self._choosable = choosable
        completer.popup().installEventFilter(self)
        self.lineEdit().installEventFilter(self)
        self.lineEdit().editingFinished.connect(self._finished)
        self.currentIndexChanged.connect(self._show_current)

    # --- What the rest of the app sees -------------------------------------------------------

    def currentText(self) -> str:  # noqa: N802 - Qt's name
        return self.itemText(self.currentIndex()) if self.currentIndex() >= 0 else ""

    def setCurrentText(self, text: str) -> None:  # noqa: N802 - Qt's name
        """Choose the entry called ``text`` (an editable box would otherwise just show the words)."""
        index = self.findText(text, Qt.MatchFlag.MatchExactly | Qt.MatchFlag.MatchCaseSensitive)
        if index >= 0:
            self.setCurrentIndex(index)

    def showPopup(self) -> None:  # noqa: N802 - Qt's name
        self._show_current()  # the whole list, from the current choice, not from the typing
        super().showPopup()

    # --- Typing -----------------------------------------------------------------------------

    def _completed(self, index: QModelIndex) -> None:
        completions = self.completer().completionModel()
        row = self._choosable.mapToSource(completions.mapToSource(index)).row()
        if row >= 0:  # Qt chooses it and says ``activated`` too; this makes sure, and tidies the text
            self.setCurrentIndex(row)
            self._show_current()

    def _finished(self) -> None:
        """Leaving the box, or Enter: an entry typed out in full is chosen, anything else undone."""
        text = self.lineEdit().text().strip()
        if text and text.casefold() != self.currentText().strip().casefold():
            for row in range(self.count()):
                if self.itemText(row).strip().casefold() == text.casefold() and self._enabled(row):
                    self.setCurrentIndex(row)
                    self.activated.emit(row)
                    break
        self._show_current()

    def _enabled(self, row: int) -> bool:
        return bool(self.model().flags(self.model().index(row, 0)) & Qt.ItemFlag.ItemIsEnabled)

    def _show_current(self, *_) -> None:
        edit = self.lineEdit()
        if self._blank_none and self.currentIndex() >= 0 and self.currentData() is None:
            edit.setPlaceholderText(self.currentText())
            edit.clear()
        else:
            edit.setText(self.currentText().strip())  # an indent is for the list
            edit.setCursorPosition(0)  # the start of a long name, not its end

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt's name
        if watched is self.lineEdit():
            if event.type() == QEvent.Type.FocusIn:
                QTimer.singleShot(0, self._select_all)  # so typing replaces the name, after the click lands
        elif event.type() == QEvent.Type.Show:
            # The matches as wide as their names, not cut short at the box's width.
            popup = self.completer().popup()
            wanted = popup.sizeHintForColumn(0) + popup.verticalScrollBar().sizeHint().width() + 12
            screen = self.screen().availableGeometry().width() if self.screen() else wanted
            popup.setMinimumWidth(min(max(wanted, self.width()), screen // 2))
        return super().eventFilter(watched, event)

    def _select_all(self) -> None:
        if self.lineEdit().hasFocus():
            self.lineEdit().selectAll()
