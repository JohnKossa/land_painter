"""Sections in one long scroll that the user checks off one by one.

Each ends with a "Looks right" button, which marks the section as checked and brings up the
next one. A bar at the bottom names the sections that are still further down, and a line under
it says what is left to do. A section with something still to choose can't be checked off.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from PySide6.QtCore import QEasingCurve, QEvent, QPropertyAnimation, Qt, QTimer, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QLayout, QPushButton, QScrollArea, QVBoxLayout, QWidget

from .colors import BAD, GOOD, MUTED, span, themed
from .section import Section, SectionStack

BLUE = "#0067c0"  # white on it is easy to read in either theme
CONTENT_WIDEST = 120  # average characters: wider than this, a choice is far from its label
MOVE_TIME = 250  # ms, scrolling to a section
BUTTON = (f"QPushButton:enabled {{ background: {BLUE}; color: white; border: 1px solid {BLUE}; padding: 4px 12px; }}"
          "QPushButton:enabled:hover, QPushButton:enabled:focus { border-color: palette(window-text); }"
          "QPushButton:disabled { border: 1px solid palette(mid); padding: 4px 12px; }")


@dataclass
class Check:
    """A section to check off. ``needs`` gives what must still be chosen in it, as the input and
    what to do there ("choose the sale date"); ``blanks`` how many optional choices are empty;
    ``summary`` what its title bar says while it is collapsed."""

    name: str
    section: Section
    needs: Callable[[], list[tuple[QWidget, str]]]
    blanks: Callable[[], int]
    summary: Callable[[], str]
    button: QPushButton = field(default_factory=lambda: QPushButton("Looks right"))
    hint: QLabel = field(default_factory=QLabel)
    checked: bool = False

    @property
    def done(self) -> bool:
        return self.checked and not self.needs()


class SectionChecks(QWidget):
    changed = Signal()  # what is checked off

    def __init__(self, parent=None):
        super().__init__(parent)
        self.checks: list[Check] = []
        self.stack = SectionStack()
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setWidget(self.stack)
        self.stack.installEventFilter(self)
        self._move = QPropertyAnimation(self.scroll.verticalScrollBar(), b"value", self)
        self._move.setDuration(MOVE_TIME)
        self._move.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.more = QPushButton()
        self.more.setAutoDefault(False)
        self.more.setCursor(Qt.CursorShape.PointingHandCursor)
        self.more.setStyleSheet(BUTTON + "QPushButton { text-align: left; font-weight: bold; padding: 8px 12px; }")
        self.more.clicked.connect(self._down)
        self.status = QLabel()
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.LinksAccessibleByMouse
                                            | Qt.TextInteractionFlag.LinksAccessibleByKeyboard)
        self.status.linkActivated.connect(lambda _: self.go_to_next())
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.scroll, 1)
        layout.addWidget(self.more)
        layout.addWidget(self.status)
        bar = self.scroll.verticalScrollBar()
        bar.valueChanged.connect(lambda _: self._show_more())
        bar.rangeChanged.connect(lambda _low, _high: self._show_more())

    # --- The sections --------------------------------------------------------------------------------

    def clear(self) -> None:
        """Take every section away, for new ones."""
        self._move.stop()
        self.stack.set_sections([])
        for check in self.checks:
            check.section.hide()
            check.section.setParent(None)
            check.section.deleteLater()
        self.checks = []

    def add(self, name: str, title: str, content: QLayout, needs: Callable[[], list[tuple[QWidget, str]]] = list,
            blanks: Callable[[], int] = int, summary: Callable[[], str] = str) -> Check:
        """A section of ``content``, open. Whether it was collapsed isn't remembered: each time
        there is something new in it to check."""
        inner = QWidget()
        content.setContentsMargins(0, 0, 0, 0)
        inner.setLayout(content)
        inner.setMaximumWidth(CONTENT_WIDEST * self.fontMetrics().averageCharWidth())
        across = QHBoxLayout()
        across.addWidget(inner, 1)
        across.addStretch()  # what is left once the content has its width
        body = QVBoxLayout()
        body.addLayout(across)
        check = Check(name, Section(title, None, body), needs, blanks, summary)
        check.button.setAutoDefault(False)  # Enter in a field must not check it off
        check.button.clicked.connect(lambda: self._check_off(check))
        check.hint.setStyleSheet(f"color: {themed(BAD)}; font-weight: bold")
        row = QHBoxLayout()
        row.setContentsMargins(0, 4, 0, 2)
        row.addWidget(check.button)
        row.addWidget(check.hint, 1)
        body.addLayout(row)
        self.checks.append(check)
        self.stack.set_sections([c.section for c in self.checks])
        return check

    # --- What is left --------------------------------------------------------------------------------

    @property
    def complete(self) -> bool:
        return all(check.done for check in self.checks)

    def refresh(self) -> None:
        """Show what is checked and what is needed, after a choice was changed."""
        first = None
        for check in self.checks:
            needs, blanks = check.needs(), check.blanks()
            said = f"{needs[0][1]}{f' (+{len(needs) - 1})' if len(needs) > 1 else ''}" if needs else ""
            check.hint.setText(f"First {said}." if needs else "")
            check.button.setEnabled(not needs and not check.checked)
            off = (f"color: {themed(GOOD)}; border-color: transparent; "
                   "text-align: left;" if check.done else f"color: {themed(MUTED)};")
            check.button.setStyleSheet(f"{BUTTON} QPushButton:disabled {{ {off} }}")
            check.button.setText("✓ Checked" if check.done else
                                 f"Looks right, leave {blanks} blank" if blanks and not needs else "Looks right")
            if needs:
                check.section.set_summary(said, warns=True)
                check.section.set_status(said, BAD)
            else:
                check.section.set_summary(("✓ " if check.checked else "Not checked yet: ") + check.summary())
                check.section.set_status(*(("✓ checked", GOOD) if check.checked else ("not checked yet",)))
            if needs and first is None:
                first = needs[0][1], sum(len(c.needs()) for c in self.checks) - 1
        done = sum(check.done for check in self.checks)
        if first is not None:
            text = f"Before you go on: {first[0]}{f' (and {first[1]} more)' if first[1] else ''}"
        elif self.complete:
            text = ""
        else:
            text = (f"{done} of {len(self.checks)} checked. Next to check: "
                    f"{next(c.name for c in self.checks if not c.done)}")
        finished = span(f"✓ All {len(self.checks)} sections checked.", GOOD)
        self.status.setText(f"<b><a href='next' style='color:{themed(BAD)}'>{text}</a></b>" if text
                            else f"<b>{finished}</b>")
        self._show_more()

    def _check_off(self, check: Check) -> None:
        check.checked = True
        self.refresh()
        self.changed.emit()
        at = self.checks.index(check)
        following = next((c for c in self.checks[at:] + self.checks[:at] if not c.done), None)
        if following is not None:
            self.go_to(following, following.section.title)

    # --- Getting about -------------------------------------------------------------------------------

    def go_to_next(self) -> None:
        """To the first thing that must be chosen, or else the first section not checked off."""
        for check in self.checks:
            if needs := check.needs():
                self.go_to(check, needs[0][0])
                return
        for check in self.checks:
            if not check.done:
                self.go_to(check, check.section.title)
                return

    def go_to(self, check: Check, focus: QWidget) -> None:
        check.section.set_collapsed(False)
        QTimer.singleShot(0, check.section, lambda: self._bring_up(check, focus))  # once it is laid out

    def _bring_up(self, check: Check, focus: QWidget) -> None:
        self._scroll_to(check.section.y())
        focus.setFocus(Qt.FocusReason.OtherFocusReason)

    def _scroll_to(self, y: int) -> None:
        bar = self.scroll.verticalScrollBar()
        self._move.stop()
        self._move.setStartValue(bar.value())
        self._move.setEndValue(max(0, min(y, bar.maximum())))
        self._move.start()

    def below(self) -> list[Check]:
        """The sections whose end is further down than what shows."""
        end = self.scroll.verticalScrollBar().value() + self.scroll.viewport().height()
        return [c for c in self.checks if c.section.y() + c.section.height() > end + 2]

    def _show_more(self) -> None:
        below = self.below()
        self.more.setVisible(bool(below))
        if below:
            count = f"{len(below)} more section{'s' if len(below) > 1 else ''} below"
            text = f"▼  {count}: {', '.join(c.name for c in below)}"
            space = self.width() - 30
            self.more.setText(text if self.more.fontMetrics().horizontalAdvance(text) <= space else f"▼  {count}")

    def _down(self) -> None:
        if below := self.below():
            y, value = below[0].section.y(), self.scroll.verticalScrollBar().value()
            self._scroll_to(y if y > value else value + self.scroll.viewport().height() * 4 // 5)  # taller than fits

    def eventFilter(self, watched, event) -> bool:
        if event.type() in (QEvent.Type.LayoutRequest, QEvent.Type.Resize):
            QTimer.singleShot(0, self, self._show_more)
        return super().eventFilter(watched, event)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        QTimer.singleShot(0, self, self._show_more)
