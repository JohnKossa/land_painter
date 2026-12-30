"""Land/building split check dialog (tests 5a and 5b), run on demand from the Tools menu."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..format import money
from ..land_table import LOT
from ..session import Session
from ..split import (
    APP,
    IMPORTED,
    LEAKAGE_FLAG,
    MEDIUM,
    MIN_GROUP,
    SplitCheck,
    Variance,
    effect_level,
    parcel_groups,
    split_check,
)
from .colors import BAD, GOOD, MUTED, span, themed
from .section import Section, fit_rows
from .section_board import WheelGuard
from .settings_beside import SettingsBeside, widen
from .tasks import LatestOnly

EXPLAIN = (
    "What this checks: whether the current roll has loaded location value onto buildings instead of land.\n\n"
    "A building costs about the same to build wherever it stands, so its roll value as a share of its cost "
    "shouldn't depend much on the neighborhood. When it does — when whole neighborhoods run high — that location "
    "value has likely been booked as building, which means land is under-valued there.\n\n"
    "How to read it:\n"
    "  • Variance scores how strongly the neighborhood explains the building-to-cost ratio. Higher means "
    "more location value sitting in buildings; it's highlighted once the effect is more than small.\n"
    "  • Leakage compares that with how strongly the neighborhood explains land value per unit. If location "
    "explains buildings about as well as land (or better), the land/building split is off.\n"
    "  • Neighborhoods are listed by building-to-cost ratio, highest first — where land is most "
    "likely under-booked.\n\n"
    "The numbers: η² is the share of the variation explained by neighborhood; ω² adjusts it to stay fair when "
    "there are many small neighborhoods, and the ICC is a related reliability measure. Rough guide: 0.01 small, "
    "0.06 moderate, 0.14 large.\n\n"
    "This only means something if the depreciated cost you mapped is location-free — straight from the cost "
    "manual, with no neighborhood or market factor baked in. If location is already in the cost, every ratio "
    f"sits near 1 and nothing shows up. Neighborhoods with fewer than {MIN_GROUP} improved parcels are left out.")

RATIO = 2  # the neighborhoods' column of building-to-cost ratios
SIZE = (900, 680)  # px, until the results say how wide
LEAST_HEIGHT = 380  # px
LEAST_WIDTH = 62  # average characters; the tables scroll sideways when they need more
LIST_HEIGHT = 200  # px, the least the neighborhoods get below the settings
LIST_LEAST = 66  # average characters: with less beside the settings than this, the list goes below them
NAME_WIDEST = 34  # average characters, a neighborhood's name before it is cut short
ROW = 22  # px, a table row
SHOW_AFTER = 300  # ms of checking before saying so: less would only flicker


def _num(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _unit_text(unit: str) -> str:
    return "lot" if unit == LOT else unit.lower()


def _aligned(item: QTableWidgetItem, column: int) -> QTableWidgetItem:
    if column:  # numbers
        item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    return item


class SplitCheckDialog(QDialog):
    """Settings and Variance beside the neighborhoods, or above them when the window is narrow.
    It checks when it opens and at each change of a setting, off the UI thread. The results so
    far stay up, faded, until the new ones are ready."""

    def __init__(self, session: Session, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Land/building split check (current roll)")
        self.resize(*SIZE)
        self._session = session
        self._job = LatestOnly(self)
        self._result: SplitCheck | None = None
        self._shown: tuple[str, str] | None = None  # the settings of the results that are up
        self._fitted: int | None = self.width()  # the width last given to it here, not by the user
        wheel = WheelGuard(self)
        dataset = session.dataset

        self.group_by = QComboBox()
        if dataset.neighborhood_codes() is not None:
            self.group_by.addItem("Imported codes (the roll's neighborhoods)", IMPORTED)
        self.group_by.addItem("Neighborhoods drawn in this session", APP)
        self.unit = QComboBox()
        names = dataset.unit_names()
        for name in [n for n in names if n != LOT] + [LOT]:
            self.unit.addItem(name)
        options = QFormLayout()
        options.addRow("Group parcels by:", self.group_by)
        options.addRow("Land per:", self.unit)
        for box in (self.group_by, self.unit):
            box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            box.setMinimumContentsLength(30)
            wheel.watch(box)
            box.currentIndexChanged.connect(self.check)
        self.settings_section = Section("Settings", "split.settings", options)

        self.summary_table = QTableWidget(0, 6)
        self.summary_table.setHorizontalHeaderLabels(["Measure", "Parcels", "Neighborhoods", "η²", "ω²", "ICC"])
        self.summary_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.summary_table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.summary_table.setToolTip(EXPLAIN)
        self.answer = QLabel()
        self.reading = QLabel()
        variance = QVBoxLayout()
        variance.addWidget(self.answer)
        variance.addWidget(self.summary_table)
        variance.addWidget(self.reading)
        self.variance_section = Section("Variance", "split.variance", variance)

        self.groups = QTableWidget(0, 5)
        self.groups.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.groups.horizontalHeader().setSortIndicator(RATIO, Qt.SortOrder.DescendingOrder)  # until the user re-sorts
        self.groups.setSortingEnabled(True)
        self.groups.setToolTip("Neighborhoods with the highest building-to-cost ratios are where location value "
                               "is most likely booked as building — and land most likely under-assessed.")
        self.where = QLabel("Land is most likely under-assessed where building ÷ cost is highest.")
        self.where.setStyleSheet(f"color: {themed(MUTED)}")
        listed = QVBoxLayout()
        listed.addWidget(self.where)
        listed.addWidget(self.groups, 1)
        self.groups_section = Section("Neighborhoods", "split.neighborhoods", listed)

        for table in (self.summary_table, self.groups):
            table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
            table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
            table.verticalHeader().setVisible(False)
            table.verticalHeader().setMinimumSectionSize(ROW)
            table.verticalHeader().setDefaultSectionSize(ROW)
        for text in (self.answer, self.reading, self.where):
            text.setWordWrap(True)
            text.setTextFormat(Qt.TextFormat.RichText)
            fade = QGraphicsOpacityEffect(text)
            fade.setOpacity(0.5)
            fade.setEnabled(False)
            text.setGraphicsEffect(fade)

        # While it checks, once that has taken a moment, and after it was cancelled
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)  # how far along it is isn't known
        self.progress.setTextVisible(False)
        self.progress.setMaximumWidth(140)
        self.progress.setMaximumHeight(12)
        self.status = QLabel()
        self.stop_button = QPushButton("Cancel")
        self.stop_button.setAutoDefault(False)
        self.stop_button.clicked.connect(self._stop_or_check)
        self._notice = QWidget()
        notice = QHBoxLayout(self._notice)
        notice.setContentsMargins(0, 0, 0, 0)
        for part in (self.progress, self.status, self.stop_button):
            notice.addWidget(part)
        self._notice.hide()
        self._wait = QTimer(self)
        self._wait.setSingleShot(True)
        self._wait.setInterval(SHOW_AFTER)
        self._wait.timeout.connect(self._show_waiting)

        help_label = QLabel("ⓘ What to look for (hover)")
        help_label.setToolTip(EXPLAIN)
        help_label.setStyleSheet(f"color: {themed(MUTED)}")
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        bottom = QHBoxLayout()
        bottom.addWidget(help_label)
        bottom.addStretch()
        bottom.addWidget(self._notice)
        bottom.addWidget(buttons)

        self.body = SettingsBeside([self.settings_section, self.variance_section], self.groups_section,
                                   main_height=LIST_HEIGHT)
        layout = QVBoxLayout(self)
        layout.setSizeConstraint(QVBoxLayout.SizeConstraint.SetNoConstraint)  # _arrange says how narrow it can get
        layout.addWidget(self.body, 1)
        layout.addLayout(bottom)
        self._show(SplitCheck(self.unit.currentText()), blank=True)
        self.check()

    # --- Layout --------------------------------------------------------------------------------------

    def _settings_width(self) -> int:
        """What the settings need so that the whole variance table shows, beside a scroll bar."""
        margins = self.variance_section.body.layout().contentsMargins()
        table = self.summary_table
        return (max(table.horizontalHeader().length() + 2 * table.frameWidth(),
                    self.settings_section.body.layout().sizeHint().width() - margins.left() - margins.right())
                + margins.left() + margins.right() + 2 + self.body.bar)

    def _arrange(self) -> None:
        settings, margins = self._settings_width(), self.layout().contentsMargins()
        least = LEAST_WIDTH * self.fontMetrics().averageCharWidth()
        self.setMinimumSize(least, LEAST_HEIGHT)
        across = self.width() - margins.left() - margins.right()
        self.body.arrange(self.width(), min(settings, across), LIST_LEAST * self.fontMetrics().averageCharWidth())
        fit_rows(self.summary_table, scrolls_sideways=settings > across)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._arrange()

    def _fit_width(self) -> None:
        """Widen the window until every column shows. Not once the user has given it a width."""
        if self.width() == self._fitted and not self.isMaximized():
            margins, table = self.layout().contentsMargins(), self.groups
            content = table.horizontalHeader().length() + 2 * table.frameWidth() + self.body.bar
            widen(self, self.body.width_for(self._settings_width(), content) + margins.left() + margins.right())
            self._fitted = self.width()

    # --- Checking ------------------------------------------------------------------------------------

    def _settings(self) -> tuple[str, str]:
        return self.group_by.currentData(), self.unit.currentText()

    def check(self) -> None:
        """Check on the settings as they are now, unless those results are already up."""
        group_by, unit = settings = self._settings()
        self.settings_section.set_summary(f"{'imported codes' if group_by == IMPORTED else 'drawn here'} · "
                                          f"land per {_unit_text(unit)}")
        if settings == self._shown:
            self._job.cancel()
            self._settle()
            return
        session, land = self._session, self._session.land_values.copy()  # as they are now: an AI edit may come
        groups = parcel_groups(session, APP) if group_by == APP else None

        def work() -> SplitCheck:
            return split_check(session.dataset, land, *(groups or parcel_groups(session, IMPORTED)), unit)

        self._job.start(work, lambda result: self._done(result, settings))
        self._fade(True)
        if self._notice.isHidden() or not self._waiting():
            self._notice.hide()
            self._wait.start()

    def _waiting(self) -> bool:
        return not self.progress.isHidden()

    def _show_waiting(self) -> None:
        self.progress.show()
        self.status.setText("Checking…")
        self.stop_button.setText("Cancel")
        self._notice.show()

    def _stop_or_check(self) -> None:
        if not self._waiting():
            self.check()
            return
        self._job.cancel()
        self.progress.hide()
        self.status.setText("Cancelled." if self._shown is None
                            else "Cancelled. These results are for the settings before.")
        self.stop_button.setText("Check again")

    def _done(self, result: SplitCheck, settings: tuple[str, str]) -> None:
        self._shown = settings
        self._show(result)
        self._settle()
        self._fit_width()

    def _settle(self) -> None:
        """The results up are for the settings as they are."""
        self._wait.stop()
        self.progress.hide()
        self._notice.hide()
        self._fade(False)

    def _fade(self, faded: bool) -> None:
        for text in (self.answer, self.reading, self.where):
            text.graphicsEffect().setEnabled(faded)
        color = QBrush(QColor(themed(MUTED))) if faded else QBrush()  # an empty one is the usual color
        for table in (self.summary_table, self.groups):
            for row in range(table.rowCount()):
                for column in range(table.columnCount()):
                    table.item(row, column).setForeground(color)

    def done(self, code: int) -> None:
        self._job.cancel()  # closed: nobody wants the result
        self._wait.stop()
        super().done(code)

    # --- Results -------------------------------------------------------------------------------------

    def _show(self, r: SplitCheck, blank: bool = False) -> None:
        """Show ``r``; ``blank`` is the window before there is a result."""
        self._result = r
        unit = _unit_text(r.unit)
        rows: list[tuple[str, Variance | None]] = [
            ("Building ÷ cost ratio (roll)", r.building),
            (f"Land per {unit} (roll)", r.roll_land),
            (f"Land per {unit} (your tables)", r.app_land),
        ]
        self.summary_table.setRowCount(len(rows))
        for i, (name, v) in enumerate(rows):
            cells = [name] + (["" if blank else "—"] * 5 if v is None else
                              [f"{v.n:,}", f"{v.k:,}", _num(v.eta2), _num(v.omega2), _num(v.icc)])
            for c, text in enumerate(cells):
                self.summary_table.setItem(i, c, _aligned(QTableWidgetItem(text), c))
        self.summary_table.resizeColumnsToContents()

        answer, good, short = ("Checking…", None, "") if blank else self._answer(r)
        self.answer.setText(f"<b>{answer if good is None else span(answer, GOOD if good else BAD)}</b>")
        self.variance_section.set_summary(short, good is False)
        self.reading.setText("" if blank else "<br>".join(self._reading(r, unit)))
        self.reading.setVisible(bool(self.reading.text()))
        self.where.setVisible(r.building is not None and r.building.omega2 >= MEDIUM)

        self.groups.setSortingEnabled(False)
        self.groups.setHorizontalHeaderLabels(["Neighborhood", "Improved\nparcels", "Building ÷ cost\n(median)",
                                               f"Roll land per\n{unit} (median)", f"Your land per\n{unit} (median)"])
        self.groups.setRowCount(len(r.groups))
        for i, g in enumerate(r.groups):
            values = [g.name, g.n, g.building_ratio, g.roll_land_per_unit, g.app_land_per_unit]
            texts = [g.name, f"{g.n:,}", _num(g.building_ratio), money(g.roll_land_per_unit, decimals=2),
                     money(g.app_land_per_unit, decimals=2)]
            for c, (value, text) in enumerate(zip(values, texts)):
                item = (QTableWidgetItem(text) if c == 0  # numbers sort numerically, missing last
                        else NumericItem(text, -np.inf if value is None else float(value)))
                self.groups.setItem(i, c, _aligned(item, c))
        self.groups.setSortingEnabled(True)
        self.groups.resizeColumnsToContents()
        widest = NAME_WIDEST * self.fontMetrics().averageCharWidth()
        self.groups.setColumnWidth(0, min(self.groups.columnWidth(0), widest))
        top = max(r.groups, key=lambda g: g.building_ratio, default=None)
        self.groups_section.set_summary("" if blank else "none" if top is None else
                                        f"{len(r.groups):,} · highest {top.name} {top.building_ratio:.2f}")
        self._arrange()

    @staticmethod
    def _answer(r: SplitCheck) -> tuple[str, bool | None, str]:
        """What to take from it, whether that is good (None: it can't tell), and the same for a title bar."""
        if r.problem:
            return r.problem, False, "can't check"
        if r.building is None:
            return ("Not enough data to measure this — it needs at least 2 neighborhoods with some variation in "
                    "their building-to-cost ratios."), None, "not enough data"
        if r.building.omega2 >= MEDIUM:
            return ("Location value is likely being recorded as building, which under-assesses land in some "
                    "neighborhoods."), False, "location likely booked as building"
        return ("Location barely shows up in building values, which is what you want.", True,
                "location barely shows in buildings")

    @staticmethod
    def _reading(r: SplitCheck, unit: str) -> list[str]:
        """What the answer rests on."""
        out, b = [], r.building
        if r.problem:
            return out
        if b is not None:
            color = GOOD if b.omega2 < MEDIUM else BAD
            out.append(f"Neighborhood explains {span(f'{b.omega2 * 100:.0f}%', color)} of the differences in "
                       f"building-to-cost ratios — a {effect_level(b.omega2)} effect (ω² {b.omega2:.2f}, "
                       f"η² {b.eta2:.2f}).")
            if r.roll_land is None:
                out.append("Map the roll's land value (with positive units) to also check it against the land side.")
            elif r.leakage is not None:
                color = BAD if r.leakage >= LEAKAGE_FLAG else GOOD
                out.append(f"Neighborhood explains building values {span(f'{r.leakage:.2f}×', color)} as strongly as "
                           f"it explains land values (ω² {b.omega2:.2f} vs {r.roll_land.omega2:.2f})."
                           + (" Location is split across both, so land is under-booked where building ratios run high."
                              if r.leakage >= LEAKAGE_FLAG else " Location sits mainly in land, as it should."))
        out.append(span(f"{r.n_improved:,} improved parcels have both a roll building value and a depreciated cost "
                        f"(the median building value is {_num(r.median_ratio)}× its cost).", MUTED))
        if r.excluded_groups:
            out.append(span(f"{r.excluded_groups:,} neighborhoods with fewer than {MIN_GROUP} such parcels were left "
                            f"out ({r.excluded_parcels:,} parcels).", MUTED))
        return out


class NumericItem(QTableWidgetItem):
    """A table cell that sorts by a number rather than its text."""

    def __init__(self, text: str, value: float):
        super().__init__(text)
        self._value = value

    def __lt__(self, other):
        if isinstance(other, NumericItem):
            return self._value < other._value
        return super().__lt__(other)
