"""Check an adjustment's amenity against the market (land/building allocation, test 5c).

The sales and controls are set in sections on the left (above the results, when the window is
narrow). It runs when it opens, on the settings last used. After that a change of the sales or
controls leaves the results up, marked out of date, until it is run again."""

from __future__ import annotations

import html

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QRadioButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from ..allocation import WITHIN, Z95, AmenityCheck, Premium, amenity_allocation, verdict
from ..data.config import CONTINUOUS
from ..format import money, percent
from ..land_table import LOT, Adjustment, LandTable, excess_quantity
from ..session import Session
from .colors import BAD, GOOD, MUTED, span, themed
from .search_combo import SearchCombo
from .section import Section, fit_rows
from .section_board import WheelGuard
from .settings_beside import SettingsBeside, widen
from .tasks import run_with_progress

SIZE = (900, 640)  # px, until the results say how wide
LEAST_HEIGHT = 380  # px
ROW = 22  # px, a table row
NAME_CHARS = 24  # of a neighborhood's name in a choice; the rest is in its tooltip
SETTINGS_CHARS = 42  # average characters: how wide the settings are
RESULTS_LEAST = 72  # average characters: with less beside the settings than this, the results go below them
CONTROLS_BESIDE, CONTROLS_ABOVE = 14, 6  # controls showing at once
ALL, PARENT, ONE = "all", "parent", "neighborhood"
EXPLAIN = (
    "Fits ln(sale price), ln(land value) and ln(depreciated cost) on the same improved sales, with the chosen "
    "controls and (across neighborhoods) neighborhood fixed effects. Each amenity coefficient is shown as a "
    "percent and in dollars at the median sale.\n\n"
    "What to look for:\n"
    "  • Building share: how much of the assessed premium sits in the building. A building's cost shouldn't "
    "depend on location, so a large share means the cost side is carrying location value the land table "
    "should hold.\n"
    "  • Land + building vs market: whether the assessed premium matches what buyers pay. A sign that differs "
    "from the market (e.g. a premium where buyers pay a discount) points to a wrong adjustment.\n"
    "  • A wide market range that spans 0 means the sales can't pin down the premium; don't tune to it.\n\n"
    "Per unit: each dollar premium divided by the mean counted quantity on the sales with the amenity "
    "(for a per-unit adjustment, the units above its threshold). Compare the land row with the adjustment's "
    "amount; the market row is what buyers imply.\n\n"
    "Land values include this neighborhood's draft land table. Controls enter as ln(x) when every value is "
    "positive, otherwise linearly.")


def _pct(value: float) -> str:
    return percent(value, signed=True)


def matches(check: AmenityCheck) -> bool:
    """Whether the sales give an answer and the assessment agrees with it: nothing to act on."""
    share = check.assessed_over_market if check.problem is None else None
    return share is not None and WITHIN[0] <= share <= WITHIN[1]


def _plain(text: str) -> str:
    """``text`` for a button, where an & would underline the letter after it."""
    return text.replace("&", "&&")


class AmenityCheckDialog(QDialog):
    # Remembered between openings within a session (control keys, scope)
    remembered_controls: set[str] | None = None
    remembered_scope: str = ALL

    def __init__(self, session: Session, neighborhood: int, draft: LandTable, adjustment: Adjustment,
                 label: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Check against market — {label}")
        self.resize(*SIZE)
        self._session = session
        self._neighborhood = neighborhood
        self._draft = draft
        self._adjustment = adjustment
        self._ran: tuple[str, list[tuple[str, str]]] | None = None  # the scope and controls the results are for
        self._per_key: str | None = None
        self._wheel = WheelGuard(self)

        heading = QLabel(f"Amenity: <b>{html.escape(label)}</b>")
        heading.setWordWrap(True)

        # Scope
        model = session.neighborhoods
        parent = model.neighborhoods[neighborhood].parent
        above = None if parent is None else model.neighborhoods[parent].name
        self.all_scope = QRadioButton("All neighborhoods, with neighborhood\nfixed effects (more sales)")
        shown = above if above is None or len(above) <= NAME_CHARS else f"{above[:NAME_CHARS - 1]}…"
        self.parent_scope = QRadioButton("Its parent and everything under it" if above is None else
                                         f"{_plain(shown)} and everything under it")
        self.parent_scope.setToolTip("The neighborhoods around this one in the tree: more sales than this "
                                     "neighborhood alone,\nfrom property that is more like it than the whole "
                                     "county's." + (f"\n\n{above}" if shown != above else ""))
        self.parent_scope.setEnabled(parent is not None)
        self.one_scope = QRadioButton("This neighborhood only")
        self._scope_names = {ALL: "all neighborhoods", PARENT: f"{above} and under",
                             ONE: "this neighborhood only"}
        scope_group = QButtonGroup(self)
        scopes = QVBoxLayout()
        self._scopes = {ALL: self.all_scope, PARENT: self.parent_scope, ONE: self.one_scope}
        for button in self._scopes.values():
            scope_group.addButton(button)
            scopes.addWidget(button)
        remembered = AmenityCheckDialog.remembered_scope
        self._scopes[remembered if self._scopes[remembered].isEnabled() else ALL].setChecked(True)
        scope_group.buttonToggled.connect(lambda _button, on: on and self._settings_changed())
        self.sales_section = Section("Sales used", "market.sales", scopes)

        # Controls: units (sizes) and continuous characteristics
        dataset = session.dataset
        self.controls = QListWidget()
        default = {f"unit:{draft.unit}"} if draft.unit != LOT else set()
        chosen = AmenityCheckDialog.remembered_controls if AmenityCheckDialog.remembered_controls is not None \
            else default
        options = [(f"unit:{name}", name) for name in dataset.unit_names() if name != LOT]
        options += [(f"char:{key}", label) for key, label, kind in dataset.filter_fields() if kind == CONTINUOUS]
        for key, text in options:
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, key)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if key in chosen else Qt.CheckState.Unchecked)
            self.controls.addItem(item)
        self.controls.itemChanged.connect(self._settings_changed)
        self.controls.setVisible(bool(options))
        about = QLabel("What else about the property to allow for, such as living area, age and lot size."
                       if options else "No units or continuous characteristics are available as controls.")
        about.setWordWrap(True)
        about.setStyleSheet(f"color: {themed(MUTED)}")
        controls = QVBoxLayout()
        controls.addWidget(about)
        controls.addWidget(self.controls)
        self.controls_section = Section("Controls", "market.controls", controls)

        # Per-unit view: defaults to what a per-unit adjustment counts, else the table's unit.
        self.per = SearchCombo()
        self.per.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.per.setMinimumContentsLength(18)
        self.per.addItem("(none)", None)
        for key, text in dataset.numeric_fields():
            self.per.addItem(text, key)
        default_per = adjustment.per or (f"unit:{draft.unit}" if draft.unit != LOT else None)
        index = self.per.findData(default_per)
        self.per.setCurrentIndex(index if index >= 0 else 0)
        self.per.setToolTip("Also show each premium per unit of this field, to compare with a\n"
                            "per-unit adjustment's amount.")
        self.per.currentIndexChanged.connect(self._per_changed)
        self._wheel.watch(self.per)
        per_row = QHBoxLayout()
        per_row.addWidget(QLabel("Show premiums per unit of:"))
        per_row.addWidget(self.per)
        per_row.addStretch()

        self.stale = QLabel("The sales or controls have changed since this ran. Run again to update it.")
        self.stale.setWordWrap(True)
        self.stale.setStyleSheet(f"color: {themed(BAD)}; font-weight: bold")
        self.stale.hide()
        self.summary = QLabel()  # the answer, and what it rests on
        self.reading = QLabel()
        for text in (self.summary, self.reading):
            text.setWordWrap(True)
            text.setTextFormat(Qt.TextFormat.RichText)
            text.setToolTip(EXPLAIN)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["", "Premium", "95% range", "≈ $ at median", "≈ $ per unit",
                                              "Median value"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setMinimumSectionSize(ROW)
        self.table.verticalHeader().setDefaultSectionSize(ROW)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.setToolTip(EXPLAIN)
        for text in (self.summary, self.reading):  # not the table: Qt paints a faded one dark
            fade = QGraphicsOpacityEffect(text)
            fade.setOpacity(0.5)
            text.setGraphicsEffect(fade)
        table_row = QHBoxLayout()
        table_row.addWidget(self.table, 1)
        table_row.addStretch()  # what is left once the table has the width of its columns
        results = QVBoxLayout()
        results.addWidget(self.stale)
        results.addWidget(self.summary)
        results.addLayout(per_row)
        results.addLayout(table_row)
        results.addWidget(self.reading)
        results.addStretch(1)
        self.results_section = Section("Results", "market.results", results)

        help_label = QLabel("ⓘ What to look for (hover)")
        help_label.setToolTip(EXPLAIN)
        help_label.setStyleSheet(f"color: {themed(MUTED)}")
        self.run_button = QPushButton("Run")
        self.run_button.clicked.connect(self._run)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.addButton(self.run_button, QDialogButtonBox.ButtonRole.ActionRole)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.StandardButton.Close).setAutoDefault(False)
        self.run_button.setDefault(True)
        self.run_button.setFocus()
        bottom = QHBoxLayout()
        bottom.addWidget(help_label, 1)
        bottom.addWidget(buttons)

        self.body = SettingsBeside([self.sales_section, self.controls_section], self.results_section)
        layout = QVBoxLayout(self)
        layout.setSizeConstraint(QVBoxLayout.SizeConstraint.SetNoConstraint)  # _arrange says how narrow it can get
        layout.addWidget(heading)
        layout.addWidget(self.body, 1)
        layout.addLayout(bottom)
        self._show_settings()
        self.results_section.set_summary("not run yet")
        self._arrange()

    # --- Layout --------------------------------------------------------------------------------------

    def _settings_width(self) -> int:
        margins = self.sales_section.body.layout().contentsMargins()
        widest = max(SETTINGS_CHARS * self.fontMetrics().averageCharWidth(),
                     *(button.sizeHint().width() for button in self._scopes.values()))
        return widest + margins.left() + margins.right() + 2 + self.body.bar

    def _arrange(self) -> None:
        settings, margins = self._settings_width(), self.layout().contentsMargins()
        self.setMinimumSize(self.body.least_width(settings) + margins.left() + margins.right(), LEAST_HEIGHT)
        self.body.arrange(self.width(), settings, RESULTS_LEAST * self.fontMetrics().averageCharWidth())
        rows = min(self.controls.count(), CONTROLS_BESIDE if self.body.beside else CONTROLS_ABOVE)
        self.controls.setFixedHeight(rows * max(self.controls.sizeHintForRow(0), 1) + 2 * self.controls.frameWidth())
        self._fit_table()

    def _fit_table(self) -> None:
        """As tall as its rows, and a scroll bar when the window is too narrow for its columns."""
        table = self.table
        margins = self.results_section.body.layout().contentsMargins()
        space = self.results_section.width() - 2 - margins.left() - margins.right() - 2 * table.frameWidth()
        table.setMaximumWidth(table.horizontalHeader().length() + 2 * table.frameWidth())
        fit_rows(table, scrolls_sideways=table.horizontalHeader().length() > space)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._arrange()
        QTimer.singleShot(0, self, self._fit_table)  # once the sections have their new widths

    def check(self) -> None:
        """Run on the settings last used, then show the window, wide enough for the results."""
        self._run()
        margins, table = self.layout().contentsMargins(), self.table
        content = table.horizontalHeader().length() + 2 * table.frameWidth() + self.body.bar
        widen(self, self.body.width_for(self._settings_width(), content) + margins.left() + margins.right())
        self.exec()

    # --- Settings ------------------------------------------------------------------------------------

    def _scope(self) -> str:
        return next(name for name, button in self._scopes.items() if button.isChecked())

    def _settings_changed(self, *_args) -> None:
        self._show_settings()
        stale = self._ran is not None and self._ran != (self._scope(), self._chosen_controls())
        self.stale.setVisible(stale)
        for text in (self.summary, self.reading):
            text.graphicsEffect().setEnabled(stale)
        color = QBrush(QColor(themed(MUTED))) if stale else QBrush()  # an empty one is the usual color
        for row in range(self.table.rowCount()):
            for column in range(self.table.columnCount()):
                self.table.item(row, column).setForeground(color)
        self.run_button.setText("Run again" if stale else "Run")
        if stale:
            self.results_section.set_summary("out of date: run again", True)
        elif self._ran is not None:
            self.results_section.set_summary(*self._short)

    def _show_settings(self) -> None:
        """What the settings' title bars say while collapsed."""
        self.sales_section.set_summary(self._scope_names[self._scope()])
        self.controls_section.set_summary(", ".join(text for _, text in self._chosen_controls()) or "none")

    def _chosen_controls(self) -> list[tuple[str, str]]:
        items = (self.controls.item(i) for i in range(self.controls.count()))
        return [(item.data(Qt.ItemDataRole.UserRole), item.text()) for item in items
                if item.checkState() == Qt.CheckState.Checked]

    def _run(self) -> None:
        """Check on the settings as they are now."""
        scope, chosen = self._scope(), self._chosen_controls()
        AmenityCheckDialog.remembered_controls = {key for key, _ in chosen}
        AmenityCheckDialog.remembered_scope = scope
        self._ran = (scope, chosen)
        self._estimate()
        self._settings_changed()

    def _per_changed(self) -> None:
        """Another unit to show the premiums by, for the check that was run."""
        if self._ran is not None:
            self._estimate()
            self._settings_changed()  # still out of date if it was

    def _estimate(self) -> None:
        session, dataset = self._session, self._session.dataset
        scope, chosen = self._ran
        self._per_key = self.per.currentData()

        def work() -> AmenityCheck:
            controls = {}
            for key, text in chosen:
                kind, name = key.split(":", 1)
                values = dataset.unit_values(name) if kind == "unit" else dataset.characteristic(name)
                controls[text] = np.asarray(values, dtype=float)
            # Land values with this neighborhood's draft table in place
            parcels, preview = session.values_for(self._neighborhood, self._draft)
            land = session.land_values.copy()
            land[parcels] = preview
            model = session.neighborhoods
            if scope == ALL:
                mask = np.ones(len(land), dtype=bool)
            elif scope == PARENT:
                mask = model.subtree_mask(model.neighborhoods[self._neighborhood].parent)[model.assignment]
            else:
                mask = model.assignment == self._neighborhood
            quantity = None
            if self._per_key is not None:
                # The adjustment's own threshold applies when viewing the field it counts.
                above = self._adjustment.above if self._per_key == self._adjustment.per else 0.0
                quantity = excess_quantity(dataset.characteristic(self._per_key), above)
            return amenity_allocation(session, self._adjustment.condition, mask, controls, land, quantity)

        self._show(run_with_progress(self if self.isVisible() else self.parentWidget(),
                                     "Checking against the market…", work))

    def _show(self, r: AmenityCheck) -> None:
        rows: list[tuple[str, Premium | None]] = [("Market (sale price)", r.market), ("Land (land tables)", r.land),
                                                   ("Building (depreciated cost)", r.building)]
        unit_name = self._per_label()
        self.table.horizontalHeaderItem(4).setText(f"≈ $ per {unit_name}" if unit_name else "≈ $ per unit")

        def per_unit(dollars: float | None) -> str:
            value = r.per_unit(dollars)
            return "—" if value is None else money(value)

        self.table.setRowCount(len(rows) + 1)
        for i, (name, prem) in enumerate(rows):
            if prem is None:
                cells = [name, "—", "—", "—", "—", "—"]
            else:
                low, high = np.expm1(prem.beta - Z95 * prem.se), np.expm1(prem.beta + Z95 * prem.se)
                cells = [name, _pct(prem.percent), f"{_pct(low)} to {_pct(high)}", money(prem.dollars),
                         per_unit(prem.dollars), money(prem.median)]
            for c, text in enumerate(cells):
                self.table.setItem(i, c, self._cell(c, text))
        assessed = r.assessed_dollars
        last = ["Land + building (assessed)", "", "", money(assessed), per_unit(assessed), ""]
        for c, text in enumerate(last):
            self.table.setItem(len(rows), c, self._cell(c, text, bold=True))
        self._fit_table()

        scope = (f"{r.n_groups:,} neighborhoods (fixed effects)" if r.n_groups > 1 else "one neighborhood")
        controls = ", ".join(r.controls) if r.controls else "none"
        # The reading first, in the same words a connected model is given, then what it rests on.
        good = matches(r)
        self.summary.setText(f"<b>{span(verdict(r), GOOD if good else BAD)}</b><br>"
                             f"{r.n_sales:,} improved sales ({r.n_amenity:,} with the amenity) across {scope}. "
                             f"Controls: {html.escape(controls)}.")
        lines = [] if r.problem else self._reading(r) + self._per_unit_reading(r)
        self.reading.setText("<br>".join(lines))
        self.reading.setVisible(bool(lines))
        if r.problem is not None:
            short = "no estimate"
        elif not r.market_distinguishable:
            short = "can't be told from zero"
        else:
            share = r.assessed_over_market
            assessed = "" if share is None else f" · {share:.0%} of it assessed"
            short = f"buyers pay {r.market.percent:+.0%}{assessed}"
        self._short = (short, not good)

    @staticmethod
    def _cell(column: int, text: str, bold: bool = False) -> QTableWidgetItem:
        item = QTableWidgetItem(text)
        if column:
            item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        font = item.font()
        font.setBold(bold)
        item.setFont(font)
        return item

    def _per_label(self) -> str | None:
        key = getattr(self, "_per_key", None)
        if key is None:
            return None
        label = self._session.dataset.field_label(key).lower()
        above = self._adjustment.above if key == self._adjustment.per else 0.0
        return f"{label} over {above:g}" if above else label

    def _per_unit_reading(self, r: AmenityCheck) -> list[str]:
        """Per-unit comparison; for a per-unit adjustment counting this field, the change that
        would bring the assessed premium in line with the market."""
        name = self._per_label()
        if name is None or r.market is None:
            return []
        if not r.mean_quantity:
            return [span(f"The sales with the amenity have no {name}, so there's no per-unit view.", BAD)]
        market, assessed = r.per_unit(r.market.dollars), r.per_unit(r.assessed_dollars)
        text = (f"Per {name} (mean {r.mean_quantity:,.4g} on the amenity sales): market ≈ {money(market)}"
                + (f", assessed ≈ {money(assessed)}" if assessed is not None else "") + ".")
        out = [text]
        adj = self._adjustment
        if adj.per is not None and adj.per == self._per_key and assessed is not None:
            target = adj.amount + (market - assessed)
            out.append(f"To match the market, this adjustment's {money(adj.amount)} per {name} would be about "
                       f"{span(money(target), GOOD)} (a rough guide: the premiums are log-model estimates at "
                       "the median sale).")
        return out

    @staticmethod
    def _reading(r: AmenityCheck) -> list[str]:
        out = []
        market = r.market
        share = r.building_share
        if r.building is None:
            out.append("No depreciated cost is mapped, so the building side can't be checked.")
        elif share is None:
            out.append(span(f"Land and building premiums have opposite signs "
                            f"(land {money(r.land.dollars)}, building {money(r.building.dollars)}).", BAD))
        else:
            color = BAD if share > 0.5 else GOOD
            out.append(f"Building share of the assessed premium: {span(f'{share * 100:.0f}%', color)}"
                       + (" — location value is likely booked as building." if share > 0.5 else ""))
        assessed = r.assessed_dollars
        # Against a market premium that can't be told from zero, a share of it means nothing.
        if assessed is not None and r.market_distinguishable and market.dollars != 0:
            same_sign = assessed * market.dollars > 0
            color = GOOD if same_sign and WITHIN[0] <= assessed / market.dollars <= WITHIN[1] else BAD
            inner = (f"{assessed / market.dollars * 100:.0f}% of the market premium" if same_sign
                     else "opposite sign to the market")
            text = f"Assessed premium {money(assessed)} vs market {money(market.dollars)}: {span(inner, color)}"
            if not same_sign:
                text += " — the adjustment's direction may be wrong"
            out.append(text)
        return out
