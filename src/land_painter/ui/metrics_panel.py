"""Metrics & evidence panel, and the ratio study banner."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFormLayout,
    QHeaderView,
    QLabel,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import format as formats
from ..format import money, percent
from ..metrics import (
    CHD_MIN_PARCELS,
    CHD_TARGET,
    MIN_SALES,
    MIN_UNIT_COVERAGE,
    Metrics,
    Range,
    RatioStudy,
    RollComparison,
    in_target,
)
from ..spatial import PERMUTATIONS, SIGNIFICANCE, WINDOW_DAYS, Autocorrelation, K, SpatialTest
from .colors import BAD, GOOD, MUTED, span, themed
from .section import Section, SectionStack

UNDEFINED = "Undefined"
ROLL_COLUMN = 3  # evidence table column for the previous roll's land per unit
COVERAGE_COLUMN = 7  # evidence table column for the share of parcels with the unit


def fmt(value: float | None, digits: int = 2, percent: bool = False) -> str:
    if value is None:
        return UNDEFINED
    return f"{value * 100:.1f}%" if percent else f"{value:,.{digits}f}"


def range_text(r: Range | None) -> str:
    if r is None:
        return UNDEFINED
    return (f"{money(r.minimum, decimals=2)} ≤ {money(r.mean, decimals=2)} ≤ "
            f"{money(r.maximum, decimals=2)}  (n={r.n:,})")


def stat_color(name: str, value: float | None) -> str:
    """GOOD inside the target range for ``name``, BAD outside, MUTED when undefined."""
    inside = in_target(name, value)
    return MUTED if inside is None else GOOD if inside else BAD


def colored(name: str, value: float | None, digits: int) -> str:
    return span(fmt(value, digits), stat_color(name, value))


# Ratio study table: (RatioStudy attribute, decimals); the attribute is also the metrics.TARGETS key
RATIO_STATS = [("median", 3), ("cod", 1), ("prd", 3), ("prb", 3)]
RATIO_COLUMNS = ["Land values", "Sales", "Median", "COD", "PRD", "PRB"]


def autocorrelation_html(a: Autocorrelation) -> str:
    """e.g. 'r 0.42, p-value 0.003 — unlikely to be chance' (r coloured by significance)."""
    if a.rho is None:
        return span(UNDEFINED, MUTED)
    significant = a.p_value < SIGNIFICANCE
    gloss = "unlikely to be chance" if significant else "could be chance"
    return f"{span(f'r {a.rho:.2f}', BAD if significant else GOOD)}, p-value {a.p_value:.3f} — {gloss}"


def spatial_html(test: SpatialTest | None, pending: bool = False) -> str:
    if pending:
        return span("Working it out…", MUTED)
    if test is None or test.n_sales < 3:
        return UNDEFINED + " (needs 3+ vacant sales with a land value)"
    main = test.all_pairs
    lines = [autocorrelation_html(main)]
    if main.rho is not None and main.p_value < SIGNIFICANCE:
        lines.append(span("→ likely a missing location factor, or a neighborhood that should be split.", BAD))
    lines.append(f"After excluding sales within {WINDOW_DAYS} days of a neighbor: "
                 f"{autocorrelation_html(test.time_controlled)}")
    lines.append(f"{test.n_sales:,} vacant sales · {test.k} nearest neighbors each")
    return "<br>".join(lines)


def clustering_summary(test: SpatialTest | None) -> str:
    """The clustering test for a collapsed section's title bar, or "" with nothing to report."""
    rho = test.all_pairs.rho if test is not None and test.n_sales >= 3 else None
    return "" if rho is None else f"clustering r {rho:.2f}"


def ratio_html(study: RatioStudy, tint=span) -> str:
    """The four statistics in a line. ``tint`` colours a text: ``span`` follows the theme."""
    return " · ".join(f"{label} {tint(fmt(getattr(study, stat), digits), stat_color(stat, getattr(study, stat)))}"
                      for label, (stat, digits) in zip(RATIO_COLUMNS[2:], RATIO_STATS))


def signed(value: float | None) -> str:
    return percent(value, signed=True, blank=UNDEFINED)


def roll_change_html(r: RollComparison) -> str:
    """Median change from the roll and its middle half, e.g. "+8.4% median (middle half +2.0% to +15.1%)"."""
    if r.median_change is None:
        return UNDEFINED + " (no parcels with both a roll and a new land value)"
    return f"{signed(r.median_change)} median (middle half {signed(r.q25)} to {signed(r.q75)})"


def banner_html(study: RatioStudy) -> str:
    return f"Land ratio study, all vacant sales (n={study.n:,}):  " + ratio_html(
        study, formats.span)  # the banner is dark under either theme, so not the themed one


class MetricsPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.sales_info = QLabel()  # placed in the header, by the pop-up this panel is part of

        # One row per source of land values (the land tables, and the previous roll when mapped),
        # on the same vacant sales, so they compare head to head.
        self.ratio_table = QTableWidget(0, len(RATIO_COLUMNS))
        self.ratio_table.setHorizontalHeaderLabels(RATIO_COLUMNS)
        self.ratio_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.ratio_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.ratio_table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.ratio_table.verticalHeader().setVisible(False)
        self.ratio_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.ratio_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.ratio_table.setToolTip(
            "Land value ÷ sale price on this neighborhood's usable vacant sales. Highlighted when outside IAAO "
            "ranges: median 0.90–1.10, COD ≤ 25 (vacant land), PRD 0.98–1.03, PRB −0.05 to 0.05.\n"
            "With roll land value mapped, the previous roll is studied on the same sales, so the two rows compare "
            "head to head. Sales count only where that source has a land value.")
        self.ratio_note = QLabel()
        self.ratio_note.setStyleSheet(f"color: {themed(MUTED)}")
        r_layout = QVBoxLayout()
        r_layout.addWidget(self.ratio_table)
        r_layout.addWidget(self.ratio_note)
        self.ratio_section = Section("Land ratio study", "neighborhood.ratio_study", r_layout)

        self.spread = QLabel()
        self.alloc_table = QLabel()
        self.alloc_vacant = QLabel()
        self.alloc_sales = QLabel()
        self.over_price = QLabel()
        self.spatial = QLabel()
        spatial_tip = (
            "Do over- and under-assessed vacant sales cluster together in one part of this neighborhood?\n\n"
            "When they do, one area is consistently over-assessed and another under-assessed — a sign that:\n"
            "  • the neighborhood is too large and really holds two sub-markets — consider splitting it, or\n"
            "  • an adjustment is missing (water, a busy road, a view, a flood zone) — consider adding one.\n\n"
            "r is the main number — how strongly similar ratios sit near each other: under ~0.1 negligible, "
            "0.1–0.3 worth a look on the map, over ~0.3 strong. The p-value just confirms the pattern isn't "
            f"chance (highlighted below {SIGNIFICANCE}); when the p-value is high, any clustering could be random, "
            "so ignore r.\n"
            f"If r drops sharply once sales within {WINDOW_DAYS} days of a neighbor are excluded, suspect sale "
            "timing (your time adjustment) rather than location.\n\n"
            "How it works: each sale's residual is ln(land value ÷ price) minus the neighborhood median; r is how "
            f"closely each residual tracks the average of its {K} nearest sales (never the same parcel). The "
            f"p-value is one-sided, from {PERMUTATIONS} reshuffles of the residuals. With fewer than ~30 sales the "
            "test has little power.")
        self.spatial.setToolTip(spatial_tip)
        spatial_label = QLabel("Clustering of sale ratios ⓘ:")
        spatial_label.setToolTip(spatial_tip)
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.addRow("CHD:", self.spread)
        self.spread.setToolTip(
            "Coefficient of horizontal dispersion: COD of land value per unit (the land table's unit) across the "
            "neighborhood's parcels, sold or not. Measures whether similar land is valued alike.\n"
            f"Rule of thumb: ≤ {CHD_TARGET:g}, with {CHD_MIN_PARCELS}+ parcels.")
        form.addRow(spatial_label, self.spatial)
        self.uniformity_section = Section("Uniformity", "neighborhood.uniformity", form)
        self._chd_summary = ""

        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        note = QLabel("Share of total value that is land")
        note.setStyleSheet(f"color: {themed(MUTED)}")
        form.addRow(note)
        form.addRow("From land table:", self.alloc_table)
        form.addRow("From vacant sales:", self.alloc_vacant)
        form.addRow("From improved sales:", self.alloc_sales)
        form.addRow("Land value > sale price:", self.over_price)
        self.allocation_section = Section("Land allocation", "neighborhood.allocation", form)
        for label in (self.spread, self.alloc_table, self.alloc_vacant, self.alloc_sales, self.over_price,
                      self.spatial):
            label.setWordWrap(True)

        self.evidence = QTableWidget(0, 8)
        self.evidence.setHorizontalHeaderLabels(["Unit", "Vacant sales: price per unit", "Cost residual per unit",
                                                 "Previous roll: land per unit", "Spread (vacant)",
                                                 "Spread (improved)", "Score", "Parcels with it"])
        self.evidence.horizontalHeaderItem(ROLL_COLUMN).setToolTip(
            "The previous roll's land value per unit across this neighborhood's parcels. A reference for the "
            "rate, not market evidence: it doesn't count toward the score or the best unit.")
        self.evidence.horizontalHeaderItem(COVERAGE_COLUMN).setToolTip(
            f"Share of this neighborhood's parcels with a value above zero in the unit. A unit on under "
            f"{MIN_UNIT_COVERAGE:.0%} of them can't be the best unit, however low its score: a land table on it "
            f"would leave the rest without land value.")
        self.evidence.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.evidence.verticalHeader().setVisible(False)
        self.evidence.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.evidence.setToolTip(
            "Ranges are min ≤ mean ≤ max. The cost residual (sale price − depreciated cost) is also the land value "
            "implied by the sale-based allocation ratio.\n\n"
            f"Spreads are the SD of log(value per unit) in percent (≈ COV), needing {MIN_SALES}+ sales; residuals "
            "≤ 0 are left out.\nScore combines both groups, weighting each sale by 1 / its group's noise (the "
            "group's lowest spread across units), around one shared mean. Lowest score is best.\n\n"
            "Previous roll (when mapped) is a reference, not evidence, and isn't scored.")
        self.best = QLabel()
        self.best.setWordWrap(True)
        e_layout = QVBoxLayout()
        e_layout.addWidget(self.evidence)
        e_layout.addWidget(self.best)
        self.evidence_section = Section("Evidence", "neighborhood.evidence", e_layout)

        # Previous roll (shown only when roll land value is mapped)
        self.roll_change = QLabel()
        self.roll_movers = QLabel()
        self.roll_coverage = QLabel()
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.addRow("Change from roll:", self.roll_change)
        form.addRow("Big movers:", self.roll_movers)
        form.addRow("Not compared:", self.roll_coverage)
        for label in (self.roll_change, self.roll_movers, self.roll_coverage):
            label.setWordWrap(True)
        self.roll_section = Section("Change from previous roll", "neighborhood.roll_change", form)
        self.roll_section.setToolTip(
            "How far this neighborhood's land values moved from the previous roll's, parcel by parcel "
            "(new ÷ roll − 1).\nHow well each matches the market is in the ratio study above.")
        self.roll_section.hide()

        body = SectionStack()
        for section in (self.ratio_section, self.uniformity_section, self.allocation_section, self.roll_section):
            body.add(section)
        body.add(self.evidence_section, 1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)  # the sections have their own outline
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)  # wrap text instead
        self.evidence.setMinimumHeight(130)
        scroll.setWidget(body)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

    def show_spatial(self, test: SpatialTest | None, pending: bool = False) -> None:
        """The clustering test on its own: it can arrive after the rest (see ``show_metrics``)."""
        self.spatial.setText(spatial_html(test, pending))
        self.uniformity_section.set_summary(
            " · ".join(filter(None, (self._chd_summary, "" if pending else clustering_summary(test)))))

    def show_metrics(self, m: Metrics, table_unit: str | None, spatial: SpatialTest | None = None,
                     spatial_pending: bool = False) -> None:
        """``spatial_pending``: the clustering test is still being worked out, and will be
        filled in with ``show_spatial``."""
        self.sales_info.setText(f"· {m.n_vacant:,} vacant and {m.n_improved:,} improved sales "
                                "(excluding disqualified)")
        rows = [("Land tables", m.ratio)]
        if m.roll is not None:
            rows.append(("Previous roll", m.roll.roll_ratio))
        self._show_ratio_rows(rows)
        self.ratio_note.setText("Vacant sales only" + ("" if table_unit
                                                       else " · no land table in this neighborhood yet"))
        self.ratio_section.set_summary(f"Median {fmt(m.ratio.median, 3)} · COD {fmt(m.ratio.cod, 1)} · "
                                       f"PRD {fmt(m.ratio.prd, 3)}")

        unit = (m.spread_unit or "").lower()
        few = (f"  {span(f'(under {CHD_MIN_PARCELS}, unreliable)', BAD)}"
               if m.chd is not None and m.chd_n < CHD_MIN_PARCELS else "")
        self.spread.setText(f"{colored('chd', m.chd, 1)} of land value per {unit or 'unit'} "
                            f"({m.chd_n:,} parcels){few}")
        self._chd_summary = f"CHD {fmt(m.chd, 1)}"
        self.allocation_section.set_summary(" · ".join(
            ([] if m.allocation_table is None else [f"{fmt(m.allocation_table, percent=True)} land"])
            + ([f"{m.over_price:,} over price"] if m.over_price_checked else [])))
        if not m.has_cost and m.allocation_vacant is None:
            for label in (self.alloc_table, self.alloc_vacant, self.alloc_sales):
                label.setText("Undefined (no depreciated cost mapped)")
        else:
            self.alloc_table.setText(f"{fmt(m.allocation_table, percent=True)} median of built parcels")
            self.alloc_vacant.setText(f"{fmt(m.allocation_vacant, percent=True)} median of built parcels "
                                      f"(mean vacant price per {unit})")
            self.alloc_sales.setText(f"{fmt(m.allocation_sales, percent=True)} median of improved sales")
        if m.over_price_checked:
            color = BAD if m.over_price else GOOD
            self.over_price.setText(f"{span(f'{m.over_price:,}', color)} of "
                                    f"{m.over_price_checked:,} sales")
        else:
            self.over_price.setText(UNDEFINED + " (no valued sales)")
        self.show_spatial(spatial, spatial_pending)
        self._show_roll(m)

        self.evidence.setRowCount(len(m.evidence))
        for r, e in enumerate(m.evidence):
            label = e.unit + ("  ★" if e.unit == m.best_unit else "") + ("  (table)" if e.unit == table_unit else "")
            improved = fmt(e.residual_spread, 1) + (f"  ({e.residuals_dropped:,} ≤ 0 left out)"
                                                    if e.residuals_dropped else "")
            coverage = f"{e.coverage:.0%}" + ("" if e.covers else " (too few to suggest)")
            for c, text in enumerate([label, range_text(e.vacant), range_text(e.residual), range_text(e.roll),
                                      fmt(e.vacant_spread, 1), improved, fmt(e.score, 1), coverage]):
                self.evidence.setItem(r, c, QTableWidgetItem(text))
            if not e.covers:
                self.evidence.item(r, COVERAGE_COLUMN).setForeground(QColor(themed(BAD)))
        self.evidence.setColumnHidden(ROLL_COLUMN, m.roll is None)
        self.evidence_section.set_summary(f"Best unit: {m.best_unit or UNDEFINED}")
        w = m.weights
        if w.vacant_weight and w.improved_weight:
            basis = (f"vacant noise {fmt(w.vacant_noise, 1)}, improved noise {fmt(w.improved_noise, 1)}; "
                     f"each vacant sale counts {w.vacant_weight / w.improved_weight:.2f}× an improved sale")
        elif w.vacant_weight or w.improved_weight:
            basis = f"{'vacant' if w.vacant_weight else 'improved'} sales only (the other group has under {MIN_SALES})"
        else:
            basis = f"needs {MIN_SALES}+ vacant or improved sales"
        self.best.setText(f"★ Best unit (lowest precision-weighted spread among units on at least "
                          f"{MIN_UNIT_COVERAGE:.0%} of the parcels): {m.best_unit or UNDEFINED} — {basis}")

    def _show_roll(self, m: Metrics) -> None:
        r = m.roll
        self.roll_section.setVisible(r is not None)
        if r is None:
            return
        self.roll_change.setText(roll_change_html(r))
        self.roll_section.set_summary(
            f"{signed(r.median_change)} median · {r.n_up + r.n_down:,} big movers" if r.n_compared else UNDEFINED)
        if r.n_compared:
            share = (r.n_up + r.n_down) / r.n_compared
            color = BAD if r.n_up or r.n_down else GOOD
            self.roll_movers.setText(
                f"{span(f'{r.n_up + r.n_down:,}', color)} of {r.n_compared:,} parcels "
                f"({share * 100:.0f}%) moved more than ±{r.threshold * 100:.0f}% · {r.n_up:,} up, {r.n_down:,} down")
        else:
            self.roll_movers.setText(UNDEFINED)
        parcels = "parcel" if r.n_no_roll == 1 else "parcels"
        self.roll_coverage.setText(f"{r.n_no_roll:,} {parcels} with no roll land value · "
                                   f"{r.n_no_value:,} with no new land value")

    def _show_ratio_rows(self, rows: list[tuple[str, RatioStudy]]) -> None:
        table = self.ratio_table
        table.setRowCount(len(rows))
        for r, (name, study) in enumerate(rows):
            cells = [(name, None), (f"{study.n:,}", None)]
            cells += [(fmt(getattr(study, stat), digits), stat) for stat, digits in RATIO_STATS]
            for c, (text, stat) in enumerate(cells):
                item = QTableWidgetItem(text)
                if c > 0:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if stat is not None:
                    item.setForeground(QColor(themed(stat_color(stat, getattr(study, stat)))))
                table.setItem(r, c, item)
        # Fit the rows exactly: no scrolling, no empty space
        height = table.horizontalHeader().height() + 2 * table.frameWidth()
        height += sum(table.rowHeight(r) for r in range(len(rows)))
        table.setFixedHeight(height)
