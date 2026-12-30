"""Check an adjustment's amenity against the market (land/building allocation, test 5c)."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QGroupBox,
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


class AmenityCheckDialog(QDialog):
    # Remembered between openings within a session (control keys, scope)
    remembered_controls: set[str] | None = None
    remembered_scope: str = ALL

    def __init__(self, session: Session, neighborhood: int, draft: LandTable, adjustment: Adjustment,
                 label: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Check against market — {label}")
        self.resize(760, 640)
        self._session = session
        self._neighborhood = neighborhood
        self._draft = draft
        self._adjustment = adjustment

        heading = QLabel(f"Amenity: <b>{label}</b>")
        heading.setWordWrap(True)

        # Scope
        model = session.neighborhoods
        parent = model.neighborhoods[neighborhood].parent
        self.all_scope = QRadioButton("All neighborhoods, with neighborhood fixed effects (more sales)")
        self.parent_scope = QRadioButton("Its parent and everything under it" if parent is None else
                                         f"{model.neighborhoods[parent].name} and everything under it")
        self.parent_scope.setToolTip("The neighborhoods around this one in the tree: more sales than this "
                                     "neighborhood alone,\nfrom property that is more like it than the whole "
                                     "county's.")
        self.parent_scope.setEnabled(parent is not None)
        self.one_scope = QRadioButton("This neighborhood only")
        scope_group = QButtonGroup(self)
        scope_box = QGroupBox("Sales used")
        s_layout = QVBoxLayout(scope_box)
        self._scopes = {ALL: self.all_scope, PARENT: self.parent_scope, ONE: self.one_scope}
        for button in self._scopes.values():
            scope_group.addButton(button)
            s_layout.addWidget(button)
        remembered = AmenityCheckDialog.remembered_scope
        self._scopes[remembered if self._scopes[remembered].isEnabled() else ALL].setChecked(True)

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
        self.controls.setMaximumHeight(130)
        controls_box = QGroupBox("Structural controls (e.g. living area, age, lot size)")
        c_layout = QVBoxLayout(controls_box)
        c_layout.addWidget(self.controls)
        if not options:
            c_layout.addWidget(QLabel("No units or continuous characteristics are available as controls."))

        # Per-unit view: defaults to what a per-unit adjustment counts, else the table's unit.
        self.per = QComboBox()
        self.per.addItem("(none)", None)
        for key, text in dataset.numeric_fields():
            self.per.addItem(text, key)
        default_per = adjustment.per or (f"unit:{draft.unit}" if draft.unit != LOT else None)
        index = self.per.findData(default_per)
        self.per.setCurrentIndex(index if index >= 0 else 0)
        self.per.setToolTip("Also show each premium per unit of this field, to compare with a\n"
                            "per-unit adjustment's amount.")
        per_row = QHBoxLayout()
        per_row.addWidget(QLabel("Show premiums per unit of:"))
        per_row.addWidget(self.per)
        per_row.addStretch()

        run = QPushButton("Run")
        run.setDefault(True)
        run.clicked.connect(self._run)
        top = QHBoxLayout()
        top.addWidget(scope_box, 1)
        top.addWidget(controls_box, 1)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["", "Premium", "95% range", "≈ $ at median", "≈ $ per unit",
                                              "Median value"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.setToolTip(EXPLAIN)
        self.summary = QLabel("Choose the sales and controls, then Run.")
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.TextFormat.RichText)
        self.summary.setToolTip(EXPLAIN)
        help_label = QLabel("ⓘ What to look for (hover)")
        help_label.setToolTip(EXPLAIN)
        help_label.setStyleSheet(f"color: {themed(MUTED)}")

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(heading)
        layout.addLayout(top)
        layout.addLayout(per_row)
        layout.addWidget(run, 0, Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.table, 1)
        layout.addWidget(self.summary)
        layout.addWidget(help_label)
        layout.addWidget(buttons)

    def _chosen_controls(self) -> list[tuple[str, str]]:
        items = (self.controls.item(i) for i in range(self.controls.count()))
        return [(item.data(Qt.ItemDataRole.UserRole), item.text()) for item in items
                if item.checkState() == Qt.CheckState.Checked]

    def _run(self) -> None:
        session, dataset = self._session, self._session.dataset
        chosen = self._chosen_controls()
        AmenityCheckDialog.remembered_controls = {key for key, _ in chosen}
        scope = next(name for name, button in self._scopes.items() if button.isChecked())
        AmenityCheckDialog.remembered_scope = scope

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
        self._per_key = self.per.currentData()
        quantity = None
        if self._per_key is not None:
            # The adjustment's own threshold applies when viewing the field it counts.
            above = self._adjustment.above if self._per_key == self._adjustment.per else 0.0
            quantity = excess_quantity(dataset.characteristic(self._per_key), above)
        self._show(amenity_allocation(session, self._adjustment.condition, mask, controls, land, quantity))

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
                self.table.setItem(i, c, QTableWidgetItem(text))
        assessed = r.assessed_dollars
        last = ["Land + building (assessed)", "", "", money(assessed), per_unit(assessed), ""]
        for c, text in enumerate(last):
            self.table.setItem(len(rows), c, QTableWidgetItem(text))

        scope = (f"{r.n_groups:,} neighborhoods (fixed effects)" if r.n_groups > 1 else "one neighborhood")
        controls = ", ".join(r.controls) if r.controls else "none"
        # The reading first, in the same words a connected model is given, then what it rests on.
        clear = r.problem is None and r.market_distinguishable
        lines = [f"<b>{span(verdict(r), GOOD if clear else BAD)}</b>",
                 f"{r.n_sales:,} improved sales ({r.n_amenity:,} with the amenity) across {scope}. "
                 f"Controls: {controls}."]
        if not r.problem:
            lines += self._reading(r)
            lines += self._per_unit_reading(r)
        self.summary.setText("<br>".join(lines))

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
