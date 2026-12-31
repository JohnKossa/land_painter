"""Upload wizard: choose files and roles, map columns, then review the data.

Nothing about the data's shape is assumed: column choices are pre-filled from
name-based suggestions, and every one is shown to the user to confirm.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import polars as pl
from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QAction, QBrush, QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QWizard,
    QWizardPage,
)

from ..data.config import (
    CHARACTERISTIC_KINDS,
    DEFAULT_UNITS,
    DEPRECIATED_COST,
    FIELD_CATEGORIES,
    FILL_MEDIAN,
    FILL_NONE,
    FILL_VALUE,
    FILL_ZERO,
    MISSING_RULES,
    NEIGHBORHOOD,
    REPLACEMENT_COST,
    ROLE_ATTRIBUTES,
    ROLE_PARCELS,
    ROLE_SALES,
    ROLL_BUILDING,
    ROLL_LAND,
    SALE_DATE,
    SALE_PRICE,
    SALE_VACANT,
    UNKNOWN,
    Cleaning,
    ColumnRef,
    FileSpec,
    ImportConfig,
    SalesMapping,
    suggest,
    suggest_roles,
    suggest_vacant_value,
    unit_field,
)
from ..data.review import (
    DATE_FORMATS,
    ERROR,
    INFO,
    WARNING,
    ColumnProfile,
    Issue,
    Prepared,
    clean_numeric,
    distinct_values,
    guess_field_categories,
    numeric_stats,
    prepare,
    profile_characteristics,
    vacant_parcel_keys,
)
from ..data.sources import BOOLEAN, DATE, FILE_FILTER, NUMERIC, TEXT, SourceInfo, inspect, read_columns
from ..format import number
from . import recent
from .colors import AMBER, GREEN, MUTED, RED, themed
from .search_combo import SearchCombo
from .section_board import WheelGuard
from .section_checks import SectionChecks
from .tasks import run_with_progress

NONE_LABEL = "(none)"
CHOOSE_LABEL = "Choose a column"  # for one that can't be left out
ROLE_LABELS = {ROLE_PARCELS: "Parcel geometry", ROLE_SALES: "Sales", ROLE_ATTRIBUTES: "Parcel attributes"}
KIND_LABELS = {"continuous": "Continuous", "categorical": "Categorical", "boolean": "Yes/No",
               "date": "Date", "unused": "Not used"}
CATEGORY_LABELS = {"land": "Land", "building": "Building", "other": "Other (not a parcel attribute)",
                   "unknown": "Unknown"}
CATEGORY_TIP = ("What the column describes. Building and Other columns are left out when fields are ranked as "
                "reasons to adjust land,\nand are listed last where a filter's field is chosen. Unknown costs "
                "nothing: the column is still offered.\nWhere this is filled in already it is a guess (a column "
                "empty on vacant parcels is probably about buildings): correct it freely, now or later\nunder "
                "File → Data Sources.")
RULE_LABELS = {"zero": "Zero values", "negative": "Negative values", "placeholder": "Placeholder values",
               "outlier": "Outliers"}
SEVERITY_COLORS = {ERROR: RED, WARNING: AMBER, INFO: GREEN}


def _name(path: str) -> str:
    return Path(path).name


CHARACTERISTIC_COLUMNS = ["Column", "File", "Stored as", "Distinct", "Missing", "Use as", "Describes", "Why review"]
REVIEW_COLUMN = len(CHARACTERISTIC_COLUMNS) - 1


def category_combo(categories: dict[str, str], key: str) -> QComboBox:
    """A choice of what a field describes that writes into ``categories`` (unset keys are unknown)."""
    combo = QComboBox()
    for category in FIELD_CATEGORIES:
        combo.addItem(CATEGORY_LABELS[category], category)
    combo.setCurrentIndex(combo.findData(categories.get(key, UNKNOWN)))
    combo.setToolTip(CATEGORY_TIP)
    combo.currentIndexChanged.connect(lambda _, cb=combo: categories.__setitem__(key, cb.currentData()))
    return combo


def show_characteristics(table: QTableWidget, profiles: list[ColumnProfile], kinds: dict[str, str],
                         categories: dict[str, str] | None = None) -> None:
    """Fill ``table`` (CHARACTERISTIC_COLUMNS) with one row per profiled column, a "Use as"
    choice that writes into ``kinds`` (keyed "path::column"; unset keys get the suggestion), and
    a "Describes" choice that writes into ``categories``."""
    table.setRowCount(len(profiles))
    for r, p in enumerate(profiles):
        kinds.setdefault(p.config_key, p.suggested)
        for c, text in enumerate([p.ref.column, _name(p.ref.file), p.storage, f"{p.distinct:,}",
                                  f"{p.missing:,}"]):
            table.setItem(r, c, QTableWidgetItem(text))
        combo = QComboBox()
        for kind in CHARACTERISTIC_KINDS:
            combo.addItem(KIND_LABELS[kind], kind)
        combo.setCurrentIndex(combo.findData(kinds[p.config_key]))
        combo.currentIndexChanged.connect(
            lambda _, key=p.config_key, cb=combo: kinds.__setitem__(key, cb.currentData()))
        table.setCellWidget(r, 5, combo)
        if categories is not None:
            table.setCellWidget(r, 6, category_combo(categories, p.config_key))
        note = QTableWidgetItem(p.review or "")
        if p.review:
            note.setForeground(QBrush(QColor(themed(SEVERITY_COLORS[WARNING]))))
        table.setItem(r, REVIEW_COLUMN, note)
    table.resizeColumnsToContents()


# --- Small widgets ---------------------------------------------------------------------


class _Outline(QWidget):
    """An amber frame laid over a box, above anything inside it (such as the text of one that can
    be typed in), letting clicks through."""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        parent.installEventFilter(self)
        self.setGeometry(parent.rect())

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt's name
        if event.type() == QEvent.Type.Resize:
            self.setGeometry(watched.rect())
            self.raise_()
        return False

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt's name
        painter = QPainter(self)
        painter.setPen(QPen(QColor(themed(AMBER)), 2))
        painter.drawRect(self.rect().adjusted(1, 1, -1, -1))


class ChoiceCombo(QComboBox):
    """A choice that can be outlined as still to be made. The outline is drawn over the box: a
    style sheet would cost it the look of the system's own."""

    needed = False
    _outline: _Outline | None = None

    def set_needed(self, needed: bool) -> None:
        if needed != self.needed:
            self.needed = needed
            if needed and self._outline is None:
                self._outline = _Outline(self)
            if self._outline is not None:
                self._outline.raise_()
                self._outline.setVisible(needed)


class ColumnCombo(ChoiceCombo, SearchCombo):
    """Choose one column, by picking or by typing part of its name; item data is a ColumnRef (or
    None). One that is ``required`` starts with none chosen, never just the first, which would
    look like a choice somebody made."""

    def __init__(self, options: list[tuple[ColumnRef, str]], allow_none: bool = False, required: bool = False,
                 parent=None):
        super().__init__(parent, blank_none=required)
        self.setMinimumWidth(260)
        if required or allow_none:
            self.addItem(CHOOSE_LABEL if required else NONE_LABEL, None)
        for ref, label in options:
            self.addItem(label, ref)

    def ref(self) -> ColumnRef | None:
        return self.currentData()

    def set_ref(self, ref: ColumnRef | None) -> None:
        for i in range(self.count()):
            if self.itemData(i) == ref:
                self.setCurrentIndex(i)
                return
        self.setCurrentIndex(0 if self.count() else -1)

    def keep(self, ref: ColumnRef) -> None:
        """Choose ``ref`` if it is offered, and otherwise leave the choice as it is."""
        if any(self.itemData(i) == ref for i in range(self.count())):
            self.set_ref(ref)


class ColumnMultiPicker(QToolButton):
    """Choose any number of columns (summed)."""

    changed = Signal()

    def __init__(self, options: list[tuple[ColumnRef, str]], parent=None):
        super().__init__(parent)
        self.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.setMinimumWidth(260)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setStyleSheet("QToolButton { text-align: left; padding-left: 6px; }")
        self._menu = QMenu(self)
        self._actions: list[QAction] = []
        for ref, label in options:
            action = self._menu.addAction(label)
            action.setCheckable(True)
            action.setData(ref)
            action.toggled.connect(self._update)
            self._actions.append(action)
        self.setMenu(self._menu)
        self._update()

    def refs(self) -> list[ColumnRef]:
        return [a.data() for a in self._actions if a.isChecked()]

    def set_refs(self, refs: list[ColumnRef]) -> None:
        for a in self._actions:
            a.setChecked(a.data() in refs)
        self._update()

    def _update(self) -> None:
        chosen = [a.text() for a in self._actions if a.isChecked()]
        self.setText(" + ".join(chosen) if chosen else NONE_LABEL)
        self.changed.emit()


class AddUnitDialog(QDialog):
    """Name a new unit of measure and choose its column, side by side.

    The columns can be searched and looked at (how many parcels have a value, the typical size)
    before deciding what to call the unit; picking a column while the name is blank suggests the
    column's name, which can then be edited.
    """

    def __init__(self, options: list[tuple[ColumnRef, str]], taken: list[str], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Add unit of measure")
        self.resize(480, 520)
        self._taken = {name.lower() for name in taken}
        self._autofilled = ""  # the name this dialog filled in, replaced while the user leaves it alone
        self._summaries: dict[ColumnRef, str] = {}

        self.name = QLineEdit()
        self.name.setPlaceholderText('e.g. "Canal frontage"')
        self.name.textChanged.connect(self._update)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Filter columns…")
        self.search.textChanged.connect(self._filter)
        self.columns = QListWidget()
        for ref, label in options:
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, ref)
            self.columns.addItem(item)
        self.columns.currentItemChanged.connect(self._column_chosen)
        self.columns.itemDoubleClicked.connect(lambda _: self._accept_if_ready())
        self.summary = QLabel("Choose the column that holds this unit's amount for each parcel.")
        self.summary.setWordWrap(True)
        self.summary.setStyleSheet(f"color: {themed(MUTED)}")
        self.problem = QLabel()
        self.problem.setStyleSheet(f"color: {themed(SEVERITY_COLORS[WARNING])}")
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self._accept_if_ready)
        self.buttons.rejected.connect(self.reject)

        form = QFormLayout()
        form.addRow("Name:", self.name)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(QLabel("Column:"))
        layout.addWidget(self.search)
        layout.addWidget(self.columns, 1)
        layout.addWidget(self.summary)
        layout.addWidget(self.problem)
        layout.addWidget(self.buttons)
        self.search.setFocus()
        self._update()

    def unit_name(self) -> str:
        return self.name.text().strip()

    def ref(self) -> ColumnRef | None:
        item = self.columns.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item is not None and not item.isHidden() else None

    def _filter(self, text: str) -> None:
        text = text.strip().lower()
        for i in range(self.columns.count()):
            item = self.columns.item(i)
            item.setHidden(bool(text) and text not in item.text().lower())
        self._update()

    def _column_chosen(self, item: QListWidgetItem | None, _previous=None) -> None:
        if item is None:
            self._update()
            return
        ref = item.data(Qt.ItemDataRole.UserRole)
        if ref not in self._summaries:
            self._summaries[ref] = _column_summary(ref)
        self.summary.setText(self._summaries[ref])
        if not self.unit_name() or self.unit_name() == self._autofilled:
            self._autofilled = ref.column
            self.name.setText(ref.column)  # a starting point; edit it freely
        self._update()

    def _problem(self) -> str:
        name = self.unit_name()
        return unit_name_problem(name, list(self._taken)) if name else ""

    def _update(self) -> None:
        problem = self._problem()
        self.problem.setText(problem)
        self.problem.setVisible(bool(problem))
        ready = bool(self.unit_name()) and not problem and self.ref() is not None
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(ready)

    def _accept_if_ready(self) -> None:
        if self.buttons.button(QDialogButtonBox.StandardButton.Ok).isEnabled():
            self.accept()


def unit_name_problem(name: str, others: list[str]) -> str:
    """Why ``name`` can't be a unit's name beside ``others``, or "" when it can."""
    if not name:
        return "A unit needs a name."
    if name.lower() == "lot":
        return "Lot is built in: every parcel is 1 lot."
    if name.lower() in {other.lower() for other in others}:
        return f"There is already a unit named {name}."
    return ""


def _muted(text: str) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setStyleSheet(f"color: {themed(MUTED)}")
    return label


def _columns(combos) -> str:
    return ", ".join(combo.ref().column for combo in combos if combo.ref() is not None) or "none"


class UnitList(QWidget):
    """Units of measure, one row each: its name (click to rename), the field that chooses its
    column, and a button that removes the row. A row can be ``locked`` (with the reason as its
    tooltip): its name and its removal are then fixed, as for a unit land tables may already use."""

    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._rows: list[tuple[QLineEdit, QWidget, QToolButton]] = []
        self._grid = QGridLayout()
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setColumnStretch(1, 1)
        self.problem = QLabel()
        self.problem.setWordWrap(True)
        self.problem.setStyleSheet(f"color: {themed(SEVERITY_COLORS[WARNING])}")
        self.problem.hide()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(self._grid)
        layout.addWidget(self.problem)

    def add(self, name: str, field: QWidget, locked: str = "") -> None:
        edit = QLineEdit(name)
        edit.setProperty("unit_name", name)
        edit.setMinimumWidth(140)
        remove = QToolButton()
        remove.setText("✕")
        remove.setAutoRaise(True)
        if locked:
            edit.setReadOnly(True)
            edit.setFrame(False)
            remove.setEnabled(False)
            for widget in (edit, remove):
                widget.setToolTip(locked)
        else:
            edit.setToolTip("Click to rename this unit")
            remove.setToolTip(f"Remove {name}")
            edit.editingFinished.connect(lambda edit=edit: self._renamed(edit))
            remove.clicked.connect(lambda _=False, edit=edit: self.remove(edit.property("unit_name")))
        self._rows.append((edit, field, remove))
        self._lay_out()
        self.changed.emit()

    def names(self) -> list[str]:
        return [edit.property("unit_name") for edit, _, _ in self._rows]

    def fields(self) -> dict:
        """Unit name -> its field, in the order shown."""
        return {edit.property("unit_name"): field for edit, field, _ in self._rows}

    def remove(self, name: str) -> None:
        row = next((r for r in self._rows if r[0].property("unit_name") == name), None)
        if row is None:
            return
        self._rows.remove(row)
        for widget in row:
            self._grid.removeWidget(widget)
            widget.deleteLater()
        self._lay_out()
        self._say("")
        self.changed.emit()

    def _renamed(self, edit: QLineEdit) -> None:
        old, new = edit.property("unit_name"), edit.text().strip()
        if new == old:
            edit.setText(old)  # drop stray spaces
            return
        problem = unit_name_problem(new, [n for n in self.names() if n != old])
        if problem:
            edit.setText(old)
            self._say(f"{problem} {old} keeps its name.")
            return
        edit.setText(new)
        edit.setProperty("unit_name", new)
        next(r[2] for r in self._rows if r[0] is edit).setToolTip(f"Remove {new}")
        self._say("")
        self.changed.emit()

    def _say(self, text: str) -> None:
        self.problem.setText(text)
        self.problem.setVisible(bool(text))

    def _lay_out(self) -> None:
        for i, (edit, field, remove) in enumerate(self._rows):
            self._grid.addWidget(edit, i, 0)
            self._grid.addWidget(field, i, 1)
            self._grid.addWidget(remove, i, 2)


def _column_summary(ref: ColumnRef) -> str:
    """A line about a numeric column's values, to tell a frontage column from a look-alike."""
    try:
        values = read_columns(ref.file, [ref.column]).to_series().cast(pl.Float64, strict=False)
    except Exception:  # noqa: BLE001 - the summary is a help, not a requirement
        return f"{ref.column}: the values could not be read."
    present = values.drop_nulls()
    filled = present.filter(present != 0)
    if filled.is_empty():
        return f"{ref.column}: no parcel has a value other than zero ({len(values):,} rows)."
    return (f"{ref.column}: a value other than zero on {len(filled):,} of {len(values):,} rows; "
            f"typical {number(filled.median())}, largest {number(filled.max())}.")


# --- Page 1: files and roles ---------------------------------------------------------------


class FilesPage(QWizardPage):
    COL_FILE, COL_ROWS, COL_COLUMNS = 0, 1, 2
    ROLE_COLUMNS = {ROLE_PARCELS: 3, ROLE_SALES: 4, ROLE_ATTRIBUTES: 5}
    EXCLUSIVE = (ROLE_PARCELS, ROLE_SALES)

    def __init__(self, wizard: UploadWizard):
        super().__init__()
        self._wizard = wizard
        self.setTitle("Input files")
        self.setSubTitle("Add your data files and say what each one contains. One file can play several roles. "
                         "The parcel geometry file must contain parcel shapes; its other columns are available "
                         "as parcel attributes.")

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["File", "Rows", "Columns", *ROLE_LABELS.values()])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.itemChanged.connect(self._role_changed)

        add = QPushButton("Add files…")
        add.clicked.connect(self._add_clicked)
        remove = QPushButton("Remove")
        remove.clicked.connect(self._remove_clicked)
        open_session = QPushButton("Open an existing session instead…")
        open_session.clicked.connect(self._open_session)
        self.problem = QLabel()
        self.problem.setStyleSheet(f"color: {themed(SEVERITY_COLORS[WARNING])}")

        buttons = QHBoxLayout()
        buttons.addWidget(add)
        buttons.addWidget(remove)
        buttons.addStretch()
        buttons.addWidget(open_session)
        layout = QVBoxLayout(self)
        layout.addWidget(self.table)
        layout.addLayout(buttons)
        layout.addWidget(self.problem)

    def add_files(self, paths: list[str]) -> None:
        for path in paths:
            path = str(Path(path).resolve())
            if path in self._wizard.infos:
                continue
            try:
                info = run_with_progress(self, f"Reading {_name(path)}…", lambda p=path: inspect(p))
            except Exception as exc:  # noqa: BLE001 - report any read failure to the user
                QMessageBox.warning(self, "Could not read file", f"{_name(path)}:\n{exc}")
                continue
            self._wizard.infos[path] = info
            self._append_row(info, suggest_roles(info))
        self._enforce_single_parcels()
        self.completeChanged.emit()

    def _append_row(self, info: SourceInfo, roles: list[str]) -> None:
        self.table.blockSignals(True)
        row = self.table.rowCount()
        self.table.insertRow(row)
        name = QTableWidgetItem(info.name)
        name.setData(Qt.ItemDataRole.UserRole, str(info.path))
        name.setToolTip(str(info.path) + ("" if info.geometry_column else "\n(no geometry)"))
        self.table.setItem(row, self.COL_FILE, name)
        self.table.setItem(row, self.COL_ROWS, QTableWidgetItem(f"{info.n_rows:,}"))
        self.table.setItem(row, self.COL_COLUMNS, QTableWidgetItem(f"{len(info.columns):,}"))
        for role, column in self.ROLE_COLUMNS.items():
            item = QTableWidgetItem()
            flags = Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled
            if role == ROLE_PARCELS and not info.geometry_column:
                flags = Qt.ItemFlag.NoItemFlags
            item.setFlags(flags)
            item.setCheckState(Qt.CheckState.Checked if role in roles else Qt.CheckState.Unchecked)
            self.table.setItem(row, column, item)
        self.table.blockSignals(False)
        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)

    def _enforce_single_parcels(self) -> None:
        """If several files were suggested as parcel geometry, keep only the first."""
        seen = False
        self.table.blockSignals(True)
        for row in range(self.table.rowCount()):
            item = self.table.item(row, self.ROLE_COLUMNS[ROLE_PARCELS])
            if item.checkState() == Qt.CheckState.Checked:
                if seen:
                    item.setCheckState(Qt.CheckState.Unchecked)
                    self.table.item(row, self.ROLE_COLUMNS[ROLE_ATTRIBUTES]).setCheckState(Qt.CheckState.Checked)
                seen = True
        self.table.blockSignals(False)

    def _role_changed(self, item: QTableWidgetItem) -> None:
        role = next((r for r, c in self.ROLE_COLUMNS.items() if c == item.column()), None)
        if role in self.EXCLUSIVE and item.checkState() == Qt.CheckState.Checked:
            self.table.blockSignals(True)
            for row in range(self.table.rowCount()):
                if row != item.row():
                    self.table.item(row, item.column()).setCheckState(Qt.CheckState.Unchecked)
            self.table.blockSignals(False)
        self.completeChanged.emit()

    def _add_clicked(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Add data files", recent.folder(recent.DATA), FILE_FILTER)
        if paths:
            recent.remember_folder(recent.DATA, paths[0])
        self.add_files(paths)

    def _remove_clicked(self) -> None:
        for row in sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True):
            path = self.table.item(row, self.COL_FILE).data(Qt.ItemDataRole.UserRole)
            self._wizard.infos.pop(path, None)
            self.table.removeRow(row)
        self.completeChanged.emit()

    def _open_session(self) -> None:
        from .session_files import SESSION_FILTER

        path = QFileDialog.getOpenFileName(self, "Open session", recent.folder(recent.SESSIONS), SESSION_FILTER)[0]
        if path:
            self._wizard.session_path = path
            self._wizard.reject()

    def file_specs(self) -> list[FileSpec]:
        specs = []
        for row in range(self.table.rowCount()):
            path = self.table.item(row, self.COL_FILE).data(Qt.ItemDataRole.UserRole)
            roles = [r for r, c in self.ROLE_COLUMNS.items()
                     if self.table.item(row, c).checkState() == Qt.CheckState.Checked]
            if roles:
                specs.append(FileSpec(path, roles))
        return specs

    def isComplete(self) -> bool:
        specs = self.file_specs()
        parcels = [s for s in specs if ROLE_PARCELS in s.roles]
        if not parcels:
            self.problem.setText("Choose the file that contains parcel geometry.")
            return False
        self.problem.setText("" if any(ROLE_SALES in s.roles for s in specs)
                             else "No sales file is selected. Metrics need sales; you can continue without them.")
        return True


# --- Page 2: column mapping ---------------------------------------------------------------


class ColumnsPage(QWizardPage):
    def __init__(self, wizard: UploadWizard):
        super().__init__()
        self._wizard = wizard
        self._built_for: list | None = None
        self.setTitle("What the columns mean")
        self.setSubTitle("Choices are pre-filled from column names where possible. Check each section, and click "
                         "Looks right when it is.")
        self._wheel = WheelGuard(self, always=True)
        self.checks = SectionChecks()
        self.checks.changed.connect(self.completeChanged)
        self.completeChanged.connect(self._show_state)
        layout = QVBoxLayout(self)
        layout.addWidget(self.checks)

    # Options ---------------------------------------------------------------------------

    def _parcel_options(self, kinds=None) -> list[tuple[ColumnRef, str]]:
        files = self._parcel_level_files()
        options = []
        for path in files:
            for column, kind in self._wizard.infos[path].columns.items():
                if kinds is None or kind in kinds:
                    label = column if len(files) == 1 else f"{column}  ({_name(path)})"
                    options.append((ColumnRef(path, column), label))
        return options

    def _file_options(self, path: str, kinds=None) -> list[tuple[ColumnRef, str]]:
        return [(ColumnRef(path, c), c) for c, k in self._wizard.infos[path].columns.items()
                if kinds is None or k in kinds]

    def _parcel_level_files(self) -> list[str]:
        specs = self._wizard.files_page.file_specs()
        parcel = [s.path for s in specs if ROLE_PARCELS in s.roles]
        return parcel + [s.path for s in specs if ROLE_ATTRIBUTES in s.roles and s.path not in parcel]

    def _suggested(self, field_id: str, options: list[tuple[ColumnRef, str]]) -> ColumnRef | None:
        """Suggest among options, preferring the parcel file."""
        by_file: dict[str, dict[str, str]] = {}
        for ref, _ in options:
            by_file.setdefault(ref.file, {})[ref.column] = self._wizard.infos[ref.file].columns[ref.column]
        for path, columns in by_file.items():
            if name := suggest(field_id, columns):
                return ColumnRef(path, name)
        return None

    # Building the form ----------------------------------------------------------------------

    def initializePage(self) -> None:
        specs = self._wizard.files_page.file_specs()
        signature = [(s.path, sorted(s.roles)) for s in specs]
        if signature == self._built_for:
            return  # keep the user's choices when coming back
        self._built_for = signature
        previous = self._wizard.config  # choices made before going back and changing files

        self.checks.clear()
        self._labels: list[QLabel] = []
        numeric = (*NUMERIC, TEXT)
        parcel_file = next(s.path for s in specs if ROLE_PARCELS in s.roles)
        self.sales_file = next((s.path for s in specs if ROLE_SALES in s.roles), None)

        # Keys
        form = QFormLayout()
        self.keys: dict[str, ColumnCombo] = {}  # by file, the parcel file first
        for path in self._parcel_level_files():
            options = self._file_options(path, (TEXT, *NUMERIC))
            combo = self.keys[path] = ColumnCombo(options, required=True)
            combo.set_ref(self._suggested("key", options))
            self._row(form, f"Key in {_name(path)}:", combo)
        self.parcel_key = self.keys[parcel_file]
        self.attribute_keys = {path: combo for path, combo in self.keys.items() if path != parcel_file}
        self.checks.add("Parcel keys", "Parcel keys", form, summary=lambda: _columns(self.keys.values()),
                        needs=lambda: [(combo, f"choose the key in {_name(path)}") for path, combo in self.keys.items()
                                       if combo.ref() is None])

        # Sales
        self._sales_check = None
        if self.sales_file:
            form = QFormLayout()
            self.sale_key = self._sales_combo("key", (TEXT, *NUMERIC))
            self.sale_price = self._sales_combo(SALE_PRICE, numeric)
            self.sale_date = self._sales_combo(SALE_DATE, (DATE, TEXT, *NUMERIC))
            self.sale_vacant = self._sales_combo(SALE_VACANT, (BOOLEAN, TEXT, *NUMERIC))
            self.vacant_value = ChoiceCombo()
            self.vacant_value.setEditable(True)
            self.vacant_value.lineEdit().setPlaceholderText("Choose the value that means a vacant sale")
            self._row(form, "Parcel key:", self.sale_key)
            self._row(form, "Sale price (time-adjusted):", self.sale_price)
            self._row(form, "Sale date:", self.sale_date)
            self._row(form, "Vacant/improved indicator:", self.sale_vacant)
            self._row(form, "Vacant when the value is:", self.vacant_value)
            self._sales_check = self.checks.add(
                "Sales", f"Sales ({_name(self.sales_file)})", form, needs=self._sales_needs,
                summary=lambda: f"{_columns([self.sale_key, self.sale_price, self.sale_date, self.sale_vacant])} · "
                                f"vacant is {self._vacant_text()}")
            self._fill_vacant_values()
            self.vacant_value.editTextChanged.connect(self.completeChanged)
            self.sale_vacant.currentIndexChanged.connect(self._fill_vacant_values)

        # Costs
        form = QFormLayout()
        cost_options = self._parcel_options(numeric)
        form.addRow(_muted("Building only, excluding land. Several columns are summed."))
        self.replacement = self._picker(form, "Replacement cost:", REPLACEMENT_COST, cost_options)
        self.depreciated = self._picker(form, "Depreciated cost:", DEPRECIATED_COST, cost_options)
        self._add_pickers("Improvement costs", "Improvement costs", form, self.replacement, self.depreciated)

        # Current roll values
        form = QFormLayout()
        form.addRow(_muted("Several columns are summed."))
        self.roll_building = self._picker(form, "Assessed building value:", ROLL_BUILDING, cost_options)
        self.roll_land = self._picker(form, "Assessed land value:", ROLL_LAND, cost_options)
        form.addRow(_muted(
            "The existing assessment's split of value between building and land. Used only to audit "
            "that split (is location value booked as building?) and to compare the roll with your "
            "land tables; it never sets land values. The building audit compares against the "
            "depreciated cost above, so it's only meaningful if that cost is location-free (cost "
            "book only, no neighborhood or market factor)."))
        self._add_pickers("Current roll values", "Current roll values (optional)", form, self.roll_building,
                          self.roll_land)

        # Units of measure
        units = QVBoxLayout()
        self.unit_list = UnitList()
        self._unit_options = cost_options
        for name in DEFAULT_UNITS:
            self._add_unit_row(name)
        self.unit_list.changed.connect(self.completeChanged)
        add_unit = QPushButton("Add another unit of measure…")
        add_unit.setAutoDefault(False)
        add_unit.clicked.connect(self._add_unit_clicked)
        units.addWidget(_muted("Lot is automatic: every parcel is 1 lot. Click a unit's name to rename it; ✕ removes "
                               "a unit you don't need."))
        units.addWidget(self.unit_list)
        units.addWidget(add_unit, alignment=Qt.AlignmentFlag.AlignLeft)
        self.checks.add(
            "Units of measure", "Units of measure (optional)", units,
            blanks=lambda: sum(combo.ref() is None for combo in self.unit_combos.values()),
            summary=lambda: ", ".join(n for n, combo in self.unit_combos.items() if combo.ref()) or "lot only")

        # Neighborhoods
        form = QFormLayout()
        self.neighborhood = ColumnCombo(self._parcel_options((TEXT, *NUMERIC)), allow_none=True)
        self._row(form, "Start from:", self.neighborhood)
        form.addRow(_muted("Each distinct value becomes a neighborhood under \"Everything\"."))
        self.checks.add("Existing neighborhoods", "Existing neighborhoods (optional)", form,
                        blanks=lambda: int(self.neighborhood.ref() is None),
                        summary=lambda: _columns([self.neighborhood]))

        widest = max(label.sizeHint().width() for label in self._labels)
        for label in self._labels:  # so that the choices line up from one section to the next
            label.setMinimumWidth(widest)
        if previous is not None:
            self._restore(previous)
        for check in self.checks.checks:
            check.checked = False  # the guesses are new, and so is what there is to check
        self.checks.scroll.verticalScrollBar().setValue(0)
        self.completeChanged.emit()

    def _row(self, form: QFormLayout, text: str, choice: QWidget) -> None:
        label = QLabel(text)
        self._labels.append(label)
        form.addRow(label, choice)
        self._wheel.watch(choice)
        if isinstance(choice, ColumnCombo):
            choice.currentIndexChanged.connect(self.completeChanged)

    def _picker(self, form: QFormLayout, text: str, field_id: str, options) -> ColumnMultiPicker:
        picker = ColumnMultiPicker(options)
        suggestion = self._suggested(field_id, options)
        picker.set_refs([suggestion] if suggestion else [])
        picker.changed.connect(self.completeChanged)
        self._row(form, text, picker)
        return picker

    def _add_pickers(self, name: str, title: str, form: QFormLayout, *pickers: ColumnMultiPicker) -> None:
        self.checks.add(name, title, form, blanks=lambda: sum(not p.refs() for p in pickers),
                        summary=lambda: ", ".join(p.text() for p in pickers if p.refs()) or "none")

    def _sales_needs(self) -> list[tuple[QWidget, str]]:
        needs = [(combo, f"choose the {what}") for combo, what in (
            (self.sale_key, "sales file's parcel key"), (self.sale_price, "sale price"),
            (self.sale_date, "sale date"), (self.sale_vacant, "vacant/improved indicator")) if combo.ref() is None]
        if self.sale_vacant.ref() is not None and not self._vacant_text().strip():
            needs.append((self.vacant_value, "choose the value that means vacant"))
        return needs

    def _show_state(self) -> None:
        """Outline what must still be chosen, and say what is left to check."""
        needed = [choice for check in self.checks.checks for choice, _ in check.needs()]
        for choice in self.checks.findChildren(ChoiceCombo):
            choice.set_needed(choice in needed)
        self.checks.refresh()

    def _sales_combo(self, field_id: str, kinds) -> ColumnCombo:
        options = self._file_options(self.sales_file, kinds)
        combo = ColumnCombo(options, required=True)
        combo.set_ref(self._suggested(field_id, options))
        return combo

    def _fill_vacant_values(self) -> None:
        ref = self.sale_vacant.ref()
        self.vacant_value.clear()
        if ref is None:
            return
        try:
            values = distinct_values(read_columns(ref.file, [ref.column]).to_series())
        except Exception:  # noqa: BLE001 - leave the box editable if the read fails
            values = []
        self.vacant_value.addItems(values)
        # Never just the first: a wrong one silently swaps vacant and improved sales.
        suggested = suggest_vacant_value(ref.column, values)
        self.vacant_value.setCurrentIndex(-1 if suggested is None else self._vacant_index(suggested))
        if self._sales_check is not None:
            self._sales_check.checked = False  # a new guess, not looked at yet
        self.completeChanged.emit()

    def _vacant_index(self, value: str) -> int:
        return self.vacant_value.findText(value, Qt.MatchFlag.MatchExactly | Qt.MatchFlag.MatchCaseSensitive)

    def _vacant_text(self) -> str:
        """As typed, less stray spaces; but a value of the file's own is kept exactly, to match it."""
        text = self.vacant_value.currentText()
        return text if self._vacant_index(text) >= 0 else text.strip()

    @property
    def unit_combos(self) -> dict[str, ColumnCombo]:
        """Unit name -> the combo choosing its column, as currently named."""
        return self.unit_list.fields()

    def _add_unit_row(self, name: str, ref: ColumnRef | None = None) -> None:
        combo = ColumnCombo(self._unit_options, allow_none=True)
        combo.set_ref(ref or self._suggested(unit_field(name), self._unit_options))
        self._wheel.watch(combo)
        combo.currentIndexChanged.connect(self.completeChanged)
        self.unit_list.add(name, combo)

    def _add_unit_clicked(self) -> None:
        dialog = AddUnitDialog(self._unit_options, list(self.unit_combos), self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._add_unit_row(dialog.unit_name(), dialog.ref())

    def _restore(self, config: ImportConfig) -> None:
        """Re-apply earlier choices where the columns still exist."""
        for path, combo in self.keys.items():
            earlier = config.parcel_key if path == config.parcel_file else config.attribute_keys.get(path)
            if earlier is not None:
                combo.keep(ColumnRef(path, earlier))
        self.replacement.set_refs(config.replacement_cost)
        self.depreciated.set_refs(config.depreciated_cost)
        self.roll_building.set_refs(config.roll_building_value)
        self.roll_land.set_refs(config.roll_land_value)
        for name, ref in config.units.items():
            if name not in self.unit_combos:
                self._add_unit_row(name)
            self.unit_combos[name].set_ref(ref)
        self.neighborhood.set_ref(config.neighborhood)
        if config.sales and self.sales_file and config.sales_file == self.sales_file:
            for combo, column in ((self.sale_key, config.sales.key), (self.sale_price, config.sales.price),
                                  (self.sale_date, config.sales.date)):
                combo.keep(ColumnRef(self.sales_file, column))
            self.sale_vacant.set_ref(ColumnRef(self.sales_file, config.sales.vacant))
            if self.sale_vacant.ref() is not None:
                self.vacant_value.setCurrentText(config.sales.vacant_values[0])

    # Result ---------------------------------------------------------------------------------

    def isComplete(self) -> bool:
        """Once everything needed is chosen and every section checked off."""
        return bool(self.checks.checks) and self.checks.complete

    def build_config(self) -> ImportConfig:
        sales = None
        if self.sales_file:
            sales = SalesMapping(
                key=self.sale_key.ref().column,
                price=self.sale_price.ref().column,
                date=self.sale_date.ref().column,
                vacant=self.sale_vacant.ref().column,
                vacant_values=[self._vacant_text()],
            )
        return ImportConfig(
            files=self._wizard.files_page.file_specs(),
            parcel_key=self.parcel_key.ref().column,
            attribute_keys={path: combo.ref().column for path, combo in self.attribute_keys.items()},
            sales=sales,
            replacement_cost=self.replacement.refs(),
            depreciated_cost=self.depreciated.refs(),
            roll_building_value=self.roll_building.refs(),
            roll_land_value=self.roll_land.refs(),
            units={name: combo.ref() for name, combo in self.unit_combos.items() if combo.ref() is not None},
            neighborhood=self.neighborhood.ref(),
        )


# --- Page 3: review ---------------------------------------------------------------------------


class ReviewPage(QWizardPage):
    FIELD_COLUMNS = ["Field", "Column", "Values", "Missing", "Unreadable", "Zero", "Negative",
                     "Placeholder", "Outliers", "Handling", "Missing after", "Min", "Median", "Max"]

    def __init__(self, wizard: UploadWizard):
        super().__init__()
        self._wizard = wizard
        self.setTitle("Review the data")
        self.setSubTitle("Check the problems found and decide how to handle suspect values. Nothing is changed "
                         "unless you choose it here.")
        self.prepared: Prepared | None = None
        self.profiles: list[ColumnProfile] = []
        self.config: ImportConfig | None = None

        self.issues = QListWidget()
        self.issues.setMaximumHeight(140)
        self.fields = QTableWidget(0, len(self.FIELD_COLUMNS))
        self.fields.setHorizontalHeaderLabels(self.FIELD_COLUMNS)
        self.fields.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.fields.verticalHeader().setVisible(False)

        self.characteristics = QTableWidget(0, len(CHARACTERISTIC_COLUMNS))
        self.characteristics.setHorizontalHeaderLabels(CHARACTERISTIC_COLUMNS)
        self.characteristics.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.characteristics.verticalHeader().setVisible(False)
        self.only_review = QCheckBox("Only show columns that need review")
        self.only_review.setChecked(True)
        self.only_review.toggled.connect(self._filter_characteristics)
        characteristics = QWidget()
        c_layout = QVBoxLayout(characteristics)
        c_layout.addWidget(QLabel("How each parcel characteristic can be used in land table adjustment filters, "
                                  "and what it describes (a guess where filled in; nothing here is required)."))
        c_layout.addWidget(self.only_review)
        c_layout.addWidget(self.characteristics)

        tabs = QTabWidget()
        tabs.addTab(self.fields, "Mapped fields")
        tabs.addTab(characteristics, "Characteristics")
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Problems found:"))
        layout.addWidget(self.issues)
        layout.addWidget(tabs, 1)

    def initializePage(self) -> None:
        config = self._wizard.columns_page.build_config()
        if self.config is not None:  # keep review choices when returning to this page
            config.cleaning = dict(self.config.cleaning)
            config.characteristic_kinds = dict(self.config.characteristic_kinds)
            config.field_categories = dict(self.config.field_categories or {})
            if config.sales and self.config.sales and config.sales.date == self.config.sales.date:
                config.sales.date_format = self.config.sales.date_format
        self.config = config
        self._analyze(profile=True)

    def _analyze(self, profile: bool) -> None:
        config, infos = self.config, self._wizard.infos

        def work():
            prepared = prepare(config)
            profiles = profile_characteristics(config, infos) if profile else None
            guess = {}
            if profile:
                # The kinds the table is about to suggest, so the guess looks at the same columns.
                suggested = replace(config, characteristic_kinds={
                    p.config_key: p.suggested for p in profiles} | config.characteristic_kinds)
                guess = guess_field_categories(suggested, vacant_parcel_keys(prepared.parcels, prepared.sales))
            return prepared, profiles, guess

        try:
            prepared, profiles, guess = run_with_progress(self, "Analyzing data…", work)
        except Exception as exc:  # noqa: BLE001 - show any read/convert failure
            QMessageBox.critical(self, "Could not analyze data", str(exc))
            self.prepared = None
            self.completeChanged.emit()
            return
        self.prepared = prepared
        if profiles is not None:
            self.profiles = profiles
            # A starting point only: anything the user has already chosen stands.
            config.field_categories = guess | (config.field_categories or {})
            self._show_characteristics()
        self._show_issues()
        self._show_fields()
        self.completeChanged.emit()

    # Issues ------------------------------------------------------------------------------

    def _show_issues(self) -> None:
        self.issues.clear()
        issues = list(self.prepared.issues)
        if self.config.neighborhood is not None:
            codes = self.prepared.parcels[NEIGHBORHOOD].drop_nulls()
            n = codes.filter(codes.str.strip_chars() != "").n_unique()
            issues.append(Issue(INFO, f"{n:,} neighborhoods will be imported."))
        for issue in sorted(issues, key=lambda i: (ERROR, WARNING, INFO).index(i.severity)):
            item = QListWidgetItem(f"{issue.severity.upper()}: {issue.message}")
            item.setForeground(QBrush(QColor(themed(SEVERITY_COLORS[issue.severity]))))
            self.issues.addItem(item)
        if not issues:
            self.issues.addItem("No problems found.")

    # Mapped fields ------------------------------------------------------------------------------

    def _field_rows(self) -> list[tuple[str, str, str, pl.Series | None]]:
        """(field id, label, source column label, values) for every mapped field."""
        rows = []
        config, prepared = self.config, self.prepared
        if config.sales and prepared.sales is not None:
            rows += [(SALE_PRICE, "Sale price", config.sales.price, prepared.sales["price"]),
                     (SALE_DATE, "Sale date", config.sales.date, prepared.sales["date"]),
                     (SALE_VACANT, "Vacant indicator", config.sales.vacant, prepared.sales["vacant"])]
        sources = {REPLACEMENT_COST: config.replacement_cost, DEPRECIATED_COST: config.depreciated_cost,
                   ROLL_BUILDING: config.roll_building_value, ROLL_LAND: config.roll_land_value}
        sources.update({unit_field(name): [ref] for name, ref in config.units.items()})
        labels = {REPLACEMENT_COST: "Replacement cost", DEPRECIATED_COST: "Depreciated cost",
                  ROLL_BUILDING: "Roll building value", ROLL_LAND: "Roll land value"}
        for field_id, refs in sources.items():
            if refs:
                label = labels.get(field_id, field_id.removeprefix("unit:"))
                rows.append((field_id, label, " + ".join(r.column for r in refs), prepared.parcels[field_id]))
        if config.neighborhood:
            rows.append((NEIGHBORHOOD, "Neighborhood", config.neighborhood.column, prepared.parcels[NEIGHBORHOOD]))
        return rows

    def _show_fields(self) -> None:
        rows = self._field_rows()
        self.fields.setRowCount(len(rows))
        for r, (field_id, label, source, values) in enumerate(rows):
            cells = {0: label, 1: source, 2: f"{len(values):,}", 3: f"{values.null_count():,}"}
            if field_id == SALE_DATE:
                cells.update({4: f"{self.prepared.unparseable.get(SALE_DATE, 0):,}",
                              11: str(values.min() or ""), 13: str(values.max() or "")})
                self.fields.setCellWidget(r, 9, self._date_format_combo())
            elif field_id == SALE_VACANT:
                cells[2] = f"{int(values.sum()):,} vacant · {int((~values).sum()):,} improved"
            elif field_id == NEIGHBORHOOD:
                cells[2] = f"{values.drop_nulls().n_unique():,} distinct"
            else:
                stats = numeric_stats(values, self.prepared.unparseable.get(field_id, 0))
                cells.update({4: f"{stats.unparseable:,}", 5: f"{stats.zero:,}", 6: f"{stats.negative:,}",
                              7: f"{stats.placeholder:,}", 8: f"{stats.outlier:,}",
                              11: number(stats.minimum), 12: number(stats.median), 13: number(stats.maximum)})
                self.fields.setCellWidget(r, 9, self._cleaning_widget(field_id, values, stats, r))
                self._update_missing_after(r, field_id, values, stats)
            for c, text in cells.items():
                item = QTableWidgetItem(text)
                if c in (4, 5, 6, 7, 8) and text not in ("", "0"):
                    item.setForeground(QBrush(QColor(themed(SEVERITY_COLORS[WARNING]))))
                self.fields.setItem(r, c, item)
            if field_id not in (SALE_DATE, SALE_VACANT, NEIGHBORHOOD) and stats.low_fence is not None:
                self.fields.item(r, 8).setToolTip(f"Outside {number(stats.low_fence)} to {number(stats.high_fence)} "
                                                  "(3 × IQR of log values)")
        self.fields.resizeColumnsToContents()

    def _date_format_combo(self) -> QWidget:
        combo = QComboBox()
        if self.prepared.date_format is None:
            combo.addItem("Stored as dates", None)
            combo.setEnabled(False)
            return combo
        for fmt, example in DATE_FORMATS.items():
            combo.addItem(f"Format: {example}", fmt)
        combo.setCurrentIndex(combo.findData(self.prepared.date_format))
        combo.currentIndexChanged.connect(lambda: self._date_format_changed(combo.currentData()))
        return combo

    def _date_format_changed(self, fmt: str) -> None:
        self.config.sales.date_format = fmt
        self._analyze(profile=False)

    def _cleaning_widget(self, field_id: str, values: pl.Series, stats, row: int) -> QWidget:
        cleaning = self.config.cleaning.setdefault(field_id, Cleaning())
        counts = {"zero": stats.zero, "negative": stats.negative, "placeholder": stats.placeholder,
                  "outlier": stats.outlier}

        rules = QToolButton()
        rules.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(rules)
        for rule in MISSING_RULES:
            action = menu.addAction(f"{RULE_LABELS[rule]} ({counts[rule]:,})")
            action.setCheckable(True)
            action.setChecked(rule in cleaning.missing)
            action.setEnabled(counts[rule] > 0 or rule in cleaning.missing)
            action.setData(rule)
        rules.setMenu(menu)

        fill = QComboBox()
        fill.addItem("Don't fill", FILL_NONE)
        fill.addItem("Fill: 0", FILL_ZERO)
        fill.addItem("Fill: median", FILL_MEDIAN)
        fill.addItem("Fill: value…", FILL_VALUE)
        fill.setToolTip("How to fill missing values")
        fill.setCurrentIndex(fill.findData(cleaning.fill))
        if cleaning.fill == FILL_VALUE:
            fill.setItemText(3, f"Fill: {cleaning.value:g}")

        def refresh_text():
            chosen = [RULE_LABELS[r].split()[0].lower() for r in cleaning.missing]
            rules.setText("As missing: " + (", ".join(chosen) if chosen else "none"))
            rules.setToolTip("Values to treat as missing before filling")

        def rules_changed():
            cleaning.missing = [a.data() for a in menu.actions() if a.isChecked()]
            refresh_text()
            self._update_missing_after(row, field_id, values, stats)

        def fill_changed():
            mode = fill.currentData()
            if mode == FILL_VALUE:
                value, ok = QInputDialog.getDouble(self, "Fill missing values", "Value:", cleaning.value or 0.0,
                                                   -1e15, 1e15, 4)
                if not ok:
                    fill.blockSignals(True)
                    fill.setCurrentIndex(fill.findData(cleaning.fill))
                    fill.blockSignals(False)
                    return
                cleaning.value = value
                fill.setItemText(3, f"Fill: {value:g}")
            cleaning.fill = mode
            self._update_missing_after(row, field_id, values, stats)

        for action in menu.actions():
            action.toggled.connect(rules_changed)
        fill.currentIndexChanged.connect(fill_changed)
        refresh_text()

        widget = QWidget()
        layout = QHBoxLayout(widget)
        layout.setContentsMargins(2, 0, 2, 0)
        layout.addWidget(rules)
        layout.addWidget(fill)
        return widget

    def _update_missing_after(self, row: int, field_id: str, values: pl.Series, stats) -> None:
        cleaned = clean_numeric(values, stats, self.config.cleaning.get(field_id, Cleaning()))
        self.fields.setItem(row, 10, QTableWidgetItem(f"{cleaned.null_count():,}"))

    # Characteristics ----------------------------------------------------------------------------

    def _show_characteristics(self) -> None:
        show_characteristics(self.characteristics, self.profiles, self.config.characteristic_kinds,
                             self.config.field_categories)
        self._filter_characteristics()

    def _filter_characteristics(self) -> None:
        only = self.only_review.isChecked()
        for r, p in enumerate(self.profiles):
            self.characteristics.setRowHidden(r, only and not p.review)

    def isComplete(self) -> bool:
        return self.prepared is not None and not self.prepared.blocking


# --- Wizard -----------------------------------------------------------------------------------


class UploadWizard(QWizard):
    def __init__(self, files: list[str] | None = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Land Painter — New session")
        self.setWizardStyle(QWizard.WizardStyle.ModernStyle)
        self.setOption(QWizard.WizardOption.NoBackButtonOnStartPage)
        self.setButtonText(QWizard.WizardButton.FinishButton, "Load")
        self.resize(1300, 820)
        self.infos: dict[str, SourceInfo] = {}
        self.session_path: str | None = None  # set if the user chose to open a session instead

        self.files_page = FilesPage(self)
        self.columns_page = ColumnsPage(self)
        self.review_page = ReviewPage(self)
        self.addPage(self.files_page)
        self.addPage(self.columns_page)
        self.addPage(self.review_page)
        if files:
            self.files_page.add_files(files)

    @property
    def config(self) -> ImportConfig | None:
        """The configuration as reviewed so far (complete once the wizard is accepted)."""
        return self.review_page.config

    def prepared(self) -> Prepared | None:
        return self.review_page.prepared
