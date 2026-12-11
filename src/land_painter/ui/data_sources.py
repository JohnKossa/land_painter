"""Data sources of an open session: add a parcel attribute file, or replace a file with a newer version.

Both produce a new ImportConfig; the main window rebuilds the session from it
(``Session.rebuild``), replaying the journal, so no work is lost. Parcels and
sales must stay the same; attribute columns can change freely.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QGuiApplication
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from ..data.config import (
    DEFAULT_UNITS,
    ROLE_ATTRIBUTES,
    ROLE_PARCELS,
    ColumnRef,
    ImportConfig,
    suggest,
    unit_field,
)
from ..data.review import ERROR, ColumnProfile, KeyMatch, match_attribute_keys, profile_file
from ..data.sources import FILE_FILTER, NUMERIC, TEXT, SourceInfo, inspect
from ..session import Session
from .upload import CHARACTERISTIC_COLUMNS, KIND_LABELS, ROLE_LABELS, SEVERITY_COLORS, show_characteristics

KEEP = "__keep__"


def _name(path: str) -> str:
    return Path(path).name


def _copy(config: ImportConfig) -> ImportConfig:
    return ImportConfig.from_json(config.to_json())


def _busy(work):
    QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
    try:
        return work()
    finally:
        QGuiApplication.restoreOverrideCursor()


# --- Add an attribute file ----------------------------------------------------------------------


class AddSourceDialog(QDialog):
    """Choose how a new parcel attribute file joins the session and what its columns are used for."""

    def __init__(self, session: Session, path: str, info: SourceInfo, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Add {info.name}")
        self.resize(1000, 720)
        self._session = session
        self._path = path
        self._info = info
        self._base = session.dataset.config
        self._kinds: dict[str, str] = {}
        self._profiles: list[ColumnProfile] = []
        self.match: KeyMatch | None = None

        key_options = [c for c, kind in info.columns.items() if kind in (TEXT, *NUMERIC)]
        self.key = QComboBox()
        self.key.addItems(key_options)
        guess = self._base.parcel_key if self._base.parcel_key in key_options else suggest("key", info.columns)
        if guess:
            self.key.setCurrentText(guess)
        self.match_label = QLabel()
        self.match_label.setWordWrap(True)
        self.issues = QListWidget()
        self.issues.setMaximumHeight(90)
        key_box = QGroupBox("Join to parcels")
        key_form = QFormLayout(key_box)
        key_form.addRow("Parcel key column in this file:", self.key)
        key_form.addRow(self.match_label)
        key_form.addRow(self.issues)

        self.characteristics = QTableWidget(0, len(CHARACTERISTIC_COLUMNS))
        self.characteristics.setHorizontalHeaderLabels(CHARACTERISTIC_COLUMNS)
        self.characteristics.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.characteristics.verticalHeader().setVisible(False)
        char_box = QGroupBox("Characteristics: how each column can be used in land table adjustments")
        QVBoxLayout(char_box).addWidget(self.characteristics)

        self._unit_combos: dict[str, QComboBox] = {}
        self._units_form = QFormLayout()
        units_box = QGroupBox("Units of measure (optional)")
        units_layout = QVBoxLayout(units_box)
        units_layout.addWidget(QLabel(
            "Point a unit at a column of this file. Changing a unit that is already mapped revalues every "
            "land table priced or counted per that unit."))
        units_layout.addLayout(self._units_form)
        add_unit = QPushButton("Add unit…")
        add_unit.clicked.connect(self._add_unit_clicked)
        units_layout.addWidget(add_unit, alignment=Qt.AlignmentFlag.AlignLeft)
        for name in dict.fromkeys([*self._base.units, *DEFAULT_UNITS]):
            self._add_unit_row(name)

        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Add to session")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(f"<b>{info.name}</b> — {info.n_rows:,} rows, {len(info.columns)} columns"))
        layout.addWidget(key_box)
        layout.addWidget(char_box, 1)
        layout.addWidget(units_box)
        layout.addWidget(self.buttons)

        self.key.currentTextChanged.connect(self._key_changed)
        self._key_changed()

    # --- Key and characteristics --------------------------------------------------------------

    def _key_changed(self) -> None:
        key = self.key.currentText()
        if not key:
            self.match = None
            self.match_label.setText("This file has no column that could hold parcel IDs.")
            self._update_ok()
            return
        parcel_keys = self._session.dataset.parcels["key"]
        self.match = _busy(lambda: match_attribute_keys(self._base, self._path, key, parcel_keys))
        m = self.match
        share = m.matched / m.parcels if m.parcels else 0
        self.match_label.setText(f"{m.matched:,} of {m.parcels:,} parcels ({share:.1%}) have a row in this file.")
        self.issues.clear()
        for issue in m.issues:
            item = QListWidgetItem(issue.message)
            item.setForeground(QBrush(QColor(SEVERITY_COLORS[issue.severity])))
            self.issues.addItem(item)
        self.issues.setVisible(bool(m.issues))

        self._profiles = _busy(lambda: profile_file(self._path, self._info, key))
        self._kinds = {}
        show_characteristics(self.characteristics, self._profiles, self._kinds)
        self.characteristics.hideColumn(1)  # every row is this one file
        self.characteristics.horizontalHeader().setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        for name, combo in self._unit_combos.items():
            self._fill_unit_combo(name, combo)
        self._update_ok()

    def _update_ok(self) -> None:
        ok = self.match is not None and not any(i.severity == ERROR for i in self.match.issues)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(ok)

    # --- Units ------------------------------------------------------------------------------

    def _numeric_columns(self) -> dict[str, str]:
        key = self.key.currentText()
        return {c: kind for c, kind in self._info.columns.items() if kind in NUMERIC and c != key}

    def _add_unit_row(self, name: str) -> None:
        combo = QComboBox()
        self._unit_combos[name] = combo
        self._fill_unit_combo(name, combo)
        self._units_form.addRow(f"{name}:", combo)

    def _fill_unit_combo(self, name: str, combo: QComboBox) -> None:
        current = self._base.units.get(name)
        chosen = combo.currentData()
        combo.blockSignals(True)
        combo.clear()
        combo.addItem(f"Keep: {current.column} ({_name(current.file)})" if current else "(not mapped)", KEEP)
        columns = self._numeric_columns()
        for column in columns:
            combo.addItem(column, column)
        if chosen and combo.findData(chosen) >= 0:
            combo.setCurrentIndex(combo.findData(chosen))
        elif current is None and (guess := suggest(unit_field(name), columns)):
            combo.setCurrentIndex(combo.findData(guess))  # a suggestion for an unmapped unit only
        combo.blockSignals(False)

    def _add_unit_clicked(self) -> None:
        name, ok = QInputDialog.getText(self, "Add unit of measure", "Unit name (e.g. Waterfront frontage):")
        name = name.strip()
        if not ok or not name:
            return
        if name in self._unit_combos:
            QMessageBox.information(self, "Unit exists", f"There is already a unit named {name}.")
            return
        self._add_unit_row(name)

    # --- Result -------------------------------------------------------------------------------

    def unit_changes(self) -> dict[str, str]:
        """Unit name -> column of this file, for each unit the user pointed at it."""
        return {name: combo.currentData() for name, combo in self._unit_combos.items()
                if combo.currentData() not in (None, KEEP)}

    def build_config(self) -> ImportConfig:
        config = _copy(self._base)
        kinds = {key.split("::", 1)[1]: kind for key, kind in self._kinds.items()}  # keyed path::column
        config.add_attribute_file(self._path, self.key.currentText(), kinds)
        for name, column in self.unit_changes().items():
            config.units[name] = ColumnRef(self._path, column)
        return config

    def summary(self) -> str:
        used = sum(1 for kind in self._kinds.values() if kind != "unused")
        lines = [f"Added {_name(self._path)}: {self.match.matched:,} parcels matched, "
                 f"{used} characteristics available to adjustments."]
        for name, column in self.unit_changes().items():
            was = self._base.units.get(name)
            lines.append(f"{name} now reads {column}" + (f" (was {was.column})." if was else "."))
        return "\n".join(lines)


# --- Replace a file with a newer version -----------------------------------------------------------


def plan_replacement(session: Session, old: str, new: str, info: SourceInfo) -> tuple[ImportConfig, list[str]]:
    """The config with ``old`` replaced by ``new``, and notes for the user.

    Raises ValueError listing the columns the session needs that ``new`` lacks: every mapped
    column, and every characteristic a journaled land table uses (it must replay).
    """
    base = session.dataset.config
    if any(f.path == new for f in base.files):
        raise ValueError(f"{_name(new)} is already part of this session.")
    available = set(info.columns)
    used = {key.split("::", 1)[1] for key in session.referenced_fields() if key.split("::", 1)[0] == old}
    missing = sorted((base.mapped_columns(old) | used) - available)
    if missing:
        raise ValueError(f"{_name(new)} is missing columns this session uses: {', '.join(missing)}.")

    config = _copy(base)
    notes: list[str] = []
    if old in base.parcel_level_files():
        dropped = sorted(key.split("::", 1)[1] for key in base.characteristic_kinds
                         if key.split("::", 1)[0] == old and key.split("::", 1)[1] not in available)
        for column in dropped:
            del config.characteristic_kinds[f"{old}::{column}"]
        if dropped:
            notes.append(f"No longer available (not used by any land table): {', '.join(dropped)}.")
    config.relocate(old, new)
    if old in base.parcel_level_files():
        known = {key.split("::", 1)[1] for key in config.characteristic_kinds if key.split("::", 1)[0] == new}
        key = config.key_for(new)
        fresh = [p for p in profile_file(new, info, key) if p.ref.column not in known]
        for p in fresh:
            config.characteristic_kinds[p.config_key] = p.suggested
        if fresh:
            notes.append("New columns: " + ", ".join(
                f"{p.ref.column} ({KIND_LABELS[p.suggested]})" for p in fresh) + ".")
    return config, notes


# --- The sources list -------------------------------------------------------------------------------


class DataSourcesDialog(QDialog):
    """Lists the session's input files. Accepting means ``config`` should be applied (rebuilt)."""

    COLUMNS = ["File", "Used for", "Parcel key column", "Folder"]

    def __init__(self, session: Session, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Data sources")
        self.resize(900, 360)
        self._session = session
        self.config: ImportConfig | None = None
        self.summary = ""

        config = session.dataset.config
        self.table = QTableWidget(len(config.files), len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        for r, spec in enumerate(config.files):
            roles = [ROLE_LABELS[role] for role in spec.roles if not (
                role == ROLE_ATTRIBUTES and ROLE_PARCELS in spec.roles)]  # the parcel file always has attributes
            key = config.key_for(spec.path) if spec.path in config.parcel_level_files() else (
                config.sales.key if config.sales and spec.path == config.sales_file else "")
            for c, text in enumerate([_name(spec.path), ", ".join(roles), key, str(Path(spec.path).parent)]):
                item = QTableWidgetItem(text)
                item.setData(Qt.ItemDataRole.UserRole, spec.path)
                self.table.setItem(r, c, item)
        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setStretchLastSection(True)

        add = QPushButton("Add parcel attribute file…")
        add.setToolTip("Join another file of parcel characteristics (e.g. updated frontages) to this session.")
        add.clicked.connect(self._add)
        self.replace = QPushButton("Replace with newer version…")
        self.replace.setToolTip("Swap the selected file for an updated copy. Parcels and sales must not change.")
        self.replace.setEnabled(False)
        self.replace.clicked.connect(self._replace)
        self.table.itemSelectionChanged.connect(
            lambda: self.replace.setEnabled(bool(self.table.selectedItems())))
        close = QPushButton("Close")
        close.clicked.connect(self.reject)

        buttons = QHBoxLayout()
        buttons.addWidget(add)
        buttons.addWidget(self.replace)
        buttons.addStretch(1)
        buttons.addWidget(close)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            "Files are read from where they are listed each time the session opens. Adding or replacing a "
            "file rebuilds the session's data and replays all of your work on top of it."))
        layout.addWidget(self.table, 1)
        layout.addLayout(buttons)

    def _inspect(self, title: str) -> tuple[str, SourceInfo] | None:
        path = QFileDialog.getOpenFileName(self, title, "", FILE_FILTER)[0]
        if not path:
            return None
        path = str(Path(path).resolve())
        try:
            return path, inspect(path)
        except (ValueError, OSError) as exc:
            QMessageBox.critical(self, "Could not read file", str(exc))
            return None

    def _add(self) -> None:
        chosen = self._inspect("Add parcel attribute file")
        if chosen is None:
            return
        path, info = chosen
        if any(f.path == path for f in self._session.dataset.config.files):
            QMessageBox.information(self, "Already added",
                                    f"{info.name} is already part of this session. To load an updated copy, "
                                    "select it and choose Replace with newer version.")
            return
        dialog = AddSourceDialog(self._session, path, info, self)
        if dialog.exec():
            self.config, self.summary = dialog.build_config(), dialog.summary()
            self.accept()

    def _replace(self) -> None:
        items = self.table.selectedItems()
        if not items:
            return
        old = items[0].data(Qt.ItemDataRole.UserRole)
        chosen = self._inspect(f"Replace {_name(old)} with")
        if chosen is None:
            return
        new, info = chosen
        try:
            config, notes = _busy(lambda: plan_replacement(self._session, old, new, info))
        except ValueError as exc:
            QMessageBox.critical(self, "Cannot replace file", str(exc))
            return
        detail = "".join(f"<p>{n}</p>" for n in notes)
        answer = QMessageBox.question(
            self, "Replace file", f"<p>Replace <b>{_name(old)}</b> with <b>{info.name}</b>?</p>{detail}",
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel)
        if answer == QMessageBox.StandardButton.Ok:
            self.config = config
            self.summary = "\n".join([f"Replaced {_name(old)} with {info.name}.", *notes])
            self.accept()
