"""Main window: wires the session to the map and menus."""

from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import shiboken6
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QAction, QActionGroup, QCursor, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QDockWidget,
    QFileDialog,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .data.config import DEPRECIATED_COST
from .data.dataset import build_dataset
from .data.review import DataError
from .data.sources import FILE_FILTER
from .map import MapView, basemap
from .map import renderer as map_renderer
from .neighborhoods import ROOT
from .sales import DISQUALIFIED, KNOWN_GOOD, UNFLAGGED, sale_land_ratios, sale_shapes
from .session import Session, SessionError, read_config, relocate_inputs
from .ui import recent
from .ui.colors import ratio_colors
from .ui.map_controller import MapController, versioned
from .ui.sales_pane import COLOR_BY_RATIO, COLOR_BY_RATIO_REL
from .ui.session_files import SessionFilesMixin
from .ui.tasks import LatestOnly, run_with_progress

SALE_COLORS = {UNFLAGGED: (240, 240, 240, 255), KNOWN_GOOD: (152, 195, 121, 255), DISQUALIFIED: (224, 108, 117, 255)}

def _basemap_config() -> dict | None:
    return basemap.BasemapSettings.load().page_config()


_windows: list[MainWindow] = []  # keep top-level windows alive


def dispose(dialog: QWidget) -> None:
    """Delete a finished dialog now, here on the UI thread.

    Its Python side may be in a reference cycle (the wizard's pages keep the wizard), and then
    it is only freed when Python next collects garbage, which can happen at any moment: on the
    worker thread that loads a session, or in the middle of the event loop. Qt widgets deleted
    there crash the app (an access violation). Read everything needed from it first.
    """
    if isinstance(dialog, QObject) and shiboken6.isValid(dialog):
        shiboken6.delete(dialog)


def show_window(session: Session) -> MainWindow:
    window = MainWindow(session)
    _windows.append(window)
    window.show()
    return window


def start() -> Session | None:
    """What the app opens when it is started without files: a recent session, one from a file or
    a new one, as chosen in the start window; without recent sessions, a new one. Giving up on the
    chosen way comes back to the window. None when that is closed."""
    from .ui.start_window import StartWindow

    if not recent.load():
        return new_session()
    while True:
        window = StartWindow()
        chosen = window.exec()
        path = window.path
        dispose(window)
        if not chosen:
            return None
        session = open_session(path) if path else new_session()
        if session is not None:
            return session


def new_session(parent=None, files: list[str] | None = None) -> Session | None:
    """Run the upload wizard and build a session from it (or open a session, if the user chose that)."""
    from .ui.upload import UploadWizard

    wizard = UploadWizard(files, parent)
    try:
        accepted = wizard.exec()
        session_path, config, prepared = wizard.session_path, wizard.config, wizard.prepared()
    finally:
        dispose(wizard)
    if session_path:
        return open_session(session_path, parent)
    if not accepted:
        return None
    try:
        return run_with_progress(parent, "Loading parcels and building the session…",
                                 lambda: Session.new(build_dataset(config, prepared)))
    except (DataError, ValueError, OSError) as exc:
        QMessageBox.critical(parent, "Could not load data", str(exc))
        return None


def open_session(path: str, parent=None) -> Session | None:
    """Open a session file, asking the user to locate any input files that have moved."""
    def locate(missing: Path) -> Path | None:
        QMessageBox.information(parent, "Input file not found",
                                f"Could not find {missing}.\nPlease locate it (it may have been moved or renamed).")
        chosen = QFileDialog.getOpenFileName(parent, f"Locate {missing.name}", recent.folder(recent.DATA),
                                             FILE_FILTER)[0]
        if chosen:
            recent.remember_folder(recent.DATA, chosen)
        return Path(chosen) if chosen else None

    try:
        config = read_config(path)
        relocate_inputs(config, path, locate)
        session = run_with_progress(parent, "Opening session…", lambda: Session.open(path, config))
    except (SessionError, DataError, ValueError, OSError) as exc:
        QMessageBox.critical(parent, "Could not open session", str(exc))
        return None
    recent.add(path, session.layer.n_parcels)
    return session


class MainWindow(SessionFilesMixin, QMainWindow):
    timing = Signal(str, float)  # every timing, Python- or JS-side, in ms

    def __init__(self, session: Session):
        super().__init__()
        self.resize(1400, 900)
        # Panels that share a place have their tabs on top, as everywhere; Qt puts them below by default.
        self.setTabPosition(Qt.DockWidgetArea.AllDockWidgetAreas, QTabWidget.TabPosition.North)

        self.session = session
        self.layer = session.layer
        self.selected = ROOT
        self._detail_target: tuple[int, int] | None = None  # (parcel, sale) shown in the details panel; sale -1 if none
        self._sale_view_version = 0  # bumped when the shown set of sales changes (not on flag-only changes)
        self._spatial_job = LatestOnly(self)  # the popup's clustering test, when it is too slow to wait for

        self.banner = QLabel()
        self.banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # Wraps rather than setting the map's minimum width: on one line its full text would
        # decide how narrow the map can get, and so how wide the docked panels can be.
        self.banner.setWordWrap(True)
        self.banner.setStyleSheet("padding: 4px; color: #ccc; background: #2b2d30;")
        self.banner.setToolTip("Highlighted when outside IAAO ranges: median 0.90–1.10, COD ≤ 25 (vacant land), "
                               "PRD 0.98–1.03, PRB −0.05–0.05")
        self.map = MapView()
        self.map_controller = MapController(self.map, session, _basemap_config,
                                            fade=map_renderer.MapSettings.load().fade_others)
        # Sale points and shapes depend only on the shown set, so a flag-only change (which
        # bumps colors) does not rebuild them; colors are cheap and always rebuilt.
        self.map_controller.provide_sales(
            versioned(self._sale_points, lambda: self._sale_view_version), self._sale_colors,
            versioned(self._sale_shapes, lambda: self._sale_view_version))

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.banner)
        layout.addWidget(self.map, 1)
        self.setCentralWidget(central)
        self._build_menus()
        self.sales_pane = None
        if session.dataset.sales is not None:
            self._build_sales_pane()
        self._build_neighborhood_popup()
        self._build_compare_pane()
        self._build_parcel_details()
        self._refresh_banner()  # panel metrics are computed when the popup is first shown

        bridge = self.map.bridge
        bridge.partClicked.connect(self._on_part_clicked)
        bridge.saleClicked.connect(self._on_sale_point_clicked)
        bridge.lassoDrawn.connect(self.lasso)
        bridge.clearRequested.connect(self.clear_selection)
        bridge.timingReported.connect(self.timing)
        self.timing.connect(self._show_timing)
        self.map.rendererChanged.connect(self._map_renderer_changed)
        self.map.problem.connect(self._map_problem)
        self._build_map_renderer_menu()

        self._refresh_chrome()
        self._show_data_summary()
        self.map.start()
        self.statusBar().showMessage("Click a neighborhood to open it · shift+drag: new sub-neighborhood · "
                                     "ctrl+shift+drag: move parcels into the selected neighborhood", 15000)

    # --- Menus -------------------------------------------------------------------

    def _build_menus(self) -> None:
        def action(menu, text, slot, shortcut=None):
            a = QAction(text, self)
            if shortcut is not None:
                a.setShortcut(shortcut)
            a.triggered.connect(slot)
            menu.addAction(a)
            return a

        file_menu = self.menuBar().addMenu("&File")
        action(file_menu, "&New Session…", self._new_session, QKeySequence.StandardKey.New)
        action(file_menu, "&Open Session…", self._open_session, QKeySequence.StandardKey.Open)
        self.recent_menu = file_menu.addMenu("Open &Recent")
        self.recent_menu.setToolTipsVisible(True)
        self.recent_menu.aboutToShow.connect(self._fill_recent_menu)
        action(file_menu, "&Save Session", self._save, QKeySequence.StandardKey.Save)
        action(file_menu, "Save Session &As…", self._save_as, QKeySequence.StandardKey.SaveAs)
        file_menu.addSeparator()
        action(file_menu, "&Data Sources…", self._data_sources)
        action(file_menu, "&Export…", self._export, QKeySequence("Ctrl+E"))
        file_menu.addSeparator()
        action(file_menu, "E&xit", QApplication.closeAllWindows, QKeySequence.StandardKey.Quit)

        edit_menu = self.menuBar().addMenu("&Edit")
        self.undo_action = action(edit_menu, "Undo", self.undo, QKeySequence.StandardKey.Undo)
        self.redo_action = action(edit_menu, "Redo", self.redo, QKeySequence.StandardKey.Redo)

        tools_menu = self.menuBar().addMenu("&Tools")
        action(tools_menu, "&Land/Building Split Check (current roll)…", self._split_check)
        action(tools_menu, "&Neighborhood Metrics…", self._neighborhood_metrics)
        action(tools_menu, "&Propose Levels…", self._propose_levels)
        # The AI model connection (MCP) feature is a package a build can leave out. This is the
        # one place the rest of the app touches it: when it is there, it adds its own submenu.
        if importlib.util.find_spec("land_painter.mcp") is not None:
            from .mcp.ui import install

            install(self, tools_menu)

    def _split_check(self) -> None:
        from .ui.split_check import SplitCheckDialog

        if getattr(self, "session", None) is None:
            return
        SplitCheckDialog(self.session, self).exec()

    def _neighborhood_metrics(self) -> None:
        """Open the all-neighborhoods table (not modal, so a double-clicked row can be looked at on the map)."""
        from .ui.neighborhood_metrics import NeighborhoodMetricsDialog

        dialog = getattr(self, "_metrics_dialog", None)
        if dialog is None:
            dialog = self._metrics_dialog = NeighborhoodMetricsDialog(self.session, self)
            dialog.neighborhoodChosen.connect(self.select_neighborhood)
        dialog.show()
        dialog.raise_()
        dialog.refresh()

    def _propose_levels(self) -> None:
        """Open the level proposals for the selected neighborhood and everything under it (not
        modal, so a double-clicked row can be looked at on the map)."""
        from .ui.propose_levels import ProposeLevelsDialog

        if getattr(self, "session", None) is None:
            return
        dialog = getattr(self, "_levels_dialog", None)
        if dialog is None:
            dialog = self._levels_dialog = ProposeLevelsDialog(self.session, self, self.apply_chosen_levels)
            dialog.neighborhoodChosen.connect(self.select_neighborhood)
        dialog.show()
        dialog.raise_()
        dialog.open_on(self.selected)

    def apply_chosen_levels(self, edits: list) -> list[int] | None:
        """Apply the levels chosen in Propose Levels as one undoable action. An unapplied draft
        in the land table panel is kept, unless it is on one of these neighborhoods: then
        nothing is applied and None is returned, since one of the two would have to be lost."""
        drafting = self.land_panel.dirty
        if drafting and any(neighborhood == self.selected for neighborhood, _ in edits):
            name = self.session.neighborhoods.neighborhoods[self.selected].name
            QMessageBox.information(self, "Land Painter",
                                    f"{name} has changes in the land table panel that are not applied yet, and it "
                                    "is one of the neighborhoods chosen here. Apply or discard those first.")
            return None
        changed = self.session.set_land_tables(edits)
        if changed:
            self._values_changed(keep_draft=drafting)
        return changed

    def select_neighborhood(self, neighborhood: int) -> None:
        """Select a neighborhood on the map and in the panels, as a click on one of its parcels does."""
        self._select(neighborhood)

    def _build_sales_pane(self) -> None:
        from .ui.sales_pane import SalesPane, SalesTableModel

        sales = self.session.dataset.sales
        self._sale_parcels = sales["parcel"].to_numpy()
        self._sale_xy = self.layer.parcel_points(self._sale_parcels)
        parcels = self.session.dataset.parcels
        units = {c.removeprefix("unit:"): parcels[c].to_numpy()[self._sale_parcels]
                 for c in parcels.columns if c.startswith("unit:")}
        # Static per-sale inputs for the ratio overlay; land value (the numerator)
        # is read live from the session so the overlay tracks land-table edits.
        self._sale_price = sales["price"].to_numpy().astype(float)
        self._sale_vacant = sales["vacant"].fill_null(False).to_numpy()
        self._sale_type_known = sales["vacant"].is_not_null().to_numpy()
        if DEPRECIATED_COST in parcels.columns:
            self._sale_cost = self.session.dataset.float_column(DEPRECIATED_COST)[self._sale_parcels]
        else:
            self._sale_cost = np.full(len(self._sale_parcels), np.nan)
        model = SalesTableModel(sales, self.session.sale_flags, self.session.land_values, units,
                                self._neighborhood_names)
        self.sales_pane = pane = SalesPane(model)
        pane.flagRequested.connect(self._flag_sales)
        pane.saleSelected.connect(self._highlight_sale)
        pane.saleSelected.connect(self._follow_sale_details)
        pane.saleActivated.connect(self._zoom_to_sale)
        pane.detailsRequested.connect(self._show_sale_details)
        pane.visibleChanged.connect(self._sales_view_changed)
        pane.show_on_map.toggled.connect(self._sales_view_changed)
        pane.colorModeChanged.connect(self._sales_changed)  # recolour only; the shown set is unchanged

        dock = QDockWidget("Sales", self)
        dock.setObjectName("sales")
        dock.setWidget(pane)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
        self.resizeDocks([dock], [620], Qt.Orientation.Horizontal)
        self._view_menu().addAction(dock.toggleViewAction())
        self.sales_dock = dock
        self._update_sales_neighborhood()

    def _build_compare_pane(self) -> None:
        from .ui.compare_pane import ComparePane
        from .ui.dock_width import DockWidth

        self.compare_pane = ComparePane(self.session)
        self.compare_pane.map_selection = self.selected
        self.compare_pane.focusRequested.connect(self._focus_parcels)
        self.compare_pane.zoomRequested.connect(self._zoom_to_parcels)
        dock = QDockWidget("Compare", self)
        dock.setObjectName("compare")
        dock.setWidget(self.compare_pane)
        sales_dock = getattr(self, "sales_dock", None)
        if sales_dock is not None:
            self.tabifyDockWidget(sales_dock, dock)  # a tab beside Sales
            sales_dock.raise_()  # Sales stays the tab shown first
        else:
            self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
            self.resizeDocks([dock], [620], Qt.Orientation.Horizontal)
        self._view_menu().addAction(dock.toggleViewAction())
        self.compare_dock = dock
        self._side_width = DockWidth(self, [d for d in (sales_dock, dock) if d is not None], "sales_compare",
                                     default=620)

    def _build_neighborhood_popup(self) -> None:
        from .ui.dock_width import DockWidth
        from .ui.land_table_panel import LandTablePanel
        from .ui.metrics_panel import MetricsPanel
        from .ui.neighborhood_popup import NeighborhoodPopup

        self.land_panel = LandTablePanel(self.session)
        self.land_panel.neighborhoodChosen.connect(self._select)
        self.land_panel.applyRequested.connect(self._apply_land_table)
        self.land_panel.applyToChildrenRequested.connect(self._apply_table_to_children)
        self.metrics_panel = MetricsPanel()
        self.popup = NeighborhoodPopup(self.session, self.land_panel, self.metrics_panel)
        self.popup.renameRequested.connect(self._rename_neighborhood)
        self.popup.deleteRequested.connect(self._delete_neighborhood)
        self.popup.splitRequested.connect(self._split_neighborhood)
        self.popup.mergeRequested.connect(self._merge_neighborhood)
        self.land_panel.convertRequested.connect(self._convert_adjustment)
        self.popup.show_neighborhood(self.selected)

        # Docked beside the map, one column of sections wide until the user widens it. It opens
        # with the first neighborhood clicked, and can be dragged out to float.
        self.popup_dock = dock = QDockWidget("Neighborhood", self)
        dock.setObjectName("neighborhood")
        dock.setWidget(self.popup)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)
        # Floating, it opens beside the clicked parcel without taking the keyboard from the map,
        # so that Escape then still clears the selection (and the panel with it); a click in it
        # gives it the keyboard as usual. (Windows already shows a floating dock so; this says
        # it is wanted, wherever that is not so.)
        dock.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        dock.hide()
        self._popup_width = DockWidth(self, [dock], "neighborhood", default=self.popup.minimumWidth() + 16)
        # The panel's metrics (and the spatial permutation test) are only computed
        # while the dock is shown; compute them when it opens. See _refresh_panel_metrics.
        dock.visibilityChanged.connect(self._popup_visibility)
        view = self._view_menu()
        view.addAction(dock.toggleViewAction())
        self._build_click_mode(view)

    def _build_click_mode(self, view) -> None:
        """Set up the 'what does a click do' mode, shown both in the View menu and as
        an always-visible toggle floating over the map."""
        from .ui.map_mode_overlay import MapModeOverlay

        self.act_open_neighborhood = QAction("Neighborhood", self)
        self.act_inspect_parcel = QAction("Parcel", self)
        group = self.click_mode_group = QActionGroup(self)
        for act, tip in ((self.act_open_neighborhood, "Click a parcel to open its neighborhood"),
                         (self.act_inspect_parcel, "Click a parcel to inspect its details")):
            act.setCheckable(True)
            act.setToolTip(tip)
            group.addAction(act)
        self.act_open_neighborhood.setChecked(True)

        menu = view.addMenu("On Click")
        menu.addAction(self.act_open_neighborhood)
        menu.addAction(self.act_inspect_parcel)

        # No keyboard shortcut of its own: Escape clears only on the map (see lasso.js), not in a panel.
        self.act_clear_selection = QAction("✕  Clear selection", self)
        self.act_clear_selection.setToolTip("Select nothing, so every neighborhood shows in its own colors "
                                            "(or press Esc on the map)")
        self.act_clear_selection.triggered.connect(self.clear_selection)
        self.map_mode_overlay = MapModeOverlay(self.act_open_neighborhood, self.act_inspect_parcel,
                                               self.act_clear_selection)
        self.map_mode_overlay.attach(self.map)
        self.map_mode_overlay.set_can_clear(self.selected != ROOT)

    def _build_map_renderer_menu(self) -> None:
        """View > Map Renderer: how the map is drawn. Automatic uses the GPU where the map page
        finds one that works and parcel tiles drawn in Python where it does not (most virtual
        machines); the others force one way, for when Automatic guesses wrong."""
        view = self._view_menu()
        view.addSeparator()
        menu = view.addMenu("Map Renderer")
        group = self.map_renderer_group = QActionGroup(self)
        current = map_renderer.MapSettings.load().renderer
        for choice, text, tip in (
                (map_renderer.AUTO, "&Automatic",
                 "Use the GPU if it can draw the map, otherwise the compatibility map"),
                (map_renderer.GPU, "&GPU", "Always draw the map with the GPU (WebGL)"),
                (map_renderer.TILES, "&Compatibility (no GPU needed)",
                 "Draw the map without the GPU: for virtual machines and remote desktops")):
            act = QAction(text, self)
            act.setCheckable(True)
            act.setChecked(choice == current)
            act.setToolTip(tip)
            act.setStatusTip(tip)
            act.triggered.connect(lambda _checked, choice=choice: self._set_map_renderer(choice))
            group.addAction(act)
            menu.addAction(act)
        forced = map_renderer.forced()
        if forced is not None:  # set machine-wide: the menu would be overruled
            menu.setEnabled(False)
            menu.setTitle(f"Map Renderer (set to {forced} by {map_renderer.ENV})")
        self._build_basemap_menu(view)
        act = self.act_fade_others = QAction("&Fade Other Neighborhoods", self)
        act.setCheckable(True)
        act.setChecked(map_renderer.MapSettings.load().fade_others)
        tip = "While a neighborhood is selected, draw the others mostly grey, so it and any piece of it apart stand out"
        act.setToolTip(tip)
        act.setStatusTip(tip)
        act.toggled.connect(self._set_fade_others)
        view.addAction(act)
        act = QAction("Copy Map &Diagnostics", self)
        act.setStatusTip("Copy how the map is being drawn on this computer, to send to support")
        act.triggered.connect(self._copy_map_diagnostics)
        view.addAction(act)

    def _build_basemap_menu(self, view) -> None:
        """View > Basemap: the street map beneath the parcels (see map/basemap.py)."""
        menu = view.addMenu("Basemap")
        group = self.basemap_group = QActionGroup(self)
        self.basemap_actions: dict[str, QAction] = {}
        for choice, text, tip in (
                (basemap.OSM, "&OpenStreetMap", "Street map from OpenStreetMap (needs an internet connection)"),
                (basemap.NONE, "&None", "No street map: parcels on a plain background"),
                (basemap.CUSTOM, "&Custom Tile Source…",
                 "Use another {z}/{x}/{y} tile service, such as county imagery")):
            act = QAction(text, self)
            act.setCheckable(True)
            act.setToolTip(tip)
            act.setStatusTip(tip)
            act.triggered.connect(lambda _checked, choice=choice: self._set_basemap(choice))
            group.addAction(act)
            menu.addAction(act)
            self.basemap_actions[choice] = act
        self.basemap_actions[basemap.BasemapSettings.load().source].setChecked(True)

    def _set_basemap(self, choice: str) -> None:
        settings = basemap.BasemapSettings.load()
        if choice == basemap.CUSTOM and not self._ask_custom_basemap(settings):
            self.basemap_actions[settings.source].setChecked(True)  # cancelled: put the check back
            return
        settings.source = choice
        settings.save()
        self.map.start()  # the page picks its state back up from the map controller

    def _ask_custom_basemap(self, settings: basemap.BasemapSettings) -> bool:
        """Ask for a custom tile source, filling in ``settings``. False if the user cancels."""
        url = settings.custom_url
        while True:
            url, ok = QInputDialog.getText(
                self, "Custom Tile Source",
                "Tile address, with {z}, {x} and {y} where the zoom, column and row go:\n"
                "e.g. https://example.com/tiles/{z}/{x}/{y}.png\n\n"
                "You are responsible for following the tile provider's terms of use.",
                text=url)
            if not ok:
                return False
            problem = basemap.url_problem(url)
            if not problem:
                break
            QMessageBox.warning(self, "Custom Tile Source", problem)
        zoom, ok = QInputDialog.getInt(
            self, "Custom Tile Source", "Deepest zoom level the source has (OpenStreetMap's is 19):",
            settings.custom_max_zoom, 0, 24)
        if not ok:
            return False
        attribution, ok = QInputDialog.getText(
            self, "Custom Tile Source", "Credit line the provider asks you to show on the map:",
            text=settings.custom_attribution)
        if not ok:
            return False
        settings.custom_url, settings.custom_max_zoom = url.strip(), zoom
        settings.custom_attribution = attribution.strip()
        return True

    def _set_map_renderer(self, choice: str) -> None:
        # Choosing is also how to try the GPU again after Automatic gave up on it.
        settings = map_renderer.MapSettings.load()
        settings.renderer, settings.gpu_failed = choice, ""
        settings.save()
        self.map.start()  # the page picks its state back up from the map controller

    def _set_fade_others(self, on: bool) -> None:
        settings = map_renderer.MapSettings.load()
        settings.fade_others = on
        settings.save()
        self.map_controller.set_fade(on)

    def _map_renderer_changed(self, name: str, reason: str) -> None:
        if name == map_renderer.TILES and reason:
            self.statusBar().showMessage(
                f"Using the compatibility map: {reason}. To change this: View > Map Renderer", 30000)

    def _map_problem(self, reason: str) -> None:
        self.statusBar().showMessage(
            f"The map could not be drawn: {reason}. View > Copy Map Diagnostics has details for support.")

    def _copy_map_diagnostics(self) -> None:
        QApplication.clipboard().setText(self.map.diagnostics())
        self.statusBar().showMessage("Map diagnostics copied to the clipboard", 5000)

    def _click_mode(self) -> str:
        return "parcel" if self.act_inspect_parcel.isChecked() else "neighborhood"

    def _open_popup(self) -> None:
        dock = self.popup_dock
        if dock.isFloating() and not dock.isVisible():
            # Beside the cursor, kept on the screen.
            screen = self.screen().availableGeometry()
            pos = QCursor.pos()
            x = pos.x() + 30 if pos.x() + 30 + dock.width() < screen.right() else pos.x() - 30 - dock.width()
            y = min(max(screen.top(), pos.y() - dock.height() // 3), screen.bottom() - dock.height())
            dock.move(max(screen.left(), x), y)
        dock.show()
        dock.raise_()

    def _build_parcel_details(self) -> None:
        from .ui.parcel_details_panel import ParcelDetailsPanel

        self.parcel_details_panel = ParcelDetailsPanel()
        dock = self.parcel_details_dock = QDockWidget("Parcel details", self)
        dock.setObjectName("parcel_details")
        dock.setWidget(self.parcel_details_panel)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)
        dock.setFloating(True)
        dock.resize(560, 680)
        dock.hide()
        # Fill in (or clear) the panel whenever it is shown.
        dock.visibilityChanged.connect(self._parcel_details_visibility)
        self._view_menu().addAction(dock.toggleViewAction())

    def _parcel_details_visibility(self, visible: bool) -> None:
        if visible and self._detail_target is not None:
            self._render_parcel_details(*self._detail_target)
        elif visible:
            self.parcel_details_panel.clear_view()

    def _sale_context(self, sale: int) -> str:
        model = self.sales_pane.model
        price, date, kind = model.price[sale], model.date_text[sale], model._type_text(sale)
        ratio = model.ratios()[sale]
        bits = [f"Price ${price:,.0f}" if not np.isnan(price) else "Price —"]
        if date:
            bits.append(date)
        bits.append(kind)
        bits.append(f"Ratio {ratio:.3f}" if np.isfinite(ratio) else "Ratio —")
        return "<b>Sale</b> · " + " · ".join(bits)

    def _render_parcel_details(self, parcel: int, sale: int = -1) -> None:
        from .parcel_details import parcel_details

        self._detail_target = (parcel, sale)
        details = parcel_details(self.session.dataset, self.session.land_values,
                                 self.session.neighborhoods.assignment, parcel)
        name = self.session.neighborhoods.neighborhoods[details.neighborhood].name
        self.parcel_details_panel.show_parcel(details, name, self._sale_context(sale) if sale >= 0 else None)

    def _show_parcel_details(self, parcel: int, sale: int = -1) -> None:
        self._render_parcel_details(parcel, sale)
        dock = self.parcel_details_dock
        dock.show()
        dock.raise_()

    def _show_sale_details(self, sale: int) -> None:
        self._show_parcel_details(int(self._sale_parcels[sale]), sale)

    def _follow_sale_details(self, sale: int) -> None:
        """Track the Sales list selection while the details dock is open."""
        if self.parcel_details_dock.isVisible():
            self._show_parcel_details(int(self._sale_parcels[sale]), sale)

    def _refresh_parcel_details(self) -> None:
        """Recompute the open details panel after values or neighborhoods change (without raising it)."""
        if self._detail_target is not None and self.parcel_details_dock.isVisible():
            self._render_parcel_details(*self._detail_target)

    def _rename_neighborhood(self, index: int) -> None:
        current = self.session.neighborhoods.neighborhoods[index].name
        name, ok = QInputDialog.getText(self, "Rename neighborhood", "Name:", text=current)
        if ok and self.session.rename_neighborhood(index, name):
            self._assignment_changed()

    def _delete_neighborhood(self, index: int) -> None:
        from .ui.neighborhood_popup import DeleteDialog

        dialog = DeleteDialog(self.session, index, self)
        if dialog.exec():
            recipient = dialog.chosen()
            self.session.delete_neighborhood(index, recipient)
            self.selected = recipient
            self._assignment_changed()
            self._select(recipient)

    def _merge_neighborhood(self, index: int) -> None:
        from .ui.neighborhood_popup import MergeDialog

        dialog = MergeDialog(self.session, index, self)
        if dialog.exec():
            destination = dialog.chosen()
            name = self.session.neighborhoods.neighborhoods[index].name
            self.session.merge_neighborhood(index, destination)
            self.selected = destination
            self._assignment_changed()
            self._select(destination)
            self.statusBar().showMessage(
                f"Merged {name} into {self.session.neighborhoods.neighborhoods[destination].name}", 5000)

    def _split_neighborhood(self, index: int) -> None:
        from .ui.land_table_panel import SplitDialog

        if self.land_panel.dirty and self.land_panel.neighborhood == index:
            QMessageBox.information(self, "Unapplied changes",
                                    "Apply or revert your land table changes first: the new neighborhood "
                                    "starts with a copy of this neighborhood's applied land table.")
            return
        dialog = SplitDialog(self.session, index, self)
        try:
            if not dialog.exec():
                return
            child = self.session.split_neighborhood(index, dialog.filter_value(), dialog.name_value())
            self._after_split(child)
        finally:
            # Parented to the main window, so free it (and its FilterEditor/histograms) now.
            dialog.deleteLater()

    def _convert_adjustment(self, neighborhood: int, position: int) -> None:
        from .land_table import MULTIPLY, FlatRate
        from .ui.land_table_panel import SNAPSHOT_NOTE

        model = self.session.neighborhoods
        parent = model.neighborhoods[neighborhood]
        table = parent.table
        if table is None or not 0 <= position < len(table.adjustments):
            return
        adjustment = table.adjustments[position]
        n = len(self.session.matching_parcels(neighborhood, adjustment.condition))
        where = self.session.describe_condition(adjustment.condition)
        effect = adjustment.describe(self.session.dataset.field_label)
        if adjustment.kind == MULTIPLY and isinstance(table.rate, FlatRate):
            rate = table.rate.rate
            table_text = (f"Its land table copies {parent.name}'s, with the {effect} adjustment folded "
                          f"into the rate (${rate:,.4g} → ${rate * adjustment.amount:,.4g}).")
        else:
            table_text = (f"Its land table copies {parent.name}'s, keeping the {effect} adjustment "
                          "(it applies to every parcel there).")
        message = (f"Moves the {n:,} parcels directly in {parent.name} where {where} into a new child "
                   f"neighborhood. {table_text} The adjustment is removed from {parent.name}. "
                   f"Land values don't change.\n\n{SNAPSHOT_NOTE}\n\nName:")
        name, ok = QInputDialog.getText(self, "Convert to child neighborhood", message,
                                        text=adjustment.name or where)
        if not ok:
            return
        child = self.session.convert_adjustment(neighborhood, position, name)
        self._after_split(child)

    def _after_split(self, child: int | None) -> None:
        if child is None:
            self.statusBar().showMessage("No parcels matched, so no neighborhood was created", 5000)
            return
        n = int((self.session.neighborhoods.assignment == child).sum())
        name = self.session.neighborhoods.neighborhoods[child].name
        self.statusBar().showMessage(f"Created {name} with {n:,} parcels", 5000)
        self._assignment_changed()

    def _refresh_banner(self) -> None:
        """The always-visible county-wide ratio study.

        It depends on land values and sale flags, not on the selection, so it is
        refreshed on value/flag/assignment changes but not on a mere selection.
        """
        from .metrics import ratio_studies
        from .ui.metrics_panel import banner_html

        if not hasattr(self, "metrics_panel"):
            return
        # Only the ratio study is shown, so not ``compute``: county-wide, its unit evidence,
        # allocations and roll comparison cost twenty times the study itself.
        everything = np.ones(self.layer.n_parcels, dtype=bool)
        self.banner.setText(banner_html(ratio_studies(self.session, everything)[0]))

    def _refresh_panel_metrics(self) -> None:
        """The selected neighborhood's metrics and spatial test, shown in the popup panel.

        Skipped while the popup is hidden (recomputed when it is shown, via
        _popup_visibility), so that every map click, flag and edit doesn't pay for
        metrics nothing shows: the popup is hidden by default.

        The spatial permutation test is the expensive part, a second or more for a
        neighborhood with thousands of vacant sales. Where it isn't quick it is worked
        out off the UI thread and filled in when it is ready, so that selecting such a
        neighborhood or applying an edit to it doesn't wait on it.
        """
        from . import spatial
        from .metrics import compute

        if not hasattr(self, "metrics_panel") or not self.popup_dock.isVisible():
            return
        model = self.session.neighborhoods
        table = model.neighborhoods[self.selected].table
        unit = table.unit if table else None
        mask = model.assignment == self.selected
        metrics = compute(self.session, mask, unit)
        prepared = spatial.prepare(self.session, mask)  # selected neighborhood only: not cheap county-wide
        self._spatial_job.cancel()  # an earlier test still under way is for what was shown before
        test = prepared if isinstance(prepared, spatial.SpatialTest) else None
        if test is None and prepared.quick:
            test = spatial.run(prepared)
        self.metrics_panel.show_metrics(metrics, unit, test, spatial_pending=test is None)
        if test is None:
            self._spatial_job.start(lambda: spatial.run(prepared), self.metrics_panel.show_spatial)

    def _popup_visibility(self, visible: bool) -> None:
        if visible:
            self._refresh_panel_metrics()

    def _view_menu(self):
        if not hasattr(self, "_view"):
            self._view = self.menuBar().addMenu("&View")
        return self._view

    # --- Land table edits ------------------------------------------------------------------
    # One entry point each for the user's edits and a connected AI model's (``origin`` set):
    # journal the action, then refresh everything that shows land values. A model's edit is
    # announced in the status bar, and leaves the user's unapplied draft (necessarily on
    # another neighborhood: see ``mcp.tools``) alone.

    def apply_land_table(self, neighborhood: int, table, origin: dict | None = None) -> bool:
        """Set a neighborhood's land table as one undoable action; False if it was already that."""
        keep_draft = origin is not None and self.land_panel.dirty  # asked before the applied table moves
        if not self.session.set_land_table(neighborhood, table, origin):
            return False
        self._values_changed(keep_draft)
        if origin is not None:
            name = self.session.neighborhoods.neighborhoods[neighborhood].name
            self._announce(origin, f"{'removed' if table is None else 'changed'} the land table of {name}")
        return True

    def apply_land_tables(self, edits: list, origin: dict | None = None) -> list[int]:
        """Set several neighborhoods' land tables ((neighborhood, table) pairs) as one undoable
        action; returns the neighborhoods whose table changed."""
        keep_draft = origin is not None and self.land_panel.dirty
        changed = self.session.set_land_tables(edits, origin)
        if changed:
            self._values_changed(keep_draft)
            if origin is not None:
                self._announce(origin, f"changed the land tables of {len(changed):,} neighborhoods")
        return changed

    def apply_table_to_children(self, neighborhood: int, origin: dict | None = None) -> int:
        """Copy a neighborhood's land table to its direct children; returns how many changed."""
        keep_draft = origin is not None and self.land_panel.dirty
        n = self.session.apply_table_to_children(neighborhood, origin)
        if n:
            self._values_changed(keep_draft)
            if origin is not None:
                name = self.session.neighborhoods.neighborhoods[neighborhood].name
                self._announce(origin, f"applied {name}'s land table to {n:,} child neighborhoods")
        return n

    def flag_sales(self, sales: np.ndarray, flag: int, origin: dict | None = None) -> bool:
        """Flag sales as one undoable action; False if none of them changed."""
        if not self.session.set_sale_flags(sales, flag, origin):
            return False
        self._flags_changed()
        if origin is not None:
            what = {DISQUALIFIED: "disqualified", KNOWN_GOOD: "marked as known good"}.get(flag, "cleared the flag of")
            n = len(self.session.last_action().sales)
            self._announce(origin, f"{what} {n:,} sale{'s' if n != 1 else ''}")
        return True

    def _flags_changed(self) -> None:
        if self.sales_pane is not None:
            self.sales_pane.flags_changed()
            self._sales_changed()
        self._compare_data_changed()
        self._refresh_banner()
        self._refresh_panel_metrics()
        self._refresh_chrome()

    def undo_table_edit(self, origin: dict | None = None):
        """Undo the latest action, which the caller has checked is a land table edit or a sale
        flagging (so land values or flags change, not neighborhoods). Returns the undone action."""
        keep_draft = origin is not None and self.land_panel.dirty
        action = self.session.undo()
        if action is not None:
            if action.changes_values:
                self._values_changed(keep_draft)
            else:
                self._flags_changed()
            if origin is not None:
                self._announce(origin, f"undid its own {action.title()}", with_rationale=False)
        return action

    def _announce(self, origin: dict, what: str, with_rationale: bool = True) -> None:
        text = f"{origin.get('client') or 'An AI model'} {what}"
        if with_rationale and origin.get("rationale"):
            text += f": {origin['rationale']}"
        self.statusBar().showMessage(text + "  (Ctrl+Z to undo)" if with_rationale else text, 15000)

    def _apply_land_table(self, neighborhood: int, table) -> None:
        self.apply_land_table(neighborhood, table)

    def _apply_table_to_children(self, neighborhood: int) -> None:
        n = self.apply_table_to_children(neighborhood)
        self.statusBar().showMessage(f"Land table applied to {n:,} child neighborhoods" if n
                                     else "All child neighborhoods already have this land table", 5000)

    def _values_changed(self, keep_draft: bool = False) -> None:
        if not keep_draft:
            self.land_panel.reload()  # re-reads the applied table, dropping any unapplied draft
        if self.sales_pane is not None:
            self.sales_pane.model.refresh()
            self._sales_changed()  # land values changed the ratios, so recolour the overlay
        self._compare_data_changed()
        self._refresh_banner()
        self._refresh_panel_metrics()
        self._refresh_parcel_details()
        self._refresh_chrome()

    def _focus_parcels(self, parcels) -> None:
        self.map_controller.focus_parcels(parcels)

    def _zoom_to_parcels(self, parcels) -> None:
        self.map_controller.zoom_to_parcels(parcels)

    def _compare_data_changed(self) -> None:
        """Land values, neighborhoods or sale flags changed (the Compare tab recomputes only while shown)."""
        if hasattr(self, "compare_pane"):
            self.compare_pane.data_changed()

    def _refresh_chrome(self) -> None:
        path = self.session.path
        self.setWindowTitle(f"Land Painter — {path.name if path else 'Unsaved session'}")
        undo, redo = self.session.undo_label(), self.session.redo_label()
        self.undo_action.setText(f"Undo {undo}" if undo else "Undo")
        self.undo_action.setEnabled(undo is not None)
        self.redo_action.setText(f"Redo {redo}" if redo else "Redo")
        self.redo_action.setEnabled(redo is not None)

    def _show_data_summary(self) -> None:
        dataset = self.session.dataset
        parts = [f"{self.layer.n_parcels:,} parcels"]
        if dataset.sales is not None:
            vacant = int(dataset.sales["vacant"].sum())
            parts.append(f"{dataset.sales.height:,} sales ({vacant:,} vacant)")
        parts.append(f"{len(self.session.neighborhoods.neighborhoods):,} neighborhoods")
        self.statusBar().showMessage(" · ".join(parts), 15000)

    def _assignment_changed(self) -> None:
        self.map_controller.refresh_assignment()
        if self.sales_pane is not None:
            self.sales_pane.model.refresh_neighborhoods()
            self._update_sales_neighborhood()
        if hasattr(self, "land_panel"):
            self.land_panel.reload()
            self.popup.show_neighborhood(self.selected)
        self._compare_data_changed()
        self._refresh_banner()
        self._refresh_panel_metrics()
        self._refresh_parcel_details()
        self._refresh_chrome()

    def _neighborhood_names(self, parcels: np.ndarray) -> np.ndarray:
        names = np.array([n.name for n in self.session.neighborhoods.neighborhoods], dtype=object)
        return names[self.session.neighborhoods.assignment[parcels]]

    # --- Sales -------------------------------------------------------------------------

    def _sale_points(self) -> bytes:
        if self.sales_pane is None or not self.sales_pane.show_on_map.isChecked():
            return b""
        visible = self.sales_pane.visible_sales()
        points = np.zeros((len(visible), 3), dtype=np.float64)
        points[:, :2] = self._sale_xy[visible]
        return points.tobytes()

    def _sale_shapes(self) -> bytes:
        """One byte per shown sale: its marker (see sales.sale_shapes)."""
        if self.sales_pane is None or not self.sales_pane.show_on_map.isChecked():
            return b""
        visible = self.sales_pane.visible_sales()
        return sale_shapes(self._sale_vacant[visible], self._sale_type_known[visible]).tobytes()

    def _sale_colors(self) -> bytes:
        if self.sales_pane is None or not self.sales_pane.show_on_map.isChecked():
            return b""
        visible = self.sales_pane.visible_sales()
        mode = self.sales_pane.color_mode()
        if mode in (COLOR_BY_RATIO, COLOR_BY_RATIO_REL):
            ratios = sale_land_ratios(self.session.land_values, self._sale_parcels, self._sale_price,
                                      self._sale_vacant, self._sale_type_known, self._sale_cost)
            overlay = ratio_colors(ratios[visible], relative=mode == COLOR_BY_RATIO_REL)
            self.sales_pane.set_ratio_legend(overlay)
            return overlay.rgba
        lut = np.array([SALE_COLORS[f] for f in (UNFLAGGED, KNOWN_GOOD, DISQUALIFIED)], dtype=np.uint8)
        return lut[self.session.sale_flags[visible]].tobytes()

    def _sales_changed(self) -> None:
        self.map_controller.refresh_sales()

    def _sales_view_changed(self, *_args) -> None:
        """The shown set of sales changed (filter, neighborhood scope, show-on-map),
        so the sale points — not just their colors — must be rebuilt."""
        self._sale_view_version += 1
        self._sales_changed()

    def _flag_sales(self, sales: np.ndarray, flag: int) -> None:
        self.flag_sales(sales, flag)

    def _highlight_sale(self, sale: int) -> None:
        self.map_controller.highlight_rings(json.dumps(self.layer.parcel_rings(int(self._sale_parcels[sale]))))

    def _zoom_to_sale(self, sale: int) -> None:
        lng, lat = self._sale_xy[sale]
        self.map_controller.fly_to(float(lng), float(lat), 17.0)

    def _on_sale_point_clicked(self, index: int) -> None:
        visible = self.sales_pane.visible_sales()
        if 0 <= index < len(visible):
            self.sales_pane.select_sale(int(visible[index]))

    def _update_sales_neighborhood(self) -> None:
        if self.sales_pane is None:
            return
        # Exact membership (not the subtree): the sales list must match the sales behind
        # the neighborhood's ratios, which use ``assignment == selected``. Otherwise a
        # neighborhood with sub-neighborhoods would list their sales too. The Compare pane
        # still offers an explicit "+ sub-neighborhoods" roll-up for when that's wanted.
        model = self.session.neighborhoods
        in_neighborhood = model.assignment[self._sale_parcels] == self.selected
        self.sales_pane.set_neighborhood_mask(in_neighborhood)

    # --- Interaction -----------------------------------------------------------------

    def _on_part_clicked(self, part: int) -> None:
        parcel = int(self.layer.part_parcel[part])
        self._select(int(self.session.neighborhoods.assignment[parcel]))
        if self._click_mode() == "parcel":
            # Inspect mode: raise the details panel for the clicked parcel. The
            # neighborhood selection above already syncs an open neighborhood popup.
            self._show_parcel_details(parcel)
        else:
            self._open_popup()
            if self.parcel_details_dock.isVisible():
                self._render_parcel_details(parcel)
        value = self.session.land_values[parcel]
        name = self.session.neighborhoods.neighborhoods[self.selected].name
        self.statusBar().showMessage(
            f"Parcel {self.layer.keys[parcel]} · {name} · land value "
            + ("none (no land table or missing units)" if np.isnan(value) else f"${value:,.0f}"), 10000)

    def _select(self, neighborhood: int) -> None:
        self.selected = neighborhood
        if hasattr(self, "compare_pane"):
            self.compare_pane.map_selection = neighborhood
        self.statusBar().showMessage(f"Selected {self.session.neighborhoods.neighborhoods[neighborhood].name}", 5000)
        self.map_controller.select(neighborhood)
        if hasattr(self, "map_mode_overlay"):
            self.map_mode_overlay.set_can_clear(neighborhood != ROOT)
        self._update_sales_neighborhood()
        if hasattr(self, "land_panel"):
            self.land_panel.show_neighborhood(neighborhood)
            self.popup.show_neighborhood(neighborhood)
        self._refresh_panel_metrics()  # selection doesn't change the county-wide banner

    def clear_selection(self) -> None:
        """Select nothing (the top of the tree, "Everything"), so that no neighborhood is faded, and
        put the neighborhood panel away. Escape on the map, or its ✕ button."""
        if self.selected != ROOT:
            self._select(ROOT)
        self.popup_dock.hide()
        self.statusBar().showMessage("Nothing selected · click a parcel to select its neighborhood", 5000)

    def lasso(self, coords, mode: str = "create") -> int | None:
        """Shift+drag: create a child of the selected neighborhood from lassoed parcels.
        Ctrl+shift+drag (``mode="reassign"``): move lassoed parcels into the selected neighborhood."""
        if mode == "reassign":
            return self.reassign(coords)
        t0 = time.perf_counter()
        parcels = self.layer.query_polygon(coords)
        child = self.session.create_neighborhood(self.selected, parcels)
        self.timing.emit("lasso_query", (time.perf_counter() - t0) * 1000)
        if child is None:
            self.statusBar().showMessage("Lasso contained no parcels from the selected neighborhood", 5000)
            return None
        self._assignment_changed()
        return child

    def reassign(self, coords) -> int | None:
        if self.selected == ROOT:  # would take the parcels out of their neighborhoods: rarely meant
            self.statusBar().showMessage("Select a neighborhood first: ctrl+shift+drag moves parcels into the "
                                         "selected neighborhood", 8000)
            return None
        model = self.session.neighborhoods
        moving, emptied = self.session.plan_reassign(self.selected, self.layer.query_polygon(coords))
        target = model.neighborhoods[self.selected].name
        if moving.size == 0:
            self.statusBar().showMessage(f"Lasso contained no parcels outside {target}", 5000)
            return None
        if emptied:
            names = "".join(f"<li>{model.neighborhoods[e].name}</li>" for e in emptied)
            answer = QMessageBox.question(
                self, "Neighborhoods will be deleted",
                f"Moving {moving.size:,} parcels into <b>{target}</b> leaves "
                f"{'this neighborhood' if len(emptied) == 1 else 'these neighborhoods'} empty:<ul>{names}</ul>"
                f"{'It' if len(emptied) == 1 else 'They'} will be deleted. Continue?",
                QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel)
            if answer != QMessageBox.StandardButton.Ok:
                return None
        self.session.reassign(self.selected, moving)
        self._assignment_changed()
        self.statusBar().showMessage(f"Moved {moving.size:,} parcels into {target}"
                                     + (f"; deleted {len(emptied)} empty neighborhood(s)" if emptied else ""), 8000)
        return self.selected

    def undo(self) -> None:
        action = self.session.undo()
        if action is not None:
            self._after_history_change(action)

    def redo(self) -> None:
        action = self.session.redo()
        if action is not None:
            self._after_history_change(action)

    def _after_history_change(self, action) -> None:
        """Refresh what the undone or redone ``action`` touches. Most of what is undone is
        land table edits and sale flags, which leave the neighborhoods as they were: the map
        need not fetch and recolor every parcel again, nor the lists of neighborhoods be rebuilt."""
        if not action.changes_neighborhoods:
            if action.changes_values:
                self._values_changed()
            else:
                self._flags_changed()
            return
        # The selected neighborhood may no longer exist after undo (or may be deleted after redo).
        model = self.session.neighborhoods
        if self.selected >= len(model.neighborhoods) or model.neighborhoods[self.selected].deleted:
            self._select(ROOT)
        self._assignment_changed()
        if self.sales_pane is not None:
            self.sales_pane.flags_changed()
            self._sales_changed()

    def _show_timing(self, name: str, ms: float) -> None:
        self.statusBar().showMessage(f"{name}: {ms:,.0f} ms", 8000)
