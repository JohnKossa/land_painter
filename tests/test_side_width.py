"""Sales and Compare share a place in the window: how narrow it gets, and that its width is kept."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from test_responsiveness import qapp, session  # noqa: F401 - fixtures


def settle(app):
    for _ in range(5):
        app.processEvents()


def test_the_sales_filters_wrap_and_both_tabs_share_a_remembered_width(qapp, session):  # noqa: F811
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QBoxLayout, QTabBar
    from test_section import send_move

    from land_painter.app import MainWindow
    from land_painter.ui.section import load_width

    def open_window():
        w = MainWindow(session)
        w._discard_on_close = True
        w.resize(1900, 900)
        w.show()
        settle(qapp)
        return w

    w = open_window()
    sales, wide = w.sales_pane, QBoxLayout.Direction.LeftToRight
    needed = max(sales.minimumWidth(), w.compare_pane.minimumWidth())
    assert needed < sales._one_row  # neither tab keeps the space as wide as the filters in one row
    # Start well wider than the narrowest it can go, so there is room to drag it narrower.
    # (The default width may already be that narrowest where the fonts are wide.)
    w.resizeDocks([w.sales_dock], [needed + 200], Qt.Orientation.Horizontal)
    settle(qapp)
    border = QPoint(w.sales_dock.geometry().left() - 3, 400)
    before, to = w.sales_dock.width(), border + QPoint(w.sales_dock.width() - needed, 0)
    QTest.mousePress(w, Qt.MouseButton.LeftButton, pos=border)
    send_move(qapp, w, to)
    settle(qapp)
    QTest.mouseRelease(w, Qt.MouseButton.LeftButton, pos=to)
    settle(qapp)
    given = w.sales_dock.width()
    assert given < before and abs(given - needed) <= 3 and load_width("sales_compare") == given
    assert sales.filters.direction() != wide
    assert sales.show_on_map.geometry().right() <= sales.width()

    tabs = next(b for b in w.findChildren(QTabBar) if [b.tabText(i) for i in range(b.count())] == ["Sales", "Compare"])
    assert tabs.geometry().bottom() <= w.sales_dock.geometry().top()  # on top

    w.compare_dock.raise_()
    settle(qapp)
    assert w.compare_dock.width() == given
    w.close()

    again = open_window()
    assert again.sales_dock.width() == given
    again.resizeDocks([again.sales_dock], [sales._one_row + 20], Qt.Orientation.Horizontal)
    settle(qapp)
    assert again.sales_pane.filters.direction() == wide
    again.close()
