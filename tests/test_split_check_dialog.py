"""The Land/building split check window."""

import os
from types import SimpleNamespace

import pytest

from land_painter.split import GroupRow, SplitCheck


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_the_highest_ratio_comes_first_until_sorted_otherwise(qapp):
    from PySide6.QtCore import Qt

    from land_painter.ui.split_check import SplitCheckDialog

    dataset = SimpleNamespace(neighborhood_codes=lambda: None, unit_names=lambda: ["Lot", "Area"])
    dialog = SplitCheckDialog(SimpleNamespace(dataset=dataset))
    found = SplitCheck("Area", groups=[GroupRow(name, 9, ratio, None, None)
                                       for name, ratio in (("Mill", 10.5), ("Airport", 1.2), ("West", 0.9))])

    def names():
        dialog._show(found)
        return [dialog.groups.item(row, 0).text() for row in range(3)]

    assert names() == ["Mill", "Airport", "West"]
    dialog.groups.sortByColumn(0, Qt.SortOrder.AscendingOrder)
    assert names() == ["Airport", "Mill", "West"]  # a choice of order is kept on the next run
    dialog.deleteLater()
