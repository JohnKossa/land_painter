"""Starting the app: dialogs that are done with are deleted at once (offscreen).

A cancelled upload wizard used to stay alive, held by a reference cycle with its pages, until
Python next collected garbage. That came during the next session load, on its worker thread or
mid-way through its event loop, and deleting the wizard there crashed the app (an access
violation): start, New session, Cancel, then open a recent session.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402
from test_app import qapp  # noqa: F401, E402 - fixture
from test_core import synthetic  # noqa: E402

from land_painter.data.config import parcel_only_config  # noqa: E402
from land_painter.data.dataset import build_dataset  # noqa: E402
from land_painter.data.sources import inspect  # noqa: E402
from land_painter.session import Session  # noqa: E402


def alive(name: str) -> int:
    from PySide6.QtWidgets import QApplication

    return sum(type(w).__name__ == name for w in QApplication.topLevelWidgets())


def when_shown(name: str, act) -> None:
    """Do ``act`` to the dialog called ``name`` once it is the one on screen."""
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    def check():
        modal = QApplication.activeModalWidget()
        if modal is not None and type(modal).__name__ == name:
            act(modal)
        else:
            QTimer.singleShot(20, check)

    QTimer.singleShot(0, check)


def cancel(wizard) -> None:
    wizard.button(wizard.WizardButton.CancelButton).click()


@pytest.fixture
def saved_session(tmp_path, monkeypatch):
    from land_painter.ui import recent

    monkeypatch.setattr(recent, "settings_path", lambda: tmp_path / "recent.json")
    synthetic.make_parcels(6).to_parquet(tmp_path / "p.parquet")
    path = tmp_path / "demo.lpsession"
    Session.new(build_dataset(parcel_only_config(inspect(tmp_path / "p.parquet")))).save_as(path)
    recent.add(path, 6)
    return path


def test_a_cancelled_wizard_is_deleted_at_once(qapp):  # noqa: F811
    from land_painter.app import new_session

    for _ in range(2):
        when_shown("UploadWizard", cancel)
        assert new_session() is None
        assert alive("UploadWizard") == 0  # not left for a garbage collection to delete later


def test_new_session_cancelled_then_a_recent_session_opens(qapp, saved_session):  # noqa: F811
    from land_painter.app import start

    def choose_recent(window):
        window.list.chosen.emit(window.list.item(0))

    when_shown("StartWindow", lambda window: window.new_button.click())
    when_shown("UploadWizard", lambda wizard: (cancel(wizard), when_shown("StartWindow", choose_recent)))
    session = start()
    assert session is not None and session.layer.n_parcels == 6
    assert alive("UploadWizard") == 0 and alive("StartWindow") == 0
