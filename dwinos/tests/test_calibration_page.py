"""Kalibrasi page without cameras: stored checkerboard photos for the board steps, drawn LED pictures
for the stylus steps. Results go to a temporary folder, never to tracking_b's own output folder."""

import os
import time

import numpy as np
import pytest

import stylus
from test_calibration_engine import pivot_frames, project, true_rig

FOLDER = stylus.find_tracking_b()
PHOTOS = FOLDER / "calibration_images" if FOLDER else None
pytestmark = pytest.mark.skipif(FOLDER is None, reason="tracking_b not next to this folder")
cv2 = pytest.importorskip("cv2")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt5.QtCore import pyqtSignal  # noqa: E402
from PyQt5.QtWidgets import QApplication, QWidget  # noqa: E402

STYLUS = np.array([[-50, 0, 0], [-10, 0, 0], [70, 0, 0]], float)       # three LEDs in line with the tip
TIP = np.array([-130.0, 0, 0])


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def page(app, tmp_path):
    from calibration_page import CalibrationPage
    p = CalibrationPage(str(tmp_path))
    p.auto.setChecked(False)
    yield p
    p.stop()


def photos(name):
    folder = PHOTOS / name if name else PHOTOS
    if not list((folder / "left").glob("*.png")):
        pytest.skip("checkerboard photos not in this copy")
    return folder


def folder_source(folder, **kw):
    from calibration_page import FolderSource
    return lambda: FolderSource(str(folder), hold=10, fps=12.0, **kw)


def run(app, page, key, mode, seconds=90):
    page.select(key)
    page.start(mode)
    end = time.time() + seconds
    while page.worker is not None and time.time() < end:
        app.processEvents()
        time.sleep(0.002)
    assert page.worker is None, "step did not end"
    app.processEvents()


class LedSource:
    """Pictures of three glowing dots, from 3D points through a known rig."""
    live, index = False, (0, 1)

    def __init__(self, ki, rig, X) -> None:
        self.rig, self.X = rig, X

    def open(self, bright, say) -> None:
        assert not bright                      # LED steps use the short tracking exposure
        self.n = 0

    def read(self):
        if self.n >= len(self.X):
            raise EOFError
        pictures = []
        for uv in project(self.rig, self.X[self.n]):
            img = np.zeros((720, 1280, 3), np.uint8)
            for (u, v), colour in zip(uv, ((0, 0, 255), (0, 255, 255), (0, 255, 0))):
                c = (int(round(u * 16)), int(round(v * 16)))
                cv2.circle(img, c, 7 * 16, colour, -1, cv2.LINE_AA, 4)
                cv2.circle(img, c, 3 * 16, (255, 255, 255), -1, cv2.LINE_AA, 4)
            pictures.append(img)
        self.n += 1
        return (*pictures, self.n / 60.0)

    def close(self) -> None:
        pass


def test_camera_step_swaps_left_and_right(app, page, tmp_path):
    from calibration_page import engine
    folder = photos("arsip/20261215_220500")
    for swapped, expected in ((False, (0, 1)), (True, (1, 0))):
        page.source = folder_source(folder, swapped=swapped)
        run(app, page, "kamera", "kamera")
        saved = engine()[1].baca(str(tmp_path / "setelan_lokal.json"))
        assert (saved["LEFT_CAMERA_INDEX"], saved["RIGHT_CAMERA_INDEX"]) == expected


def test_full_then_check_with_real_photos(app, page, tmp_path):
    states = []
    page.busy.connect(states.append)
    page.source = folder_source(photos("arsip/20261215_220500"))
    run(app, page, "papan", "penuh")
    assert (tmp_path / "stereo_calib.npz").exists(), page.result.text()
    assert states == [True, False]                                     # cameras taken, then given back
    assert abs(np.linalg.norm(page.kal["T"]) - 216.3) < 3              # 2_calibrate.py on the same photos: 215 to 217 mm
    run(app, page, "cek", "cek")
    assert "baik" in page.result.text() or "cukup" in page.result.text()


def test_poor_result_is_not_saved_unless_asked(app, page, tmp_path):
    page.source = folder_source(photos(""))                            # these photos have too few different poses
    run(app, page, "papan", "penuh")
    assert not (tmp_path / "stereo_calib.npz").exists()
    assert page.pending is not None and "Ulangi" in page.result.text()
    page.keep_poor()
    assert (tmp_path / "stereo_calib.npz").exists()


def test_stylus_shape_and_pivot(app, page, tmp_path):
    from calibration_page import engine
    ki, _ = engine()
    rig = true_rig(ki)
    ki.simpan_kalibrasi({**rig, "square_size_mm": 25.0, "rms_left": 0.2, "rms_right": 0.2, "rms_stereo": 0.2},
                        str(tmp_path / "stereo_calib.npz"))
    page.reload()
    page.source = lambda: LedSource(ki, rig, pivot_frames(ki, STYLUS, TIP, n=130))
    run(app, page, "model", "model")
    assert (tmp_path / "stylus_model.npz").exists(), page.result.text()
    assert sorted(np.round(page.stylus["dist_vals"])) == [40, 80, 120]

    page.source = lambda: LedSource(ki, rig, pivot_frames(ki, STYLUS, TIP, n=700))
    run(app, page, "pivot", "pivot")
    good = page.stylus["p_tip"]
    assert abs(np.linalg.norm(good) - np.linalg.norm(TIP - STYLUS.mean(axis=0))) < 1.0, page.result.text()

    # the tip slides 20 mm: refused, the old tip stays (on 19 December a 19.6 mm residual was saved)
    page.source = lambda: LedSource(ki, rig, pivot_frames(ki, STYLUS, TIP, slip=20.0, n=700))
    run(app, page, "pivot", "pivot")
    assert "TIDAK disimpan" in page.result.text()
    assert np.array_equal(page.stylus["p_tip"], good)


def test_cancel_and_broken_camera(app, page, tmp_path):
    states = []
    page.busy.connect(states.append)
    page.source = folder_source(photos(""), realtime=True)
    page.select("papan")
    page.start("penuh")
    t = time.perf_counter()
    page.cancel()
    assert time.perf_counter() - t < 0.5                               # the window does not wait for the cameras
    end = time.time() + 10
    while page.leaving is not None and time.time() < end:
        app.processEvents()
    assert states == [True, False] and not (tmp_path / "stereo_calib.npz").exists()
    page.source = folder_source(tmp_path / "tidak_ada")
    run(app, page, "papan", "penuh")
    assert "Tidak ada foto" in page.result.text() and page.buttons["full"].isEnabled()


class FakeView(QWidget):
    """View3D stand-in: VTK cannot open its window on the offscreen platform."""
    picked = pyqtSignal(object)

    def __getattr__(self, name):
        if name.startswith("set_"):
            return lambda *a, **k: None
        raise AttributeError(name)


def test_main_window_stops_and_restarts_the_tracker(app, monkeypatch, tmp_path):
    main = pytest.importorskip("main")
    monkeypatch.setattr(main, "View3D", FakeView)
    win = main.MainWindow("off", lean=True)
    started = []
    monkeypatch.setattr(win.stylus, "start", lambda source, path=None: (started.append(source), setattr(win.stylus, "source", source)))
    win.set_source("tracker")
    win.on_calibration_busy(True)
    assert win.stylus.source == "off"
    win.on_calibration_busy(False)
    assert started == ["tracker", "tracker"]
    win.show_page(win.calibration)
    assert win.stack.currentWidget() is win.calibration
    assert win.home.cal.value.text() != "-"
    win.close()


def test_new_calibration_drops_the_old_registration(app, monkeypatch, tmp_path):
    main = pytest.importorskip("main")
    import registration as reg
    monkeypatch.setattr(main, "View3D", FakeView)
    win = main.MainWindow("off", lean=True)
    win.calibration.folder = str(tmp_path)
    file = tmp_path / "stereo_calib.npz"
    file.write_bytes(b"old")
    win.regpage.points = [reg.Point("A", np.zeros(3), np.ones(3), 0.2)]
    win.regpage.T = np.eye(4)
    win.on_calibration_busy(True)                      # accuracy check only: nothing saved, registration stays
    win.on_calibration_busy(False)
    assert win.regpage.T is not None and win.regpage.points[0].tracker is not None
    win.on_calibration_busy(True)
    file.write_bytes(b"new")
    os.utime(file, (time.time() + 5, time.time() + 5))
    win.on_calibration_busy(False)
    assert win.regpage.T is None and win.regpage.points[0].tracker is None and len(win.regpage.points) == 1
    win.close()
