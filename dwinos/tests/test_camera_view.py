"""Camera pictures on the Registrasi page, and the stylus type choice that both pages share."""

import os
import time

import numpy as np
import pytest

import stylus

pytestmark = pytest.mark.skipif(stylus.find_tracking_b() is None, reason="tracking_b not next to this folder")
cv2 = pytest.importorskip("cv2")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt5.QtWidgets import QApplication  # noqa: E402

import camera_view as cv  # noqa: E402
from test_calibration_page import FakeView  # noqa: E402

LEDS = [(600.0, 200.0), (640.0, 300.0), (700.0, 420.0)]


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(app, monkeypatch, tmp_path):
    main = pytest.importorskip("main")
    monkeypatch.setattr(main, "View3D", FakeView)
    w = main.MainWindow("off", lean=True)
    w.timer.stop()                                     # the tests call on_tick themselves
    w.calibration.folder = str(tmp_path)               # never write the settings of this computer
    w.stack.setCurrentWidget(w.regpage)
    w.resize(1500, 900)
    w.show()
    app.processEvents()
    yield w
    w.close()


def picture(leds, blur=0):
    img = np.zeros((720, 1280, 3), np.uint8)
    for u, v in leds:
        cv2.circle(img, (int(u), int(v)), 5, (255, 255, 255), -1)
    return cv2.GaussianBlur(img, (0, 0), blur) if blur else img


def shot(view):
    q = view.grab().toImage().convertToFormat(4)       # RGB32
    b = q.bits()
    b.setsize(q.byteCount())
    return np.frombuffer(bytes(b), np.uint8).reshape(q.height(), q.width(), 4)[:, :, :3]


@pytest.mark.parametrize("leds, colour, words", [
    (LEDS, cv.GOOD, "3 LED"), (LEDS[:2], cv.BAD, "2 dari 3"), ([], cv.BAD, "tidak terlihat"),
    (LEDS[:2] + [(1270.0, 300.0)], cv.WARN, "tepi"), (LEDS[:2] + [(640.0, 12.0)], cv.WARN, "tepi"), (None, cv.IDLE, "")])
def test_frame_colour_tells_what_is_wrong(leds, colour, words):
    got, text = cv.judge(leds, 1280, 720)
    assert got == colour and words in text


def test_one_covered_led_is_only_a_warning_while_the_stylus_is_tracked():
    assert cv.judge(LEDS[:2], 1280, 720, tracked=True)[0] == cv.WARN
    assert cv.judge(LEDS[:1], 1280, 720, tracked=True)[0] == cv.BAD


def test_enlarged_led_shows_focus_and_the_ring_sits_on_the_led(app):
    view = cv.CameraView("Kamera kiri")
    view.resize(520, 260)
    sizes = []
    for blur in (0, 6):
        view.show_frame(picture(LEDS, blur), LEDS)
        rect, side = view.areas()
        assert rect.right() + 7 + side <= view.width() and rect.bottom() <= view.height()
        crop = shot(view)[rect.y() + 3:rect.y() + side - 4, rect.right() + 10:rect.right() + 4 + side].max(axis=2)
        sizes.append((int((crop > 25).sum()), int(crop.max())))
    assert sizes[1][0] > 1.5 * sizes[0][0] and sizes[1][1] < 0.7 * sizes[0][1]       # blurred: wider and fainter
    u, v = LEDS[0]
    x, y = rect.x() + view.rings[0][0] * rect.width(), rect.y() + view.rings[0][1] * rect.height()
    assert abs(x - rect.x() - u / 1280 * rect.width()) < 1 and abs(y - rect.y() - v / 720 * rect.height()) < 1


def test_panel_follows_the_tracker_and_hides_for_the_mouse(win, app):
    panel = win.regpage.cameras
    win.stylus.start("mouse")
    for _ in range(5):
        win.on_tick()
    assert panel.isHidden()
    win.stylus.start("tracker_sim")
    try:
        seen, end = set(), time.time() + 20
        while time.time() < end and cv.GOOD not in seen:
            win.on_tick()
            app.processEvents()
            seen.add(panel.left.colour)
            time.sleep(1 / 60)
        assert cv.GOOD in seen and panel.isVisible() and panel.left.picture is not None
        assert len(panel.right.crops) == 3 and panel.note.text() == cv.FOCUS_HINT
        assert win.regpage.cameras.height() > 100
    finally:
        win.stylus.stop()
    for _ in range(5):
        win.on_tick()
    assert panel.isHidden()


def test_camera_error_and_covered_led_are_explained(win):
    panel = win.regpage.cameras
    win.stylus.source, win.stylus.message = "tracker", "Kamera kiri tidak bisa dibuka"
    panel.refresh(win.stylus, stylus.Sample(None, False, 0.0))
    assert not panel.isHidden() and "tidak bisa dibuka" in panel.note.text() and panel.left.picture is None
    win.stylus.cameras = lambda: (picture(LEDS), picture(LEDS[:2]), LEDS, LEDS[:2])
    panel.refresh(win.stylus, stylus.Sample(np.zeros(3), True, 0.0, 2, True, estimated=True))
    assert "tertutup" in panel.note.text() and panel.left.colour == cv.GOOD and panel.right.colour == cv.WARN
    win.stylus.source = "off"


def test_works_with_a_tracking_b_that_has_no_gambar_led():
    class Old:
        def gambar(self, overlay=True, skala=1.0):
            return picture(LEDS), picture(LEDS)
    st = stylus.Stylus()
    assert st.cameras() is None
    st.pelacak = Old()
    left, _right, leds, _ = st.cameras()
    assert left.shape == (720, 1280, 3) and leds is None


def test_stylus_type_is_the_same_on_both_pages(win, tmp_path, monkeypatch):
    import setelan_lokal
    s, c = win.settings, win.calibration
    assert [s.kind.itemText(i) for i in range(2)] == [c.kind.itemText(i) for i in range(2)]
    start = c.kind_now
    s.kind.setCurrentIndex(1)
    s.kind.activated.emit(1)                           # chosen in Pengaturan
    assert c.kind_now == c.kind.currentIndex() == 1
    assert setelan_lokal.baca(str(tmp_path / "setelan_lokal.json"))["STYLUS_CINCIN"] == 1
    c.kind.activated.emit(0)                           # chosen in Kalibrasi
    assert s.kind.currentIndex() == c.kind_now == 0
    c.worker = object()                                # a calibration step is running: refused, both lists go back
    s.kind.setCurrentIndex(1)
    s.kind.activated.emit(1)
    c.worker = None
    assert s.kind.currentIndex() == c.kind.currentIndex() == c.kind_now == 0 and start in (0, 1)
