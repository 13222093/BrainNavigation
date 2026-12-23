"""The ring stylus (three glowing beads in line with the tip): detection, pose, calibration steps, switching."""

import sys

import numpy as np
import pytest

import stylus

stylus.import_tracking_b()
import config as cfg  # noqa: E402
import geometri as g  # noqa: E402
import kalibrasi_inti as ki  # noqa: E402
import setelan_lokal  # noqa: E402
import stylus_cincin as sc  # noqa: E402
import tracker_core as tc  # noqa: E402
import uji_cincin as uji  # noqa: E402


@pytest.fixture
def cincin():
    setelan_lokal.terapkan({"STYLUS_CINCIN": 1})
    yield
    setelan_lokal.terapkan({"STYLUS_CINCIN": 0})
    sc._pelacak.clear()


def lihat(cal, tip, aim, rng, **kw):
    return [uji.gambar(cal, k, tip, aim, rng, **kw) for k in (0, 1)]


def lacak(cal, trk, left, right):
    dl, dr = tc.detect_leds(left, "L")[0], tc.detect_leds(right, "R")[0]
    return trk.update(tc.triangulate_all(dl, dr, cal), 0.0), dl


def test_old_stylus_is_the_default_and_unchanged():
    assert cfg.STYLUS_CINCIN == 0 and tc.LED_DETECT == cfg.LED_DETECT == "adaptif" and cfg.STYLUS_FILE.endswith("stylus_model.npz")
    t_shape = np.array([[-30.0, 50, 0], [0, 0, 0], [38, 35, 0]])
    assert type(g.buat_tracker(t_shape, np.zeros(3))) is g.StylusTracker


def test_switching_changes_detector_and_file(cincin):
    assert tc.LED_DETECT == "manik" and cfg.STYLUS_FILE == tc.STYLUS_FILE and cfg.STYLUS_FILE.endswith("stylus_cincin.npz")
    assert type(g.buat_tracker(*sc.model_bawaan())) is sc.TrackerCincin


@pytest.mark.parametrize("hidden", [(), (0,), (1,), (2,)])
def test_tip_at_one_metre_with_any_one_bead_hidden(cincin, hidden):
    cal, rng = uji.rig(), np.random.default_rng(4)
    room, trk = uji.latar_ruang(rng), g.buat_tracker(*sc.model_bawaan(), cal)
    errors = []
    for tilt, turn in ((0, 0), (30, 40), (45, 160), (50, 250)):
        m, a = np.radians([tilt, turn])
        up = np.array([np.sin(m) * np.cos(a), -np.cos(m), np.sin(m) * np.sin(a)])
        tip = np.array([10.0, 60, 1000])
        out, _ = lacak(cal, trk, *lihat(cal, tip, -up, rng, tutup=hidden, latar=room))
        assert out["status"] == "TRACKING", (tilt, turn)
        assert out["n_led"] == 3 - len(hidden)
        errors.append(np.linalg.norm(out["tip"] - tip))
    assert np.median(errors) < 1.0 and max(errors) < 3.0


def test_one_bead_or_empty_room_gives_no_position(cincin):
    cal, rng = uji.rig(), np.random.default_rng(5)
    trk, room = g.buat_tracker(*sc.model_bawaan(), cal), uji.latar_ruang(rng)
    for hidden in ((0, 1), (0, 1, 2)):
        out, _ = lacak(cal, trk, *lihat(cal, np.array([0, 40.0, 1000]), np.array([0, 1.0, 0]), rng, tutup=hidden, latar=room))
        assert out["status"] != "TRACKING" and out["tip"] is None


def test_search_window_follows_and_recovers_after_a_jump(cincin):
    cal, rng = uji.rig(), np.random.default_rng(6)
    trk, down = g.buat_tracker(*sc.model_bawaan(), cal), np.array([0, 1.0, 0])
    for tip in ([0, 60.0, 1000], [4, 62.0, 1003], [-150, 90.0, 1100]):              # the last one is outside the window
        out, leds = lacak(cal, trk, *lihat(cal, np.array(tip), down, rng))
        assert out["status"] == "TRACKING" and np.linalg.norm(out["tip"] - tip) < 1.5
    centre = uji._proyeksi(np.array([-150, 90.0 - sc.LETAK[0], 1100]), cal, 0)[0]
    assert np.hypot(*(np.array(leds["red"][:2]) - centre)) < 1.0                    # the reported pixel is the bead's centre


def test_calibration_steps_measure_a_stylus_that_differs_from_the_drawing(cincin, monkeypatch):
    """Beads 1 to 2 mm off and a tip 1.5 mm longer than in the CAD: steps 3 and 4 must find it."""
    true = np.array([146.0, 204.0, 41.0]) + 1.5
    cal, rng = uji.rig(), np.random.default_rng(7)
    sc.pakai_model(cal)
    monkeypatch.setattr(ki.SesiModel, "N", 40)
    monkeypatch.setattr(ki.SesiPivot, "N", 60)
    monkeypatch.setattr(ki, "MIN_FRAME_MODEL", 30)
    monkeypatch.setattr(ki, "MIN_FRAME_PIVOT", 40)
    step, i = ki.SesiModel(cal), 0
    while not step.selesai:
        aim = np.array([0.02 * np.sin(i), 1.0, 0.02 * np.cos(i)])
        step.umpan(*lihat(cal, np.array([0, 60.0, 1000]), aim / np.linalg.norm(aim), rng, letak=true), i / 30)
        i += 1
    model = step.isi["model"]
    found = [np.linalg.norm(model[a] - model[b]) for a, b in ((0, 1), (0, 2), (1, 2))]
    assert np.allclose(found, [58.0, 105.0, 163.0], atol=0.6)
    pivot, i = ki.SesiPivot(cal, model), 0
    while not pivot.selesai:
        m, a = np.radians(28), 0.31 * i
        up = np.array([np.sin(m) * np.cos(a), -np.cos(m), np.sin(m) * np.sin(a)])
        pivot.umpan(*lihat(cal, np.array([0, 60.0, 1000]), -up, rng, letak=true), i / 30)
        i += 1
    assert pivot.info["pivot_rms"] < 1.0
    axis = (model[1] - model[2]) / np.linalg.norm(model[1] - model[2])
    assert (model[2] - pivot.p_tip) @ axis == pytest.approx(true[2], abs=0.8)


def test_simulation_mode_with_the_ring_stylus(cincin):
    from pelacak_stylus import PelacakStylus
    with PelacakStylus(simulasi=True) as p:
        import time
        time.sleep(0.4)
        assert p.posisi()["status"] in ("TRACKING", "PARTIAL") and p.gambar()[0] is not None


def test_page_switches_the_stylus(cincin, monkeypatch, tmp_path):
    pytest.importorskip("PyQt5")
    from PyQt5.QtWidgets import QApplication
    from calibration_page import CalibrationPage
    app = QApplication.instance() or QApplication(sys.argv)
    page, seen = CalibrationPage(str(tmp_path)), []
    page.busy.connect(seen.append)
    page.kind.setCurrentIndex(1)
    page.change_stylus(1)
    assert seen == [True, False] and setelan_lokal.baca(str(tmp_path / "setelan_lokal.json")) == {"STYLUS_CINCIN": 1}
    assert app is not None
