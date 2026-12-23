"""T stylus with one LED covered: when the tip is still given, when it must not be, and that estimated
positions never end up in a registration."""

import sys

import numpy as np
import pytest

import registration as reg
import stylus

FOLDER = stylus.find_tracking_b()
pytestmark = pytest.mark.skipif(FOLDER is None, reason="tracking_b not next to this folder")
pytest.importorskip("cv2")

MODEL = np.array([[0.0, 0, 0], [30.0, 25.0, 0], [0.0, 100.8, 0]])          # red, yellow, green (slots red, green, blue)
TIP = np.array([2.0, -104.0, 1.0])                                         # nearly in line with red and green


@pytest.fixture(scope="module")
def mods():
    sys.path.insert(0, str(FOLDER))
    sys.dont_write_bytecode = True
    import geometri
    import tracker_core
    import uji_led_hilang
    return geometri, tracker_core, uji_led_hilang


def calib():
    K = np.array([[1400.0, 0, 640], [0, 1400.0, 360], [0, 0, 1]])
    a = np.radians(12)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    T = np.array([[-150.0], [0], [30.0]])
    return dict(K_l=K, dist_l=np.zeros(5), K_r=K, dist_r=np.zeros(5), R=R, T=T, P1=K @ np.eye(3, 4), P2=K @ np.c_[R, T])


def run(mods, hidden, n=60, age=0.02, move=(5.0, 8.0), change=None, **kw):
    """hidden: {led: cameras it is covered in}. Returns (status, estimated, error mm) per random pose."""
    g, tc, u = mods
    cal, rng, out = calib(), np.random.default_rng(4), []
    trk = g.StylusTracker(MODEL, TIP, calib=cal, **kw)
    for _ in range(n):
        R, t = u.pose_acak(rng, MODEL, TIP)
        t[2] = rng.uniform(600, 750)
        uv = [list(u.piksel(MODEL @ R.T + t, cal, k) + rng.normal(0, 0.2, (3, 2))) for k in (0, 1)]
        for led, cams in hidden.items():
            for k in cams:
                uv[k][tc.LED_NAMES.index(led)] = None
        dets = [u.det(x) for x in uv]
        if change:
            change(dets, rng)
        o = u.jalankan(trk, dets, cal, u.goyang(rng, R, t, TIP, *move), age)
        out.append((o["status"], o["estimasi"], np.linalg.norm(o["tip"] - R @ TIP - t) if o["status"] == "TRACKING" else np.nan))
    return out


def good(rows, share, p95):
    e = np.array([r[2] for r in rows])
    ok = np.isfinite(e)
    assert ok.mean() >= share, ok.mean()
    assert np.percentile(e[ok], 95) < p95 and e[ok].max() < 8.0, (np.percentile(e[ok], 95), e[ok].max())


def test_yellow_covered_in_both_cameras(mods):
    rows = run(mods, {"green": (0, 1)})
    good(rows, 0.85, 3.0)
    assert all(r[1] for r in rows if r[0] == "TRACKING")


@pytest.mark.parametrize("led", ["red", "green", "blue"])
@pytest.mark.parametrize("cam", [0, 1])
def test_any_led_covered_in_one_camera(mods, led, cam):
    good(run(mods, {led: (cam,)}), 0.8, 3.0)


@pytest.mark.parametrize("led", ["red", "blue"])
def test_red_or_green_covered_in_both_cameras_gives_no_tip(mods, led):
    assert {r[0] for r in run(mods, {led: (0, 1)})} == {"PARTIAL"}


def test_no_guess_after_a_long_gap_or_without_an_earlier_pose(mods):
    assert {r[0] for r in run(mods, {"green": (0, 1)}, age=0.35)} == {"PARTIAL"}
    g, tc, u = mods
    cal, trk = calib(), g.StylusTracker(MODEL, TIP, calib=calib())
    R, t = u.pose_acak(np.random.default_rng(1), MODEL, TIP)
    dl, dr = (u.det([p if i != 1 else None for i, p in enumerate(u.piksel(MODEL @ R.T + t, cal, k))]) for k in (0, 1))
    assert trk.update(tc.triangulate_all(dl, dr, cal), 1.0, (dl, dr))["status"] == "PARTIAL"


def test_one_camera_only_is_trusted_for_one_second(mods):
    g, tc, u = mods
    cal, trk = calib(), g.StylusTracker(MODEL, TIP, calib=calib())
    R, t = u.pose_acak(np.random.default_rng(6), MODEL, TIP)
    status = {}
    for i in range(100):
        dl, dr = (u.det([None if j == 2 and k == 1 and i > 0 else p for j, p in enumerate(u.piksel(MODEL @ R.T + t, cal, k))]) for k in (0, 1))
        status[i] = trk.update(tc.triangulate_all(dl, dr, cal), i / 60, (dl, dr))["status"]
    assert all(status[i] == "TRACKING" for i in range(59)) and all(status[i] == "PARTIAL" for i in range(62, 100))


def test_swapped_colour_names_do_not_flip_the_stylus(mods):
    def swap(dets, rng):
        for d in dets:
            d["red"], d["blue"] = d["blue"], d["red"]
    e = np.array([r[2] for r in run(mods, {"green": (0, 1)}, change=swap)])
    assert np.nanmax(e) < 8.0


def test_reflection_far_from_the_covered_led_is_ignored(mods):
    def glare(dets, rng):
        dets[0]["blue"] = (dets[0]["red"][0] + 230.0, dets[0]["red"][1] + 190.0, 40.0)
    rows = run(mods, {"blue": (0, 1)}, change=glare)
    assert np.mean([r[0] == "TRACKING" for r in rows]) < 0.05


def test_old_behaviour_without_pixels_or_when_switched_off(mods, monkeypatch):
    g, tc, u = mods
    import config
    trk = g.StylusTracker(MODEL, TIP, calib=calib())
    trk.pose_lama = (np.eye(3), np.array([0, 0, 650.0]), 0.0, 0.0)
    assert trk.update({"red": MODEL[0] + [0, 0, 650], "green": None, "blue": MODEL[2] + [0, 0, 650]}, 0.02)["status"] == "PARTIAL"
    monkeypatch.setattr(config, "LED_HILANG", 0, raising=False)
    assert g.StylusTracker(MODEL, TIP, calib=calib()).led_hilang is None
    assert {r[0] for r in run(mods, {"green": (0, 1)})} == {"PARTIAL"}


def test_estimated_positions_are_shown_but_not_recorded():
    class Fake:
        galat = None
        d = {"x": 1.0, "y": 2.0, "z": 600.0, "status": "TRACKING", "t": 1.0, "n_led": 2, "estimasi": True, "hilang": "kuning"}

        def posisi(self):
            return self.d
    st = stylus.Stylus()
    st.source, st.pelacak = "tracker", Fake()
    smp = st.read()
    assert smp.valid and smp.estimated and "kuning tertutup" in st.message
    rec = reg.Recorder()
    rec.start("P1", 1, 0.0)
    assert rec.feed(smp) is None and rec.active
    Fake.d = dict(Fake.d, t=2.0, n_led=3, estimasi=False, hilang=None)
    full = st.read()
    assert not full.estimated and rec.feed(full)[0] == "P1"
