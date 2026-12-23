"""kalibrasi_inti (tracking_b) on synthetic boards and synthetic stylus paths, where the truth is known."""

import numpy as np
import pytest

import stylus

pytestmark = pytest.mark.skipif(stylus.find_tracking_b() is None, reason="tracking_b not next to this folder")
cv2 = pytest.importorskip("cv2")


@pytest.fixture(scope="module")
def ki():
    stylus.import_tracking_b()
    import kalibrasi_inti
    return kalibrasi_inti


def true_rig(ki, f=2000.0):
    """A rig like the real one: 135 mm apart, turned a few degrees towards each other."""
    K = lambda f, x, y: np.array([[f, 0, x], [0, f, y], [0, 0, 1.0]])  # noqa: E731
    R = cv2.Rodrigues(np.array([0.01, 0.12, -0.01]))[0]
    p = ki._ke_param(K(f, 620, 350), [-0.5, 0.4, 0, 0, 0], K(f * 0.95, 660, 370), [-0.55, 0.6, 0, 0, 0], R, [-134.0, 1.0, 8.0])
    kal = ki._dari_param(p)
    kal["img_shape"] = np.array(ki.UKURAN)
    return kal


def project(kal, X):
    a = cv2.projectPoints(X, np.zeros(3), np.zeros(3), kal["K_l"], kal["dist_l"])[0].reshape(-1, 2)
    b = cv2.projectPoints(X, cv2.Rodrigues(kal["R"])[0], kal["T"], kal["K_r"], kal["dist_r"])[0].reshape(-1, 2)
    return a, b


def boards(ki, kal, n, seed=0, noise=0.2):
    rng, left, right = np.random.default_rng(seed), [], []
    P = ki.titik_papan()
    while len(left) < n:
        R = cv2.Rodrigues(np.radians(rng.uniform(-30, 30, 3)))[0]
        X = (P - P.mean(axis=0)) @ R.T + [rng.uniform(-90, 90), rng.uniform(-50, 50), rng.uniform(600, 900)]
        a, b = project(kal, X)
        if min(a.min(), b.min()) > 10 and max(a[:, 0].max(), b[:, 0].max()) < 1270 and max(a[:, 1].max(), b[:, 1].max()) < 710:
            left.append(a + rng.normal(0, noise, a.shape))
            right.append(b + rng.normal(0, noise, b.shape))
    return left, right


def error_100mm(ki, kal, truth):
    """RMS error of 100 mm lengths in the working volume, measured with kal, seen through the true rig."""
    A = np.repeat(ki.titik_kerja(truth), 3, axis=0)
    B = A + np.tile(np.eye(3) * 100, (len(A) // 3, 1))
    L = np.linalg.norm(ki.triangulasi(kal, *project(truth, B)) - ki.triangulasi(kal, *project(truth, A)), axis=1)
    return float(np.sqrt(np.mean((L - 100) ** 2)))


def test_full_calibration_recovers_the_rig(ki):
    truth = true_rig(ki)
    kal, info = ki.kalibrasi_penuh(*boards(ki, truth, 10))
    assert abs(kal["K_l"][0, 0] / truth["K_l"][0, 0] - 1) < 0.01
    assert abs(np.linalg.norm(kal["T"]) - np.linalg.norm(truth["T"])) < 1.0
    assert 0.15 < kal["rms_stereo"] / np.sqrt(2) < 0.25                # noise 0.2 px per coordinate
    assert error_100mm(ki, kal, truth) < 0.6


def test_predicted_error_matches_the_real_one(ki):
    """info['galat_100mm'] decides when the session stops, so it must be about right."""
    truth, ratio = true_rig(ki), []
    for seed in range(8):
        kal, info = ki.kalibrasi_penuh(*boards(ki, truth, 6, seed))
        ratio.append(error_100mm(ki, kal, truth) / info["galat_100mm"])
    assert 0.3 < np.median(ratio) < 1.5


def test_quick_calibration_with_moved_camera_and_changed_zoom(ki):
    truth = true_rig(ki)
    old, old_info = ki.kalibrasi_penuh(*boards(ki, truth, 12, 1))
    moved = dict(truth)
    p = ki._ke_param(truth["K_l"], truth["dist_l"], truth["K_r"], truth["dist_r"], truth["R"], truth["T"])
    p[18:21] += [0.02, -0.03, 0.01]
    p[21:24] += [3, -2, 4]
    moved = ki._dari_param(p)
    kal, info = ki.kalibrasi_cepat(*boards(ki, moved, 5, 2), old, old_info)
    assert error_100mm(ki, old, moved) > 2.0                          # the old file is wrong now
    assert error_100mm(ki, kal, moved) < 0.6
    zoomed = true_rig(ki, 2080.0)                                      # ring turned: 4 % longer
    with pytest.raises(ki.KalibrasiGagal, match="Lensa berubah"):
        ki.kalibrasi_cepat(*boards(ki, zoomed, 5, 3), old, old_info)


def test_swapped_cameras_are_seen_even_when_they_converge(ki):
    left, right = boards(ki, true_rig(ki), 8, 4)
    assert np.median([ki.posisi_kamera_kanan(a, b) for a, b in zip(left, right)]) > 0
    assert np.median([ki.posisi_kamera_kanan(b, a) for a, b in zip(left, right)]) < 0


def stylus_path(model, seconds=20.0, fps=60, seed=0):
    """Stylus waved through the working volume: function time -> (frames, LEDs, 3)."""
    rng = np.random.default_rng(seed)
    w, ph = rng.uniform(0.5, 1.0, 5), rng.uniform(0, 6, 5)
    M = model - model.mean(axis=0)

    def at(t):
        out = []
        for x in t:
            s = np.sin(w * x + ph)
            R = cv2.Rodrigues(np.array([0, 0.7 * s[3], 0]))[0] @ cv2.Rodrigues(np.array([0, 0, 1.2 + 0.9 * s[4]]))[0]
            out.append(M @ R.T + [10 + 100 * s[0], 50 * s[1], 680 + 140 * s[2]])
        return np.array(out)
    return at, np.arange(0, seconds, 1 / fps)


@pytest.mark.parametrize("model", [[[0, 0, 0], [35, 0, 0], [80, 0, 0]], [[0, 0, 0], [80, 0, 0]],
                                   [[0, 0, 0], [40, 0, 0], [10, 80, 0]], [[0, 0, 0], [30, 0, 0], [65, 0, 0], [110, 0, 0]]])
def test_wave_calibration_with_unsynchronised_cameras(ki, model):
    """2 to 4 LEDs, in line or not, 0.2 px noise, right camera 3 ms late."""
    truth, model = true_rig(ki), np.array(model, float)
    at, t = stylus_path(model)
    n = len(model)
    a = project(truth, at(t).reshape(-1, 3))[0].reshape(-1, n, 2)
    b = project(truth, at(t + 0.003).reshape(-1, 3))[1].reshape(-1, n, 2)
    rng = np.random.default_rng(5)
    a, b = a + rng.normal(0, 0.2, a.shape), b + rng.normal(0, 0.2, b.shape)
    a[::7, 0] = np.nan                                                 # sometimes hidden
    dist = {(i, j): float(np.linalg.norm(model[i] - model[j])) for i in range(n) for j in range(i + 1, n)}
    kal, info = ki.kalibrasi_ayun(a, b, t, dist, truth, pakai_awal=False)
    assert error_100mm(ki, kal, truth) < 0.3
    assert abs(info["jeda_ms"] - 3.0) < 1.0


def pivot_frames(ki, model, tip, slip=0.0, n=400, seed=0):
    """Stylus turned around a tip that stays put (slip = mm the tip slides)."""
    rng, out = np.random.default_rng(seed), []
    for k in range(n):
        tilt = cv2.Rodrigues(np.radians([35 * np.sin(k / 23), 25 * np.cos(k / 31), 25 * np.sin(k / 60)]))[0]
        R = tilt @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]])       # x axis of the stylus points up in the picture
        tip_at = np.array([10, 90, 740.0]) + slip * np.sin(k / np.array([17.0, 29.0, 41.0]))
        out.append(model @ R.T + tip_at - R @ tip + rng.normal(0, 0.15, model.shape))
    return np.array(out)


@pytest.mark.parametrize("model, tip", [([[-50, 0, 0], [-10, 0, 0], [60, 0, 0]], [-120, 0, 0]),
                                        ([[-20, 30, 0], [20, 20, 0], [0, -50, 0]], [5, -20, -110])])
def test_pivot_finds_the_tip_and_refuses_a_slipping_one(ki, model, tip):
    model, tip = np.array(model, float), np.array(tip, float)
    model = model - model.mean(axis=0)
    p_tip, info = ki.hitung_pivot(pivot_frames(ki, model, tip), model)
    assert np.linalg.norm(p_tip - tip) < 0.5 and info["pivot_rms"] < 1.0
    with pytest.raises(ki.KalibrasiGagal, match="TIDAK disimpan"):
        ki.hitung_pivot(pivot_frames(ki, model, tip, slip=20.0), model)


def test_saved_file_has_the_same_contents_as_2_calibrate(ki, tmp_path):
    kal, info = ki.kalibrasi_penuh(*boards(ki, true_rig(ki), 6, 7))
    path = str(tmp_path / "stereo_calib.npz")
    ki.simpan_kalibrasi(kal, path, info)
    ki.simpan_kalibrasi(kal, path, info)                               # the first one goes to arsip/
    assert len(list((tmp_path / "arsip").glob("stereo_calib_*.npz"))) == 1
    with np.load(path) as d:
        shapes = {k: d[k].shape for k in d.files}
    assert shapes == {"K_l": (3, 3), "dist_l": (1, 5), "K_r": (3, 3), "dist_r": (1, 5), "R": (3, 3), "T": (3, 1), "E": (3, 3),
                      "F": (3, 3), "P1": (3, 4), "P2": (3, 4), "img_shape": (2,), "square_size_mm": (), "rms_left": (),
                      "rms_right": (), "rms_stereo": ()}
    back, note = ki.muat_kalibrasi(path)
    assert np.allclose(back["K_l"], kal["K_l"]) and note["kov_lensa"].shape == (12, 12)


def test_session_stops_by_itself_when_the_suggested_poses_are_followed(ki):
    """Follow the outline the session draws; it must stop well before 25 photos with a good result."""
    truth, rng = true_rig(ki), np.random.default_rng(3)
    P, session = ki.titik_papan(), ki.SesiKalibrasi("penuh")
    first = [(0, 0), (25, 0), (0, 25)]
    outer = [0, 8, 53, 45]
    for _ in range(session.maks_foto):
        if session.saran is None:
            mx, my = np.radians(first[len(session.kiri)])
            R = cv2.Rodrigues(np.array([-my, mx, 0.0]))[0]
            X = (P - P.mean(axis=0)) @ R.T + [0, 0, 650.0]
        else:                                                          # board pose from the drawn outline
            ok, rv, tv = cv2.solvePnP(P[outer], session.saran["kiri"], truth["K_l"], truth["dist_l"])
            rv = rv + rng.normal(0, np.radians(4), rv.shape)           # a hand does not hit it exactly
            X = P @ cv2.Rodrigues(rv)[0].T + tv.ravel()
        a, b = project(truth, X)
        session.tambah(a + rng.normal(0, 0.2, a.shape), b + rng.normal(0, 0.2, b.shape))
        if session.selesai:
            break
    assert session.selesai and session.mutu[0] == "baik"
    assert len(session.kiri) <= 10
    assert error_100mm(ki, session.kal, truth) < 0.6
