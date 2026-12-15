"""SP1 maths: Kabsch finds the exact transform, errors, outliers, recording, CSV files."""

import numpy as np
import pytest

import registration as reg
from stylus import Sample


def random_rigid(rng):
    a, b, c = rng.uniform(-np.pi, np.pi, 3)
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    rx = np.array([[1, 0, 0], [0, np.cos(c), -np.sin(c)], [0, np.sin(c), np.cos(c)]])
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = rz @ ry @ rx, rng.uniform(-300, 300, 3)
    return t


def test_kabsch_recovers_exact_transform():
    rng = np.random.default_rng(0)
    truth = random_rigid(rng)
    p = rng.uniform(-50, 50, (6, 3))
    q = reg.apply(truth, p)
    assert np.allclose(reg.kabsch(p, q), truth, atol=1e-9)


def test_no_mirror_and_no_scaling():
    rng = np.random.default_rng(1)
    t = reg.kabsch(rng.normal(size=(5, 3)), rng.normal(size=(5, 3)))
    assert np.isclose(np.linalg.det(t[:3, :3]), 1.0)
    assert np.allclose(t[:3, :3] @ t[:3, :3].T, np.eye(3))


def test_collinear_points_refused():
    p = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]], float)
    with pytest.raises(ValueError):
        reg.kabsch(p, p)


def test_fre_residuals_and_outlier():
    rng = np.random.default_rng(2)
    truth = random_rigid(rng)
    image = np.array([[0, 0, 0], [60, 0, 0], [0, 60, 0], [0, 0, 60], [40, 40, 0]], float)
    pts = [reg.Point(f"D{i}", q) for i, q in enumerate(image)]
    for p in pts:
        p.tracker = reg.apply(np.linalg.inv(truth), p.image) + rng.normal(0, 0.1, 3)
    # wrong touch on D4. (A wrong touch on a point that sits alone, like D3 far up the z axis, is
    # partly absorbed by the fit and may not stand out: one reason to use well-spread points.)
    pts[4].tracker = reg.apply(np.linalg.inv(truth), pts[4].image + [6, 0, 0])
    t = reg.register(pts)
    assert reg.fre(pts, t) > 1
    assert reg.outliers(pts, t) == ["D4"]
    with pytest.raises(ValueError):
        reg.register(pts[:2])


def test_recorder_averages_new_frames_only():
    r = reg.Recorder()
    r.start("D1", 3, 0.0)
    out = None
    for i, (x, new) in enumerate([(1.0, True), (1.0, False), (2.0, True), (3.0, True)]):
        out = r.feed(Sample(np.array([x, 0, 0]), True, float(i), 3, new))
    name, mean, spread, frames = out
    assert name == "D1" and np.allclose(mean, [2, 0, 0]) and len(frames) == 3 and spread > 0
    assert not r.active


def test_csv_round_trip_and_divots(tmp_path):
    pts = [reg.Point("A", np.array([1.0, 2, 3])), reg.Point("B", np.array([4.0, 5, 6]))]
    reg.save_points_csv(pts, tmp_path / "p.csv")
    back = reg.load_points_csv(tmp_path / "p.csv")
    assert [p.name for p in back] == ["A", "B"] and np.allclose(back[1].image, [4, 5, 6])
    (tmp_path / "d.csv").write_text("name,apex_x,apex_y,apex_z,tip_center_x,tip_center_y,tip_center_z\n"
                                    "D1,1,2,3,1,2,3.5\n")
    assert np.allclose(reg.load_points_csv(tmp_path / "d.csv", "tip_center")[0].image, [1, 2, 3.5])
    (tmp_path / "b.csv").write_text("id,x,y,z\n1,0,0,0\n")
    assert reg.load_points_csv(tmp_path / "b.csv")[0].name == "D1"


def test_session_round_trip(tmp_path):
    pts = [reg.Point("A", np.array([1.0, 2, 3]), np.array([4.0, 5, 6]), 0.2)]
    reg.save_session(pts, np.eye(4), tmp_path / "s.json")
    back, t = reg.load_session(tmp_path / "s.json")
    assert np.allclose(back[0].tracker, [4, 5, 6]) and np.allclose(t, np.eye(4))
