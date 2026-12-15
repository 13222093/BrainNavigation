"""The test tools: latency, recovery, jitter, frame study, TRE file, trajectory, synthetic sweep."""

import numpy as np

import registration as reg
import testing
from stylus import Sample


def s(t, valid=True, n_led=3, x=0.0, t_read=None):
    return Sample(np.array([x, 0, 600.0]) if valid else None, valid, t, n_led, True,
                  t if t_read is None else t_read)


def test_latency_splits_capture_read_drawn(tmp_path):
    lat = testing.Latency()
    lat.start(0.0, 1.0)
    for i in range(11):
        done = lat.on_drawn(s(i * 0.1, t_read=i * 0.1 + 0.005), i * 0.1 + 0.02)
    assert done and not lat.running
    r = lat.result()
    assert r["n"] == 11 and abs(r["hz"] - 10) < 1e-6
    assert abs(r["capture_read"]["mean"] - 5) < 1e-6 and abs(r["read_drawn"]["mean"] - 15) < 1e-6
    assert abs(r["capture_drawn"]["mean"] - 20) < 1e-6
    assert lat.export(tmp_path / "lat.csv") == 11


def test_jitter_rms_of_still_stylus():
    rng = np.random.default_rng(0)
    j = testing.Jitter()
    j.start(0.0, 1.0)
    for i in range(61):
        smp = s(i / 60, x=rng.normal(0, 0.1))
        if i % 10 == 5:
            smp = s(i / 60, valid=False, n_led=2)
        done = j.on_sample(smp)
    r = j.result()
    assert done and r["frames"] == 61 and r["valid"] == 55
    assert 0.06 < r["rms_mm"] < 0.15 and abs(r["valid_pct"] - 100 * 55 / 61) < 1e-9


def test_recovery_episode_from_three_leds_to_shown():
    rec = testing.Recovery()
    rec.start()
    rec.on_drawn(s(0.0, x=1.0), 0.01)
    for t in np.arange(0.1, 5.0, 0.1):
        rec.on_drawn(s(t, valid=False, n_led=0), t + 0.01)
    rec.on_drawn(s(5.0, valid=False, n_led=3), 5.01)          # LEDs back, not yet TRACKING
    rec.on_drawn(s(5.3, x=1.2), 5.32)
    (e,) = rec.episodes
    assert abs(e["recovery_s"] - 0.32) < 1e-6 and abs(e["shift_mm"] - 0.2) < 1e-6
    assert rec.passed()


def test_frame_study_averaging_reduces_scatter():
    rng = np.random.default_rng(1)
    st = testing.FrameStudy()
    for _ in range(12):
        f = np.array([10, 20, 600.0]) + rng.normal(0, 0.05, 3) + rng.normal(0, 0.3, (60, 3))
        st.add_touch(f, np.arange(60) / 90)
    rows = {r["n"]: r for r in st.analyze()}
    assert 60 in rows and 90 not in rows
    assert rows[1]["between_mm"] > 2 * rows[30]["between_mm"]
    assert rows[30]["within_mm"] < rows[1]["within_mm"]
    assert abs(rows[30]["hold_ms"] - 1000 / 3) < 1e-6


def test_target_errors_and_csv_summary(tmp_path):
    t = np.eye(4)
    t[:3, 3] = [100, 0, 0]
    targets = [reg.Point("T1", np.array([100.5, 0, 0]), np.array([0.0, 0, 0])),
               reg.Point("D1", np.array([100.0, 0, 0]), np.array([0.0, 0, 0]))]
    errs = testing.target_errors(targets, t, {"D1"})
    assert np.allclose(errs["T1"][0], [-0.5, 0, 0]) and errs["D1"][1]
    path = tmp_path / "tre.csv"
    assert testing.append_tre_csv(path, "s1", errs, t, {"D1"}, 0.3) == 1
    testing.append_tre_csv(path, "s2", errs, t, {"D1"}, 0.5)
    summary = testing.tre_csv_summary(path)
    assert summary["sessions"] == 2 and summary["all"]["n"] == 2
    assert abs(summary["axis_image"]["ex"] - 0.5) < 1e-9 and summary["axis_image"]["ey"] == 0
    assert summary["per_target"]["T1"]["n"] == 2 and abs(summary["fre"]["mean"] - 0.4) < 1e-9


def test_trajectory_and_sweep(tmp_path):
    sw = testing.Sweep([0, 0, 0], [100, 200, 50], period_s=10, dropout_every_s=4, dropout_s=1)
    tr = testing.Trajectory()
    tr.recording = True
    pts = [sw.position(t / 10) for t in range(100)]               # 10 s
    lost = [p is None for p in pts]
    assert sum(lost) == 20                                         # 1 s of every 4 s, at 10 Hz
    inside = np.array([p for p in pts if p is not None])
    assert (inside >= 0).all() and (inside <= [100, 200, 50]).all()
    for i, p in enumerate(pts):
        tr.on_sample(Sample(p, p is not None, i / 10, None, True), p)
    assert tr.export(tmp_path / "lintasan.csv") == 100
