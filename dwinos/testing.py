"""Measurements for the B200 tests (no Qt here, so each can be unit-tested). Testing build only.

    Latency      SP6   per drawn frame: capture -> read by DwiNOS -> drawn
    Recovery     SP2   after the LEDs were hidden: time from "3 LEDs seen again" to "shown on screen"
    Jitter       SP1   stylus clamped still: RMS scatter of the raw tip
    FrameStudy   SP1   how much a recorded point scatters when averaging 1, 2, 5 ... 120 frames
    accuracy     SP1   TRE at target points that were not used for the registration, summed over sessions
    Trajectory   any   the stylus path in memory, exported to CSV
    SampleLog    any   every sample straight to a CSV file
    Sweep        -     synthetic stylus path through the scan (a test source, with optional dropouts)

All times are time.perf_counter() seconds; tracking_b stamps its frames with the same clock.
"""

from __future__ import annotations

import csv
import math
import os

import numpy as np


def stats(values) -> dict:
    v = np.asarray([x for x in values if x is not None and math.isfinite(x)], float)
    if v.size == 0:
        return {"n": 0}
    return {"n": int(v.size), "mean": float(v.mean()), "sd": float(v.std(ddof=1)) if v.size > 1 else 0.0,
            "rms": float(np.sqrt(np.mean(v ** 2))), "p95": float(np.percentile(v, 95)), "max": float(v.max())}


def write_csv(path, header, rows) -> int:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return len(rows)


def f3(v) -> str:
    return "" if v is None else f"{v:.3f}"


# --------------------------------------------------------------------------- SP6
class Latency:
    """Every frame drawn while running: (capture time, read time, drawn time)."""

    def __init__(self) -> None:
        self.rows, self.until, self.ticks = [], None, 0

    def start(self, now, seconds) -> None:
        self.rows, self.until, self.ticks = [], now + seconds, 0

    @property
    def running(self) -> bool:
        return self.until is not None

    def on_drawn(self, sample, t_drawn) -> bool:
        """Call after each redraw. Returns True when the measuring time is over."""
        if self.until is None:
            return False
        if sample.valid and sample.new:
            self.rows.append((sample.t, sample.t_read, t_drawn))
        if t_drawn >= self.until:
            self.until = None
            return True
        return False

    def result(self) -> dict:
        ms = 1000.0
        dur = self.rows[-1][2] - self.rows[0][2] if len(self.rows) > 1 else 0.0
        return {"capture_read": stats([(r - c) * ms for c, r, d in self.rows]),
                "read_drawn": stats([(d - r) * ms for c, r, d in self.rows]),
                "capture_drawn": stats([(d - c) * ms for c, r, d in self.rows]),
                "n": len(self.rows), "hz": (len(self.rows) - 1) / dur if dur > 0 else 0.0}

    def export(self, path) -> int:
        return write_csv(path, ["t_capture", "t_read", "t_drawn", "capture_read_ms", "read_drawn_ms", "capture_drawn_ms"],
                         [[f"{c:.6f}", f"{r:.6f}", f"{d:.6f}", f3((r - c) * 1000), f3((d - r) * 1000), f3((d - c) * 1000)]
                          for c, r, d in self.rows])


# --------------------------------------------------------------------------- SP2
class Recovery:
    """One episode = tracking lost, then back. recovery = shown_time - back_time, where back_time
    is the capture time of the first frame with all 3 LEDs again (spec SP2: <= 3 s).
    shift = distance between the last position before and the first position after (should be ~0)."""

    def __init__(self, limit_s=3.0, min_lost_s=0.2) -> None:
        self.limit_s, self.min_lost_s = limit_s, min_lost_s
        self.episodes, self.running = [], False
        self._before = self._lost_t = self._back_t = None

    def start(self) -> None:
        self.episodes, self.running = [], True
        self._before = self._lost_t = self._back_t = None

    def on_drawn(self, sample, t_drawn) -> None:
        if not self.running:
            return
        if sample.valid:
            if self._lost_t is not None and self._before is not None:
                back = self._back_t if self._back_t is not None else sample.t
                if back - self._lost_t >= self.min_lost_s:
                    self.episodes.append({"lost_s": back - self._lost_t, "recovery_s": t_drawn - back,
                                          "shift_mm": float(np.linalg.norm(sample.raw - self._before))})
            self._before, self._lost_t, self._back_t = sample.raw, None, None
        else:
            if self._lost_t is None:
                self._lost_t = sample.t
            if sample.n_led == 3 and self._back_t is None:
                self._back_t = sample.t                  # LEDs visible again, not yet TRACKING
            elif sample.n_led is not None and sample.n_led < 3:
                self._back_t = None

    def passed(self):
        return None if not self.episodes else all(e["recovery_s"] <= self.limit_s for e in self.episodes)

    def export(self, path) -> int:
        return write_csv(path, ["episode", "lost_s", "recovery_s", "shift_mm", "pass"],
                         [[i + 1, f3(e["lost_s"]), f3(e["recovery_s"]), f3(e["shift_mm"]),
                           int(e["recovery_s"] <= self.limit_s)] for i, e in enumerate(self.episodes)])


# --------------------------------------------------------------------------- SP1
class Jitter:
    """Stylus clamped still for a few seconds: scatter of the raw (camera) tip position."""

    def __init__(self) -> None:
        self.points, self.frames, self.t0, self.until = [], 0, None, None

    def start(self, now, seconds) -> None:
        self.points, self.frames, self.t0, self.until = [], 0, now, now + seconds

    def on_sample(self, sample) -> bool:
        """Returns True when the time is over."""
        if self.until is None or not sample.new:
            return False
        self.frames += 1
        if sample.valid and not sample.estimated:
            self.points.append(sample.raw)
        if sample.t_read >= self.until:
            self.until = None
            return True
        return False

    def result(self) -> dict:
        p = np.array(self.points)
        if len(p) < 2:
            return {"valid": len(p), "frames": self.frames}
        d = np.linalg.norm(p - p.mean(axis=0), axis=1)
        return {"valid": len(p), "frames": self.frames, "valid_pct": 100.0 * len(p) / self.frames,
                "rms_mm": float(np.sqrt(np.mean(d ** 2))), "max_mm": float(d.max()),
                "sd_xyz_mm": p.std(axis=0, ddof=1).tolist()}


class FrameStudy:
    """Repeated touches of one point. For each N, a touch's point = mean of its first N frames,
    exactly like the registration recorder with N = 30."""

    COUNTS = (1, 2, 5, 10, 15, 20, 30, 45, 60, 90, 120)

    def __init__(self) -> None:
        self.touches = []                 # list of (M, 3) arrays
        self.intervals = []               # seconds between frames

    def add_touch(self, frames, times) -> None:
        self.touches.append(np.asarray(frames, float))
        self.intervals += list(np.diff(times))

    def analyze(self, t=None, reference=None) -> list:
        rows = []
        dt = float(np.median(self.intervals)) if self.intervals else None
        for n in self.COUNTS:
            if not self.touches or n > min(len(f) for f in self.touches):
                continue
            pts = np.array([f[:n].mean(axis=0) for f in self.touches])
            between = float(np.sqrt(np.mean(np.sum((pts - pts.mean(axis=0)) ** 2, axis=1)))) if len(pts) > 1 else None
            within = []                   # N-frame window means around each touch's full mean
            for f in self.touches:
                for w in range(len(f) // n):
                    within.append(np.sum((f[w * n:(w + 1) * n].mean(axis=0) - f.mean(axis=0)) ** 2))
            error = None
            if t is not None and reference is not None:
                error = float(np.mean(np.linalg.norm(pts @ t[:3, :3].T + t[:3, 3] - reference, axis=1)))
            rows.append({"n": n, "hold_ms": None if dt is None else n * dt * 1000,
                         "between_mm": between, "within_mm": float(np.sqrt(np.mean(within))), "error_mm": error})
        return rows

    def export(self, path, t=None, reference=None) -> int:
        return write_csv(path, ["n_frames", "hold_ms", "between_touches_mm", "within_touch_mm", "error_to_reference_mm"],
                         [[r["n"], f3(r["hold_ms"]), f3(r["between_mm"]), f3(r["within_mm"]), f3(r["error_mm"])]
                          for r in self.analyze(t, reference)])


def target_errors(targets, t, fiducial_names=()) -> dict:
    """name -> (error vector in image mm or None, also_used_as_fiducial). A target that was also a
    registration point is not an independent check: reported, but left out of the TRE."""
    out = {}
    for p in targets:
        e = None
        if p.tracker is not None and t is not None:
            e = p.tracker @ t[:3, :3].T + t[:3, 3] - p.image
        out[p.name] = (e, p.name in fiducial_names)
    return out


TRE_HEADER = ["session", "fiducials", "fre_mm", "target", "tre_mm", "ex", "ey", "ez", "cam_x", "cam_y", "cam_z"]


def append_tre_csv(path, session, errors, t, fiducial_names, fre) -> int:
    """Add this session's target errors to a CSV, one row per target. The error vector is stored in
    image axes (ex, ey, ez = L, P, S) and in camera axes (R^T e), to see which direction is worst."""
    new = not os.path.exists(path)
    n = 0
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(TRE_HEADER)
        for name, (e, is_fid) in errors.items():
            if e is None or is_fid:
                continue
            cam = t[:3, :3].T @ e
            w.writerow([session, "+".join(sorted(fiducial_names)), f3(fre), name, f"{np.linalg.norm(e):.4f}",
                        *[f"{v:.4f}" for v in e], *[f"{v:.4f}" for v in cam]])
            n += 1
    return n


def tre_csv_summary(path) -> dict:
    """All sessions in one CSV: overall TRE, per target, RMS per axis (image and camera), FRE."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    per_target = {}
    for r in rows:
        per_target.setdefault(r["target"], []).append(float(r["tre_mm"]))
    rms = lambda k: stats([float(r[k]) for r in rows]).get("rms")  # noqa: E731
    fre = {r["session"]: float(r["fre_mm"]) for r in rows if r.get("fre_mm")}
    return {"sessions": len({r["session"] for r in rows}),
            "all": stats([float(r["tre_mm"]) for r in rows]),
            "per_target": {k: stats(v) for k, v in sorted(per_target.items())},
            "axis_image": {k: rms(k) for k in ("ex", "ey", "ez")},
            "axis_camera": {k: rms(k) for k in ("cam_x", "cam_y", "cam_z")},
            "fre": stats(list(fre.values()))}


# --------------------------------------------------------------------------- recording
class Trajectory:
    """The stylus path in memory (Lintasan): one row per new sample while recording."""

    def __init__(self) -> None:
        self.rows, self.recording = [], False

    def on_sample(self, sample, world) -> None:
        if self.recording and sample.new:
            self.rows.append((sample.t, sample.valid, sample.raw, world))

    def export(self, path) -> int:
        xyz = lambda p: ["", "", ""] if p is None else [f"{v:.3f}" for v in p]  # noqa: E731
        return write_csv(path, ["t", "valid", "raw_x", "raw_y", "raw_z", "x", "y", "z"],
                         [[f"{t:.6f}", int(ok), *xyz(raw), *xyz(w)] for t, ok, raw, w in self.rows])


class SampleLog:
    """Every tick's sample straight to a CSV file: times, validity, LEDs, raw and registered position."""

    def __init__(self) -> None:
        self.file = self.writer = None
        self.rows = 0

    def start(self, path) -> None:
        self.file = open(path, "w", newline="")  # noqa: SIM115  (closed in stop())
        self.writer = csv.writer(self.file)
        self.writer.writerow(["t_capture", "t_read", "t_drawn", "valid", "n_led",
                              "raw_x", "raw_y", "raw_z", "x", "y", "z"])
        self.rows = 0

    def write(self, sample, world, t_drawn) -> None:
        if self.writer is None:
            return
        r = ["", "", ""] if sample.raw is None else [f"{v:.3f}" for v in sample.raw]
        w = ["", "", ""] if world is None else [f"{v:.3f}" for v in world]
        self.writer.writerow([f"{sample.t:.6f}", f"{sample.t_read:.6f}", f"{t_drawn:.6f}", int(sample.valid),
                              "" if sample.n_led is None else sample.n_led, *r, *w])
        self.rows += 1

    def stop(self) -> None:
        if self.file is not None:
            self.file.close()
        self.file = self.writer = None


# --------------------------------------------------------------------------- test source
class Sweep:
    """Synthetic stylus: a smooth closed 3D curve (Lissajous) filling the middle of the scan, one
    loop every `period_s`. With `dropout_every_s`, tracking is 'lost' for `dropout_s` each time,
    to try the recovery display without hiding real LEDs. Positions are in image mm, so they are
    passed through inv(T) like mouse clicks when a registration exists."""

    def __init__(self, low, high, period_s=24.0, dropout_every_s=None, dropout_s=1.0) -> None:
        self.center = (np.asarray(low, float) + np.asarray(high, float)) / 2
        self.half = 0.35 * (np.asarray(high, float) - np.asarray(low, float))
        self.period_s, self.dropout_every_s, self.dropout_s = period_s, dropout_every_s, dropout_s
        self.t0 = None

    def position(self, now):
        if self.t0 is None:
            self.t0 = now
        t = now - self.t0
        if self.dropout_every_s and t % self.dropout_every_s >= self.dropout_every_s - self.dropout_s:
            return None
        a = 2 * np.pi * t / self.period_s
        return self.center + self.half * np.array([np.sin(a), np.sin(2 * a), np.sin(3 * a + 0.5)])
