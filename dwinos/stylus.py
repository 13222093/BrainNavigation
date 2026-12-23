"""Where the stylus tip comes from.

Sources:
    "tracker"     the tracking team's program (tracking_b) with the two cameras
    "mouse"       a point clicked in DwiNOS (right-click the 3D surface / click a slice)
  testing build only:
    "tracker_sim" tracking_b's own simulation mode (their code, fake camera images)
    "sweep"       a synthetic path through the scan (testing.Sweep), with optional dropouts

tracking_b is used exactly as delivered: we only import its public class
PelacakStylus from its own folder and never write into that folder. It runs its own
camera thread; DwiNOS just asks for the latest position (posisi()) every timer tick.

read() returns a Sample:
    raw    (3,) tip position in the camera frame, mm, or None
    valid  True only when tracking_b says TRACKING (their rule)
    t      capture time (time.perf_counter() seconds, same clock as DwiNOS)
    n_led  how many LEDs both cameras see (None for the mouse)
    new    True if this is a frame DwiNOS has not seen before
    t_read when DwiNOS read it (so latency splits into capture -> read -> drawn)
    estimated  True when one LED is covered and tracking_b worked the tip out from the others:
           shown while navigating, never used to record registration or test points
"""

from __future__ import annotations

import importlib
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

TRACKING_B_FILES = ("pelacak_stylus.py", "config.py", "geometri.py", "tracker_core.py")


@dataclass
class Sample:
    raw: Optional[np.ndarray]
    valid: bool
    t: float
    n_led: Optional[int] = None
    new: bool = False
    t_read: float = 0.0
    estimated: bool = False


def find_tracking_b() -> Optional[Path]:
    """tracking_b folder: DWINOS_TRACKING_B, or searched upward from this program
    (works from the source folder and from dist/DwiNOS/DwiNOS.exe)."""
    env = os.environ.get("DWINOS_TRACKING_B")
    if env:
        return Path(env)
    start = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent
    for d in [start, *start.parents][:7]:
        for cand in (d / "tracking_b" / "tracking_b", d / "tracking_b"):
            if all((cand / f).is_file() for f in TRACKING_B_FILES):
                return cand
    return None


def import_tracking_b():
    folder = find_tracking_b()
    if folder is None:
        raise RuntimeError("Folder tracking_b tidak ditemukan (harus ada di samping folder program).")
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    sys.dont_write_bytecode = True          # no __pycache__ inside their folder
    return importlib.import_module("pelacak_stylus")


class Stylus:
    def __init__(self) -> None:
        self.source = "off"
        self.state = "off"          # off / starting / tracking / lost / error
        self.message = ""
        self.pelacak = None         # tracking_b's PelacakStylus while a tracker source runs
        self._mouse = None
        self._mouse_t = 0.0
        self.path = None            # "sweep": function time -> position (or None = dropout)
        self._last_t = None
        self._run = 0               # increases at every start/stop; a late camera opening checks it

    # ------------------------------------------------------------- start / stop
    def start(self, source: str, path=None) -> None:
        self.stop()
        self.source, self.path = source, path
        if source == "sweep":
            self.state, self.message = "tracking", "lintasan sintetis"
        elif source == "mouse":
            self.state, self.message = "starting", "klik kanan permukaan 3D atau klik irisan"
        elif source in ("tracker", "tracker_sim"):
            self.state, self.message = "starting", "membuka tracking_b..."
            # opening the cameras takes seconds: do it in the background so the window stays alive
            threading.Thread(target=self._open_tracker, args=(source == "tracker_sim", self._run),
                             daemon=True).start()

    def _open_tracker(self, simulation: bool, run: int) -> None:
        try:
            module = import_tracking_b()
            p = module.PelacakStylus(simulasi=simulation)
            p.mulai()                          # raises with tracking_b's own message on failure
            if run != self._run:               # the user switched source while the cameras opened
                p.berhenti()
                return
            self.pelacak = p
            self.message = "kamera stereo" if not simulation else "simulasi tracking_b"
        except Exception as exc:  # noqa: BLE001
            self.state, self.message = "error", str(exc) or type(exc).__name__

    def stop(self) -> None:
        self._run += 1
        p, self.pelacak = self.pelacak, None
        if p is not None:
            p.berhenti()                       # releases the cameras
        self.source, self.state, self.message = "off", "off", ""
        self._mouse, self._last_t = None, None

    def set_mouse(self, xyz) -> None:
        self._mouse = np.asarray(xyz, float)
        self._mouse_t = time.perf_counter()

    def cameras(self):
        """Both pictures and the LEDs found in them, from the same moment: (left, right, leds_left, leds_right),
        or None while there is no picture. Pictures are BGR, not to be changed. leds = [(u, v)] in pixels,
        or None with a tracking_b that has no gambar_led()."""
        p = self.pelacak
        if p is None:
            return None
        if hasattr(p, "gambar_led"):
            left, right, leds_l, leds_r = p.gambar_led()
        else:
            (left, right), leds_l, leds_r = p.gambar(overlay=True), None, None
        return None if left is None or right is None else (left, right, leds_l, leds_r)

    # --------------------------------------------------------------------- read
    def read(self) -> Sample:
        s = self._read()
        s.t_read = time.perf_counter()
        return s

    def _read(self) -> Sample:
        now = time.perf_counter()
        if self.source == "sweep":
            xyz = self.path(now)
            self.state = "tracking" if xyz is not None else "lost"
            return Sample(xyz, xyz is not None, now, 3 if xyz is not None else 0, True)
        if self.source == "mouse":
            if self._mouse is None:
                return Sample(None, False, now)
            self.state = "tracking"
            return Sample(self._mouse.copy(), True, now, None, True)   # held still: every tick is a frame
        p = self.pelacak
        if p is None:
            return Sample(None, False, now)
        if p.galat:                                    # their thread stopped with an error
            self.state, self.message = "error", p.galat
            return Sample(None, False, now)
        d = p.posisi()
        t = d.get("t") or now
        new = t != self._last_t
        self._last_t = t
        valid = d.get("status") == "TRACKING" and d.get("x") is not None
        self.state = "tracking" if valid else "lost"
        self.message = f"{d.get('status')}: {d.get('n_led')} LED terlihat"
        if not valid:
            return Sample(None, False, t, d.get("n_led"), new)
        raw = np.array([d["x"], d["y"], d["z"]], float)
        estimated = bool(d.get("estimasi"))
        if estimated:
            self.message += f", {d.get('hilang')} tertutup: posisi perkiraan"
        return Sample(raw, True, t, d.get("n_led"), new, estimated=estimated)

    def info(self) -> dict:
        return self.pelacak.info() if self.pelacak is not None else {}

    def has_pivot(self) -> bool:
        return self.info().get("ada_pivot", True)
