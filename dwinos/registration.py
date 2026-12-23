"""Point-based rigid registration (spec SP1): stylus (camera) space -> image (DICOM) space.

The operator touches N points with the stylus whose positions in the scan are known.
We then look for the rotation R and translation t that best map the touched positions p_i
onto the scan positions q_i:

    minimise  sum_i | R p_i + t - q_i |^2          (no scaling: the patient does not shrink)

Closed-form answer (Kabsch / Arun, by SVD):
    1. centre both point sets:      p_i' = p_i - mean(p),   q_i' = q_i - mean(q)
    2. covariance:                  H = sum_i p_i' q_i'^T
    3. SVD:                         H = U S V^T
    4. rotation:                    R = V diag(1, 1, d) U^T,  d = sign(det(V U^T))  (no mirror)
    5. translation:                 t = mean(q) - R mean(p)

Errors:
    residual of point i = | R p_i + t - q_i |
    FRE = RMS of the residuals of the points used for the fit
    TRE = the same distance at a point NOT used for the fit (Uji akurasi)
FRE and TRE are statistically independent (Fitzpatrick), so a small FRE does not prove accuracy.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class Point:
    name: str
    image: np.ndarray                     # (3,) position in the scan, mm
    tracker: Optional[np.ndarray] = None  # (3,) averaged stylus position, mm (None = not recorded)
    spread: Optional[float] = None        # RMS spread of the averaged frames, mm


def kabsch(p, q) -> np.ndarray:
    """4x4 matrix T with T @ [p, 1] ~ [q, 1]. p, q: (N, 3), N >= 3 and not on one line."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    pc, qc = p.mean(axis=0), q.mean(axis=0)
    h = (p - pc).T @ (q - qc)
    u, s, vt = np.linalg.svd(h)
    if s[1] < 1e-6 * max(s[0], 1e-12):
        raise ValueError("titik-titik segaris; sebarkan titiknya")
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    t = np.eye(4)
    t[:3, :3] = r
    t[:3, 3] = qc - r @ pc
    return t


def apply(t: np.ndarray, xyz) -> np.ndarray:
    """Apply a 4x4 matrix to one point or to an (N, 3) array."""
    xyz = np.asarray(xyz, float)
    return xyz @ t[:3, :3].T + t[:3, 3]


def residuals(points, t) -> dict:
    """name -> distance (mm) between the registered stylus point and the scan point."""
    return {p.name: float(np.linalg.norm(apply(t, p.tracker) - p.image)) for p in points if p.tracker is not None}


def fre(points, t) -> float:
    r = list(residuals(points, t).values())
    return float(np.sqrt(np.mean(np.square(r)))) if r else float("nan")


def register(points) -> np.ndarray:
    used = [p for p in points if p.tracker is not None]
    if len(used) < 3:
        raise ValueError(f"perlu minimal 3 titik terekam ({len(used)} sejauh ini)")
    return kabsch([p.tracker for p in used], [p.image for p in used])


def outliers(points, t, factor: float = 2.5, floor_mm: float = 1.0) -> list:
    """Points whose residual is much larger than the others' (probably a wrong touch). Needs 4+."""
    res = residuals(points, t)
    if len(res) < 4:
        return []
    out = []
    for name, r in res.items():
        others = [v for k, v in res.items() if k != name]
        if r > max(floor_mm, factor * float(np.median(others))):
            out.append(name)
    return out


# ------------------------------------------------------------------ recording
class Recorder:
    """Averages the next N new tracked frames while the tip rests on a point."""

    def __init__(self) -> None:
        self.name = None
        self.frames = []
        self.n = 0
        self.t_start = 0.0

    @property
    def active(self) -> bool:
        return self.name is not None

    def start(self, name, n, now) -> None:
        self.name, self.frames, self.n, self.t_start = name, [], n, now

    def cancel(self) -> None:
        self.name = None

    def feed(self, sample):
        """Give every sample. Returns (name, mean, spread, frames) when done, else None."""
        if self.name is None or not sample.valid or not sample.new or sample.estimated:
            return None
        self.frames.append(sample.raw)
        if len(self.frames) < self.n:
            return None
        f = np.array(self.frames)
        mean = f.mean(axis=0)
        spread = float(np.sqrt(np.mean(np.sum((f - mean) ** 2, axis=1))))
        name, self.name = self.name, None
        return name, mean, spread, f


# ------------------------------------------------------------------ files
def load_points_csv(path, column="apex") -> list:
    """name,x,y,z  or balok_uji's divots.csv (name,apex_x,...,tip_center_x,...)
    or tracking_b's benda_uji.csv (id,x,y,z: ids become D1, D2, ...)."""
    pts = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            row = {k.strip().lower(): v for k, v in row.items() if k}
            name = (row.get("name") or row.get("id") or "").strip()
            if not name:
                continue
            if name.replace(".", "").isdigit():
                name = f"D{int(float(name))}"
            prefix = f"{column}_" if f"{column}_x" in row else ""
            pts.append(Point(name, np.array([float(row[prefix + a]) for a in "xyz"])))
    if not pts:
        raise ValueError("CSV tidak berisi titik (kolom: name,x,y,z)")
    return pts


def save_points_csv(points, path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "x", "y", "z"])
        for p in points:
            w.writerow([p.name, *(f"{v:.4f}" for v in p.image)])


def save_session(points, t, path) -> None:
    data = {"points": [{"name": p.name, "image": p.image.tolist(),
                        "tracker": None if p.tracker is None else p.tracker.tolist(), "spread": p.spread}
                       for p in points],
            "matrix": None if t is None else t.tolist()}
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def load_session(path):
    with open(path) as f:
        data = json.load(f)
    points = [Point(d["name"], np.array(d["image"]), None if d["tracker"] is None else np.array(d["tracker"]),
                    d.get("spread")) for d in data["points"]]
    return points, None if data.get("matrix") is None else np.array(data["matrix"])
