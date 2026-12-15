"""Read a DICOM series into a volume (spec SP3).

A CT or MR scan is a folder of files, one slice per file. To turn it into a 3D array that
sits correctly in patient space we need, from the DICOM headers:
    ImagePositionPatient     where the first pixel of each slice is (mm)
    ImageOrientationPatient  the directions of the image rows and columns
    PixelSpacing             mm between pixels
    RescaleSlope/Intercept   to turn stored values into real values (Hounsfield units for CT)

Steps:
    1. read every file's header, group the files by series, keep the series the user picks
    2. sort the slices along the slice normal (file names are not reliable)
    3. stack the pixels and apply the rescale
    4. build the 4x4 matrix voxel index -> patient mm (LPS: +x left, +y posterior, +z superior)
    5. flip / swap the array axes so +i points left, +j posterior, +k superior; then the
       axial, coronal and sagittal views are plain array slices for any scan direction

Volume conventions: array[k, j, i] with i = column, j = row, k = slice;
world = affine @ [i, j, k, 1].
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import pydicom


@dataclass
class Series:
    uid: str
    description: str
    modality: str
    files: list = field(default_factory=list)

    def label(self) -> str:
        return f"{self.modality} | {self.description or '(tanpa deskripsi)'} | {len(self.files)} irisan"


@dataclass
class Volume:
    array: np.ndarray            # (nz, ny, nx) float32
    affine: np.ndarray           # 4x4 voxel index -> world mm
    modality: str = ""
    description: str = ""

    @property
    def dims(self):              # (nx, ny, nz)
        return self.array.shape[::-1]

    @property
    def spacing(self):           # mm along i, j, k
        return np.linalg.norm(self.affine[:3, :3], axis=0)

    def to_world(self, ijk):
        return np.asarray(ijk, float) @ self.affine[:3, :3].T + self.affine[:3, 3]

    def to_voxel(self, xyz):
        inv = np.linalg.inv(self.affine)
        return np.asarray(xyz, float) @ inv[:3, :3].T + inv[:3, 3]

    def nearest_voxel(self, xyz):
        ijk = np.clip(np.rint(self.to_voxel(xyz)), 0, np.array(self.dims) - 1)
        return tuple(int(v) for v in ijk)

    def contains(self, xyz) -> bool:
        ijk = self.to_voxel(xyz)
        return bool(np.all(ijk >= -0.5) and np.all(ijk <= np.array(self.dims) - 0.5))

    def center(self):
        return self.to_world((np.array(self.dims) - 1) / 2.0)


def find_series(folder, progress=None) -> list:
    """All image series in a folder (and its sub-folders), largest first."""
    paths = [os.path.join(root, f) for root, _, files in os.walk(folder) for f in sorted(files)]
    series = {}
    for n, path in enumerate(paths):
        if progress and n % 20 == 0:
            progress(n, len(paths))
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True)
        except Exception:  # noqa: BLE001  (not a DICOM file: skip it)
            continue
        if "Rows" not in ds or "ImagePositionPatient" not in ds:
            continue
        uid = str(ds.get("SeriesInstanceUID", ""))
        if uid not in series:
            series[uid] = Series(uid, str(ds.get("SeriesDescription", "")).strip(), str(ds.get("Modality", "")))
        series[uid].files.append(path)
    if not series:
        raise ValueError(f"Tidak ada citra DICOM di {folder}")
    return sorted(series.values(), key=lambda s: len(s.files), reverse=True)


def load_series(series: Series, progress=None) -> Volume:
    slices = []
    for n, path in enumerate(series.files):
        if progress and n % 10 == 0:
            progress(n, len(series.files))
        slices.append(pydicom.dcmread(path))

    # 1. slice direction = row direction x column direction
    iop = np.array(slices[0].ImageOrientationPatient, float)
    row_dir, col_dir = iop[:3], iop[3:]
    normal = np.cross(row_dir, col_dir)

    # 2. sort by position along the normal
    slices.sort(key=lambda ds: float(np.dot(np.array(ds.ImagePositionPatient, float), normal)))
    positions = [float(np.dot(np.array(ds.ImagePositionPatient, float), normal)) for ds in slices]

    # 3. pixels -> real values
    array = np.stack([ds.pixel_array.astype(np.float32) * float(ds.get("RescaleSlope", 1) or 1)
                      + float(ds.get("RescaleIntercept", 0) or 0) for ds in slices])

    # 4. voxel -> world matrix
    dy, dx = (float(v) for v in slices[0].PixelSpacing)        # DICOM order: row spacing, column spacing
    dz = float(np.median(np.diff(positions))) if len(slices) > 1 else float(slices[0].get("SliceThickness", 1))
    affine = np.eye(4)
    affine[:3, 0] = row_dir * dx
    affine[:3, 1] = col_dir * dy
    affine[:3, 2] = normal * dz
    affine[:3, 3] = np.array(slices[0].ImagePositionPatient, float)
    vol = Volume(array, affine, series.modality, series.description)

    # 5. point the axes at L, P, S
    return to_lps(vol)


def to_lps(vol: Volume) -> Volume:
    """Swap and flip array axes so voxel axis 0, 1, 2 point Left, Posterior, Superior.
    Only the indexing changes: every voxel keeps its world position."""
    direction = vol.affine[:3, :3] / vol.spacing
    perm = [int(np.argmax(np.abs(direction[a]))) for a in range(3)]    # voxel axis closest to world axis a
    if sorted(perm) != [0, 1, 2]:
        perm = [0, 1, 2]                                               # 45 degree tilt: leave as it is
    signs = [1 if direction[a, perm[a]] > 0 else -1 for a in range(3)]
    arr = vol.array.transpose(2, 1, 0).transpose(perm)                 # now indexed [i, j, k] in the new order
    m = np.zeros((4, 4))                                               # new index -> old index
    m[3, 3] = 1
    for a in range(3):
        if signs[a] < 0:
            arr = np.flip(arr, axis=a)
            m[perm[a], 3] = vol.array.shape[::-1][perm[a]] - 1
        m[perm[a], a] = signs[a]
    return Volume(np.ascontiguousarray(arr.transpose(2, 1, 0)), vol.affine @ m, vol.modality, vol.description)


# ---------------------------------------------------------------- display helpers
def default_window(vol: Volume):
    """(center, width) for the slice display: CT brain window, otherwise the 1-99 % range."""
    if vol.modality == "CT":
        return 40.0, 80.0
    lo, hi = np.percentile(vol.array[::2, ::2, ::2], [1, 99])
    return float((lo + hi) / 2), float(max(hi - lo, 1e-3))


def default_surface_level(vol: Volume) -> float:
    """Threshold for the 3D surface: skin for CT (-300 HU), Otsu's threshold otherwise."""
    if vol.modality == "CT" and vol.array.min() < -500:
        return -300.0
    return otsu(vol.array[::2, ::2, ::2])


def otsu(values) -> float:
    """Otsu's method: the threshold that best separates the histogram into two classes."""
    hist, edges = np.histogram(values, bins=256)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers) / np.maximum(w0, 1)
    m1 = (np.sum(hist * centers) - np.cumsum(hist * centers)) / np.maximum(w1, 1)
    between = w0 * w1 * (m0 - m1) ** 2
    best = np.flatnonzero(between >= between.max() * (1 - 1e-9))
    return float((centers[best[0]] + centers[best[-1]]) / 2)
