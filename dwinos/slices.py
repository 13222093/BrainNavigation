"""The three slice panels (axial, coronal, sagittal) with the stylus crosshair.

The volume comes from dicom_loader already pointed at L, P, S (voxel axis i = Left,
j = Posterior, k = Superior), so each view is a plain numpy slice:
    axial    array[k, :, :]   seen from the feet:  screen left = patient Right, top = Anterior
    coronal  array[:, j, :]   seen from the front: screen left = patient Right, top = Superior
    sagittal array[:, :, i]   seen from the left:  screen left = Anterior,      top = Superior
(the "radiological" convention used by clinical viewers). Coronal and sagittal are
flipped up-down so Superior is at the top.

Drawing: window/level the slice to 0..255, draw it with QPainter at its true mm size,
then the crosshair (green = valid, dashed orange = lost or outside) and the direction letters.
A left click on a slice gives the world point under the mouse (used by the mouse stylus).
"""

from __future__ import annotations

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QImage, QPainter, QPen
from PyQt5.QtWidgets import QWidget

from appconfig import CROSSHAIR_LOST, CROSSHAIR_OK

TITLES = {"axial": "Aksial", "coronal": "Koronal", "sagittal": "Sagital"}
LETTERS = {"axial": ("R", "L", "A", "P"), "coronal": ("R", "L", "S", "I"), "sagittal": ("A", "P", "S", "I")}


def cut(vol, plane, ijk):
    """Slice image (rows top->bottom), crosshair (col, row) and mm per (col, row)."""
    i, j, k = ijk
    a = vol.array
    nz = a.shape[0]
    sx, sy, sz = vol.spacing
    if plane == "axial":
        return a[k], (i, j), (sx, sy)
    if plane == "coronal":
        return a[:, j, :][::-1], (i, nz - 1 - k), (sx, sz)
    return a[:, :, i][::-1], (j, nz - 1 - k), (sy, sz)


def click_to_voxel(vol, plane, ijk, col, row):
    """Inverse of cut(): a pixel on a slice -> voxel index."""
    i, j, k = ijk
    nz = vol.array.shape[0]
    if plane == "axial":
        return np.array([col, row, k], float)
    if plane == "coronal":
        return np.array([col, j, nz - 1 - row], float)
    return np.array([i, col, nz - 1 - row], float)


class SlicePanel(QWidget):
    clicked = pyqtSignal(object)            # world point (3,) under a left click

    def __init__(self, plane: str) -> None:
        super().__init__()
        self.plane = plane
        self.vol = None
        self.ijk = (0, 0, 0)
        self.ok = False
        self.window = (0.0, 1.0)
        self.setMinimumSize(200, 160)
        self._rect = QRectF()

    def set_volume(self, vol, window) -> None:
        self.vol, self.window = vol, window
        self.ijk = vol.nearest_voxel(vol.center())
        self.update()

    def set_window(self, center, width) -> None:
        self.window = (center, max(width, 1e-3))
        self.update()

    def set_point(self, world, ok) -> None:
        ijk = self.vol.nearest_voxel(world)
        if (ijk, ok) != (self.ijk, self.ok):          # redraw only when something changed
            self.ijk, self.ok = ijk, ok
            self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.fillRect(self.rect(), Qt.black)
        p.setPen(QColor("#8ab4f8"))
        p.drawText(6, 16, TITLES[self.plane])
        if self.vol is None:
            return
        img, (col, row), (mx, my) = cut(self.vol, self.plane, self.ijk)
        center, width = self.window
        gray = np.clip((img - (center - width / 2)) * (255.0 / width), 0, 255).astype(np.uint8)
        gray = np.ascontiguousarray(gray)
        h, w = gray.shape
        qimg = QImage(gray.data, w, h, w, QImage.Format_Grayscale8)

        scale = min((self.width() - 8) / (w * mx), (self.height() - 26) / (h * my))   # screen pixels per mm
        dw, dh = w * mx * scale, h * my * scale
        x0, y0 = (self.width() - dw) / 2, 20 + (self.height() - 20 - dh) / 2
        self._rect = QRectF(x0, y0, dw, dh)
        p.drawImage(self._rect, qimg)

        cx, cy = x0 + (col + 0.5) * mx * scale, y0 + (row + 0.5) * my * scale
        pen = QPen(QColor(CROSSHAIR_OK if self.ok else CROSSHAIR_LOST))
        pen.setStyle(Qt.SolidLine if self.ok else Qt.DashLine)
        p.setPen(pen)
        p.drawLine(QPointF(cx, y0), QPointF(cx, y0 + dh))
        p.drawLine(QPointF(x0, cy), QPointF(x0 + dw, cy))

        left, right, top, bottom = LETTERS[self.plane]
        p.setPen(QColor("#e0c040"))
        p.drawText(QRectF(x0 + 3, y0, 20, dh), Qt.AlignVCenter | Qt.AlignLeft, left)
        p.drawText(QRectF(x0 + dw - 23, y0, 20, dh), Qt.AlignVCenter | Qt.AlignRight, right)
        p.drawText(QRectF(x0, y0 + 2, dw, 16), Qt.AlignHCenter | Qt.AlignTop, top)
        p.drawText(QRectF(x0, y0 + dh - 18, dw, 16), Qt.AlignHCenter | Qt.AlignBottom, bottom)

    def mousePressEvent(self, ev) -> None:  # noqa: N802
        if self.vol is None or ev.button() != Qt.LeftButton or not self._rect.contains(ev.pos()):
            return
        img, _, _ = cut(self.vol, self.plane, self.ijk)
        h, w = img.shape
        col = (ev.pos().x() - self._rect.x()) / self._rect.width() * w - 0.5
        row = (ev.pos().y() - self._rect.y()) / self._rect.height() * h - 0.5
        self.clicked.emit(self.vol.to_world(click_to_voxel(self.vol, self.plane, self.ijk, col, row)))
