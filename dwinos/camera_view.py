"""Live view of both cameras on the Registrasi page, so the user sees why a point is not recording.

Each camera shows its picture with a ring around every LED that tracking_b found, and beside it those
LEDs enlarged from the full-size picture: a small sharp dot is in focus, a wide faint one is not.
The frame around the picture is green when all three LEDs are seen. It is orange when one is close to the
edge of the picture, or covered while the stylus is still tracked. It is red when that camera sees too little.
"""

from __future__ import annotations

from PyQt5.QtCore import QPointF, QRect, Qt
from PyQt5.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

GOOD, WARN, BAD, IDLE = "#30d060", "#ff9a00", "#ff5050", "#44444c"
EDGE_PX = 40                  # an LED closer than this to the edge of the full-size picture is about to leave it
CROP_PX = 64                  # side of the enlarged square, in pixels of the full-size picture
N_LED = 3
FOCUS_HINT = "Kotak kanan = LED diperbesar. Titik kecil dan tegas: fokus. Melebar dan pudar: tidak fokus."


def judge(leds, width, height, tracked=False):
    """(colour, text) for one camera. leds = [(u, v)] in pixels, or None when tracking_b does not say.
    tracked: the stylus has a position now, so one covered LED is a warning and not a fault."""
    if leds is None:
        return IDLE, ""
    if not leds:
        return BAD, "stylus tidak terlihat"
    if len(leds) < N_LED:
        return WARN if tracked and len(leds) == N_LED - 1 else BAD, f"{len(leds)} dari {N_LED} LED terlihat"
    if any(min(u, v, width - 1 - u, height - 1 - v) < EDGE_PX for u, v in leds):
        return WARN, "LED dekat tepi gambar"
    return GOOD, f"{N_LED} LED terlihat"


class CameraView(QWidget):
    """One camera: picture on the left, the LEDs enlarged in a column on the right."""

    def __init__(self, name: str) -> None:
        super().__init__()
        self.name = name
        self.colour, self.text = IDLE, "menunggu gambar"
        self.picture, self.crops, self.rings = None, [], []
        self.size_px = (1280, 720)
        self.setMinimumSize(220, 110)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def areas(self):
        """(rectangle of the picture, side of one enlarged square) that fit in the widget."""
        w, h = self.size_px
        room_h = max(self.height() - 20, 30)                         # 20 px for the text line
        ph = int(min(room_h, (self.width() - 6) / (w / h + 1 / N_LED)))
        pw, side = int(ph * w / h), ph // N_LED
        left = (self.width() - pw - 6 - side) // 2
        return QRect(left, 20, pw, ph), side

    def show_frame(self, bgr, leds, tracked=False) -> None:
        """bgr: full-size picture, or None. leds: [(u, v)] px, or None when they are not known."""
        if bgr is None:
            self.picture, self.crops, self.rings = None, [], []
            self.colour, self.text = IDLE, "menunggu gambar"
            self.update()
            return
        h, w = bgr.shape[:2]
        self.size_px = (w, h)
        self.colour, self.text = judge(leds, w, h, tracked)
        rect, side = self.areas()
        dpr = self.devicePixelRatioF()

        def pixmap(image):
            pix = QPixmap.fromImage(image)
            pix.setDevicePixelRatio(dpr)
            return pix
        import cv2                      # present whenever there is a picture: tracking_b needs it
        small = cv2.resize(bgr, (max(1, int(rect.width() * dpr)), max(1, int(rect.height() * dpr))),
                           interpolation=cv2.INTER_AREA)       # averages, so a dot of a few pixels does not vanish
        self.picture = pixmap(QImage(small.data, small.shape[1], small.shape[0], small.strides[0], QImage.Format_BGR888))
        self.rings = [((u + 0.5) / w, (v + 0.5) / h) for u, v in leds or []]
        full = QImage(bgr.data, w, h, bgr.strides[0], QImage.Format_BGR888)
        half, px = CROP_PX // 2, max(1, int(side * dpr))
        self.crops = [pixmap(full.copy(int(round(u)) - half, int(round(v)) - half, CROP_PX, CROP_PX)
                             .scaled(px, px, Qt.IgnoreAspectRatio, Qt.SmoothTransformation))
                      for u, v in sorted(leds or [], key=lambda p: p[1])[:N_LED]]          # top to bottom
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        rect, side = self.areas()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(rect, QColor("#000"))
        if self.picture is not None:
            p.drawPixmap(rect.topLeft(), self.picture)
            p.setClipRect(rect)
            p.setPen(QPen(QColor("#ffffff"), 1.5))
            for x, y in self.rings:
                p.drawEllipse(QPointF(rect.x() + x * rect.width(), rect.y() + y * rect.height()), 7, 7)
            p.setClipping(False)
        p.setPen(QPen(QColor(self.colour), 2))
        p.drawRect(rect.adjusted(1, 1, -1, -1))
        for i in range(N_LED):
            box = QRect(rect.right() + 7, rect.y() + i * side, side - 2, side - 2)
            p.fillRect(box, QColor("#000"))
            if i < len(self.crops):
                p.drawPixmap(box, self.crops[i])
            p.setPen(QPen(QColor(IDLE), 1))
            p.drawRect(box)
        p.setPen(QColor(self.colour if self.colour != IDLE else "#a8a8b0"))
        p.drawText(QRect(rect.x(), 0, self.width() - rect.x(), 18), Qt.AlignVCenter | Qt.AlignLeft,
                   f"{self.name}: {self.text}" if self.text else self.name)
        p.end()


class CameraPanel(QWidget):
    """Both cameras side by side and one line of text. Hidden while the stylus does not use cameras."""

    def __init__(self) -> None:
        super().__init__()
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 2)
        root.setSpacing(2)
        row = QHBoxLayout()
        self.left, self.right = CameraView("Kamera kiri"), CameraView("Kamera kanan")
        row.addWidget(self.left)
        row.addWidget(self.right)
        root.addLayout(row, 1)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setStyleSheet("color:#a8a8b0; font-size:12px;")
        root.addWidget(self.note)
        self.hide()

    def refresh(self, stylus, sample) -> None:
        """Called by main.py about 12 times a second while the Registrasi page is open."""
        uses = stylus.source in ("tracker", "tracker_sim")
        if self.isHidden() == uses:
            self.setVisible(uses)
        if not uses:
            return
        frame = stylus.cameras()
        left, right, leds_l, leds_r = frame if frame is not None else (None, None, None, None)
        self.left.show_frame(left, leds_l, sample.valid)
        self.right.show_frame(right, leds_r, sample.valid)
        if frame is None:
            note = stylus.message
        elif sample.estimated:
            note = "Satu LED tertutup, posisi hanya perkiraan: titik baru terekam setelah ketiga LED terlihat."
        else:
            note = FOCUS_HINT
        if self.note.text() != note:
            self.note.setText(note)
