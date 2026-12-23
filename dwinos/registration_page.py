"""Registrasi page: 3D view with both cameras under it on the left, the point list and buttons on the right.

Workflow (spec SP1, B300 "panduan registrasi"):
    1. Impor titik (CSV) or right-click the 3D surface in "tambah titik" mode
    2. select a row, rest the stylus tip on that point, press F2: 30 frames are averaged
    3. Hitung registrasi: Kabsch fit -> FRE and the error of each point
    4. Simpan sesi to keep points + matrix
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (QAbstractItemView, QFileDialog, QGroupBox, QHBoxLayout, QHeaderView, QInputDialog,
                             QLabel, QMessageBox, QProgressBar, QPushButton, QRadioButton, QSplitter, QTableWidget,
                             QTableWidgetItem, QVBoxLayout, QWidget)

import registration as reg
from appconfig import REG_MAX_SPREAD_MM, REG_SAMPLES, REG_TIMEOUT_S
from camera_view import CameraPanel
from pages import TopBar

GOOD, OK, BAD = "#30d060", "#e0c040", "#ff5050"


def fmt(v) -> str:
    return "-" if v is None else f"{v[0]:.1f}  {v[1]:.1f}  {v[2]:.1f}"


def ask_column(parent, path):
    """divots.csv has two sets of coordinates per divot; ask which one (None = cancelled)."""
    header = Path(path).read_text(encoding="utf-8-sig").splitlines()[0].lower()
    if "tip_center_x" not in header:
        return "apex"
    item, ok = QInputDialog.getItem(parent, "Titik mana pada divot?",
                                    "apex = dasar kerucut (ujung runcing)\ntip_center = pusat ujung bola 0,5 mm",
                                    ["apex", "tip_center"], 0, False)
    return item if ok else None


class RegistrationPage(QWidget):
    changed = pyqtSignal()                 # points or matrix changed
    selected_point = pyqtSignal(object)    # image position of the row selected in the table, or None

    def __init__(self, view3d) -> None:
        super().__init__()
        self.points: list = []
        self.T = None                      # 4x4 camera -> image matrix, None = not registered
        self.recorder = reg.Recorder()

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        self.top = TopBar("Registrasi")
        root.addWidget(self.top)
        split = QSplitter(Qt.Horizontal)
        left = QSplitter(Qt.Vertical)      # drag the line between them to give the 3D view or the cameras more room
        self.cameras = CameraPanel()
        left.addWidget(view3d)
        left.addWidget(self.cameras)
        left.setCollapsible(0, False)
        left.setStretchFactor(0, 1)
        left.setStretchFactor(1, 0)
        left.setSizes([620, 260])
        split.addWidget(left)
        panel = QWidget()
        split.addWidget(panel)
        split.setSizes([900, 560])
        root.addWidget(split, 1)
        lay = QVBoxLayout(panel)

        mode = QGroupBox("Klik kanan pada permukaan 3D")
        ml = QVBoxLayout(mode)
        self.rb_move = QRadioButton("memindahkan stylus mouse ke sana")
        self.rb_add = QRadioButton("menambah titik registrasi di sana")
        self.rb_move.setChecked(True)
        ml.addWidget(self.rb_move)
        ml.addWidget(self.rb_add)
        lay.addWidget(mode)

        row = QHBoxLayout()
        for text, fn in (("Impor titik...", self.import_points), ("Ekspor titik...", self.export_points),
                         ("Ganti nama", self.rename_point), ("Hapus", self.remove_point)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        lay.addLayout(row)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Titik", "Citra (mm)", "Stylus (mm)", "Sebaran", "Galat"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self.on_selection)
        lay.addWidget(self.table, 1)

        row = QHBoxLayout()
        self.b_record = QPushButton("Rekam titik (F2)")
        self.b_record.clicked.connect(self.record_selected)
        b_cancel = QPushButton("Batal")
        b_cancel.clicked.connect(self.recorder.cancel)
        b_clear = QPushButton("Hapus rekaman")
        b_clear.clicked.connect(self.clear_recording)
        for b in (self.b_record, b_cancel, b_clear):
            row.addWidget(b)
        lay.addLayout(row)
        self.progress = QProgressBar()
        self.progress.setRange(0, REG_SAMPLES)
        self.progress.setFormat("%v / %m frame")
        lay.addWidget(self.progress)

        row = QHBoxLayout()
        for text, fn in (("Hitung registrasi", self.compute), ("Atur ulang", self.reset),
                         ("Simpan sesi...", self.save), ("Muat sesi...", self.load)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        lay.addLayout(row)

        self.result = QLabel("Belum teregistrasi: stylus digambar pada koordinat kamera.")
        self.result.setWordWrap(True)
        self.live = QLabel()
        self.message = QLabel()
        self.message.setWordWrap(True)
        self.message.setStyleSheet("color:#bbbbbb;")
        for w in (self.result, self.live, self.message):
            lay.addWidget(w)

    # ----------------------------------------------------------------- table
    def selected(self):
        rows = self.table.selectionModel().selectedRows()
        return self.points[rows[0].row()] if rows else None

    def on_selection(self) -> None:
        p = self.selected()
        self.selected_point.emit(None if p is None else p.image)

    def refresh(self) -> None:
        keep = self.table.currentRow()
        res = reg.residuals(self.points, self.T) if self.T is not None else {}
        bad = set(reg.outliers(self.points, self.T)) if self.T is not None else set()
        self.table.setRowCount(len(self.points))
        for r, p in enumerate(self.points):
            spread = "" if p.spread is None else f"{p.spread:.2f}"
            error = "" if p.name not in res else f"{res[p.name]:.2f}" + ("  rekam ulang" if p.name in bad else "")
            for c, text in enumerate([p.name, fmt(p.image), fmt(p.tracker), spread, error]):
                self.table.setItem(r, c, QTableWidgetItem(text))
            if p.spread is not None:
                self.table.item(r, 3).setForeground(QColor(BAD if p.spread > REG_MAX_SPREAD_MM else GOOD))
            if p.name in res:
                self.table.item(r, 4).setForeground(QColor(BAD if p.name in bad else (GOOD if res[p.name] < 1 else OK)))
        if self.points:
            self.table.selectRow(min(max(keep, 0), len(self.points) - 1))
        if self.T is None:
            self.result.setText("Belum teregistrasi: stylus digambar pada koordinat kamera.")
        else:
            n = len(res)
            text = f"Teregistrasi. FRE {reg.fre(self.points, self.T):.2f} mm dari {n} titik."
            if n == 3:
                text += " Hanya 3 titik: titik yang salah tidak terdeteksi; pakai 4 atau lebih."
            if bad:
                text += f" Galat {', '.join(sorted(bad))} jauh lebih besar dari titik lain: rekam ulang lalu hitung lagi."
            self.result.setText(text)
        self.changed.emit()

    # ------------------------------------------------------------- point list
    def import_points(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Titik registrasi (CSV)", "", "CSV (*.csv)")
        column = ask_column(self, path) if path else None
        if column is None:
            return
        try:
            self.points, self.T = reg.load_points_csv(path, column), None
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Impor titik", str(exc))
            return
        self.message.setText(f"{len(self.points)} titik dimuat. Hapus titik yang tidak dipakai.")
        self.refresh()

    def export_points(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Ekspor titik", "titik_registrasi.csv", "CSV (*.csv)")
        if path:
            reg.save_points_csv(self.points, path)

    def add_point(self, world) -> None:
        names = {p.name for p in self.points}
        n = 1
        while f"P{n}" in names:
            n += 1
        self.points.append(reg.Point(f"P{n}", np.asarray(world, float)))
        self.message.setText(f"P{n} ditambahkan. Klik 'Ganti nama' untuk memberi nama.")
        self.refresh()

    def rename_point(self) -> None:
        p = self.selected()
        if p is None:
            return
        name, ok = QInputDialog.getText(self, "Ganti nama", "Nama baru:", text=p.name)
        if ok and name.strip() and name.strip() not in {q.name for q in self.points}:
            p.name = name.strip()
            self.refresh()

    def remove_point(self) -> None:
        p = self.selected()
        if p is not None:
            self.points.remove(p)
            self.refresh()

    def clear_recording(self) -> None:
        p = self.selected()
        if p is not None:
            p.tracker = p.spread = None
            self.refresh()

    # -------------------------------------------------------------- recording
    def record_selected(self) -> None:
        p = self.selected()
        if p is None:
            self.message.setText("Pilih satu titik di tabel terlebih dahulu.")
            return
        self.recorder.start(p.name, REG_SAMPLES, time.perf_counter())
        self.message.setText(f"Merekam {p.name}: tahan ujung stylus diam...")

    def on_sample(self, sample, world) -> None:
        """Called by main.py at every timer tick."""
        if self.recorder.active:
            done = self.recorder.feed(sample)
            self.progress.setValue(len(self.recorder.frames))
            if done is not None:
                name, mean, spread, _frames = done
                p = next(q for q in self.points if q.name == name)
                p.tracker, p.spread = mean, spread
                warn = "  Sebaran tinggi: rekam ulang." if spread > REG_MAX_SPREAD_MM else ""
                self.message.setText(f"{name} terekam, sebaran {spread:.2f} mm.{warn}")
                i = self.points.index(p)
                self.refresh()
                self.table.selectRow(min(i + 1, len(self.points) - 1))       # go to the next point
            elif time.perf_counter() - self.recorder.t_start > REG_TIMEOUT_S:
                self.recorder.cancel()
                self.message.setText("Waktu habis: apakah stylus TERLACAK?")
        else:
            self.progress.setValue(0)
        if self.T is not None and world is not None and self.points:
            d = [float(np.linalg.norm(p.image - world)) for p in self.points]
            i = int(np.argmin(d))
            self.live.setText(f"Stylus → titik terdekat {self.points[i].name}: {d[i]:.2f} mm")
        else:
            self.live.setText("")

    # ------------------------------------------------------------ registration
    def compute(self) -> None:
        try:
            self.T = reg.register(self.points)
        except ValueError as exc:
            QMessageBox.warning(self, "Registrasi", str(exc))
            return
        self.message.setText("Registrasi diterapkan. Verifikasi dengan menyentuh titik yang dikenal.")
        self.refresh()

    def reset(self) -> None:
        self.T = None
        self.refresh()

    def calibration_changed(self) -> None:
        """New camera or tip calibration: positions recorded before it are in the old coordinates, so drop them."""
        if self.T is None and all(p.tracker is None for p in self.points):
            return
        self.T = None
        for p in self.points:
            p.tracker = p.spread = None
        self.message.setText("Kalibrasi berubah, jadi registrasi lama dihapus. Rekam ulang tiap titik lalu hitung lagi.")
        self.refresh()

    def save(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Simpan sesi", "registrasi.json", "JSON (*.json)")
        if path:
            reg.save_session(self.points, self.T, path)

    def load(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Muat sesi", "", "JSON (*.json)")
        if path:
            self.points, self.T = reg.load_session(path)
            self.refresh()
