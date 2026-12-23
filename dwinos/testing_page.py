"""Pengaturan > Pengujian: the in-app test tools (logic in testing.py). Testing build only:
the lean build (DwiNOS.exe) is made without this file and testing.py.

    Latensi        SP6  start, keep the stylus moving in view; capture -> read -> drawn in ms
    Pemulihan      SP2  start monitoring, cover the LEDs ~5 s, uncover, repeat
    Jitter         SP1  clamp the stylus still: RMS scatter of the raw tip
    Jumlah frame   SP1  touch one divot repeatedly: scatter for 1 ... 120 averaged frames
    Uji akurasi    SP1  after registration: record target points, TRE per target, add the session to a CSV
    TRE antar sesi SP1  summary of that CSV over all sessions
    Lintasan       any  record the stylus path, export to CSV
    Log sampel     any  every sample straight to a CSV file
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PyQt5.QtCore import pyqtSignal
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QHeaderView, QLabel,
                             QMessageBox, QPushButton, QSpinBox, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

import registration as reg
import testing
from appconfig import REG_SAMPLES
from registration_page import ask_column


def stats_text(s: dict, unit: str, d: int = 1) -> str:
    if s.get("n", 0) == 0:
        return "tidak ada data"
    return (f"rata-rata {s['mean']:.{d}f}  sd {s['sd']:.{d}f}  p95 {s['p95']:.{d}f}  maks {s['max']:.{d}f} {unit}"
            f"  (n={s['n']})")


def note(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setWordWrap(True)
    lbl.setStyleSheet("color:#a8a8b0;")
    return lbl


def output() -> QLabel:
    lbl = QLabel("-")
    lbl.setWordWrap(True)
    lbl.setFont(QFont("Consolas"))
    return lbl


def table(headers) -> QTableWidget:
    t = QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.verticalHeader().setVisible(False)
    t.setEditTriggers(QAbstractItemView.NoEditTriggers)
    t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    t.setMinimumHeight(200)
    return t


def fill(t: QTableWidget, rows) -> None:
    t.setRowCount(len(rows))
    for r, values in enumerate(rows):
        for c, v in enumerate(values):
            t.setItem(r, c, QTableWidgetItem(v))


def page(*items) -> QWidget:
    w = QWidget()
    lay = QVBoxLayout(w)
    for it in items:
        (lay.addLayout if isinstance(it, QHBoxLayout) else lay.addWidget)(it)
    lay.addStretch(1)
    return w


def row(*widgets) -> QHBoxLayout:
    r = QHBoxLayout()
    for w in widgets:
        r.addWidget(w)
    r.addStretch(1)
    return r


def button(text, fn) -> QPushButton:
    b = QPushButton(text)
    b.clicked.connect(fn)
    return b


def seconds_box(value, high) -> QSpinBox:
    s = QSpinBox()
    s.setRange(2, high)
    s.setValue(value)
    s.setSuffix(" s")
    return s


class TestingPage(QTabWidget):
    go_viewer = pyqtSignal()
    square = pyqtSignal(bool)

    def __init__(self, registration_page) -> None:
        super().__init__()
        self.regpage = registration_page          # for the current points and matrix
        self.latency, self.recovery, self.jitter = testing.Latency(), testing.Recovery(), testing.Jitter()
        self.study, self.trajectory, self.log = testing.FrameStudy(), testing.Trajectory(), testing.SampleLog()
        self.targets, self.target_rec = [], reg.Recorder()
        self.touch = None                         # (frames, times) while a frame-study touch records

        # Latensi
        self.lat_seconds = seconds_box(10, 300)
        sq = QCheckBox("Tampilkan kotak pelacakan di Penampil (putih = stylus valid digambar) untuk uji video / fotodioda")
        sq.toggled.connect(self.square.emit)
        self.lat_out = output()
        self.addTab(page(note("Uji SP6 (bagian perangkat lunak). Untuk setiap frame yang digambar Penampil: "
                              "<b>tangkap → dibaca</b> (tracking_b memproses frame, DwiNOS mengambilnya pada detak "
                              "berikutnya), <b>dibaca → digambar</b> (penggambaran DwiNOS), dan totalnya. Exposure "
                              "kamera dan jeda monitor tidak termasuk; ukur seluruh rantai dengan video gerak lambat "
                              "atau fotodioda pada kotak pelacakan. Gerakkan stylus selama pengukuran."),
                         row(QLabel("Durasi"), self.lat_seconds, button("Mulai", self.start_latency),
                             button("Ekspor CSV...", lambda: self.export(self.latency.export, "latensi.csv"))),
                         self.lat_out, sq), "Latensi")

        # Pemulihan
        self.b_rec = QPushButton("Mulai pemantauan")
        self.b_rec.setCheckable(True)
        self.b_rec.toggled.connect(self.toggle_recovery)
        self.sweep_dropout = QCheckBox("Sumber 'Lintasan sintetis' putus 1 s setiap 8 s (mencoba tanpa menutup LED)")
        self.rec_out, self.rec_table = output(), table(["#", "Hilang (s)", "Pemulihan (s)", "Pergeseran (mm)", "Lulus"])
        self.addTab(page(note("Uji SP2: jepit stylus di divot, mulai pemantauan, tutup LED ~5 s, buka, ulangi. "
                              "Pemulihan = dari frame pertama ketiga LED terlihat lagi sampai posisi valid tampil "
                              "(lulus &le; 3 s). Pergeseran = posisi sesudah vs sebelum (harus ~0)."),
                         row(self.b_rec, button("Ekspor CSV...", lambda: self.export(self.recovery.export,
                                                                                    "pemulihan.csv"))),
                         self.sweep_dropout, self.rec_out, self.rec_table), "Pemulihan")

        # Jitter
        self.jit_seconds = seconds_box(10, 120)
        self.jit_out = output()
        self.addTab(page(note("Jepit stylus agar tidak bisa bergerak, lalu mulai. Sebaran RMS posisi ujung mentah "
                              "(sumbu kamera), persentase frame terlacak."),
                         row(QLabel("Durasi"), self.jit_seconds, button("Mulai", self.start_jitter)), self.jit_out),
                    "Jitter")

        # Jumlah frame
        self.fr_frames = QSpinBox()
        self.fr_frames.setRange(30, 600)
        self.fr_frames.setValue(120)
        self.fr_ref = QComboBox()
        self.fr_out, self.fr_table = output(), table(["N frame", "Waktu tahan (ms)", "Antar sentuhan (mm)",
                                                      "Dalam sentuhan (mm)", "Galat ke acuan (mm)"])
        self.addTab(page(note("Membandingkan perekaman titik dengan 1 frame, sedikit frame, 30 frame (bawaan) dan "
                              "lebih banyak. Letakkan ujung stylus di satu divot, tekan Rekam sentuhan, tahan diam. "
                              "Angkat, letakkan lagi, ulangi (minimal 10 kali). Pilih N tempat sebaran berhenti turun."),
                         row(QLabel("Frame per sentuhan"), self.fr_frames, QLabel("Titik acuan"), self.fr_ref),
                         row(button("Rekam sentuhan", self.start_touch), button("Hapus semua", self.clear_touches),
                             button("Ekspor CSV...", lambda: self.export(self.export_study, "jumlah_frame.csv"))),
                         self.fr_out, self.fr_table), "Jumlah frame")

        # Uji akurasi
        self.acc_table, self.acc_out = table(["Target", "Citra (mm)", "Sebaran (mm)", "TRE (mm)", "Catatan"]), output()
        self.acc_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.addTab(page(note("Uji SP1: setelah registrasi, sentuh titik target yang TIDAK dipakai untuk registrasi. "
                              "TRE = jarak antara posisi stylus teregistrasi dan posisi target pada citra. Tambahkan "
                              "setiap sesi ke CSV yang sama; ringkasannya ada di tab TRE antar sesi."),
                         row(button("Impor titik target...", self.load_targets),
                             button("Rekam target terpilih", self.record_target),
                             button("Tambahkan ke CSV...", self.save_targets)),
                         self.acc_table, self.acc_out), "Uji akurasi")

        # TRE antar sesi
        self.tre_out = output()
        self.tre_table = table(["Target", "n", "Rata-rata (mm)", "RMS (mm)", "Maks (mm)"])
        self.addTab(page(note("Ringkasan CSV dari tab Uji akurasi: TRE semua sesi, per target, RMS per sumbu "
                              "(citra L/P/S dan kamera x/y/z, untuk melihat arah galat terbesar) dan FRE tiap sesi."),
                         row(button("Pilih CSV...", self.summary)), self.tre_out, self.tre_table), "TRE antar sesi")

        # Lintasan
        self.b_traj = QPushButton("Mulai rekam")
        self.b_traj.setCheckable(True)
        self.b_traj.toggled.connect(self.toggle_trajectory)
        self.traj_out = QLabel("0 sampel")
        self.addTab(page(note("Merekam jalur stylus (waktu, valid, posisi mentah dan teregistrasi) di memori."),
                         row(self.b_traj, button("Bersihkan", self.clear_trajectory),
                             button("Ekspor CSV...", lambda: self.export(self.trajectory.export, "lintasan.csv")),
                             self.traj_out)), "Lintasan")

        # Log sampel
        self.b_log = QPushButton("Mulai log...")
        self.b_log.clicked.connect(self.toggle_log)
        self.log_out = QLabel("tidak mencatat")
        self.addTab(page(note("Menulis sampel setiap detak langsung ke CSV: waktu tangkap, dibaca, digambar, valid, "
                              "jumlah LED, posisi mentah dan teregistrasi."), row(self.b_log, self.log_out)),
                    "Log sampel")

    # ---------------------------------------------------------- called by main
    def on_sample(self, sample, world, t_drawn, drawn: bool) -> None:
        if drawn and self.latency.on_drawn(sample, t_drawn):
            self.show_latency()
        if drawn and self.recovery.running:
            n = len(self.recovery.episodes)
            self.recovery.on_drawn(sample, t_drawn)
            if len(self.recovery.episodes) != n:
                self.show_recovery()
        if self.jitter.on_sample(sample):
            self.show_jitter()
        self.trajectory.on_sample(sample, world)
        if self.trajectory.recording and sample.new:
            self.traj_out.setText(f"{len(self.trajectory.rows)} sampel")
        self.log.write(sample, world, t_drawn)
        if self.touch is not None and sample.valid and sample.new and not sample.estimated:
            self.touch[0].append(sample.raw)
            self.touch[1].append(sample.t)
            if len(self.touch[0]) >= self.fr_frames.value():
                self.study.add_touch(*self.touch)
                self.touch = None
                self.show_study()
        done = self.target_rec.feed(sample)
        if done is not None:
            name, mean, spread, _ = done
            p = next(q for q in self.targets if q.name == name)
            p.tracker, p.spread = mean, spread
            self.show_targets()

    def export(self, fn, default_name) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Ekspor CSV", default_name, "CSV (*.csv)")
        if path:
            n = fn(path)
            QMessageBox.information(self, "Ekspor", f"{n} baris disimpan ke {Path(path).name}")

    # ----------------------------------------------------------------- latency
    def start_latency(self) -> None:
        self.latency.start(time.perf_counter(), self.lat_seconds.value())
        self.lat_out.setText("mengukur...")
        self.go_viewer.emit()                 # only the Penampil draws every frame

    def show_latency(self) -> None:
        r = self.latency.result()
        self.lat_out.setText(f"tangkap → dibaca   : {stats_text(r['capture_read'], 'ms')}\n"
                             f"dibaca → digambar : {stats_text(r['read_drawn'], 'ms')}\n"
                             f"tangkap → digambar: {stats_text(r['capture_drawn'], 'ms')}\n"
                             f"{r['n']} frame digambar ({r['hz']:.0f} Hz). SP6: seluruh rantai <= 100 ms.")

    # ---------------------------------------------------------------- recovery
    def toggle_recovery(self, on: bool) -> None:
        if on:
            self.recovery.start()
        else:
            self.recovery.running = False
        self.b_rec.setText("Hentikan pemantauan" if on else "Mulai pemantauan")

    def show_recovery(self) -> None:
        eps = self.recovery.episodes
        fill(self.rec_table, [[str(i + 1), f"{e['lost_s']:.2f}", f"{e['recovery_s']:.3f}", f"{e['shift_mm']:.2f}",
                               "ya" if e["recovery_s"] <= self.recovery.limit_s else "TIDAK"] for i, e in enumerate(eps)])
        verdict = "SEMUA LULUS" if self.recovery.passed() else "ADA YANG GAGAL"
        self.rec_out.setText(f"{len(eps)} episode, {verdict}\npemulihan: "
                             f"{stats_text(testing.stats([e['recovery_s'] for e in eps]), 's', 3)}")

    # ------------------------------------------------------------------ jitter
    def start_jitter(self) -> None:
        self.jitter.start(time.perf_counter(), self.jit_seconds.value())
        self.jit_out.setText("mengukur: jangan sentuh stylus...")

    def show_jitter(self) -> None:
        r = self.jitter.result()
        if r["valid"] < 2:
            self.jit_out.setText(f"sampel valid kurang ({r['valid']} dari {r['frames']})")
            return
        sd = r["sd_xyz_mm"]
        self.jit_out.setText(f"RMS {r['rms_mm']:.3f} mm   maks {r['max_mm']:.3f} mm   "
                             f"SD x/y/z {sd[0]:.3f} / {sd[1]:.3f} / {sd[2]:.3f} mm (sumbu kamera)\n"
                             f"{r['valid']} dari {r['frames']} frame terlacak ({r['valid_pct']:.1f} %)")

    # ------------------------------------------------------------- frame study
    def start_touch(self) -> None:
        if self.touch is None:
            self.touch = ([], [])
            self.fr_out.setText(f"merekam sentuhan {len(self.study.touches) + 1}: tahan diam...")

    def clear_touches(self) -> None:
        self.study, self.touch = testing.FrameStudy(), None
        self.show_study()

    def study_reference(self):
        if self.fr_ref.currentIndex() > 0 and self.regpage.T is not None:
            return self.regpage.points[self.fr_ref.currentIndex() - 1].image
        return None

    def show_study(self) -> None:
        names = [p.name for p in self.regpage.points]
        if [self.fr_ref.itemText(i) for i in range(1, self.fr_ref.count())] != names:
            self.fr_ref.clear()
            self.fr_ref.addItems(["(tanpa acuan)", *names])
        rows = self.study.analyze(self.regpage.T, self.study_reference())
        f = lambda v, d=3: "-" if v is None else f"{v:.{d}f}"  # noqa: E731
        fill(self.fr_table, [[str(r["n"]), f(r["hold_ms"], 0), f(r["between_mm"]), f(r["within_mm"]), f(r["error_mm"])]
                             for r in rows])
        self.fr_out.setText(f"{len(self.study.touches)} sentuhan")

    def export_study(self, path) -> int:
        return self.study.export(path, self.regpage.T, self.study_reference())

    # ---------------------------------------------------------------- accuracy
    def load_targets(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Titik target (CSV)", "", "CSV (*.csv)")
        column = ask_column(self, path) if path else None
        if column is not None:
            self.targets = reg.load_points_csv(path, column)
            self.show_targets()

    def record_target(self) -> None:
        rows = self.acc_table.selectionModel().selectedRows()
        if rows:
            self.target_rec.start(self.targets[rows[0].row()].name, REG_SAMPLES, time.perf_counter())
            self.acc_out.setText("merekam target: tahan diam...")

    def fiducials(self) -> set:
        return {p.name for p in self.regpage.points if p.tracker is not None}

    def errors(self) -> dict:
        return testing.target_errors(self.targets, self.regpage.T, self.fiducials())

    def show_targets(self) -> None:
        errs = {k: (None if e is None else float(np.linalg.norm(e)), fid) for k, (e, fid) in self.errors().items()}
        fill(self.acc_table, [[p.name, f"{p.image[0]:.1f} {p.image[1]:.1f} {p.image[2]:.1f}",
                               "" if p.spread is None else f"{p.spread:.2f}",
                               "" if errs[p.name][0] is None else f"{errs[p.name][0]:.2f}",
                               "titik registrasi: tidak dihitung" if errs[p.name][1] else ""] for p in self.targets])
        s = testing.stats([e for e, is_fid in errs.values() if not is_fid])
        self.acc_out.setText("Belum ada registrasi." if self.regpage.T is None else f"TRE: {stats_text(s, 'mm', 2)}")

    def save_targets(self) -> None:
        T = self.regpage.T
        if T is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Tambahkan ke CSV TRE", "tre.csv", "CSV (*.csv)",
                                              options=QFileDialog.DontConfirmOverwrite)
        if path:
            n = testing.append_tre_csv(path, time.strftime("%Y-%m-%d %H:%M:%S"), self.errors(), T, self.fiducials(),
                                       reg.fre(self.regpage.points, T))
            self.acc_out.setText(f"{n} target ditambahkan ke {Path(path).name}")

    def summary(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "CSV TRE", "", "CSV (*.csv)")
        if not path:
            return
        s = testing.tre_csv_summary(path)
        ai, ac = s["axis_image"], s["axis_camera"]
        f = lambda v: "-" if v is None else f"{v:.2f}"  # noqa: E731
        self.tre_out.setText(f"{s['sessions']} sesi. TRE: {stats_text(s['all'], 'mm', 2)}  (SP1: <= 2,0 mm)\n"
                             f"RMS sumbu citra  L {f(ai['ex'])}  P {f(ai['ey'])}  S {f(ai['ez'])} mm\n"
                             f"RMS sumbu kamera x {f(ac['cam_x'])}  y {f(ac['cam_y'])}  z {f(ac['cam_z'])} mm\n"
                             f"FRE per sesi: {stats_text(s['fre'], 'mm', 2)}")
        fill(self.tre_table, [[name, str(v["n"]), f(v["mean"]), f(v["rms"]), f(v["max"])]
                              for name, v in s["per_target"].items()])

    # ------------------------------------------------------------- recordings
    def toggle_trajectory(self, on: bool) -> None:
        self.trajectory.recording = on
        self.b_traj.setText("Hentikan rekam" if on else "Mulai rekam")

    def clear_trajectory(self) -> None:
        self.trajectory.rows = []
        self.traj_out.setText("0 sampel")

    def toggle_log(self) -> None:
        if self.log.writer is not None:
            self.log.stop()
            self.b_log.setText("Mulai log...")
            self.log_out.setText(f"{self.log.rows} sampel disimpan")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Log sampel", "sampel.csv", "CSV (*.csv)")
        if path:
            self.log.start(path)
            self.b_log.setText("Hentikan log")
            self.log_out.setText("mencatat...")

    def stop(self) -> None:
        self.log.stop()
