"""Kalibrasi page: every calibration step in one place, instead of running tracking_b's scripts by hand.

    1 Kamera             find the two cameras, check that left is left (board shown for a moment)
    2 Kalibrasi kamera   Cepat (lens kept, 5 photos), Penuh (8 to 15 photos) or Ayun stylus (no board)
    3 Model stylus       shape of the LEDs, 100 frames
    4 Ujung stylus       pivot; a bad residual is refused and the old tip stays
    5 Cek akurasi        measure the board at 3 poses

The maths and the step logic are in tracking_b/kalibrasi_inti.py. This file only has the image
sources, one worker thread (Worker) and the widgets. The tracker must not use the cameras while a
step runs: main.py stops it on busy(True) and starts it again on busy(False), with the new files.
Results go to tracking_b's output folder; the old file is always archived first.
"""

from __future__ import annotations

import glob
import os
import time

import numpy as np
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QFrame, QHBoxLayout, QLabel, QProgressBar, QPushButton, QSizePolicy,
                             QVBoxLayout, QWidget)

import stylus
from pages import STYLUS_KINDS, TopBar

GREEN, YELLOW, RED, GREY, BLUE = "#30d060", "#e0c040", "#ff5050", "#777777", "#8ab4f8"
VERDICT = {"baik": GREEN, "cukup": YELLOW, "kurang": RED}
STEPS = [("kamera", "Kamera", "Colok kedua kamera langsung ke laptop, lalu tekan Mulai. DwiNOS mencari kamera sendiri dan "
                              "memeriksa kiri dan kanan dengan papan catur."),
         ("papan", "Kalibrasi kamera", "Cepat: kamera tergeser, ring zoom dan fokus tidak disentuh. Penuh: pertama kali atau ring "
                                       "berubah. Ayun stylus: tanpa papan, hanya posisi kamera. Foto diambil sendiri."),
         ("model", "Model stylus", "Nyalakan stylus dan hadapkan semua LED ke kedua kamera. Cukup sekali per stylus."),
         ("pivot", "Ujung stylus (pivot)", "Letakkan ujung stylus di cekungan, tekan Mulai, lalu putar dan miringkan stylus ke semua "
                                           "arah tanpa menggeser ujungnya."),
         ("cek", "Cek akurasi", "Tunjukkan papan di 3 pose. DwiNOS mengukur jarak 200 mm di papan dengan kalibrasi yang dipakai.")]


def engine():
    """tracking_b's calibration modules (imported late: the folder may be missing)."""
    stylus.import_tracking_b()
    import kalibrasi_inti
    import setelan_lokal
    return kalibrasi_inti, setelan_lokal


# --------------------------------------------------------------------------- image sources
class CameraSource:
    """The two real cameras. open() may take seconds: only call it from the worker thread."""
    live = True

    def __init__(self, left=None, right=None) -> None:
        self.index = (left, right)
        self.caps = []

    def open(self, bright: bool, say) -> None:
        """bright: long exposure for the board; otherwise the tracking exposure for the LEDs."""
        import config as cfg
        import tracker_core as tc
        if None in self.index:
            self.index = self.find(say)
        say("Membuka kamera (beberapa detik)...")
        exposure = cfg.EXPOSURE_KALIBRASI if bright else tc.EXPOSURE
        for i in self.index:
            for attempt in range(8):              # the tracker may still be letting go of the camera
                try:
                    self.caps.append(tc.setup_camera(i, exposure=exposure))
                    break
                except RuntimeError:
                    if attempt == 7:
                        raise RuntimeError(f"Kamera index {i} tidak bisa dibuka. Cek kabel USB, tutup program lain yang memakai "
                                           "kamera, lalu ulangi.") from None
                    time.sleep(1.0)
        for cap in self.caps:                     # opening the second camera can reset the first one
            tc.apply_manual(cap, exposure, cfg.GAIN)

    @staticmethod
    def find(say):
        import setelan_lokal
        import tracker_core as tc
        found = setelan_lokal.pindai(kabar=say)
        two = setelan_lokal.pilih_dua(found, (tc.LEFT_CAMERA_INDEX, tc.RIGHT_CAMERA_INDEX))
        if two is None:
            raise RuntimeError(f"Hanya {len(found)} kamera yang mengirim gambar, butuh 2. Colok keduanya langsung ke laptop, "
                               "bukan lewat hub, lalu ulangi.")
        return two

    def read(self):
        """(left, right, time), or None when no picture came. EOFError = no more pictures (folder only)."""
        t = time.perf_counter()
        if not all([cap.grab() for cap in self.caps]):
            return None
        (ok_l, left), (ok_r, right) = (cap.retrieve() for cap in self.caps)
        return (left, right, t) if ok_l and ok_r else None

    def close(self) -> None:
        for cap in self.caps:
            cap.release()
        self.caps = []


class FolderSource:
    """Stored picture pairs (left/*.png, right/*.png) shown as if the board stood still for a moment.
    For trying the page without cameras and for the tests."""
    live = False

    def __init__(self, folder, hold=24, fps=30.0, swapped=False, realtime=False) -> None:
        self.folder, self.hold, self.fps, self.swapped, self.realtime = folder, hold, fps, swapped, realtime
        self.index = (0, 1)

    def open(self, bright, say) -> None:
        left, right = (sorted(glob.glob(os.path.join(self.folder, s, "*.png"))) for s in ("left", "right"))
        self.pairs = list(zip(right, left) if self.swapped else zip(left, right))
        if not self.pairs:
            raise RuntimeError(f"Tidak ada foto di {self.folder}.")
        self.n, self.now = 0, None

    def read(self):
        import cv2
        k = self.n // self.hold
        if k >= len(self.pairs):
            raise EOFError                       # the worker then finishes the step with what it has
        if self.n % self.hold == 0:
            self.now = [cv2.imread(p) for p in self.pairs[k]]
        if self.realtime:
            time.sleep(1.0 / self.fps)
        self.n += 1
        return (*self.now, self.n / self.fps)

    def close(self) -> None:
        self.now = None


# --------------------------------------------------------------------------- worker thread
def draw(image, corners, ghost, leds, colour, width=640):
    """Small copy of a camera image with the found board, the suggested board outline and the LEDs."""
    import cv2
    k = width / image.shape[1]
    out = cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    if ghost is not None:
        cv2.polylines(out, [np.int32(ghost * k)], True, (0, 200, 255), 2, cv2.LINE_AA)
    if corners is not None:
        for p in corners:
            cv2.circle(out, tuple(int(v * k) for v in p), 3, colour, -1, cv2.LINE_AA)
    for p in (leds or {}).values():
        if p is not None:
            cv2.circle(out, (int(p[0] * k), int(p[1] * k)), 9, (0, 255, 255), 2, cv2.LINE_AA)
    return np.ascontiguousarray(out)


class Worker(QThread):
    """Reads the source and feeds one step (a Sesi... object) until it is done, refused or cancelled."""
    say = pyqtSignal(str)
    frame = pyqtSignal(object, object, object)       # left, right (BGR, small), state of the step
    done = pyqtSignal(object)                        # the finished step
    failed = pyqtSignal(str)

    def __init__(self, source, make_step, bright) -> None:
        super().__init__()
        self.source, self.make_step, self.bright = source, make_step, bright
        self.stop_flag = self.finish_flag = False
        self.shown = True                            # the page has drawn the last frame

    def run(self) -> None:
        try:
            step = self.make_step()                  # imports and file reading stay out of the GUI thread too
            self.source.open(self.bright, self.say.emit)
            missed, last = 0, 0.0
            while not self.stop_flag:
                try:
                    got = self.source.read()
                except EOFError:
                    if not hasattr(step, "akhiri"):
                        raise RuntimeError("Foto di folder sudah habis sebelum langkah ini selesai.") from None
                    step.akhiri()
                    self.done.emit(step)
                    return
                if got is None:
                    missed += 1
                    if missed > 100:
                        raise RuntimeError("Gambar kamera terputus. Cek kabel USB lalu ulangi.")
                    time.sleep(0.01)
                    continue
                missed = 0
                left, right, t = got
                state = step.umpan(left, right, t)
                if self.finish_flag and not step.selesai:
                    self.finish_flag = False
                    step.akhiri()
                now = time.perf_counter()
                if self.shown and now - last > 0.04 or step.selesai or state["status"] == "foto":
                    self.shown, last = False, now
                    colour = {"cari": (80, 80, 255), "gerak": (0, 200, 255), "mirip": (0, 200, 255)}.get(state["status"], (90, 230, 60))
                    ghost = state.get("saran") or {}
                    self.frame.emit(draw(left, state.get("sudut_kiri"), ghost.get("kiri"), state.get("led_kiri"), colour),
                                    draw(right, state.get("sudut_kanan"), ghost.get("kanan"), state.get("led_kanan"), colour), state)
                if step.selesai:
                    self.done.emit(step)
                    return
        except Exception as exc:  # noqa: BLE001
            if not self.stop_flag:
                self.failed.emit(str(exc) or type(exc).__name__)
        finally:
            self.source.close()


# --------------------------------------------------------------------------- widgets
class StepRow(QFrame):
    clicked = pyqtSignal()

    def __init__(self, number, title) -> None:
        super().__init__()
        self.setObjectName("card")
        self.setCursor(Qt.PointingHandCursor)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 8)
        self.dot = QLabel(str(number))
        self.dot.setFixedSize(26, 26)
        self.dot.setAlignment(Qt.AlignCenter)
        text = QVBoxLayout()
        text.setSpacing(2)
        self.title = QLabel(f"<b>{title}</b>")
        self.detail = QLabel()
        self.detail.setWordWrap(True)
        self.detail.setStyleSheet("color:#a8a8b0;")
        self.detail.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.detail.ensurePolished()
        self.detail.setMinimumHeight(2 * self.detail.fontMetrics().lineSpacing() + 8)   # always two lines: rows never jump or clip
        text.addWidget(self.title)
        text.addWidget(self.detail)
        lay.addWidget(self.dot, 0, Qt.AlignTop)
        lay.addLayout(text, 1)
        self.set_state(GREY, "Belum")

    def set_state(self, colour, detail) -> None:
        self.dot.setStyleSheet(f"background:{colour}; color:#111; border-radius:13px; font-weight:700;")
        self.detail.setText(detail)

    def set_selected(self, on) -> None:
        self.setStyleSheet(f"QFrame#card {{ border:2px solid {BLUE}; }}" if on else "")

    def mousePressEvent(self, _event) -> None:  # noqa: N802
        self.clicked.emit()


class Preview(QLabel):
    """A camera picture that scales with the window."""

    def __init__(self, name) -> None:
        super().__init__(name)
        self.name = name
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(320, 180)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet("background:#000; color:#777; border-radius:6px;")

    def show_image(self, bgr) -> None:
        h, w, _ = bgr.shape
        q = QImage(bgr.data, w, h, 3 * w, QImage.Format_BGR888)
        self.setPixmap(QPixmap.fromImage(q).scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def clear_image(self) -> None:
        self.clear()
        self.setText(self.name)


class CalibrationPage(QWidget):
    busy = pyqtSignal(bool)                # True: release the cameras; False: start the tracker again
    summary = pyqtSignal(str, str)         # status for the card on Beranda: value, detail
    kind_changed = pyqtSignal(int)         # stylus type now in use (index in STYLUS_KINDS)

    def __init__(self, folder=None) -> None:
        """folder: where results are written (tests); None = tracking_b's own output folder."""
        super().__init__()
        self.folder = folder
        self.worker = self.leaving = None  # leaving: a cancelled worker that is still closing its cameras
        self.pending = None                # a finished but poor result waiting for "Pakai saja"
        self.source = lambda: CameraSource(*self.camera_choice())
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        self.top = TopBar("Kalibrasi")
        root.addWidget(self.top)
        body = QHBoxLayout()
        body.setContentsMargins(12, 6, 12, 12)
        body.setSpacing(14)
        root.addLayout(body, 1)

        left = QWidget()
        left.setFixedWidth(380)
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        self.rows = {}
        for i, (key, title, _) in enumerate(STEPS):
            row = StepRow(i + 1, title)
            row.clicked.connect(lambda k=key: self.select(k))
            self.rows[key] = row
            ll.addWidget(row)
        self.auto = QCheckBox("Lanjut sendiri ke langkah berikutnya")
        self.auto.setChecked(True)
        ll.addWidget(self.auto)
        kind = QHBoxLayout()
        self.kind = QComboBox()
        self.kind.addItems(STYLUS_KINDS)
        self.kind.setToolTip("Tiap jenis stylus punya model dan ujungnya sendiri, jadi berganti tidak menghapus yang lain.")
        kind.addWidget(QLabel("Jenis stylus"))
        kind.addWidget(self.kind, 1)
        ll.addLayout(kind)
        ll.addStretch(1)
        body.addWidget(left)

        right = QVBoxLayout()
        body.addLayout(right, 1)
        self.instruction = QLabel()
        self.instruction.setWordWrap(True)
        self.instruction.setMinimumHeight(84)
        self.instruction.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        right.addWidget(self.instruction)
        pictures = QHBoxLayout()
        self.pic_left, self.pic_right = Preview("Kamera KIRI"), Preview("Kamera KANAN")
        pictures.addWidget(self.pic_left, 1)
        pictures.addWidget(self.pic_right, 1)
        right.addLayout(pictures, 1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        right.addWidget(self.progress)
        self.result = QLabel()
        self.result.setWordWrap(True)
        self.result.setMinimumHeight(44)
        right.addWidget(self.result)

        line = QHBoxLayout()
        self.cam_left, self.cam_right = QComboBox(), QComboBox()
        self.cam_label = QLabel("Kamera kiri / kanan")
        for box in (self.cam_left, self.cam_right):
            box.addItem("otomatis", None)
            for i in range(6):
                box.addItem(f"index {i}", i)
        self.buttons = {}
        for key, text, fn in (("start", "Mulai", self.start_default), ("quick", "Cepat", lambda: self.start("cepat")),
                              ("full", "Penuh", lambda: self.start("penuh")), ("wave", "Ayun stylus", lambda: self.start("ayun")),
                              ("finish", "Selesai lebih awal", self.finish_early), ("keep", "Pakai saja", self.keep_poor),
                              ("cancel", "Batal", self.cancel)):
            b = QPushButton(text)
            b.setMinimumHeight(38)
            b.setMinimumWidth(110)
            b.clicked.connect(fn)
            self.buttons[key] = b
        for w in (self.cam_label, self.cam_left, self.cam_right, *[self.buttons[k] for k in ("start", "quick", "full", "wave")]):
            line.addWidget(w)
        line.addStretch(1)
        for k in ("finish", "keep", "cancel"):
            line.addWidget(self.buttons[k])
        right.addLayout(line)

        self.step = "kamera"
        if folder is None:
            try:                           # camera indices found earlier on this computer win over config.py
                engine()[1].terapkan(engine()[1].baca())
            except Exception:  # noqa: BLE001, S110  (tracking_b missing: reload() shows the reason)
                pass
            else:
                import config as cfg
                self.kind.setCurrentIndex(int(cfg.STYLUS_CINCIN))
        self.kind_now = self.kind.currentIndex()
        self.kind.activated.connect(self.change_stylus)
        self.reload()
        self.select("kamera")

    def change_stylus(self, kind) -> None:
        """Another stylus: its own model file, its own LED detection. The tracker starts again with it.
        Called from here and from Pengaturan > Stylus; kind_changed keeps the two lists the same."""
        try:
            _, settings = engine()
        except Exception:  # noqa: BLE001  (tracking_b missing: there is no stylus to choose)
            settings = None
        if settings is None or self.worker is not None or self.leaving is not None:
            self.kind.setCurrentIndex(self.kind_now)
            self.kind_changed.emit(self.kind_now)
            return
        self.kind_now = kind
        self.kind.setCurrentIndex(kind)
        self.kind_changed.emit(kind)
        self.busy.emit(True)
        saved = settings.simpan(self.path("setelan_lokal.json"), STYLUS_CINCIN=kind)
        if self.folder is None:
            settings.terapkan(saved)
        self.reload()
        self.busy.emit(False)
        self.select("model" if self.kal is not None else "papan")

    # ------------------------------------------------------------ files and states
    def path(self, name) -> str:
        if self.folder:
            return os.path.join(self.folder, name)
        _, settings = engine()
        import config as cfg
        return {"stereo_calib.npz": cfg.OUTPUT_FILE, "stylus_model.npz": cfg.STYLUS_FILE,
                "setelan_lokal.json": settings.FILE}[name]

    def file_times(self) -> dict:
        """When each saved calibration last changed: a registration made before that is no longer valid."""
        folder = self.folder
        if not folder:
            try:
                engine()
                import config as cfg
            except Exception:  # noqa: BLE001  (tracking_b missing: nothing to compare)
                return {}
            folder = cfg.OUTPUT_DIR
        files = [os.path.join(folder, n) for n in ("stereo_calib.npz", "stylus_model.npz", "stylus_cincin.npz")]
        return {f: os.path.getmtime(f) if os.path.isfile(f) else None for f in files}

    def reload(self) -> None:
        """Read what is already calibrated and fill the step list and the Beranda card."""
        self.kal = self.lens = self.stylus = None
        try:
            ki, settings = engine()
            self.kal, self.lens = ki.muat_kalibrasi(self.path("stereo_calib.npz"))
            if os.path.exists(self.path("stylus_model.npz")):
                with np.load(self.path("stylus_model.npz")) as d:
                    self.stylus = {k: d[k] for k in d.files}
            saved = settings.baca(self.path("setelan_lokal.json"))
        except Exception as exc:  # noqa: BLE001
            self.summary.emit("Tidak tersedia", str(exc))
            self.instruction.setText(str(exc))
            return
        day = lambda name: time.strftime("%d-%m-%Y %H:%M", time.localtime(os.path.getmtime(self.path(name))))  # noqa: E731
        if "LEFT_CAMERA_INDEX" in saved:
            self.rows["kamera"].set_state(GREEN, f"Kiri index {saved['LEFT_CAMERA_INDEX']}, kanan index {saved['RIGHT_CAMERA_INDEX']}")
        else:
            self.rows["kamera"].set_state(YELLOW, "Memakai index di config.py, belum diperiksa di sini")
        if self.kal is None:
            self.rows["papan"].set_state(RED, "Belum ada kalibrasi kamera")
            self.summary_text = ("Belum dikalibrasi", "Kamera belum dikalibrasi: buka halaman Kalibrasi.")
        else:
            note = self.lens or {}
            error = (f"galat {float(note['galat_uji']):.2f} mm per 200 mm" if "galat_uji" in note else
                     f"sisa {float(self.kal['rms_stereo']):.2f} px")
            text = f"{day('stereo_calib.npz')}, {error}, jarak kamera {np.linalg.norm(self.kal['T']):.1f} mm"
            self.rows["papan"].set_state(VERDICT.get(str(note.get("mutu")), GREEN), text)
            self.summary_text = ("Kamera OK", f"{day('stereo_calib.npz')}, {error}")
        if self.stylus is None:
            self.rows["model"].set_state(RED, "Belum ada model stylus")
            self.rows["pivot"].set_state(RED, "Belum dikalibrasi")
        else:
            d = self.stylus
            self.rows["model"].set_state(GREEN, "Jarak antar-LED " + ", ".join(f"{float(v):.1f}" for v in d.get("dist_vals", [])) + " mm")
            if "p_tip" not in d:
                self.rows["pivot"].set_state(RED, "Belum dikalibrasi: yang dilacak pusat LED")
                self.summary_text = (self.summary_text[0], self.summary_text[1] + "<br>Ujung stylus belum dikalibrasi.")
            elif "pivot_rms" in d:
                rms = float(d["pivot_rms"])
                self.rows["pivot"].set_state(GREEN if rms <= 1.0 else YELLOW if rms <= 1.5 else RED, f"Residual {rms:.2f} mm" +
                                             ("" if rms <= 1.5 else ", terlalu besar: ulangi"))
            else:
                self.rows["pivot"].set_state(YELLOW, "Ujung diisi dari gambar CAD, belum diukur dengan pivot")
        self.summary.emit(*self.summary_text)

    def camera_choice(self):
        """Indices for the next step: the boxes, or (step Kamera) a new search, or the current setting."""
        pick = (self.cam_left.currentData(), self.cam_right.currentData())
        if self.step == "kamera":
            return pick if None not in pick else (None, None)
        engine()
        import tracker_core as tc
        saved = engine()[1].baca(self.path("setelan_lokal.json"))
        return (saved.get("LEFT_CAMERA_INDEX", tc.LEFT_CAMERA_INDEX), saved.get("RIGHT_CAMERA_INDEX", tc.RIGHT_CAMERA_INDEX))

    # ------------------------------------------------------------ choosing and starting
    def say(self, text, colour="#f0f0f4") -> None:
        self.instruction.setText(f"<span style='font-size:21px; font-weight:600; color:{colour};'>{text}</span>")

    def select(self, key) -> None:
        if self.worker is not None:
            return
        self.step, self.pending = key, None
        for k, row in self.rows.items():
            row.set_selected(k == key)
        self.say(next(s[2] for s in STEPS if s[0] == key))
        self.result.setText("")
        self.progress.setValue(0)
        self.refresh_buttons()

    def refresh_buttons(self) -> None:
        running, b = self.worker is not None, self.buttons
        board = self.step == "papan"
        for k in ("quick", "full", "wave"):
            b[k].setVisible(board and not running)
        b["start"].setVisible(not board and not running)
        for w in (self.cam_label, self.cam_left, self.cam_right):
            w.setVisible(self.step == "kamera" and not running)
        free = self.leaving is None
        self.kind.setEnabled(free and not running)
        b["full"].setEnabled(free)
        b["quick"].setEnabled(free and self.kal is not None)
        b["wave"].setEnabled(free and self.kal is not None and self.stylus is not None)
        b["quick"].setToolTip("" if self.kal is not None else "Butuh kalibrasi Penuh lebih dulu")
        ready = {"kamera": True, "papan": True, "model": self.kal is not None, "cek": self.kal is not None,
                 "pivot": self.kal is not None and self.stylus is not None}[self.step]
        b["start"].setEnabled(ready and free)
        if not ready and not running:
            self.result.setText("Selesaikan langkah sebelumnya dulu." if self.kal is None or self.step == "pivot" else "")
        b["finish"].setVisible(running and self.step in ("papan", "cek") and self.mode != "ayun")
        b["cancel"].setVisible(running)
        b["keep"].setVisible(self.pending is not None and not running)

    mode = ""

    def start_default(self) -> None:
        self.start(self.step)

    def start(self, mode) -> None:
        """Start one step. mode: kamera / cepat / penuh / ayun / model / pivot / cek."""
        if self.worker is not None or self.leaving is not None:
            return
        ki, _ = engine()
        kal, lens, sty = self.kal, self.lens, self.stylus
        names = sty.get("names") if sty else None
        make = {"kamera": ki.SesiKamera,
                "penuh": lambda: ki.SesiKalibrasi("penuh"),
                "cepat": lambda: ki.SesiKalibrasi("cepat", kal, lens),
                "ayun": lambda: ki.SesiAyun(kal, sty["model"], names),
                "model": lambda: ki.SesiModel(kal),
                "pivot": lambda: ki.SesiPivot(kal, sty["model"], names),
                "cek": lambda: ki.SesiCek(kal)}[mode]
        self.mode, self.pending = mode, None
        self.rows[self.step].set_state(BLUE, "Sedang berjalan")
        self.result.setText("")
        self.progress.setValue(0)
        self.say("Menyiapkan kamera...")
        self.busy.emit(True)
        w = self.worker = Worker(self.source(), make, bright=mode in ("kamera", "penuh", "cepat", "cek"))
        w.say.connect(self.say)
        w.frame.connect(self.on_frame)
        w.done.connect(self.on_done)
        w.failed.connect(self.on_failed)
        w.start()
        self.refresh_buttons()

    def finish_early(self) -> None:
        if self.worker is not None:
            self.worker.finish_flag = True

    def cancel(self) -> None:
        if self.worker is not None:
            self.end_worker(wait=False)
            self.reload()
            self.say("Dibatalkan. Kalibrasi lama tetap dipakai.")
            self.refresh_buttons()

    def end_worker(self, wait=True) -> None:
        """Stop the thread. wait=False: do not block the window (it may still be opening a camera);
        on_left then gives the cameras back when the thread has really ended."""
        w, self.worker = self.worker, None
        if w is None:
            return
        w.stop_flag = True
        for signal in (w.say, w.frame, w.done, w.failed):
            signal.disconnect()
        for p in (self.pic_left, self.pic_right):
            p.clear_image()
        if wait:
            w.wait(8000)
        elif w.isFinished():
            self.busy.emit(False)
        else:
            self.leaving = w
            w.finished.connect(self.on_left)

    def on_left(self) -> None:
        self.leaving = None
        self.busy.emit(False)
        self.refresh_buttons()

    def stop(self) -> None:
        """The program is closing."""
        self.end_worker()

    # ------------------------------------------------------------ from the worker
    def on_frame(self, left, right, state) -> None:
        if self.worker is None:
            return
        self.pic_left.show_image(left)
        self.pic_right.show_image(right)
        self.say(state["pesan"], {"cari": "#ffb0a0", "gerak": YELLOW, "mirip": YELLOW}.get(state["status"], GREEN))
        self.progress.setValue(int(100 * state.get("kemajuan", 0)))
        if state.get("n"):
            text = f"Foto tersimpan: {state['n']}."
            if state.get("galat") is not None:
                text += f" Perkiraan galat {state['galat']:.2f} mm per 100 mm (berhenti sendiri di 0.50)."
            self.result.setText(text)
        self.worker.shown = True

    def on_failed(self, reason) -> None:
        self.end_worker()
        self.busy.emit(False)
        self.reload()
        self.rows[self.step].set_state(RED, "Gagal, silakan ulangi")
        self.progress.setValue(0)
        self.say("Belum berhasil.", RED)
        self.result.setText(reason)
        self.refresh_buttons()

    def on_done(self, step) -> None:
        verdict, text = step.mutu if getattr(step, "mutu", None) else ("baik", "")
        index = self.worker.source.index if self.worker else None
        self.end_worker()
        if verdict == "kurang" and self.step == "papan":
            self.pending = step
            self.busy.emit(False)
            self.reload()
            self.rows["papan"].set_state(RED, "Hasil kurang teliti, belum disimpan")
            self.say("Hasil belum cukup teliti. Kalibrasi lama masih dipakai.", RED)
            self.result.setText(text)
            self.refresh_buttons()
            return
        self.store(step, index)
        if self.step == "papan":
            self.rows["cek"].set_state(GREY, "Belum, kalibrasi kamera baru saja diganti")
        self.finish_step(verdict, text)

    def keep_poor(self) -> None:
        """Save a result that was judged too poor, because the user asks for it."""
        step, self.pending = self.pending, None
        self.busy.emit(True)
        self.store(step, None)
        self.rows["cek"].set_state(GREY, "Belum, kalibrasi kamera baru saja diganti")
        self.finish_step(*step.mutu)

    def store(self, step, index) -> None:
        """Write the result of a finished step."""
        ki, settings = engine()
        if self.mode == "kamera":
            left, right = index[::-1] if step.tertukar else index
            saved = settings.simpan(self.path("setelan_lokal.json"), LEFT_CAMERA_INDEX=left, RIGHT_CAMERA_INDEX=right)
            if self.folder is None:
                settings.terapkan(saved)
        elif self.mode in ("penuh", "cepat", "ayun"):
            ki.simpan_kalibrasi(step.kal, self.path("stereo_calib.npz"), step.info)
        elif self.mode == "model":
            ki.simpan_stylus(step.isi, self.path("stylus_model.npz"))        # a new shape: the old tip no longer fits
        elif self.mode == "pivot":
            info = {k: v for k, v in self.stylus.items() if k != "p_tip_sumber"}
            ki.simpan_stylus({**info, "p_tip": step.p_tip, **step.info}, self.path("stylus_model.npz"))

    def finish_step(self, verdict, text) -> None:
        """Show the verdict, start the tracker again, go to the next step."""
        done = self.step
        self.reload()
        if done == "cek":
            self.rows["cek"].set_state(VERDICT[verdict], text)
        self.busy.emit(False)
        keys = [s[0] for s in STEPS]
        i = keys.index(done)
        title = STEPS[i][1]
        if self.auto.isChecked() and verdict != "kurang" and i + 1 < len(keys):
            self.select(keys[i + 1])
        else:
            self.refresh_buttons()
            self.say(f"{title}: {verdict}.", VERDICT[verdict])
        self.progress.setValue(100)
        self.result.setText(f"<span style='color:{VERDICT[verdict]};'><b>{title} selesai ({verdict}).</b></span> {text}")
