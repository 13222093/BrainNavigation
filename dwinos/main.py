"""DwiNOS: start here.

    python main.py                      real stylus (tracking_b cameras)
    python main.py --source mouse       mouse stylus, no hardware
    python main.py --source tracker_sim tracking_b's simulation (testing build)
    python main.py --source sweep       synthetic path through the scan (testing build)
    python main.py --dicom FOLDER       open a scan at start-up
    python main.py --lean               run as the lean build (no testing tools), to check it

Two builds from the same files: DwiNOS_Uji.exe has everything; DwiNOS.exe is made without
testing.py and testing_page.py, so the Pengujian tab and the test sources are simply absent.

How the program runs: one timer, 60 times a second (on_tick):
    1. read the stylus                     stylus.read()          -> tip in camera mm, valid?
    2. map it into the scan                registration.apply(T)  -> tip in image (DICOM) mm
    3. redraw the page that is visible     3D view + three slices, or the registration 3D view
    4. hand the sample to registration recording, the test tools and the log
Everything else reacts to buttons. DwiNOS starts no threads of its own except one that
opens the cameras (it takes seconds) and one while a calibration step runs (calibration_page.py);
tracking_b runs its own camera thread.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import (QApplication, QFileDialog, QInputDialog, QLabel, QMainWindow, QMessageBox, QProgressDialog,
                             QShortcut, QStackedWidget)

import dicom_loader
import registration as reg
from appconfig import APP_NAME, APP_VERSION, STATUS_TEXT, STYLE, TICK_HZ, dark_palette
from calibration_page import CalibrationPage
from pages import (LEAN_SOURCES, SOURCES, STYLUS_KINDS, TESTING_SOURCES, GuidePage, HomePage, SettingsPage, ViewerPage,
                   status_html)
from registration_page import RegistrationPage
from slices import SlicePanel
from stylus import Stylus
from view3d import ENGINE, View3D, build_scene

try:                                     # the lean build is made without these two files
    import testing
    from testing_page import TestingPage
except ImportError:
    testing = TestingPage = None


class MainWindow(QMainWindow):
    def __init__(self, source: str, lean: bool = False) -> None:
        super().__init__()
        with_tests = TestingPage is not None and not lean
        self.sources = TESTING_SOURCES if with_tests else LEAN_SOURCES
        self.setWindowTitle(f"{APP_NAME} {APP_VERSION} ({ENGINE}{'' if with_tests else ', ringkas'})")
        self.resize(1600, 950)
        self.setStyleSheet(STYLE)
        self.volume = None
        self.folder = ""
        self.stylus = Stylus()
        self.closing = False
        self.last_world = None             # last valid stylus position, kept while tracking is lost
        self.sweep = None                  # testing.Sweep while the "sweep" source runs

        # views: one 3D view per page that shows 3D (a Qt widget can only sit in one place)
        self.view3d, self.reg3d = View3D(), View3D()
        self.slices = {p: SlicePanel(p) for p in ("axial", "coronal", "sagittal")}

        # pages
        self.home = HomePage()
        self.viewer = ViewerPage(self.view3d, self.slices)
        self.regpage = RegistrationPage(self.reg3d)
        self.testing = TestingPage(self.regpage) if with_tests else None
        self.settings = SettingsPage(self.sources, self.testing)
        self.calibration = CalibrationPage()
        self.resume_source = None          # stylus source to start again after a calibration step
        self.calib_times = None            # saved calibration files at the start of a step
        self.guide = GuidePage()
        self.stack = QStackedWidget()
        for p in (self.home, self.viewer, self.regpage, self.calibration, self.settings, self.guide):
            self.stack.addWidget(p)
        self.setCentralWidget(self.stack)
        self.square = QLabel()            # tracking square for the video / photodiode latency test
        self.square.setFixedSize(28, 28)
        self.square.hide()
        self.viewer.top.layout().insertWidget(3, self.square)

        self.connect_signals()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.on_tick)
        self.timer.start(int(1000 / TICK_HZ))
        self.tick_count = 0
        self.set_source(source)
        self.show_page(self.home)

    # ------------------------------------------------------------------ wiring
    def connect_signals(self) -> None:
        h = self.home
        h.load.connect(self.open_dicom)
        h.viewer.connect(lambda: self.show_page(self.viewer))
        h.registration.connect(lambda: self.show_page(self.regpage))
        h.calibration.connect(lambda: self.show_page(self.calibration))
        h.settings.connect(lambda: self.show_page(self.settings))
        h.guide.connect(lambda: self.show_page(self.guide))
        h.quit.connect(self.close)
        for page in (self.viewer, self.regpage, self.calibration, self.settings, self.guide):
            page.top.home.connect(lambda: self.show_page(self.home))
            page.top.quit.connect(self.close)

        self.calibration.busy.connect(self.on_calibration_busy)
        self.calibration.summary.connect(h.show_calibration)
        self.calibration.reload()
        s = self.settings
        s.kind.setCurrentIndex(self.calibration.kind_now)
        s.kind_changed.connect(self.calibration.change_stylus)
        self.calibration.kind_changed.connect(s.kind.setCurrentIndex)
        s.source_changed.connect(self.set_source)
        s.restart.connect(lambda: self.set_source(self.stylus.source))
        s.level_changed.connect(self.set_level)
        s.window_changed.connect(lambda c, w: [p.set_window(c, w) for p in self.slices.values()])
        s.surface_toggled.connect(lambda on: [v.set_surface_visible(on) for v in (self.view3d, self.reg3d)])
        s.volume_toggled.connect(lambda on: [v.set_volume_visible(on) for v in (self.view3d, self.reg3d)])

        self.view3d.picked.connect(self.on_pick)
        self.reg3d.picked.connect(self.on_pick)
        for panel in self.slices.values():
            panel.clicked.connect(self.on_pick)
        self.regpage.changed.connect(self.on_registration_changed)
        self.regpage.selected_point.connect(lambda p: [v.set_selected(p) for v in (self.view3d, self.reg3d)])
        if self.testing:
            self.testing.go_viewer.connect(lambda: self.show_page(self.viewer))
            self.testing.square.connect(self.square.setVisible)

        for key, fn in (("Ctrl+O", self.open_dicom), ("Ctrl+H", lambda: self.show_page(self.home)),
                        ("Ctrl+1", lambda: self.show_page(self.viewer)), ("Ctrl+2", lambda: self.show_page(self.regpage)),
                        ("Ctrl+3", lambda: self.show_page(self.settings)),
                        ("Ctrl+4", lambda: self.show_page(self.calibration)), ("F1", lambda: self.show_page(self.guide)),
                        ("F2", self.regpage.record_selected), ("Ctrl+Q", self.close)):
            QShortcut(QKeySequence(key), self, activated=fn)

    def show_page(self, page) -> None:
        if page in (self.viewer, self.regpage) and self.volume is None:
            QMessageBox.information(self, APP_NAME, "Muat citra DICOM terlebih dahulu.")
            return
        if self.calibration.worker is not None and page is not self.calibration:
            self.calibration.cancel()          # leaving the page gives the cameras back to the tracker
        self.stack.setCurrentWidget(page)

    # ------------------------------------------------------------------ stylus
    def set_source(self, source: str) -> None:
        if source not in self.sources:
            source = "off"
        if source == "sweep":
            if self.volume is None:
                QMessageBox.information(self, APP_NAME, "Lintasan sintetis butuh citra: muat DICOM dulu.")
                source = "off"
            else:
                corners = np.array([self.volume.to_world((0, 0, 0)), self.volume.to_world(np.array(self.volume.dims) - 1)])
                self.sweep = testing.Sweep(corners.min(axis=0), corners.max(axis=0),
                                           dropout_every_s=8.0 if self.testing.sweep_dropout.isChecked() else None)
        self.stylus.start(source, path=self.sweep_path if source == "sweep" else None)
        self.settings.source.setCurrentIndex(self.sources.index(source))

    def on_calibration_busy(self, busy: bool) -> None:
        """A calibration step needs the cameras: stop the tracker, start it again afterwards."""
        if busy:
            if self.calib_times is None:
                self.calib_times = self.calibration.file_times()
            if self.stylus.source in ("tracker", "tracker_sim"):
                self.resume_source = self.stylus.source
                self.stylus.stop()
            return
        before, self.calib_times = self.calib_times, None
        if before is not None and before != self.calibration.file_times():
            self.regpage.calibration_changed()
        if self.resume_source:
            source, self.resume_source = self.resume_source, None
            self.set_source(source)

    def sweep_path(self, now):
        """The synthetic path is in image mm; like a mouse click, undo the registration."""
        p = self.sweep.position(now)
        T = self.regpage.T
        return p if p is None or T is None else reg.apply(np.linalg.inv(T), p)

    def on_pick(self, world) -> None:
        """Right-click on a 3D surface or left-click on a slice."""
        if self.stack.currentWidget() is self.regpage and self.regpage.rb_add.isChecked():
            self.regpage.add_point(world)
        elif self.stylus.source == "mouse":
            # the click is in image space; the stylus lives in camera space, so undo the registration
            T = self.regpage.T
            self.stylus.set_mouse(world if T is None else reg.apply(np.linalg.inv(T), world))

    # --------------------------------------------------------------- the loop
    def on_tick(self) -> None:
        sample = self.stylus.read()
        T = self.regpage.T
        world = None
        if sample.valid:
            world = sample.raw if T is None else reg.apply(T, sample.raw)
            self.last_world = world
        drawn = False
        if self.volume is not None:
            shown = world if world is not None else self.last_world
            if shown is not None:
                ok = sample.valid and self.volume.contains(shown)
                page = self.stack.currentWidget()
                if page is self.viewer:
                    self.view3d.set_stylus(shown, ok)
                    for panel in self.slices.values():
                        panel.set_point(shown, ok)
                    drawn = True
                elif page is self.regpage:
                    self.reg3d.set_stylus(shown, ok)
                    drawn = True
        t_drawn = time.perf_counter()
        self.regpage.on_sample(sample, world)
        if self.testing:
            self.testing.on_sample(sample, world, t_drawn, drawn)
        colour = "background:#fff;" if sample.valid else "background:#000;"
        if self.square.isVisible() and self.square.styleSheet() != colour:
            self.square.setStyleSheet(colour)
        self.tick_count += 1
        if self.tick_count % 5 == 0 and self.stack.currentWidget() is self.regpage:
            self.regpage.cameras.refresh(self.stylus, sample)       # 12 times a second: smooth enough to aim with
        if self.tick_count % 15 == 0:          # status text 4 times a second is enough
            self.update_status(sample, world)

    def update_status(self, sample, world) -> None:
        st = self.stylus
        label = SOURCES[st.source]
        text = f"{STATUS_TEXT[st.state]}"
        warn = "" if st.pelacak is None or st.has_pivot() else "Ujung stylus BELUM dikalibrasi pivot: yang dilacak pusat LED."
        self.home.stylus.value.setText(status_html(st.state, text))
        kind = f"Jenis: {STYLUS_KINDS[self.calibration.kind_now]}<br>" if st.source in ("tracker", "tracker_sim") else ""
        self.home.stylus.detail.setText(f"{label}<br>{kind}{st.message}" + (f"<br><span style='color:#ff5050;'>{warn}</span>"
                                                                            if warn else ""))
        self.settings.stylus_status.setText(status_html(st.state, f"{text}: {st.message}"))
        f = lambda p: "-" if p is None else f"{p[0]:.1f} {p[1]:.1f} {p[2]:.1f}"  # noqa: E731
        self.settings.position.setText(f"{f(sample.raw)}  /  {f(world)}")
        T = self.regpage.T
        reg_text = "Belum teregistrasi" if T is None else f"Teregistrasi, FRE {reg.fre(self.regpage.points, T):.2f} mm"
        self.home.reg.value.setText(reg_text)
        self.home.reg.detail.setText(f"{len(self.regpage.points)} titik, "
                                     f"{sum(p.tracker is not None for p in self.regpage.points)} terekam.")
        line = f"{status_html(st.state, text)} &nbsp; {reg_text}"
        for page in (self.viewer, self.regpage, self.calibration, self.settings, self.guide):
            page.top.status.setText(line)
        if self.stack.currentWidget() is self.settings and st.pelacak is not None:
            left, right = st.pelacak.gambar(overlay=True, skala=0.5)
            self.settings.show_cameras(left, right)
            info = st.info()
            cal = info.get("kalibrasi") or {}
            v = lambda x, d=2: f"{x:.{d}f}" if isinstance(x, (int, float)) else ("-" if x is None else str(x))  # noqa: E731
            self.settings.cam_info.setText(f"{v(info.get('fps'), 0)} fps · kalibrasi {cal.get('file', '-')} · "
                                           f"RMS stereo {v(cal.get('rms_stereo_px'))} px · "
                                           f"baseline {v(cal.get('baseline_mm'), 1)} mm")

    # ------------------------------------------------------------------- DICOM
    def open_dicom(self, folder=None) -> None:
        """Read a DICOM folder with a progress window: find the files (0-30 %), read the slices
        (30-80 %), build the 3D surface (80-100 %). Everything runs in the GUI thread; the window
        repaints between steps (processEvents)."""
        folder = folder or QFileDialog.getExistingDirectory(self, "Pilih folder DICOM")
        if not folder:
            return
        dialog = QProgressDialog("Mencari berkas DICOM...", None, 0, 100, self)
        dialog.setWindowTitle(APP_NAME)
        dialog.setWindowModality(Qt.WindowModal)
        dialog.setMinimumDuration(0)                    # show at once (Qt waits 4 s by default)
        QApplication.setOverrideCursor(Qt.WaitCursor)

        def step(text, start, end):                     # a progress function for one stage
            dialog.setLabelText(text)
            dialog.setValue(start)
            QApplication.processEvents()
            return lambda done, total: (dialog.setValue(start + (end - start) * done // max(total, 1)),
                                        QApplication.processEvents())
        error = None
        try:
            series = dicom_loader.find_series(folder, step("Mencari berkas DICOM...", 0, 30))
            chosen = series[0]
            if len(series) > 1:
                labels = [s.label() for s in series]
                QApplication.restoreOverrideCursor()
                label, ok = QInputDialog.getItem(self, "Pilih seri", "Ditemukan beberapa seri:", labels, 0, False)
                QApplication.setOverrideCursor(Qt.WaitCursor)
                if not ok:
                    return
                chosen = series[labels.index(label)]
            vol = dicom_loader.load_series(chosen, step(f"Membaca {len(chosen.files)} irisan...", 30, 80))
            step("Membuat permukaan 3D...", 80, 100)
            self.set_volume(vol, folder)
        except Exception as exc:  # noqa: BLE001
            error = str(exc)
        finally:
            QApplication.restoreOverrideCursor()
            dialog.close()
        if error:
            QMessageBox.critical(self, "DICOM", error)

    def set_volume(self, vol, folder) -> None:
        self.volume, self.folder = vol, folder
        level = dicom_loader.default_surface_level(vol)
        center, width = dicom_loader.default_window(vol)
        self.settings.set_display_values(level, center, width)
        scene = build_scene(vol, level)                 # computed once, shown by both 3D views
        for v in (self.view3d, self.reg3d):
            v.set_volume(vol, level, scene)
        for panel in self.slices.values():
            panel.set_volume(vol, (center, width))
        nx, ny, nz = vol.dims
        sx, sy, sz = vol.spacing
        self.home.scan.value.setText(vol.description or os.path.basename(folder))
        self.home.scan.detail.setText(f"{vol.modality}  {nx} x {ny} x {nz} voxel  {sx:.2f} x {sy:.2f} x {sz:.2f} mm"
                                      f"<br>{folder}")
        self.on_registration_changed()

    def set_level(self, level: float) -> None:
        if self.volume is not None:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            scene = build_scene(self.volume, level)
            for v in (self.view3d, self.reg3d):
                v.set_volume(self.volume, level, scene)
            QApplication.restoreOverrideCursor()
            self.on_registration_changed()

    def on_registration_changed(self) -> None:
        """Redraw the point markers: blue = point on the scan, green = where the stylus recorded it."""
        T = self.regpage.T
        image = [p.image for p in self.regpage.points]
        measured = [reg.apply(T, p.tracker) for p in self.regpage.points if T is not None and p.tracker is not None]
        for v in (self.view3d, self.reg3d):
            v.set_points(image, measured)
        if self.testing and self.testing.targets:
            self.testing.show_targets()

    # -------------------------------------------------------------------- quit
    def closeEvent(self, event) -> None:  # noqa: N802
        """Keluar, Ctrl+Q and the window's X all come here: stop the timer first, then the cameras."""
        if not self.closing:
            self.closing = True
            self.timer.stop()
            if self.testing:
                self.testing.stop()
            self.calibration.stop()
            self.stylus.stop()
            for v in (self.view3d, self.reg3d):
                v.close()
        event.accept()


def main() -> None:
    parser = argparse.ArgumentParser(description="DwiNOS")
    parser.add_argument("--source", default="tracker", choices=list(SOURCES))
    parser.add_argument("--dicom", help="folder DICOM yang dibuka saat mulai")
    parser.add_argument("--lean", action="store_true", help="jalankan sebagai versi ringkas (tanpa alat uji)")
    args = parser.parse_args()
    if sys.stdout is None:                           # the .exe has no console: write output to a log file
        sys.stdout = sys.stderr = open(os.path.join(os.path.expanduser("~"), "dwinos.log"), "a")  # noqa: SIM115
    # follow Windows' display scaling (125 %, 150 %...): without this every widget is drawn at 100 %
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setPalette(dark_palette())
    win = MainWindow("off" if args.source == "sweep" else args.source, args.lean)
    room = app.primaryScreen().availableGeometry()   # screen without the taskbar
    if win.width() > room.width() or win.height() + 40 > room.height():      # 40: the title bar
        win.showMaximized()
    else:
        win.show()
    if args.dicom:
        win.open_dicom(args.dicom)
    if args.source == "sweep":                        # the synthetic path needs the scan first
        win.set_source("sweep")
    code = app.exec_()
    sys.stdout.flush()
    os._exit(code)                                    # skip slow VTK / OpenCV clean-up after the window closed


if __name__ == "__main__":
    main()
