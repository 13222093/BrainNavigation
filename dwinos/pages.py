"""The pages of DwiNOS (layout only; main.py connects them):

    Beranda     status of scan, stylus, registration and calibration + the four main buttons
    Penampil    3D view + axial, coronal, sagittal (four equal panes)
    Pengaturan  stylus source, display, camera images, testing
    Panduan     written steps and help
(Registrasi and Kalibrasi have their own files, registration_page.py and calibration_page.py.)
"""

from __future__ import annotations

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QFrame, QGridLayout, QHBoxLayout,
                             QLabel, QPushButton, QScrollArea, QTabWidget, QVBoxLayout, QWidget)

from appconfig import APP_FULL_NAME, APP_VERSION, STATUS_COLOR

SOURCES = {"tracker": "Stylus asli (kamera stereo, tracking_b)",
           "mouse": "Mouse (klik kanan permukaan 3D / klik irisan)",
           "tracker_sim": "Uji: simulasi tracking_b (tanpa kamera)",
           "sweep": "Uji: lintasan sintetis melalui citra",
           "off": "Mati"}
LEAN_SOURCES = ["tracker", "mouse", "off"]
STYLUS_KINDS = ["T (3 LED di satu sisi)", "LED lurus (3 manik segaris)"]      # index = STYLUS_CINCIN in tracking_b
TESTING_SOURCES = ["tracker", "mouse", "tracker_sim", "sweep", "off"]


def status_html(state: str, text: str) -> str:
    return f"<span style='color:{STATUS_COLOR.get(state, '#777')};'>&#9679;</span> {text}"


def scrolled(widget: QWidget) -> QScrollArea:
    area = QScrollArea()
    area.setWidget(widget)
    area.setWidgetResizable(True)
    return area


class TopBar(QWidget):
    """Beranda button, page title, status line, Keluar button."""
    home = pyqtSignal()
    quit = pyqtSignal()

    def __init__(self, title: str) -> None:
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 4)
        b_home = QPushButton("⌂  Beranda")
        b_home.clicked.connect(self.home.emit)
        t = QLabel(f"<b>{title}</b>")
        self.status = QLabel()
        b_quit = QPushButton("Keluar")
        b_quit.setObjectName("quit")
        b_quit.clicked.connect(self.quit.emit)
        for w in (b_home, t):
            lay.addWidget(w)
        lay.addStretch(1)
        lay.addWidget(self.status)
        lay.addWidget(b_quit)


class Card(QFrame):
    def __init__(self, title: str) -> None:
        super().__init__()
        self.setObjectName("card")
        self.setMinimumHeight(150)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(f"<span style='color:#8ab4f8;'><b>{title}</b></span>"))
        self.value = QLabel("-")
        self.value.setStyleSheet("font-size:17px; font-weight:600;")
        self.detail = QLabel()
        self.detail.setWordWrap(True)
        self.detail.setStyleSheet("color:#a8a8b0;")
        lay.addWidget(self.value)
        lay.addWidget(self.detail, 1)


class HomePage(QWidget):
    load = pyqtSignal()
    viewer = pyqtSignal()
    registration = pyqtSignal()
    calibration = pyqtSignal()
    settings = pyqtSignal()
    guide = pyqtSignal()
    quit = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        root = QVBoxLayout(self)
        root.setContentsMargins(40, 28, 40, 24)
        head = QHBoxLayout()
        head.addWidget(QLabel(f"<span style='font-size:30px; font-weight:700;'>DwiNOS</span>"
                              f"&nbsp;&nbsp;<span style='color:#a8a8b0;'>{APP_FULL_NAME} | Iterasi {APP_VERSION}</span>"))
        head.addStretch(1)
        for text, sig in (("Panduan", self.guide), ("Pengaturan", self.settings), ("Keluar", self.quit)):
            b = QPushButton(text)
            if text == "Keluar":
                b.setObjectName("quit")
            b.clicked.connect(sig.emit)
            head.addWidget(b)
        root.addLayout(head)

        cards = QHBoxLayout()
        self.scan, self.stylus, self.reg = Card("CITRA (DICOM)"), Card("STYLUS"), Card("REGISTRASI")
        self.cal = Card("KALIBRASI")
        for c in (self.scan, self.stylus, self.reg, self.cal):
            cards.addWidget(c, 1)
        root.addLayout(cards)

        buttons = QHBoxLayout()
        self.b_load, self.b_viewer, self.b_reg = QPushButton("Muat DICOM"), QPushButton("Penampil"), QPushButton("Registrasi")
        self.b_cal = QPushButton("Kalibrasi")
        for b, sig in ((self.b_load, self.load), (self.b_viewer, self.viewer), (self.b_reg, self.registration),
                       (self.b_cal, self.calibration)):
            b.setObjectName("big")
            b.clicked.connect(sig.emit)
            buttons.addWidget(b)
        root.addLayout(buttons)
        root.addStretch(1)

    def show_calibration(self, value: str, detail: str) -> None:
        self.cal.value.setText(value)
        self.cal.detail.setText(detail)


class ViewerPage(QWidget):
    def __init__(self, view3d, panels: dict) -> None:
        super().__init__()
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        self.top = TopBar("Penampil")
        root.addWidget(self.top)
        grid = QGridLayout()
        grid.addWidget(view3d, 0, 0)
        grid.addWidget(panels["axial"], 0, 1)
        grid.addWidget(panels["coronal"], 1, 0)
        grid.addWidget(panels["sagittal"], 1, 1)
        for i in range(2):
            grid.setRowStretch(i, 1)
            grid.setColumnStretch(i, 1)
        root.addLayout(grid, 1)


class SettingsPage(QWidget):
    """Tabs: Stylus, Tampilan, Kamera, and Pengujian in the testing build."""
    source_changed = pyqtSignal(str)
    kind_changed = pyqtSignal(int)
    restart = pyqtSignal()
    level_changed = pyqtSignal(float)
    window_changed = pyqtSignal(float, float)
    surface_toggled = pyqtSignal(bool)
    volume_toggled = pyqtSignal(bool)

    def __init__(self, sources, testing_widget=None) -> None:
        super().__init__()
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        self.top = TopBar("Pengaturan")
        root.addWidget(self.top)
        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)

        # --- Stylus
        w = QWidget()
        f = QFormLayout(w)
        self.source = QComboBox()
        for key in sources:
            self.source.addItem(SOURCES[key], key)
        self.source.activated.connect(lambda _i: self.source_changed.emit(self.source.currentData()))
        self.kind = QComboBox()
        self.kind.addItems(STYLUS_KINDS)
        self.kind.setToolTip("Sama dengan pilihan di halaman Kalibrasi. Tiap jenis punya model dan ujungnya sendiri.")
        self.kind.activated.connect(self.kind_changed.emit)
        b_restart = QPushButton("Mulai ulang sumber")
        b_restart.clicked.connect(self.restart.emit)
        self.stylus_status = QLabel()
        self.stylus_status.setWordWrap(True)
        self.position = QLabel("-")
        f.addRow("Sumber", self.source)
        f.addRow("Jenis stylus", self.kind)
        f.addRow("", b_restart)
        f.addRow("Status", self.stylus_status)
        f.addRow("Posisi (kamera / citra)", self.position)
        self.tabs.addTab(w, "Stylus")

        # --- Tampilan (display)
        w = QWidget()
        f = QFormLayout(w)
        self.level = QDoubleSpinBox()
        self.level.setRange(-1e5, 1e5)
        self.level.setKeyboardTracking(False)
        self.level.valueChanged.connect(self.level_changed.emit)
        self.center, self.width = QDoubleSpinBox(), QDoubleSpinBox()
        for s in (self.center, self.width):
            s.setRange(-1e5, 1e5)
            s.setKeyboardTracking(False)
            s.valueChanged.connect(lambda _v: self.window_changed.emit(self.center.value(), self.width.value()))
        self.chk_surface = QCheckBox("Permukaan")
        self.chk_surface.setChecked(True)
        self.chk_surface.toggled.connect(self.surface_toggled.emit)
        self.chk_volume = QCheckBox("Volume rendering (dapat menutupi stylus di bagian padat)")
        self.chk_volume.setChecked(True)
        self.chk_volume.toggled.connect(self.volume_toggled.emit)
        f.addRow("Ambang permukaan 3D", self.level)
        f.addRow("Irisan: pusat (L)", self.center)
        f.addRow("Irisan: lebar (W)", self.width)
        f.addRow(self.chk_surface)
        f.addRow(self.chk_volume)
        self.tabs.addTab(w, "Tampilan")

        # --- Kamera
        w = QWidget()
        lay = QVBoxLayout(w)
        self.cam_info = QLabel("Gambar kamera muncul bila sumber stylus adalah tracking_b.")
        self.cam_info.setWordWrap(True)
        self.cam_left, self.cam_right = QLabel(), QLabel()
        for lbl in (self.cam_left, self.cam_right):
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setMinimumHeight(200)
            lbl.setStyleSheet("background:#000;")
        lay.addWidget(self.cam_info)
        lay.addWidget(self.cam_left, 1)
        lay.addWidget(self.cam_right, 1)
        self.tabs.addTab(w, "Kamera")

        # --- Pengujian (testing build only)
        if testing_widget is not None:
            self.tabs.addTab(scrolled(testing_widget), "Pengujian")

    def set_display_values(self, level, center, width) -> None:
        for spin, value in ((self.level, level), (self.center, center), (self.width, width)):
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)

    def show_cameras(self, left, right) -> None:
        """left, right: BGR images from tracking_b (with their LED marks), or None."""
        for lbl, img in ((self.cam_left, left), (self.cam_right, right)):
            if img is None:
                lbl.clear()
                continue
            rgb = img[:, :, ::-1].copy()
            h, w, _ = rgb.shape
            q = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
            lbl.setPixmap(QPixmap.fromImage(q).scaled(lbl.width(), lbl.height(), Qt.KeepAspectRatio))


GUIDE = """
<h3>Langkah penggunaan</h3>
<ol>
<li><b>Pasang kamera.</b> Kedua kamera pada dudukan tetap, dicolok langsung ke laptop (bukan lewat hub).
Pertama kali, atau setelah kamera tergeser: Beranda &gt; Kalibrasi, ikuti kelima langkahnya.</li>
<li><b>Muat DICOM.</b> Beranda &gt; Muat DICOM, pilih folder seri CT/MR. Periksa nama seri dan ukurannya di kotak Citra.</li>
<li><b>Periksa stylus.</b> Arahkan stylus ke kamera; status harus TERLACAK (hijau). Jika HILANG, pastikan semua
LED menyala dan terlihat kedua kamera (gambarnya ada di halaman Registrasi dan di Pengaturan &gt; Kamera).</li>
<li><b>Siapkan titik registrasi.</b> Halaman Registrasi: Impor titik (CSV), atau pilih "menambah titik" lalu klik
kanan permukaan 3D. Pakai minimal 4 titik yang tersebar, tidak segaris.</li>
<li><b>Rekam titik.</b> Pilih baris, letakkan ujung stylus tepat di titik itu, tahan diam, tekan F2. DwiNOS
merata-ratakan 30 frame. Sebaran merah (&gt; 0,5 mm) berarti tangan bergerak: rekam ulang. Kalau tidak terekam,
lihat gambar kamera di bawah tampilan 3D: bingkai oranye = ada LED yang
tertutup atau dekat tepi gambar, merah = LED yang terlihat kurang.</li>
<li><b>Hitung registrasi.</b> Lihat FRE dan galat tiap titik. Titik bertanda merah kemungkinan salah sentuh:
rekam ulang dan hitung lagi.</li>
<li><b>Verifikasi.</b> Sentuh beberapa titik yang dikenal dan periksa jaraknya ("Stylus &rarr; titik terdekat").</li>
<li><b>Navigasi.</b> Buka Penampil. Silang hijau = posisi valid; oranye putus-putus = stylus hilang atau di luar
citra. Kamera dan objek tidak boleh dipindah setelah registrasi. Selesai: tekan Keluar.</li>
</ol>
<h3>Pintasan</h3>
<p>Ctrl+O muat DICOM &middot; Ctrl+1 Penampil &middot; Ctrl+2 Registrasi &middot; Ctrl+3 Pengaturan &middot;
Ctrl+4 Kalibrasi &middot; F1 Panduan &middot; Ctrl+H Beranda &middot; F2 rekam titik &middot; Ctrl+Q keluar</p>
<h3>Mouse di 3D</h3>
<p>Seret kiri: putar. Roda: zoom. Seret tengah: geser. Klik kanan permukaan: pindahkan stylus mouse, atau tambah
titik (mode tambah di Registrasi).</p>
<h3>Koordinat</h3>
<p>Citra: ruang pasien DICOM (LPS, mm): +x kiri, +y posterior, +z superior. Irisan memakai konvensi radiologis
(kanan pasien di kiri layar). Pelacak: kamera kiri, x kanan, y bawah, z menjauhi kamera.</p>
"""


class GuidePage(QWidget):
    def __init__(self) -> None:
        super().__init__()
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        self.top = TopBar("Panduan")
        root.addWidget(self.top)
        text = QLabel(GUIDE)
        text.setWordWrap(True)
        text.setTextFormat(Qt.RichText)
        text.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        text.setContentsMargins(20, 10, 20, 10)
        root.addWidget(scrolled(text), 1)
