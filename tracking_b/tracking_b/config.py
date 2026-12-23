"""
config.py
=========
Semua setting bagian B ada di sini (kamera, deteksi LED, checkerboard, path file,
pengiriman data). Edit file ini, jangan edit script lain.

PENTING: setelah mencetak checkerboard, UKUR ULANG ukuran kotak dengan jangka sorong
dan isi SQUARE_SIZE_MM di bawah. Beda 1% di sini = error 1% di semua pengukuran 3D.
"""

import json
import os

# Folder paket ini. Semua path di bawah dibuat absolut dari sini, jadi program tetap
# menemukan file kalibrasi walaupun dijalankan / di-import dari folder lain.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

# ---------------------------------------------------------------------------
# KAMERA
# ---------------------------------------------------------------------------
LEFT_CAMERA_INDEX = 0
RIGHT_CAMERA_INDEX = 1

WIDTH = 1280
HEIGHT = 720
FPS = 90              # kamera ELP AR0234: 90 fps di 1280x720

# Backend kamera Windows: "DSHOW" (default PoC) atau "MSMF".
# Coba "MSMF" kalau di DSHOW kamera mentok format YUY2 / 10 fps di 720p.
# Cek dulu dengan: python 0_cek_kamera.py --backend msmf
BACKEND = "DSHOW"     # kamera ELP: DSHOW buka 1,6 s, MJPG 89 fps (MSMF buka +-45 s per kamera)

# Deteksi LED: "rank" = 3 titik paling terang, dinamai dari URUTAN hue
# (merah < hijau < biru); tahan beda white balance antar kamera.
# "hsv" = rentang warna tetap (cara lama, setel dengan 9_tuning_hsv.py).
# "adaptif" = sama persis dengan "rank" selama 3 LED lolos BRIGHT_V. Kalau kurang dari 3
# (mis. LED hijau GaP yang redup), LED redup dicari lagi di ambang BRIGHT_V_MIN; titik
# tengahnya dari piksel >= 70% puncak LED itu sendiri (pendaran casing tidak ikut).
# Kembali ke perilaku lama: LED_DETECT = "rank".
# "manik" = stylus cincin (3 manik menyala sesumbu ujung, stylus_cincin.py). Dipasang oleh pasang_stylus() di bawah.
LED_DETECT = "adaptif"
BRIGHT_V = 180        # ambang terang untuk mode rank; turunkan kalau LED tidak terdeteksi
BRIGHT_V_MIN = 100    # ambang LED redup (mode adaptif saja); naikkan kalau benda lain ikut terdeteksi

# Exposure Windows = 2^n detik: -5 ~ 30 fps maks, -6 ~ 60 fps, -7 ~ 90 fps.
# Exposure TIDAK mengubah geometri, jadi boleh beda antara kalibrasi dan tracking.
# Yang WAJIB sama antara kalibrasi dan tracking: resolusi, ring zoom, ring fokus,
# posisi kamera di rig.
EXPOSURE = -6
# Exposure KHUSUS saat capture checkerboard (1_capture.py). Boleh lebih lama dari EXPOSURE
# supaya papan terang, ASAL papan tidak dipegang tangan (pakai dudukan/sandaran) dan
# tunggu border HIJAU. Exposure tidak mengubah geometri, jadi hasil kalibrasi tetap
# berlaku untuk tracking di EXPOSURE biasa. -4 = 62 ms, -3 = 125 ms.
EXPOSURE_KALIBRASI = -4
GAIN = 0
WB_TEMPERATURE =  4600   # mis. 4600 untuk mengunci white balance (kamera ELP); None = biarkan auto
USE_MANUAL_EXPOSURE = True   # set False kalau mau pakai auto-exposure untuk kalibrasi
SKALA_WINDOW = 1.0          # ukuran window kamera: 1.0 = setengah layar per kamera, 0.8 = lebih kecil

# ---------------------------------------------------------------------------
# CHECKERBOARD
# ---------------------------------------------------------------------------
# Jumlah INNER CORNER (titik pertemuan 4 kotak di bagian dalam),
# BUKAN jumlah kotak. Checkerboard 10x7 kotak punya 9x6 inner corner.
CHECKERBOARD_COLS = 9   # jumlah inner corner arah horizontal
CHECKERBOARD_ROWS = 6   # jumlah inner corner arah vertikal

# Ukuran satu kotak dalam mm. UKUR PAKAI CALIPER SETELAH PRINT.
# Contoh: 5 kotak terukur 124,2 mm -> SQUARE_SIZE_MM = 124.2 / 5 = 24.84
SQUARE_SIZE_MM = 25.0

# ---------------------------------------------------------------------------
# CAPTURE
# ---------------------------------------------------------------------------
NUM_PAIRS_TARGET = 25        # target jumlah pasang foto (minimal ~20)
SAVE_DIR_LEFT = os.path.join(BASE_DIR, "calibration_images", "left")
SAVE_DIR_RIGHT = os.path.join(BASE_DIR, "calibration_images", "right")

# ---------------------------------------------------------------------------
# OUTPUT
# ---------------------------------------------------------------------------
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "stereo_calib.npz")      # hasil kalibrasi stereo
STYLUS_FILE = os.path.join(OUTPUT_DIR, "stylus_model.npz")      # geometri 3 LED + ujung (pivot)


# ---------------------------------------------------------------------------
# PENGIRIMAN DATA KE BAGIAN C (UDP, JSON) -> format lengkap di kirim_data.py
# Tiap frame: {"x", "y", "z", "status", "t", "frame"}  (mm, koordinat kamera kiri)
# ---------------------------------------------------------------------------
KIRIM_DATA = False          # True = 6_tracking_live.py mengirim posisi ujung tiap frame
KIRIM_HOST = "127.0.0.1"    # satu laptop: 127.0.0.1; beda laptop: IP laptop C (ipconfig di laptop C)
KIRIM_PORT = 5005
KIRIM_LENGKAP = False       # True = tambah "n_led", "rms", "dir" (arah stylus) di tiap pesan
KIRIM_SAMPEL = False        # True = tombol S juga mengirim {"type": "sample", ...} ke C
                            # (default mati: sesuai kesepakatan, C merata-rata fiducial sendiri)

# ---------------------------------------------------------------------------
# SATU LED TERTUTUP (stylus T, led_hilang.py)
# 1 = ujung tetap dihitung kalau kuning tertutup, atau satu LED tertutup di satu kamera saja.
# 0 = cara lama: ketiga LED harus terlihat di kedua kamera.
# ---------------------------------------------------------------------------
LED_HILANG = 1

# ---------------------------------------------------------------------------
# JENIS STYLUS
# 0 = stylus T (3 LED di satu muka), 1 = stylus cincin (3 manik menyala, terlihat dari semua sisi).
# Tiap jenis punya file model sendiri, jadi berganti stylus tidak menghapus kalibrasi yang lain.
# ---------------------------------------------------------------------------
STYLUS_CINCIN = 0
_BIASA = (LED_DETECT, STYLUS_FILE)


def pasang_stylus(cincin):
    global STYLUS_CINCIN, LED_DETECT, STYLUS_FILE
    STYLUS_CINCIN = int(bool(cincin))
    LED_DETECT, STYLUS_FILE = ("manik", os.path.join(OUTPUT_DIR, "stylus_cincin.npz")) if cincin else _BIASA


# ---------------------------------------------------------------------------
# SETELAN KOMPUTER INI: setelan_lokal.json (ditulis halaman Kalibrasi di DwiNOS) menimpa nilai di atas
# ---------------------------------------------------------------------------
try:
    with open(os.path.join(BASE_DIR, "setelan_lokal.json"), encoding="utf-8") as _f:
        for _k, _v in json.load(_f).items():
            if _k in ("LEFT_CAMERA_INDEX", "RIGHT_CAMERA_INDEX", "EXPOSURE", "STYLUS_CINCIN"):
                globals()[_k] = int(_v)
except (OSError, ValueError, AttributeError, TypeError):
    pass
pasang_stylus(STYLUS_CINCIN)

