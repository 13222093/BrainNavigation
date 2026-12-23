"""
tracker_core.py
===============
Fungsi bersama untuk semua script pelacakan bagian B:
kamera stereo, deteksi LED, dan triangulasi 3D.

Catatan desain:
    1. Kedua kamera di-grab() dulu baru di-retrieve(), supaya selisih waktu
       antara frame kiri dan kanan sekecil mungkin (kedua kamera USB tidak
       tersinkron hardware).
    2. Format MJPG dipaksa (urutan set: lebar, tinggi, FPS, FOURCC terakhir)
       supaya dua kamera 720p muat di bandwidth USB pada ~90 fps.
    3. Deteksi LED mengembalikan juga jumlah blob per warna, untuk
       mendeteksi pantulan / warna tertukar.

Index kamera, resolusi, exposure: edit di config.py (satu tempat untuk
kalibrasi dan tracking). Rentang warna HSV (mode "hsv", tidak dipakai) ada di file ini.
"""

import json
import itertools
import os
import time
import cv2
import numpy as np

# ---------------------------------------------------------------------------
# KONFIGURASI
# ---------------------------------------------------------------------------
# Setting kamera diambil dari config.py (yang sama dengan kalibrasi), supaya
# mode kamera saat kalibrasi dan saat tracking dijamin identik.
import config as cfg

LEFT_CAMERA_INDEX = cfg.LEFT_CAMERA_INDEX
RIGHT_CAMERA_INDEX = cfg.RIGHT_CAMERA_INDEX
WIDTH = cfg.WIDTH
HEIGHT = cfg.HEIGHT
EXPOSURE = cfg.EXPOSURE        # DSHOW: makin negatif makin gelap
GAIN = cfg.GAIN
AUTO_EXPOSURE_MANUAL = 0.25    # nilai "manual" untuk DSHOW di PoC
BACKEND_ID = cv2.CAP_MSMF if getattr(cfg, "BACKEND", "DSHOW").upper() == "MSMF" else cv2.CAP_DSHOW

CALIB_FILE = cfg.OUTPUT_FILE               # hasil 2_calibrate.py
STYLUS_FILE = cfg.STYLUS_FILE              # hasil 4_ukur_model_stylus.py (+ pivot dari 5)

LED_NAMES = ("red", "green", "blue")

# Rentang warna LED dalam HSV OpenCV (H 0-179, S dan V 0-255):
#   [H_min, H_max, S_min, V_min]. H_min > H_max artinya rentang "membungkus"
#   (merah: 170..179 dan 0..10). Setelah disetel dengan 9_tuning_hsv.py, nilai
#   tersimpan di output/hsv.json dan otomatis menimpa nilai default ini.
#   Set LED: merah, hijau, biru (hue terpisah jauh: ~0, ~60, ~115), jadi
#   tidak mudah tertukar seperti kuning yang terletak di antara merah dan hijau.
HSV_DEFAULT = {
    "red":    [170, 10, 80, 80],
    "green":  [40, 85, 60, 60],
    "blue": [95, 135, 100, 80],
}
HSV_FILE = os.path.join(cfg.OUTPUT_DIR, "hsv.json")


def load_hsv(path=HSV_FILE):
    hsv = {k: list(v) for k, v in HSV_DEFAULT.items()}
    if os.path.exists(path):
        try:
            with open(path) as f:
                for k, v in json.load(f).items():
                    if k in hsv and len(v) == 4:
                        hsv[k] = [int(x) for x in v]
        except (OSError, ValueError):
            print(f"Peringatan: {path} tidak bisa dibaca, pakai HSV default.")
    return hsv


HSV = load_hsv()

DISPLAY_COLORS = {
    "red":    (0, 0, 255),
    "green":  (0, 255, 0),
    "blue": (255, 80, 0),
}

MIN_BLOB_AREA = 20


# ---------------------------------------------------------------------------
# KAMERA
# ---------------------------------------------------------------------------
def setup_camera(index, exposure=None, gain=None, width=None, height=None):
    # nilai None = pakai setting modul (bisa di-override saat runtime, mis. oleh 0_cek_kamera.py)
    exposure = EXPOSURE if exposure is None else exposure
    gain = GAIN if gain is None else gain
    width = WIDTH if width is None else width
    height = HEIGHT if height is None else height
    cap = cv2.VideoCapture(index, BACKEND_ID)
    if not cap.isOpened():
        raise RuntimeError(f"Kamera index {index} tidak bisa dibuka")
    # Urutan penting (diuji di kamera ELP, tes_dshow_mjpg.py): lebar, tinggi, FPS,
    # lalu FOURCC PALING AKHIR. Kalau FOURCC duluan, driver DSHOW memilih YUY2 (10 fps).
    mjpg = cv2.VideoWriter_fourcc(*"MJPG")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, getattr(cfg, "FPS", 30))
    cap.set(cv2.CAP_PROP_FOURCC, mjpg)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # antrean driver sekecil mungkin (tidak semua backend mendukung)
    apply_manual(cap, exposure, gain)
    # MSMF sering mengabaikan setting exposure yang dikirim sebelum streaming
    # dimulai: baca beberapa frame dulu, lalu set ulang.
    for _ in range(5):
        cap.read()
    apply_manual(cap, exposure, gain)
    for _ in range(3):
        cap.read()
    return cap


def apply_manual(cap, exposure, gain):
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, AUTO_EXPOSURE_MANUAL)
    cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
    cap.set(cv2.CAP_PROP_GAIN, gain)
    wb = getattr(cfg, "WB_TEMPERATURE", None)
    if wb:                                   # kunci white balance supaya warna LED sama di kedua kamera
        cap.set(cv2.CAP_PROP_AUTO_WB, 0)
        cap.set(cv2.CAP_PROP_WB_TEMPERATURE, wb)


def _mean_brightness(cap, n=5):
    vals = []
    for _ in range(n):
        ok, f = cap.read()
        if ok:
            vals.append(float(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).mean()))
    return float(np.mean(vals)) if vals else -1.0


def lock_exposure(cap, name, exposure=None, gain=None, max_bright=40.0):
    """
    Pastikan exposure manual benar-benar aktif. Driver berbeda memakai nilai
    'manual' yang berbeda untuk CAP_PROP_AUTO_EXPOSURE (DSHOW 0.25, sebagian
    MSMF 1 atau 0), jadi dicoba bergantian sampai gambar menggelap.
    max_bright: ambang rata-rata kecerahan (0-255) gambar yang dianggap 'gelap'.
    """
    global AUTO_EXPOSURE_MANUAL
    exposure = EXPOSURE if exposure is None else exposure
    gain = GAIN if gain is None else gain
    b = _mean_brightness(cap)
    if b <= max_bright or exposure > -5:
        print(f"[kamera {name}] exposure {exposure}, kecerahan rata2 {b:.1f}")
        return b
    for mode in (AUTO_EXPOSURE_MANUAL, 1, 0, 0.75, 3):
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, mode)
        cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
        cap.set(cv2.CAP_PROP_GAIN, gain)
        b = _mean_brightness(cap, 8)
        if b <= max_bright:
            AUTO_EXPOSURE_MANUAL = mode
            print(f"[kamera {name}] exposure {exposure} terkunci (mode auto_exposure={mode}), kecerahan {b:.1f}")
            return b
    print(f"[kamera {name}] PERINGATAN: gambar masih terang (kecerahan {b:.1f}) walau exposure={exposure}.")
    print("              Cek config.py yang terbaca, atau matikan auto exposure lewat:")
    print("              python 0_cek_kamera.py --dialog")
    return b


class StereoCamera:
    """Dua kamera dibaca bergantian dengan grab() lalu retrieve()."""

    def __init__(self, left=None, right=None):
        left = LEFT_CAMERA_INDEX if left is None else left          # dibaca saat dipanggil: bisa diganti saat program jalan
        right = RIGHT_CAMERA_INDEX if right is None else right
        print(f"[config] {cfg.__file__} | backend {getattr(cfg, 'BACKEND', 'DSHOW')} | "
              f"{WIDTH}x{HEIGHT} | exposure {EXPOSURE}")
        self.cap_l = setup_camera(left)
        self.cap_r = setup_camera(right)
        # membuka kamera kedua kadang me-reset setting kamera pertama:
        # terapkan ulang ke keduanya, lalu pastikan benar-benar gelap
        for cap in (self.cap_l, self.cap_r):
            apply_manual(cap, EXPOSURE, GAIN)
        lock_exposure(self.cap_l, "kiri")
        lock_exposure(self.cap_r, "kanan")

    def read(self):
        """
        Return (frame_l, frame_r, t, dt_ms). dt_ms = jeda grab kiri→kanan.
        self.timing (ms) diisi untuk profiling:
            grab   : menunggu frame dari kedua kamera (besar = program menunggu
                     kamera; kecil = frame sudah antre, program yang lambat)
            decode : retrieve() = dekompresi MJPG kedua gambar
        """
        t0 = time.perf_counter()
        ok_l = self.cap_l.grab()
        t1 = time.perf_counter()
        ok_r = self.cap_r.grab()
        t2 = time.perf_counter()
        if not (ok_l and ok_r):
            return None, None, t0, None
        _, frame_l = self.cap_l.retrieve()
        _, frame_r = self.cap_r.retrieve()
        t3 = time.perf_counter()
        self.timing = {"grab": (t2 - t0) * 1000.0, "decode": (t3 - t2) * 1000.0}
        return frame_l, frame_r, t0, (t1 - t0) * 1000.0

    def release(self):
        self.cap_l.release()
        self.cap_r.release()


# ---------------------------------------------------------------------------
# DETEKSI LED
# ---------------------------------------------------------------------------
def _blobs(mask, min_area=MIN_BLOB_AREA):
    k3 = np.ones((3, 3), np.uint8)
    k7 = np.ones((7, 7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3)    # buang bintik noise
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k7)   # satukan cincin LED yang pecah
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c for c in contours if cv2.contourArea(c) >= min_area]


def _centroid(contour):
    M = cv2.moments(contour)
    if M["m00"] == 0:
        return None
    return M["m10"] / M["m00"], M["m01"] / M["m00"], cv2.contourArea(contour)


def mask_hsv(hsv_img, rng):
    hmin, hmax, smin, vmin = rng
    if hmin <= hmax:
        return cv2.inRange(hsv_img, np.array([hmin, smin, vmin]), np.array([hmax, 255, 255]))
    a = cv2.inRange(hsv_img, np.array([hmin, smin, vmin]), np.array([179, 255, 255]))
    b = cv2.inRange(hsv_img, np.array([0, smin, vmin]), np.array([hmax, 255, 255]))
    return cv2.bitwise_or(a, b)


def color_masks(frame, hsv_ranges=None):
    ranges = HSV if hsv_ranges is None else hsv_ranges
    hsv_img = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    return {name: mask_hsv(hsv_img, ranges[name]) for name in LED_NAMES}


# ---------------------------------------------------------------------------
# DETEKSI LED: mode "rank", "adaptif" (rank + LED redup), dan mode "hsv"
# ---------------------------------------------------------------------------
# Mode "rank": cari titik paling TERANG (tanpa melihat warna), lalu beri nama
# berdasarkan URUTAN hue: terendah = merah, tengah = hijau, tertinggi = biru.
# Urutan ini tetap sama walaupun white balance tiap kamera berbeda. Identitas
# akhir tetap dicek dari geometri (triangulate_all + StylusTracker). Titik tengah dihitung dari
# intensitas cahaya (lebih presisi dari cincin warna).
# Mode "hsv": cara lama (rentang warna tetap, disetel dengan 9_tuning_hsv.py).
LED_DETECT = getattr(cfg, "LED_DETECT", "rank")
BRIGHT_V = getattr(cfg, "BRIGHT_V", 180)     # ambang "terang" (0-255) untuk mode rank
BRIGHT_MIN_AREA = 6                          # piksel
BRIGHT_MAX_AREA = 20000                      # lebih besar = latar terlalu terang, bukan LED
RING_PX = 6                                  # lebar cincin untuk membaca warna

# hue acuan per kamera (diperbarui otomatis saat 3 LED terlihat), dipakai
# untuk memberi nama kalau hanya 1-2 LED yang terlihat
_REF_HUE_DEFAULT = {"red": 0.0, "green": 60.0, "blue": 115.0}
_ref_hue = {}


def _hue_shift(h):
    """Hue OpenCV 0-179 -> skala kontinu dengan merah di sekitar 0 (170 -> -10)."""
    h = np.asarray(h, dtype=np.float32)
    return np.where(h >= 150, h - 180.0, h)


def _bright_blobs(frame, hsv=None):
    if hsv is None:                           # hsv boleh dikirim dari luar supaya tidak dihitung dua kali
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    _, core = cv2.threshold(v, BRIGHT_V, 255, cv2.THRESH_BINARY)
    core = cv2.morphologyEx(core, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(core)
    blobs = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < BRIGHT_MIN_AREA or area > BRIGHT_MAX_AREA:
            continue
        x, y, w, h = stats[i, :4]
        pad = RING_PX + 2
        x0, y0 = max(x - pad, 0), max(y - pad, 0)
        x1, y1 = min(x + w + pad, v.shape[1]), min(y + h + pad, v.shape[0])
        m = (labels[y0:y1, x0:x1] == i).astype(np.uint8)
        # titik tengah berbobot intensitas di inti
        vv = v[y0:y1, x0:x1].astype(np.float32) * m
        M = cv2.moments(vv)
        if M["m00"] == 0:
            continue
        cx, cy = x0 + M["m10"] / M["m00"], y0 + M["m01"] / M["m00"]
        # warna dibaca dari inti + cincin di sekitarnya (inti sering putih jenuh)
        ring = cv2.dilate(m, np.ones((2 * RING_PX + 1, 2 * RING_PX + 1), np.uint8))
        hs = hsv[y0:y1, x0:x1]
        sel = (ring > 0) & (hs[:, :, 1] > 60) & (hs[:, :, 2] > 40)
        # kamera monokrom / LED putih: tidak ada warna -> hue 0, identitas
        # LED nanti ditentukan dari geometri (triangulate_all + StylusTracker)
        hue = float(np.median(_hue_shift(hs[:, :, 0][sel]))) if sel.sum() >= 3 else 0.0
        blobs.append({"u": cx, "v": cy, "area": float(area), "hue": hue,
                      "bright": float(M["m00"])})
    return blobs


# Mode "adaptif": SAMA PERSIS dengan "rank" selama >= 3 blob lolos ambang BRIGHT_V.
# Kalau kurang dari 3 (biasanya LED hijau GaP yang redup), LED redup dicari lagi di
# ambang BRIGHT_V_MIN. Titik tengah LED redup dihitung hanya dari piksel >= ADAPT_FRAC
# x puncak LED itu sendiri, jadi pendaran casing di sekitarnya tidak ikut menggeser.
BRIGHT_V_MIN = getattr(cfg, "BRIGHT_V_MIN", 100)
ADAPT_FRAC = 0.7             # 0,7 x 255 ~ 180: LED jenuh diperlakukan sama dengan mode rank
RESCUE_MAX_AREA = 1500       # piksel; LED redup kecil, bidang terang lebar (kertas, dinding) ditolak


def _hue_cincin(hs, m):
    """Hue median di inti + cincin sekitarnya (inti sering putih jenuh); 0 kalau tidak berwarna."""
    ring = cv2.dilate(m, np.ones((2 * RING_PX + 1, 2 * RING_PX + 1), np.uint8))
    sel = (ring > 0) & (hs[:, :, 1] > 60) & (hs[:, :, 2] > 40)
    return float(np.median(_hue_shift(hs[:, :, 0][sel]))) if sel.sum() >= 3 else 0.0


SAT_V = 250                  # puncak >= ini = LED jenuh: titik tengah mode rank sudah paling baik


def _titik_relatif(v, b):
    """LED tidak jenuh: hitung ulang titik tengah dari piksel >= ADAPT_FRAC x puncaknya sendiri.
    Ambang tetap BRIGHT_V hanya mengambil pucuk blob, yang mudah miring karena pendaran casing."""
    r = int(np.sqrt(b["area"])) + RING_PX + 4
    u0, v0 = int(round(b["u"])), int(round(b["v"]))
    x0, y0 = max(u0 - r, 0), max(v0 - r, 0)
    x1, y1 = min(u0 + r + 1, v.shape[1]), min(v0 + r + 1, v.shape[0])
    vv = v[y0:y1, x0:x1].astype(np.float32)
    puncak = float(vv.max())
    if puncak >= SAT_V:
        return b
    thr = max(float(BRIGHT_V_MIN), ADAPT_FRAC * puncak)
    _, lab = cv2.connectedComponents((vv >= thr).astype(np.uint8))
    ci = lab[min(v0 - y0, lab.shape[0] - 1), min(u0 - x0, lab.shape[1] - 1)]
    if ci == 0:
        return b
    M = cv2.moments(vv * (lab == ci))
    if M["m00"] == 0:
        return b
    return dict(b, u=x0 + M["m10"] / M["m00"], v=y0 + M["m01"] / M["m00"])


def _adaptive_blobs(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    blobs = [_titik_relatif(v, b) for b in _bright_blobs(frame, hsv)]
    if len(blobs) >= 3 or BRIGHT_V_MIN >= BRIGHT_V:
        return blobs
    _, low = cv2.threshold(v, BRIGHT_V_MIN, 255, cv2.THRESH_BINARY)
    low = cv2.morphologyEx(low, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(low)
    hmax, wmax = v.shape[0] - 1, v.shape[1] - 1
    sudah = {int(labels[min(int(round(b["v"])), hmax), min(int(round(b["u"])), wmax)]) for b in blobs}
    extra = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if i in sudah or area < BRIGHT_MIN_AREA or area > RESCUE_MAX_AREA:
            continue                          # i in sudah = LED terang yang sudah ketemu
        x, y, w, h = stats[i, :4]
        pad = RING_PX + 2
        x0, y0 = max(x - pad, 0), max(y - pad, 0)
        x1, y1 = min(x + w + pad, v.shape[1]), min(y + h + pad, v.shape[0])
        vv = v[y0:y1, x0:x1].astype(np.float32)
        lab = labels[y0:y1, x0:x1] == i
        thr = max(float(BRIGHT_V_MIN), ADAPT_FRAC * float(vv[lab].max()))
        m = (lab & (vv >= thr)).astype(np.uint8)
        luas = int(m.sum())
        if luas < BRIGHT_MIN_AREA:
            continue
        M = cv2.moments(vv * m)
        if M["m00"] == 0:
            continue
        extra.append({"u": x0 + M["m10"] / M["m00"], "v": y0 + M["m01"] / M["m00"], "area": float(luas),
                      "hue": _hue_cincin(hsv[y0:y1, x0:x1], m), "bright": float(M["m00"]), "redup": True})
    extra.sort(key=lambda b: b["bright"], reverse=True)
    return blobs + extra[:3 - len(blobs)]


def _detect_rank(frame, cam, blobs=None):
    if blobs is None:
        blobs = _bright_blobs(frame)
    blobs = sorted(blobs, key=lambda b: b["bright"], reverse=True)
    n_all = len(blobs)
    dets = {n: None for n in LED_NAMES}
    if n_all >= 3:
        top = sorted(blobs[:3], key=lambda b: b["hue"])
        for name, b in zip(("red", "green", "blue"), top):
            dets[name] = (b["u"], b["v"], b["area"])
        _ref_hue[cam] = {n: b["hue"] for n, b in zip(("red", "green", "blue"), top)}
    elif n_all > 0:
        # kamera ini belum pernah melihat 3 LED: pinjam acuan hue kamera lain (white balance
        # dikunci sama), supaya LED yang sama diberi nama yang sama di kiri dan kanan
        ref = _ref_hue.get(cam) or next(iter(_ref_hue.values()), _REF_HUE_DEFAULT)
        free = set(LED_NAMES)
        for b in blobs:
            name = min(free, key=lambda n: abs(ref[n] - b["hue"]))
            dets[name] = (b["u"], b["v"], b["area"])
            free.discard(name)
    extra = n_all > 3
    counts = {n: (0 if dets[n] is None else (2 if extra else 1)) for n in LED_NAMES}
    return dets, counts


def _detect_hsv(frame):
    masks = color_masks(frame)
    dets, counts = {}, {}
    for name, mask in masks.items():
        blobs = _blobs(mask)
        counts[name] = len(blobs)
        dets[name] = _centroid(max(blobs, key=cv2.contourArea)) if blobs else None
    return dets, counts


def detect_leds(frame, cam="L"):
    """
    Return dict warna -> (u, v, area) atau None, dan dict warna -> jumlah blob
    (> 1 = ada blob ekstra: pantulan / benda terang lain).
    cam: "L" atau "R" (mode rank menyimpan hue acuan per kamera).
    """
    if LED_DETECT == "manik":
        import stylus_cincin
        return stylus_cincin.deteksi(frame, cam)
    if LED_DETECT == "hsv":
        return _detect_hsv(frame)
    if LED_DETECT == "adaptif":
        return _detect_rank(frame, cam, _adaptive_blobs(frame))
    return _detect_rank(frame, cam)


# ---------------------------------------------------------------------------
# TRIANGULASI
# ---------------------------------------------------------------------------
def load_calibration(path=CALIB_FILE):
    if not os.path.exists(path):
        raise FileNotFoundError(f"File kalibrasi tidak ditemukan: {path}")
    d = np.load(path)
    return {k: d[k] for k in ("K_l", "dist_l", "K_r", "dist_r", "P1", "P2", "R", "T")}


def triangulate_point(uL, vL, uR, vR, calib):
    pt_l = np.array([[[uL, vL]]], dtype=np.float64)
    pt_r = np.array([[[uR, vR]]], dtype=np.float64)
    und_l = cv2.undistortPoints(pt_l, calib["K_l"], calib["dist_l"], P=calib["K_l"])
    und_r = cv2.undistortPoints(pt_r, calib["K_r"], calib["dist_r"], P=calib["K_r"])
    p4d = cv2.triangulatePoints(calib["P1"], calib["P2"], und_l.reshape(2, 1), und_r.reshape(2, 1))
    return (p4d[:3] / p4d[3]).ravel()


def _reproj_err(X, a, b, calib):
    """Error proyeksi ulang (px) titik 3D X ke titik terdeteksi a (kiri) dan b (kanan)."""
    Xh = np.append(X, 1.0)
    e = 0.0
    for uv, P, K, D in ((a, calib["P1"], calib["K_l"], calib["dist_l"]),
                        (b, calib["P2"], calib["K_r"], calib["dist_r"])):
        und = cv2.undistortPoints(np.array([[[uv[0], uv[1]]]], np.float64), K, D, P=K).ravel()
        x = P @ Xh
        e += float(np.hypot(x[0] / x[2] - und[0], x[1] / x[2] - und[1]))
    return e


# info pencocokan kiri-kanan frame terakhir (untuk diagnosis)
last_match = {"swapped": False, "err_px": None}


def triangulate_all(det_l, det_r, calib):
    """
    Pasangkan LED kiri-kanan lalu triangulasi. Kalau ketiga LED terlihat di
    kedua kamera, pasangan TIDAK hanya dari nama warna: keenam kemungkinan
    pasangan dicoba dan dipilih yang error proyeksi ulangnya terkecil
    (geometri epipolar). Jadi kalau warna di satu kamera tertukar, pasangannya
    tetap benar. Nama hasil = nama dari kamera kiri.
    """
    if LED_DETECT == "manik":
        import stylus_cincin
        pts = stylus_cincin.triangulasi(det_l, det_r, calib)
        last_match["swapped"], last_match["err_px"] = False, None if pts.pose is None else 2 * pts.pose["rms_px"]
        return pts
    names_l = [n for n in LED_NAMES if det_l.get(n) is not None]
    names_r = [n for n in LED_NAMES if det_r.get(n) is not None]
    if len(names_l) == 3 and len(names_r) == 3:
        best = None
        for perm in itertools.permutations(names_r):
            pts, err = {}, 0.0
            for nl, nr in zip(names_l, perm):
                a, b = det_l[nl], det_r[nr]
                X = triangulate_point(a[0], a[1], b[0], b[1], calib)
                pts[nl] = X
                err += _reproj_err(X, a, b, calib)
            if best is None or err < best[0]:
                best = (err, pts, perm)
        last_match["swapped"] = tuple(best[2]) != tuple(names_l)
        last_match["err_px"] = best[0] / 3
        return best[1]
    out = {}
    for name in LED_NAMES:
        a, b = det_l.get(name), det_r.get(name)
        out[name] = None if (a is None or b is None) else triangulate_point(a[0], a[1], b[0], b[1], calib)
    last_match["swapped"], last_match["err_px"] = False, None
    return out


# ---------------------------------------------------------------------------
# TAMPILAN WINDOW: kiri & kanan berdampingan, masing-masing setengah layar
# ---------------------------------------------------------------------------
_WINDOW_SIAP = set()


def _ukuran_layar():
    try:
        import ctypes
        u = ctypes.windll.user32
        return u.GetSystemMetrics(0), u.GetSystemMetrics(1)
    except Exception:
        return 1920, 1080


def tampilkan(nama, frame):
    """Pengganti cv2.imshow untuk window kamera. Window 'Kiri'/'LEFT' di setengah
    layar kiri, 'Kanan'/'RIGHT' di setengah layar kanan, ukuran menyesuaikan layar.
    Window tetap bisa digeser/di-resize manual dengan mouse."""
    if nama not in _WINDOW_SIAP:
        lebar_layar, tinggi_layar = _ukuran_layar()
        skala = getattr(cfg, "SKALA_WINDOW", 1.0)
        w = int((lebar_layar // 2 - 16) * skala)
        h = int(w * frame.shape[0] / frame.shape[1])
        if h > tinggi_layar - 120:                      # layar pendek: batasi tinggi
            h = tinggi_layar - 120
            w = int(h * frame.shape[1] / frame.shape[0])
        cv2.namedWindow(nama, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(nama, w, h)
        kanan = nama.lower().startswith(("kanan", "right"))
        cv2.moveWindow(nama, lebar_layar // 2 if kanan else 0, 0)
        _WINDOW_SIAP.add(nama)
    cv2.imshow(nama, frame)


# Mode "rank"/"adaptif": nama slot red/green/blue = urutan hue terkecil/tengah/terbesar
# (nama warisan set LED RGB). Stylus T memakai LED merah/kuning/hijau, jadi slot "green" =
# LED KUNING dan slot "blue" = LED HIJAU. Lingkaran digambar dengan warna LED aslinya.
# Identitas LED untuk pose tetap dari jarak antar-LED (geometri), bukan dari warna ini.
WARNA_SLOT = {
    "red":   (0, 0, 255),     # LED merah
    "green": (0, 220, 255),   # LED kuning
    "blue":  (0, 220, 0),     # LED hijau
}


NAMA_SLOT = {"red": "merah", "green": "kuning", "blue": "hijau"}


def draw_detections(frame, dets, label=None):
    hsv = LED_DETECT == "hsv"
    warna = DISPLAY_COLORS if hsv else WARNA_SLOT
    if label:
        cv2.putText(frame, label, (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    for name, d in dets.items():
        if d is not None:
            c = (int(d[0]), int(d[1]))
            # garis luar gelap dulu, supaya lingkaran tetap terlihat di atas cahaya LED warna sama
            cv2.circle(frame, c, 16, (0, 0, 0), 5)
            cv2.circle(frame, c, 16, warna[name], 2)
            teks = name if hsv else NAMA_SLOT[name]
            cv2.putText(frame, teks, (c[0] + 20, c[1] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5)
            cv2.putText(frame, teks, (c[0] + 20, c[1] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.8, warna[name], 2)
    return frame
