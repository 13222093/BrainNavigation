"""
tes_buka_kamera.py
Mengukur langkah mana yang bikin buka kamera lama (backend MSMF).
Cara pakai:  python diagnosis/tes_buka_kamera.py            (index kamera kiri dari config)
             python diagnosis/tes_buka_kamera.py --index 0
             python diagnosis/tes_buka_kamera.py --lewati1   (lewati cara 1 yang lama)
"""
import os as _os
import sys as _sys
_PAKET = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # folder tracking_b
_sys.path.insert(0, _PAKET)
_os.chdir(_PAKET)

import os
import sys
import time

# setting ini dipasang dari dalam script, sebelum OpenCV di-import
os.environ["OPENCV_VIDEO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"

import cv2
import config as cfg

idx = cfg.LEFT_CAMERA_INDEX
if "--index" in sys.argv:
    idx = int(sys.argv[sys.argv.index("--index") + 1])

MJPG = cv2.VideoWriter_fourcc(*"MJPG")
print(f"OpenCV {cv2.__version__} | kamera index {idx} | {cfg.WIDTH}x{cfg.HEIGHT} | FPS {cfg.FPS}")
print(f"HW_TRANSFORMS = {os.environ.get('OPENCV_VIDEO_MSMF_ENABLE_HW_TRANSFORMS')}")


def langkah(nama, fn):
    t = time.perf_counter()
    hasil = fn()
    print(f"  {nama:38s}: {time.perf_counter() - t:6.2f} s")
    return hasil


def ringkas(cap, t0):
    ok, f = cap.read()
    fmt = int(cap.get(cv2.CAP_PROP_FOURCC))
    fmt = "".join(chr((fmt >> 8 * i) & 0xFF) for i in range(4)).strip("\x00 ") or "?"
    shape = f"{f.shape[1]}x{f.shape[0]}" if ok else "GAGAL baca frame"
    n, t = 0, time.perf_counter()
    while time.perf_counter() - t < 2.0:
        if cap.read()[0]:
            n += 1
    print(f"  TOTAL {time.perf_counter() - t0 - 2.0:5.1f} s | frame {shape} | format {fmt} | "
          f"fps-driver {cap.get(cv2.CAP_PROP_FPS):.0f} | fps terukur {n / 2.0:.0f}")


ARG = sys.argv[1:]

if "--lewati1" not in ARG:
    print("\nCARA 1: buka dulu, lalu set satu per satu (cara script sekarang)")
    t0 = time.perf_counter()
    cap = langkah("VideoCapture()", lambda: cv2.VideoCapture(idx, cv2.CAP_MSMF))
    langkah("set FOURCC MJPG", lambda: cap.set(cv2.CAP_PROP_FOURCC, MJPG))
    langkah("set WIDTH", lambda: cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.WIDTH))
    langkah("set HEIGHT", lambda: cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.HEIGHT))
    langkah("set FPS", lambda: cap.set(cv2.CAP_PROP_FPS, cfg.FPS))
    ringkas(cap, t0)
    cap.release()

print("\nCARA 3: MSMF, lebar+tinggi+FPS dikirim sekaligus saat buka (tanpa format)")
params = [cv2.CAP_PROP_FRAME_WIDTH, cfg.WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cfg.HEIGHT,
          cv2.CAP_PROP_FPS, cfg.FPS]
t0 = time.perf_counter()
cap = langkah("VideoCapture(+setting)", lambda: cv2.VideoCapture(idx, cv2.CAP_MSMF, params))
if cap.isOpened():
    ringkas(cap, t0)
else:
    print("  gagal dibuka")
cap.release()

print("\nCARA 4: backend DSHOW (bukan MSMF), set satu per satu")
t0 = time.perf_counter()
cap = langkah("VideoCapture()", lambda: cv2.VideoCapture(idx, cv2.CAP_DSHOW))
langkah("set FOURCC MJPG", lambda: cap.set(cv2.CAP_PROP_FOURCC, MJPG))
langkah("set WIDTH", lambda: cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.WIDTH))
langkah("set HEIGHT", lambda: cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.HEIGHT))
langkah("set FOURCC lagi", lambda: cap.set(cv2.CAP_PROP_FOURCC, MJPG))
langkah("set FPS", lambda: cap.set(cv2.CAP_PROP_FPS, cfg.FPS))
ringkas(cap, t0)
langkah("set exposure", lambda: cap.set(cv2.CAP_PROP_EXPOSURE, cfg.EXPOSURE))
cap.release()

print("\nSimpan output ini untuk diagnosis.")
