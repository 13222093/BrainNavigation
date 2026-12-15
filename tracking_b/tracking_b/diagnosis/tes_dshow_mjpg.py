"""
tes_dshow_mjpg.py
Mencari urutan setting DSHOW yang membuat kamera ELP mau MJPG (cepat) dan bukan YUY2 (10 fps).
Cara pakai:  python diagnosis/tes_dshow_mjpg.py            (index kamera kiri dari config)
             python diagnosis/tes_dshow_mjpg.py --index 0
"""
import os as _os
import sys as _sys
_PAKET = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # folder tracking_b
_sys.path.insert(0, _PAKET)
_os.chdir(_PAKET)

import sys
import time
import cv2
import config as cfg

idx = cfg.LEFT_CAMERA_INDEX
if "--index" in sys.argv:
    idx = int(sys.argv[sys.argv.index("--index") + 1])
W, H = cfg.WIDTH, cfg.HEIGHT
MJPG = cv2.VideoWriter_fourcc(*"MJPG")
F = cv2.CAP_PROP_FOURCC
CW, CH, CF = cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS


def fmt(cap):
    v = int(cap.get(F))
    return "".join(chr((v >> 8 * i) & 0xFF) for i in range(4)).strip("\x00 ") or "?"


def coba(nama, urutan, params=None):
    t0 = time.perf_counter()
    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW, params) if params else cv2.VideoCapture(idx, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"{nama:44s}: gagal dibuka")
        return
    for prop, val in urutan:
        cap.set(prop, val)
    ok, f = cap.read()
    t_buka = time.perf_counter() - t0
    n, t = 0, time.perf_counter()
    while time.perf_counter() - t < 2.0:
        if cap.read()[0]:
            n += 1
    shape = f"{f.shape[1]}x{f.shape[0]}" if ok else "GAGAL"
    ok2, f2 = cap.read()
    terang = cv2.cvtColor(f2, cv2.COLOR_BGR2GRAY).mean() if ok2 else -1
    print(f"{nama:40s}: buka {t_buka:4.1f} s | {shape} | {fmt(cap):4s} | fps terukur {n / 2:3.0f} | "
          f"exposure {cap.get(cv2.CAP_PROP_EXPOSURE):3.0f} | terang {terang:5.1f}")
    cap.release()


print(f"OpenCV {cv2.__version__} | DSHOW | kamera index {idx} | target {W}x{H} @ {cfg.FPS} fps\n")
AE, EX, GN = cv2.CAP_PROP_AUTO_EXPOSURE, cv2.CAP_PROP_EXPOSURE, cv2.CAP_PROP_GAIN
BASE = [(CW, W), (CH, H), (CF, 90), (F, MJPG)]          # urutan yang berhasil MJPG
coba("C. W, H, FPS 90, FOURCC (auto exposure)", BASE)
coba("J. + exposure manual -6", BASE + [(AE, 0.25), (EX, -6), (GN, 0)])
coba("K. + exposure manual -7", BASE + [(AE, 0.25), (EX, -7), (GN, 0)])
coba("L. + exposure manual -8", BASE + [(AE, 0.25), (EX, -8), (GN, 0)])
coba("M. -7 lalu FOURCC diulang", BASE + [(AE, 0.25), (EX, -7), (GN, 0), (F, MJPG)])
print("\nSimpan output ini untuk diagnosis.")
