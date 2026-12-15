"""
tes_lag_capture.py
Cari sumber lag di 1_capture.py. Membandingkan dua cara buka kamera:
  A = setup_camera milik 1_capture.py
  B = setup_camera milik tracker_core.py (dipakai 0_cek_kamera & tracking)
Untuk tiap cara diukur fps di 3 tahap:
  1) ambil frame kamera saja
  2) + deteksi checkerboard
  3) + tampil window (imshow)
Cara pakai:  python diagnosis/tes_lag_capture.py
(Tidak perlu pegang checkerboard. Tunggu sampai selesai, +-1 menit.)
"""
import os as _os
import sys as _sys
_PAKET = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # folder tracking_b
_sys.path.insert(0, _PAKET)
_os.chdir(_PAKET)

import importlib
import time
import cv2
import config as cfg
import tracker_core as tc

cap1 = importlib.import_module("1_capture")
PATTERN = (cfg.CHECKERBOARD_COLS, cfg.CHECKERBOARD_ROWS)


def fourcc_str(v):
    v = int(v)
    s = "".join(chr((v >> 8 * i) & 0xFF) for i in range(4))
    return s if s.strip("\x00 ") else "?"


def info(cap):
    return (f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} "
            f"format {fourcc_str(cap.get(cv2.CAP_PROP_FOURCC))} "
            f"fps-driver {cap.get(cv2.CAP_PROP_FPS):.0f} "
            f"exposure {cap.get(cv2.CAP_PROP_EXPOSURE):.0f}")


def ukur(cl, cr, tahap, n=60):
    for _ in range(5):
        cl.grab(); cr.grab()
    t0 = time.perf_counter()
    t_det = 0.0
    for _ in range(n):
        cl.grab(); cr.grab()
        _, fl = cl.retrieve(); _, fr = cr.retrieve()
        if tahap >= 2:
            t1 = time.perf_counter()
            for f in (fl, fr):
                g = cv2.cvtColor(cv2.resize(f, None, fx=0.5, fy=0.5), cv2.COLOR_BGR2GRAY)
                cap1.find_corners(g, PATTERN)
            t_det += time.perf_counter() - t1
        if tahap >= 3:
            cv2.imshow("LEFT", fl); cv2.imshow("RIGHT", fr)
            cv2.waitKey(1)
    dt = time.perf_counter() - t0
    return n / dt, 1000 * t_det / n


def jalankan(nama, setup):
    print("=" * 60)
    print(nama)
    print("=" * 60)
    t0 = time.perf_counter()
    cl = setup(cfg.LEFT_CAMERA_INDEX)
    cr = setup(cfg.RIGHT_CAMERA_INDEX)
    print(f"  waktu buka 2 kamera: {time.perf_counter() - t0:.1f} s")
    print(f"  kiri : {info(cl)}")
    print(f"  kanan: {info(cr)}")
    for tahap, label in ((1, "ambil frame saja"), (2, "+ deteksi checkerboard"), (3, "+ tampil window")):
        fps, det = ukur(cl, cr, tahap)
        extra = f" | deteksi {det:.0f} ms/frame" if tahap >= 2 else ""
        print(f"  {label:26s}: {fps:5.1f} fps{extra}")
    cl.release(); cr.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    print(f"config: {cfg.__file__} | {cfg.WIDTH}x{cfg.HEIGHT} | FPS {getattr(cfg, 'FPS', '?')} | "
          f"backend {cfg.BACKEND} | exposure {cfg.EXPOSURE}")
    jalankan("A. setup ala 1_capture.py", cap1.setup_camera)
    jalankan("B. setup ala tracker_core.py", tc.setup_camera)
    print("\nSimpan semua output ini untuk diagnosis.")
