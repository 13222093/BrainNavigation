"""
13_tuning_led.py
================
Cari kecerahan LED yang membuat titik tengah (centroid) paling presisi.
Dipakai bersama POTENSIOMETER di tiap LED (bukan PWM: PWM berkedip dan bisa
"beat" dengan exposure kamera, terutama di kamera fps tinggi).

Rangkaian per LED:
    5V ── R_min (150-220 Ohm) ── potensio 5-10 kOhm ── LED ── GND
    R_min WAJIB: saat potensio di 0 Ohm, arus LED tetap aman (< 20 mA).

Yang ditampilkan live per LED per kamera (stylus harus DIAM):
    peak   : nilai piksel paling terang (0-255)
    jenuh  : jumlah piksel >= 250 (mentok). Jenuh = puncak datar, centroid kurang presisi
    luas   : luas blob di atas ambang BRIGHT_V (piksel)
    jitter : simpangan baku centroid selama ~2 s (piksel). INI yang mau dikecilkan
    deteksi: % frame LED terdeteksi. Harus 100%

Prosedur:
    1. Stylus diam di jarak kerja (50-70 cm), exposure sama dengan saat tracking.
    2. Putar potensio satu LED dari terang ke redup pelan-pelan.
    3. Catat titik di mana: jenuh = 0, peak sekitar 200-240, deteksi 100%, jitter terkecil.
       Terlalu redup -> sinyal kalah noise, jitter NAIK lagi dan deteksi turun.
    4. Ulangi untuk LED lain sampai ketiganya kira-kira sama terang.
    5. Ukur resistansi potensio dengan multimeter, catat (jadi data laporan).

Cara pakai:
    python 13_tuning_led.py
    Q = keluar (ringkasan dicetak di terminal)
Jitter piksel -> mm: kira-kira jitter_px x Z / f (Z = jarak, f = focal length piksel).
"""

import os as _os
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))  # path relatif (output/, benda_uji.csv) dihitung dari folder paket

from collections import defaultdict, deque

import cv2
import numpy as np

import tracker_core as tc

WIN = 60          # jumlah frame per jendela statistik (~0,7 s pada 90 fps)
SAT = 250
R_WIN = 12        # setengah lebar jendela di sekitar LED (piksel)


def statistik(gray, u, v):
    h, w = gray.shape
    x0, x1 = max(int(u) - R_WIN, 0), min(int(u) + R_WIN + 1, w)
    y0, y1 = max(int(v) - R_WIN, 0), min(int(v) + R_WIN + 1, h)
    patch = gray[y0:y1, x0:x1]
    return int(patch.max()), int((patch >= SAT).sum()), int((patch > tc.BRIGHT_V).sum())


def main():
    cam = tc.StereoCamera()
    hist = defaultdict(lambda: deque(maxlen=WIN))     # (cam, led) -> [(u, v, peak, sat, area) | None]
    names = tc.LED_NAMES

    while True:
        fl, fr, _, _ = cam.read()
        if fl is None:
            continue
        for camname, frame in (("L", fl), ("R", fr)):
            dets, _ = tc.detect_leds(frame, camname)
            gray = frame.max(axis=2)          # kanal paling terang (= V di HSV)
            for n in names:
                d = dets.get(n)
                hist[(camname, n)].append(None if d is None else (d[0], d[1], *statistik(gray, d[0], d[1])))
            tc.draw_detections(frame, dets, "KIRI" if camname == "L" else "KANAN")
            y = 80
            for n in names:
                H = hist[(camname, n)]
                ok = [x for x in H if x is not None]
                det = 100.0 * len(ok) / max(len(H), 1)
                if len(ok) >= 5:
                    A = np.array(ok)
                    jit = float(np.sqrt(A[:, 0].var() + A[:, 1].var()))
                    peak, sat, area = A[-1, 2], A[-1, 3], A[-1, 4]
                    warn = "JENUH" if sat > 0 else ("REDUP" if det < 100 else "OK")
                    txt = f"{n:6s} peak {peak:3.0f} jenuh {sat:3.0f}px luas {area:4.0f}px jitter {jit:.3f}px det {det:3.0f}% {warn}"
                    col = (0, 165, 255) if warn == "JENUH" else ((0, 0, 255) if warn == "REDUP" else (0, 200, 0))
                else:
                    txt, col = f"{n:6s} tidak terdeteksi", (0, 0, 255)
                cv2.putText(frame, txt, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
                y += 32
        tc.tampilkan("Kiri", fl)
        tc.tampilkan("Kanan", fr)
        if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
            break

    cam.release()
    cv2.destroyAllWindows()
    print("=" * 72)
    print(f"{'kamera':6s} {'LED':7s} {'peak':>5s} {'jenuh':>6s} {'luas':>6s} {'jitter_px':>10s} {'deteksi':>8s}")
    for c in ("L", "R"):
        for n in names:
            H = hist[(c, n)]
            ok = [x for x in H if x is not None]
            if len(ok) < 5:
                print(f"{c:6s} {n:7s}  tidak terdeteksi")
                continue
            A = np.array(ok)
            jit = float(np.sqrt(A[:, 0].var() + A[:, 1].var()))
            print(f"{c:6s} {n:7s} {A[:, 2].mean():5.0f} {A[:, 3].mean():6.1f} {A[:, 4].mean():6.0f} "
                  f"{jit:10.3f} {100 * len(ok) / len(H):7.0f}%")


if __name__ == "__main__":
    main()
