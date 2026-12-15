"""
11_cek_jarak_led.py
===================
Diagnosis cepat: apakah jarak antar-LED terukur STABIL?

Marker kaku -> jarak antar-LED harus konstan walau marker digerakkan.
Script ini menampilkan live:
    - 3 jarak antar-LED (mm) dan variasinya (std) dalam ~1 detik terakhir
    - error proyeksi ulang (px): kecocokan titik kiri-kanan (kecil = kalibrasi OK)
    - "TUKAR": warna di salah satu kamera tertukar (sudah dibetulkan otomatis)
    - beda dengan model langkah 4 (kalau output/stylus_model.npz ada)

Cara pakai:
    python 11_cek_jarak_led.py
    1) Taruh marker DIAM di meja 5 detik  -> lihat std
    2) Pegang tangan, gerakkan pelan       -> lihat std lagi
    Q = keluar (ringkasan dicetak di terminal)

Cara baca:
    diam std < 0,3 mm, pegang std < 1 mm          : normal
    diam stabil, pegang melonjak (> 2 mm)          : gerak + kamera tidak sinkron / LED miring
    diam pun melonjak                             : deteksi goyah (bloom, pantulan, LED terlalu terang)
    error proyeksi ulang > 2 px terus-menerus     : kalibrasi stereo tidak cocok -> kalibrasi ulang 1-3
"""

import os as _os
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))  # path relatif (output/, benda_uji.csv) dihitung dari folder paket

import os
from collections import deque

import cv2
import numpy as np

import tracker_core as tc
import geometri as g

WIN = 30


def main():
    calib = tc.load_calibration()
    model_dist = None
    if os.path.exists(tc.STYLUS_FILE):
        m = np.load(tc.STYLUS_FILE)["model"]
        model_dist = g.pairwise_distances(dict(zip(tc.LED_NAMES, m)))
    cam = tc.StereoCamera()
    hist = deque(maxlen=WIN)
    allrows, n_swap, n_frames, reproj = [], 0, 0, []

    while True:
        fl, fr, _, gap = cam.read()
        if fl is None:
            continue
        dl, _ = tc.detect_leds(fl, "L")
        dr, _ = tc.detect_leds(fr, "R")
        pts = tc.triangulate_all(dl, dr, calib)
        n_frames += 1
        y = 80
        if all(pts[n] is not None for n in tc.LED_NAMES):
            d = g.pairwise_distances(pts)
            hist.append(sorted(d.values()))          # urut supaya tidak terpengaruh nama warna
            allrows.append(sorted(d.values()))
            H = np.array(hist)
            sw = tc.last_match["swapped"]
            n_swap += sw
            reproj.append(tc.last_match["err_px"])
            for i, v in enumerate(H[-1]):
                cv2.putText(fl, f"jarak {i+1}: {v:6.1f} mm   std {H[:, i].std():.2f} mm",
                            (30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                y += 35
            info = f"reproj {tc.last_match['err_px']:.2f} px   grab gap {gap:.0f} ms"
            if sw:
                info += "   TUKAR"
            cv2.putText(fl, info, (30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            y += 35
            if model_dist:
                md = sorted(model_dist.values())
                e = max(abs(a - b) for a, b in zip(H[-1], md))
                cv2.putText(fl, f"beda vs model langkah 4: {e:.1f} mm", (30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (0, 200, 0) if e <= 3 else (0, 0, 255), 2)
        else:
            nl = sum(v is not None for v in dl.values())
            nr = sum(v is not None for v in dr.values())
            cv2.putText(fl, f"LED kurang: kiri {nl}/3, kanan {nr}/3", (30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        tc.tampilkan("Kiri", tc.draw_detections(fl, dl, "KIRI"))
        tc.tampilkan("Kanan", tc.draw_detections(fr, dr, "KANAN"))
        if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
            break

    cam.release()
    cv2.destroyAllWindows()
    if allrows:
        A = np.array(allrows)
        print(f"Frame lengkap {len(A)}/{n_frames} | warna tertukar {n_swap} frame | reproj median {np.median(reproj):.2f} px")
        for i in range(3):
            print(f"jarak {i+1}: rata2 {A[:, i].mean():.2f} mm, std {A[:, i].std():.2f} mm, "
                  f"rentang {A[:, i].min():.1f}-{A[:, i].max():.1f} mm")
        if model_dist:
            print("model langkah 4  : " + ", ".join(f"{v:.2f}" for v in sorted(model_dist.values())) + " mm")


if __name__ == "__main__":
    main()
