"""
12_uji_latensi.py
=================
Ukur latensi END-TO-END sistem tracking (SP6: <= 100 ms; budget B <= 50 ms).

Ide: PC menyuruh Arduino/ESP32 menyalakan LED (lewat serial) dan mencatat waktunya
(t0). Selama itu program menjalankan SIKLUS TRACKING PENUH yang sama dengan
6_tracking_live.py (deteksi, triangulasi, pose stylus, Kalman, tampilan 2 jendela). Begitu LED itu
terdeteksi di KEDUA kamera (posisi 3D bisa dihitung), waktunya dicatat (t1).
    latensi = t1 - t0
Semua waktu memakai jam PC yang sama, jadi tidak perlu sinkronisasi jam.
Yang ikut terukur: exposure + pembacaan sensor + kompresi MJPG + transfer USB +
antrean driver + deteksi LED + triangulasi + pose + Kalman + menggambar dan
menampilkan frame. Yang TIDAK ikut: refresh fisik layar monitor
(+ sekitar 10-30 ms, ukur terpisah dengan kamera slow-motion HP) dan serial
PC->Arduino (sekitar 1-4 ms, membuat hasil sedikit lebih besar dari aslinya).

Persiapan:
    1. Upload arduino_latensi/arduino_latensi.ino ke Arduino. LED + resistor 1 kOhm di pin 8.
    2. python -m pip install pyserial
    3. Taruh LED Arduino di area pandang kedua kamera. LED stylus boleh menyala
       atau mati, asal diam.
    4. Tutup Serial Monitor Arduino IDE (port tidak boleh dipakai dua program).

Cara pakai:
    python 12_uji_latensi.py --port COM5 --n 30
    (lihat nomor port di Arduino IDE > Tools > Port, atau Device Manager)

Hasil: rata-rata, std, min, maks, p95, tersimpan di output/latensi.csv.
Rentang min-maks wajar sekitar 1 periode frame (11 ms pada 90 fps, 33 ms pada 30 fps), karena LED
menyala di fase acak terhadap jadwal frame kamera.
"""

import os as _os
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))  # path relatif (output/, benda_uji.csv) dihitung dari folder paket

import argparse
import csv
import os
import random
import time

import cv2
import numpy as np

import tracker_core as tc


def n_blob(frame):
    return len(tc._bright_blobs(frame))


TRACK = {"tracker": None, "kf": None}


def siapkan_tracker():
    """Pakai model stylus kalau ada, supaya siklusnya sama persis dengan 6_tracking_live."""
    import os
    if os.path.exists(tc.STYLUS_FILE):
        import geometri as g
        d = np.load(tc.STYLUS_FILE)
        TRACK["tracker"] = g.StylusTracker(d["model"], d["p_tip"] if "p_tip" in d else np.zeros(3))
        TRACK["kf"] = g.KalmanCV()
        print("Siklus uji = siklus tracking penuh: deteksi + triangulasi + pose + Kalman + tampilan.")
    else:
        print("stylus_model.npz belum ada: siklus uji = deteksi + triangulasi + tampilan.")


def proses(cam, calib):
    """Satu siklus tracking lengkap, sama seperti 6_tracking_live (termasuk tampilan penuh)."""
    fl, fr, t_cap, _ = cam.read()
    if fl is None:
        return None, None
    dl, _ = tc.detect_leds(fl, "L")
    dr, _ = tc.detect_leds(fr, "R")
    pts = tc.triangulate_all(dl, dr, calib)
    if TRACK["tracker"] is not None:
        out = TRACK["tracker"].update(pts, t_cap)
        if out["status"] == "TRACKING":
            TRACK["kf"].update(out["tip"], t_cap)
    tc.draw_detections(fl, dl, "KIRI")
    tc.draw_detections(fr, dr, "KANAN")
    tc.tampilkan("Kiri", fl)
    tc.tampilkan("Kanan", fr)
    cv2.waitKey(1)
    return fl, fr


def baseline(cam, calib, dur=0.6):
    """Jumlah blob terang saat LED uji MATI (median beberapa frame)."""
    nl, nr = [], []
    t_end = time.perf_counter() + dur
    while time.perf_counter() < t_end:
        fl, fr = proses(cam, calib)
        if fl is not None:
            nl.append(n_blob(fl))
            nr.append(n_blob(fr))
            show(fl, fr, "LED uji MATI (baseline)")
    return int(np.median(nl)), int(np.median(nr))


def show(fl, fr, msg):
    small = np.hstack([cv2.resize(fl, (fl.shape[1] // 3, fl.shape[0] // 3)),
                       cv2.resize(fr, (fr.shape[1] // 3, fr.shape[0] // 3))])
    cv2.putText(small, msg, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.imshow("Uji latensi (kiri | kanan)  Q = berhenti", small)
    return cv2.waitKey(1) & 0xFF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True, help="port serial Arduino, mis. COM5")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--n", type=int, default=30, help="jumlah percobaan")
    ap.add_argument("--timeout", type=float, default=1.0, help="batas tunggu per percobaan (s)")
    args = ap.parse_args()

    try:
        import serial
    except ImportError:
        raise SystemExit("pyserial belum terpasang: python -m pip install pyserial")

    calib = tc.load_calibration()
    siapkan_tracker()
    ser = serial.Serial(args.port, args.baud, timeout=0)
    time.sleep(2.0)                      # Arduino reset saat port dibuka
    ser.write(b"0")
    cam = tc.StereoCamera()

    rows = []
    for i in range(args.n):
        ser.write(b"0")
        ser.flush()
        n0l, n0r = baseline(cam, calib)
        # jeda acak supaya LED menyala di fase frame yang berbeda-beda
        t_wait = time.perf_counter() + random.uniform(0.1, 0.4)
        while time.perf_counter() < t_wait:
            proses(cam, calib)

        t0 = time.perf_counter()
        ser.write(b"1")
        ser.flush()
        tl = tr = None
        while time.perf_counter() - t0 < args.timeout:
            fl, fr = proses(cam, calib)
            if fl is None:
                continue
            now = time.perf_counter()
            if tl is None and n_blob(fl) > n0l:
                tl = now
            if tr is None and n_blob(fr) > n0r:
                tr = now
            if tl is not None and tr is not None:
                break
        if tl is None or tr is None:
            print(f"  #{i+1:2d}: LED tidak terdeteksi (kiri {'ok' if tl else 'X'}, kanan {'ok' if tr else 'X'}) -> cek posisi LED / BRIGHT_V")
            continue
        lat = (max(tl, tr) - t0) * 1000.0
        rows.append((i + 1, (tl - t0) * 1000.0, (tr - t0) * 1000.0, lat))
        print(f"  #{i+1:2d}: kiri {rows[-1][1]:6.1f} ms | kanan {rows[-1][2]:6.1f} ms | 3D siap {lat:6.1f} ms")
        if show(fl, fr, f"#{i+1}: {lat:.0f} ms") in (ord("q"), 27):
            break

    ser.write(b"0")
    ser.close()
    cam.release()
    cv2.destroyAllWindows()

    if not rows:
        print("Tidak ada percobaan berhasil.")
        return
    os.makedirs("output", exist_ok=True)
    with open("output/latensi.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["percobaan", "kiri_ms", "kanan_ms", "latensi_3d_ms"])
        w.writerows([[r[0], f"{r[1]:.2f}", f"{r[2]:.2f}", f"{r[3]:.2f}"] for r in rows])

    L = np.array([r[3] for r in rows])
    selisih = np.array([r[1] - r[2] for r in rows])
    print("=" * 60)
    print(f"Percobaan berhasil : {len(L)}/{args.n}")
    print(f"Latensi end-to-end : rata2 {L.mean():.1f} ms, std {L.std():.1f}, min {L.min():.1f}, "
          f"maks {L.max():.1f}, p95 {np.percentile(L, 95):.1f} ms")
    print(f"Target             : SP6 <= 100 ms, budget B <= 50 ms "
          f"-> {'LULUS' if np.percentile(L, 95) <= 100 else 'BELUM'} (p95 vs SP6)")
    print(f"Beda kiri - kanan  : rata2 {selisih.mean():+.1f} ms, std {selisih.std():.1f} ms "
          f"(gambaran ketidaksinkronan kedua kamera)")
    print("Belum termasuk layar monitor (+10-30 ms).  Tersimpan: output/latensi.csv")


if __name__ == "__main__":
    main()
