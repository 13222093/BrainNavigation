"""
10_uji_translasi.py
===================
Uji akurasi tracking TANPA ujung stylus (cukup marker breadboard 3 LED).

Ide: marker digeser sepanjang penggaris dengan langkah yang diketahui
(mis. tiap 50 mm). Di setiap posisi, titik pusat 3 LED diukur. Jarak
perpindahan terukur dibandingkan dengan jarak sebenarnya di penggaris.
Tidak butuh pivot, model stylus, atau DICOM; hanya kalibrasi stereo.

Persiapan:
    - Tempel penggaris/meteran di meja. Taruh penggaris lain atau buku
      sebagai "rel" supaya marker bisa digeser lurus tanpa berputar.
    - Marker harus tetap tegak dan menghadap kamera; yang berubah hanya posisinya.
    - Ulangi dua kali: geser ke SAMPING (sejajar kamera) dan geser MENDEKAT/MENJAUH
      kamera (menguji kedalaman, arah yang paling sulit untuk stereo).

Cara pakai:
    python 10_uji_translasi.py --langkah 50 --jumlah 5 --nama samping
    python 10_uji_translasi.py --langkah 50 --jumlah 5 --nama kedalaman
    python 10_uji_translasi.py --dari-file output/translasi_samping.csv --langkah 50
    -> di tiap posisi: diamkan marker, tekan SPASI. Q = selesai lebih awal.

Opsional: --jarak-led 50.8,41.9,57.5  (jarak merah-hijau, merah-biru,
hijau-biru hasil ukur jangka sorong) untuk membandingkan juga jarak antar-LED.

Target bagian B: error jarak RMS <= 1,0 mm.
"""

import os as _os
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))  # path relatif (output/, benda_uji.csv) dihitung dari folder paket

import argparse
import csv
import os
import cv2
import numpy as np

import geometri as g

N_AVG = 30


def ukur(jumlah, langkah, n_avg):
    import tracker_core as tc
    calib = tc.load_calibration()
    cam = tc.StereoCamera()
    hasil = []           # list dict: pusat, red, green, blue, sebaran
    buf, capturing = [], False

    while len(hasil) < jumlah:
        fl, fr, _, _ = cam.read()
        if fl is None:
            continue
        dl, _ = tc.detect_leds(fl, "L")
        dr, _ = tc.detect_leds(fr, "R")
        pts = tc.triangulate_all(dl, dr, calib)
        lengkap = all(pts[n] is not None for n in tc.LED_NAMES)

        if capturing and lengkap:
            buf.append(np.array([pts[n] for n in tc.LED_NAMES]))
            if len(buf) >= n_avg:
                B = np.array(buf)                 # (n, 3 LED, 3)
                pusat = B.mean(axis=1)            # (n, 3)
                m = pusat.mean(axis=0)
                s = float(np.sqrt(np.mean(np.sum((pusat - m) ** 2, axis=1))))
                led = B.mean(axis=0)
                hasil.append({"pusat": m, "led": led, "sebaran": s})
                print(f"  posisi {len(hasil)-1} ({(len(hasil)-1)*langkah:.0f} mm): pusat {np.round(m, 2)} | sebaran {s:.3f} mm")
                buf, capturing = [], False
                continue

        k = len(hasil)
        msg = (f"Posisi {k} ({k*langkah:.0f} mm): diamkan, tekan SPASI" if not capturing
               else f"Merekam {len(buf)}/{n_avg}")
        cv2.putText(fl, msg, (30, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.putText(fl, "3 LED OK" if lengkap else "LED kurang!", (30, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (0, 200, 0) if lengkap else (0, 0, 255), 2)
        tc.tampilkan("Kiri", tc.draw_detections(fl, dl, "KIRI"))
        tc.tampilkan("Kanan", tc.draw_detections(fr, dr, "KANAN"))
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            capturing, buf = True, []
        elif key in (ord("q"), 27):
            break

    cam.release()
    cv2.destroyAllWindows()
    return hasil


def simpan(hasil, path):
    os.makedirs("output", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["posisi", "x", "y", "z", "sebaran_mm",
                    "red_x", "red_y", "red_z", "green_x", "green_y", "green_z", "blue_x", "blue_y", "blue_z"])
        for i, h in enumerate(hasil):
            w.writerow([i, *[f"{v:.4f}" for v in h["pusat"]], f"{h['sebaran']:.4f}",
                        *[f"{v:.4f}" for v in h["led"].ravel()]])
    print(f"Tersimpan: {path}")


def load(path):
    hasil = []
    for r in csv.DictReader(open(path, newline="")):
        led = np.array([[float(r[f"{c}_{a}"]) for a in "xyz"] for c in ("red", "green", "blue")])
        hasil.append({"pusat": np.array([float(r["x"]), float(r["y"]), float(r["z"])]),
                      "led": led, "sebaran": float(r["sebaran_mm"])})
    return hasil


def evaluasi(hasil, langkah, jarak_led=None):
    if len(hasil) < 2:
        raise RuntimeError("Butuh minimal 2 posisi.")
    P = np.array([h["pusat"] for h in hasil])
    print("=" * 64)
    print(f"{'pasangan':>9} {'nominal':>9} {'terukur':>9} {'error':>8}")
    errs = []
    for i in range(len(P)):
        for j in range(i + 1, len(P)):
            nom = (j - i) * langkah
            ukr = float(np.linalg.norm(P[j] - P[i]))
            errs.append(ukr - nom)
            print(f"{f'{i}-{j}':>9} {nom:>9.1f} {ukr:>9.2f} {ukr - nom:>+8.2f}")
    errs = np.array(errs)

    # kelurusan: jarak tiap posisi ke garis terbaik (PCA)
    c = P.mean(axis=0)
    _, _, Vt = np.linalg.svd(P - c)
    d = Vt[0]
    lurus = np.linalg.norm((P - c) - np.outer((P - c) @ d, d), axis=1)

    print("-" * 64)
    print(f"Error jarak rata-rata (abs) : {np.mean(np.abs(errs)):.3f} mm")
    print(f"Error jarak RMS             : {np.sqrt(np.mean(errs**2)):.3f} mm   (target B <= 1,0 mm)")
    print(f"Error jarak maksimum        : {np.max(np.abs(errs)):.3f} mm")
    print(f"Bias skala                  : {np.mean(errs):+.3f} mm")
    print(f"Penyimpangan dari garis lurus (RMS): {np.sqrt(np.mean(lurus**2)):.3f} mm")
    print(f"Jitter saat diam (rata-rata): {np.mean([h['sebaran'] for h in hasil]):.3f} mm")
    print(f"Arah gerak di frame kamera  : {np.round(d, 2)}  (z besar = gerak ke arah kedalaman)")

    # jarak antar-LED: harus konstan (rigid) di semua posisi
    names = ("red", "green", "blue")
    pairs = [(0, 1, "merah-hijau"), (0, 2, "merah-biru"), (1, 2, "hijau-biru")]
    print("-" * 64)
    for k, (a, b, nama) in enumerate(pairs):
        ds = np.array([np.linalg.norm(h["led"][a] - h["led"][b]) for h in hasil])
        line = f"Jarak {nama:13s}: rata2 {ds.mean():.2f} mm, variasi antar-posisi (std) {ds.std():.3f} mm"
        if jarak_led:
            line += f", jangka sorong {jarak_led[k]:.2f} -> error {ds.mean() - jarak_led[k]:+.2f} mm"
        print(line)
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langkah", type=float, default=50.0, help="jarak antar posisi (mm)")
    ap.add_argument("--jumlah", type=int, default=5, help="jumlah posisi")
    ap.add_argument("--nama", default="samping", help="label uji, mis. samping / kedalaman")
    ap.add_argument("--n", type=int, default=N_AVG)
    ap.add_argument("--dari-file", default=None)
    ap.add_argument("--jarak-led", default=None, help="mis. 50.8,41.9,57.5 (merah-hijau,merah-biru,hijau-biru)")
    args = ap.parse_args()

    jarak_led = [float(x) for x in args.jarak_led.split(",")] if args.jarak_led else None
    if args.dari_file:
        hasil = load(args.dari_file)
    else:
        hasil = ukur(args.jumlah, args.langkah, args.n)
        simpan(hasil, f"output/translasi_{args.nama}.csv")
    evaluasi(hasil, args.langkah, jarak_led)


if __name__ == "__main__":
    main()
