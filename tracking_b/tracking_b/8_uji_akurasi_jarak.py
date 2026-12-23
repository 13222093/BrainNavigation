"""
8_uji_akurasi_jarak.py
======================
Uji AKURASI TRACKING bagian B, tanpa registrasi dan tanpa DICOM.

Ide: jarak antara dua titik tidak bergantung pada sistem koordinat.
Ujung stylus menyentuh beberapa titik yang jaraknya diketahui pasti,
lalu SEMUA pasangan jarak terukur dibandingkan dengan jarak sebenarnya.
Error ini murni error tracking (kamera + kalibrasi + pose + pivot).

Benda uji (pilih salah satu):
    --checkerboard        : papan kalibrasi yang sudah ada (paling cepat).
                            Titik = 4 pojok + 1 tengah dari inner corner 9x6.
                            Ujung stylus ditempatkan TEPAT di persilangan kotak.
                            (Bidang datar: arah kedalaman kurang teruji.)
    --benda benda_uji.csv : balok uji 3D print / benda lain dengan koordinat CAD.

Cara pakai:
    python 8_uji_akurasi_jarak.py --checkerboard
    python 8_uji_akurasi_jarak.py --benda benda_uji.csv --ulang 3
    python 8_uji_akurasi_jarak.py --checkerboard --dari-file output/akurasi_ukur.csv

--ulang N : setiap titik disentuh N kali (urutan diputar), supaya ada data
            repeatability. Disarankan 3.
Saat mengukur: taruh ujung di titik yang diminta, tahan DIAM, tekan SPASI.
S = lewati, Q = selesai lebih awal.

Target bagian B: RMS error jarak <= 1,0 mm (budget dari SP1, TRE sistem <= 2,0 mm).
"""

import os as _os
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))  # path relatif (output/, benda_uji.csv) dihitung dari folder paket

import argparse
import csv
import itertools
import os
import cv2
import numpy as np

import geometri as g

N_AVG = 30
import config as cfg
SQUARE_MM = cfg.SQUARE_SIZE_MM                              # dari config.py
CB_COLS, CB_ROWS = cfg.CHECKERBOARD_COLS, cfg.CHECKERBOARD_ROWS   # inner corner


def titik_checkerboard(square=SQUARE_MM):
    c, r = CB_COLS - 1, CB_ROWS - 1
    idx = {1: (0, 0), 2: (c, 0), 3: (c, r), 4: (0, r), 5: (c // 2, r // 2)}
    return {k: np.array([i * square, j * square, 0.0]) for k, (i, j) in idx.items()}


def load_benda(path):
    return {int(r["id"]): np.array([float(r["x"]), float(r["y"]), float(r["z"])])
            for r in csv.DictReader(open(path, newline=""))}


def ukur(truth, n_avg, ulang):
    import tracker_core as tc
    calib = tc.load_calibration()
    data = np.load(tc.STYLUS_FILE)
    if "p_tip" not in data:
        raise RuntimeError("p_tip belum ada. Jalankan 5_kalibrasi_pivot.py dulu.")
    tracker = g.buat_tracker(data["model"], data["p_tip"], calib)
    cam = tc.StereoCamera()

    ids = list(truth.keys())
    urutan = [(rep, ids[(i + rep) % len(ids)]) for rep in range(ulang) for i in range(len(ids))]
    hasil = []           # (rep, id, x, y, z, sebaran)
    k, buf, capturing = 0, [], False

    while k < len(urutan):
        fl, fr, t, _ = cam.read()
        if fl is None:
            continue
        dl, _ = tc.detect_leds(fl, "L")
        dr, _ = tc.detect_leds(fr, "R")
        out = tracker.update(tc.triangulate_all(dl, dr, calib), t)
        rep, pid = urutan[k]
        if capturing and out["status"] == "TRACKING":
            buf.append(out["tip"])
            if len(buf) >= n_avg:
                B = np.array(buf)
                m = B.mean(axis=0)
                s = float(np.sqrt(np.mean(np.sum((B - m) ** 2, axis=1))))
                hasil.append((rep, pid, *m, s))
                print(f"  [{k+1}/{len(urutan)}] titik {pid}: {np.round(m, 2)} mm (sebaran {s:.2f} mm)")
                k, buf, capturing = k + 1, [], False
                continue

        msg = f"[{k+1}/{len(urutan)}] Titik {pid}: sentuh & tahan, SPASI" if not capturing else f"Merekam {len(buf)}/{n_avg}"
        cv2.putText(fl, msg, (30, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.putText(fl, out["status"], (30, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (0, 200, 0) if out["status"] == "TRACKING" else (0, 0, 255), 2)
        tc.tampilkan("Kiri", tc.draw_detections(fl, dl, "KIRI"))
        tc.tampilkan("Kanan", tc.draw_detections(fr, dr, "KANAN"))
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            capturing, buf = True, []
        elif key == ord("s"):
            k, buf, capturing = k + 1, [], False
        elif key in (ord("q"), 27):
            break

    cam.release()
    cv2.destroyAllWindows()
    os.makedirs("output", exist_ok=True)
    with open("output/akurasi_ukur.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ulang", "id", "x", "y", "z", "sebaran_mm"])
        for row in hasil:
            w.writerow([row[0], row[1], *[f"{v:.4f}" for v in row[2:]]])
    print("Hasil ukur tersimpan: output/akurasi_ukur.csv")
    return hasil


def load_ukur(path):
    return [(int(r["ulang"]), int(r["id"]), float(r["x"]), float(r["y"]), float(r["z"]), float(r["sebaran_mm"]))
            for r in csv.DictReader(open(path, newline=""))]


def evaluasi(truth, hasil):
    # kelompokkan per ulangan; jarak hanya dibandingkan di dalam ulangan yang sama
    per_rep = {}
    for rep, pid, x, y, z, s in hasil:
        per_rep.setdefault(rep, {})[pid] = np.array([x, y, z])

    rows, errs = [], []
    for rep, pts in sorted(per_rep.items()):
        for a, b in itertools.combinations(sorted(pts), 2):
            d_ukur = float(np.linalg.norm(pts[a] - pts[b]))
            d_true = float(np.linalg.norm(truth[a] - truth[b]))
            e = d_ukur - d_true
            rows.append((rep, a, b, d_true, d_ukur, e))
            errs.append(e)
    if not errs:
        raise RuntimeError("Belum ada pasangan titik yang terukur.")
    errs = np.array(errs)

    print("=" * 64)
    print(f"{'ulang':>5} {'pasangan':>9} {'jarak asli':>11} {'terukur':>9} {'error':>8}")
    for rep, a, b, dt, du, e in rows:
        print(f"{rep:>5} {f'{a}-{b}':>9} {dt:>10.2f} {du:>9.2f} {e:>+8.2f}")
    print("-" * 64)
    print(f"Jumlah pasangan        : {len(errs)}")
    print(f"Error jarak rata-rata  : {np.mean(np.abs(errs)):.3f} mm")
    print(f"Error jarak RMS        : {np.sqrt(np.mean(errs**2)):.3f} mm   (target B <= 1,0 mm)")
    print(f"Error jarak maksimum   : {np.max(np.abs(errs)):.3f} mm")
    print(f"Bias (rata-rata bertanda): {np.mean(errs):+.3f} mm  (bias besar = skala/square size salah)")

    # repeatability: posisi titik yang sama antar-ulangan, setelah disejajarkan (Kabsch)
    if len(per_rep) > 1:
        reps = sorted(per_rep)
        ref = per_rep[reps[0]]
        dev = []
        for rep in reps[1:]:
            common = sorted(set(ref) & set(per_rep[rep]))
            if len(common) >= 3:
                R, t, _, res = g.kabsch(np.array([per_rep[rep][c] for c in common]),
                                        np.array([ref[c] for c in common]))
                dev.extend(res)
        if dev:
            print(f"Repeatability antar-ulangan (RMS): {np.sqrt(np.mean(np.square(dev))):.3f} mm")
    sebaran = [h[5] for h in hasil]
    print(f"Jitter saat menahan titik (rata-rata): {np.mean(sebaran):.3f} mm")

    with open("output/akurasi_hasil.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ulang", "a", "b", "jarak_asli_mm", "jarak_ukur_mm", "error_mm"])
        for r in rows:
            w.writerow([r[0], r[1], r[2], *[f"{v:.4f}" for v in r[3:]]])
    print("Tersimpan: output/akurasi_hasil.csv")
    return errs


def main():
    ap = argparse.ArgumentParser()
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--checkerboard", action="store_true")
    grp.add_argument("--benda", default=None)
    ap.add_argument("--square", type=float, default=SQUARE_MM)
    ap.add_argument("--ulang", type=int, default=3)
    ap.add_argument("--n", type=int, default=N_AVG)
    ap.add_argument("--dari-file", default=None)
    args = ap.parse_args()

    truth = titik_checkerboard(args.square) if args.checkerboard else load_benda(args.benda)
    if args.checkerboard:
        print("Titik checkerboard (inner corner, mm):")
        for k, v in truth.items():
            print(f"  {k}: {v[:2]}")
    os.makedirs("output", exist_ok=True)
    hasil = load_ukur(args.dari_file) if args.dari_file else ukur(truth, args.n, args.ulang)
    evaluasi(truth, hasil)


if __name__ == "__main__":
    main()
