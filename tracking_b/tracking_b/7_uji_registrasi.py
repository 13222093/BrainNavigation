"""
7_uji_registrasi.py
===================
Uji registrasi titik + TRE pada BENDA KAKU (pengganti phantom sementara).

Ide: koordinat titik-titik di benda uji sudah diketahui dari CAD (file CSV).
Itu berperan sebagai "ruang gambar" (nanti diganti koordinat DICOM).
Stylus menyentuh setiap titik -> posisi ujung terukur di ruang kamera.
    - Sebagian titik dipakai sebagai FIDUCIAL untuk menghitung transformasi
      kamera -> benda (Kabsch/SVD, Arun 1987).
    - Titik sisanya jadi TARGET: TRE = jarak antara posisi terukur yang sudah
      ditransformasi dan posisi sebenarnya di CAD.

Cara pakai:
    python 7_uji_registrasi.py                         # ukur semua titik di benda_uji.csv
    python 7_uji_registrasi.py --fiducial 1,2,7,6      # pilih fiducial (default di bawah)
    python 7_uji_registrasi.py --dari-file output/registrasi_ukur.csv --fiducial 1,3,8,5
        -> hitung ulang dari hasil ukur tersimpan (tanpa kamera), coba kombinasi fiducial lain

Saat mengukur: taruh ujung stylus di titik yang diminta, tahan DIAM, tekan SPASI.
S = lewati titik, Q = selesai lebih awal.
"""

import os as _os
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))  # path relatif (output/, benda_uji.csv) dihitung dari folder paket

import argparse
import csv
import os
import cv2
import numpy as np

import geometri as g

DEFAULT_FID = [1, 2, 7, 6]   # tidak sebidang pada balok_uji.scad
N_AVG = 30


def load_benda(path):
    pts = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            pts[int(row["id"])] = np.array([float(row["x"]), float(row["y"]), float(row["z"])])
    return pts


def ukur(benda, n_avg):
    import tracker_core as tc
    calib = tc.load_calibration()
    data = np.load(tc.STYLUS_FILE)
    tracker = g.buat_tracker(data["model"], data["p_tip"], calib)
    cam = tc.StereoCamera()
    hasil = {}
    ids = list(benda.keys())
    i, buf, capturing = 0, [], False

    while i < len(ids):
        fl, fr, t, _ = cam.read()
        if fl is None:
            continue
        dl, _ = tc.detect_leds(fl, "L")
        dr, _ = tc.detect_leds(fr, "R")
        out = tracker.update(tc.triangulate_all(dl, dr, calib), t)
        if capturing and out["status"] == "TRACKING":
            buf.append(out["tip"])
            if len(buf) >= n_avg:
                B = np.array(buf)
                hasil[ids[i]] = (B.mean(axis=0), float(np.sqrt(np.mean(np.sum((B - B.mean(0)) ** 2, axis=1)))))
                print(f"  titik {ids[i]}: {np.round(hasil[ids[i]][0], 2)} mm (sebaran {hasil[ids[i]][1]:.2f} mm)")
                i, buf, capturing = i + 1, [], False
                continue

        msg = f"Titik {ids[i]}: sentuh & tahan, SPASI" if not capturing else f"Merekam {len(buf)}/{n_avg}"
        cv2.putText(fl, msg, (30, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.putText(fl, out["status"], (30, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (0, 200, 0) if out["status"] == "TRACKING" else (0, 0, 255), 2)
        tc.tampilkan("Kiri", tc.draw_detections(fl, dl, "KIRI"))
        tc.tampilkan("Kanan", tc.draw_detections(fr, dr, "KANAN"))
        k = cv2.waitKey(1) & 0xFF
        if k == ord(" "):
            capturing, buf = True, []
        elif k == ord("s"):
            print(f"  titik {ids[i]}: dilewati")
            i, buf, capturing = i + 1, [], False
        elif k in (ord("q"), 27):
            break

    cam.release()
    cv2.destroyAllWindows()
    os.makedirs("output", exist_ok=True)
    with open("output/registrasi_ukur.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "x", "y", "z", "sebaran_mm"])
        for pid, (p, s) in hasil.items():
            w.writerow([pid, *[f"{v:.4f}" for v in p], f"{s:.4f}"])
    print("Hasil ukur tersimpan: output/registrasi_ukur.csv")
    return {pid: p for pid, (p, _) in hasil.items()}


def load_ukur(path):
    return {int(r["id"]): np.array([float(r["x"]), float(r["y"]), float(r["z"])])
            for r in csv.DictReader(open(path, newline=""))}


def evaluasi(benda, ukur_cam, fid):
    fid = [f for f in fid if f in ukur_cam]
    if len(fid) < 3:
        raise RuntimeError("Butuh minimal 3 fiducial yang terukur (disarankan 4+, tidak sebidang).")
    A = np.array([ukur_cam[f] for f in fid])      # ruang kamera
    B = np.array([benda[f] for f in fid])         # ruang benda (CAD / "DICOM")
    R, t, fre, res_fid = g.kabsch(A, B)

    print("=" * 60)
    print(f"Fiducial: {fid}")
    for f, r in zip(fid, res_fid):
        print(f"  fiducial {f}: residual {r:.3f} mm")
    print(f"FRE (RMS fiducial) : {fre:.3f} mm")

    rows = []
    for pid, p in ukur_cam.items():
        if pid in fid:
            continue
        err = g.apply(R, t, p) - benda[pid]
        rows.append((pid, float(np.linalg.norm(err)), err))
    if rows:
        tre = np.array([r[1] for r in rows])
        print("-" * 60)
        for pid, e, v in rows:
            print(f"  target {pid}: TRE {e:.3f} mm  (dx {v[0]:+.2f}, dy {v[1]:+.2f}, dz {v[2]:+.2f})")
        print(f"TRE rata-rata      : {tre.mean():.3f} mm")
        print(f"TRE RMS            : {np.sqrt(np.mean(tre**2)):.3f} mm")
        print(f"TRE maksimum       : {tre.max():.3f} mm   (spesifikasi SP1: <= 2,0 mm)")
    else:
        print("Tidak ada titik target (semua titik dipakai sebagai fiducial).")

    with open("output/registrasi_hasil.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "peran", "error_mm"])
        for pid, r in zip(fid, res_fid):
            w.writerow([pid, "fiducial", f"{r:.4f}"])
        for pid, e, _ in rows:
            w.writerow([pid, "target", f"{e:.4f}"])
    print("Tersimpan: output/registrasi_hasil.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benda", default="benda_uji.csv")
    ap.add_argument("--fiducial", default=",".join(map(str, DEFAULT_FID)))
    ap.add_argument("--dari-file", default=None)
    ap.add_argument("--n", type=int, default=N_AVG)
    args = ap.parse_args()

    benda = load_benda(args.benda)
    fid = [int(x) for x in args.fiducial.split(",")]
    ukur_cam = load_ukur(args.dari_file) if args.dari_file else ukur(benda, args.n)
    os.makedirs("output", exist_ok=True)
    evaluasi(benda, ukur_cam, fid)


if __name__ == "__main__":
    main()
