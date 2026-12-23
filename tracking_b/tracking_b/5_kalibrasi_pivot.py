"""
5_kalibrasi_pivot.py
====================
Cari posisi UJUNG stylus relatif terhadap 3 LED (p_tip), tanpa mengukur
manual.

Caranya: taruh ujung stylus di sebuah cekungan kecil (lubang kerucut di
kayu/akrilik/balok uji), lalu putar-putar stylus ke segala arah sementara
ujungnya TIDAK bergeser dari cekungan. Semua pose itu harus menunjuk ke
satu titik yang sama -> diselesaikan dengan least squares:

    [R_i  -I] [p_tip; p_pivot] = -t_i

Cara pakai:
    python 5_kalibrasi_pivot.py
    -> SPASI mulai rekam, putar stylus 15-20 detik (miring kiri, kanan,
       depan, belakang, minimal ~30 derajat), SPASI lagi untuk selesai.

Target: RMS residual <= 1,0 mm (simulasi noise LED 0,15 mm memberi ~0,7 mm). Kalau > 1,5 mm: ujung bergeser dari
cekungan, stylus kurang kaku, atau sudut putarnya terlalu kecil.
"""

import os as _os
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))  # path relatif (output/, benda_uji.csv) dihitung dari folder paket

import argparse
from collections import Counter

import cv2
import numpy as np

import tracker_core as tc
from arsip import arsipkan
import geometri as g

MIN_FRAMES = 150


def alasan(out, nl, nr):
    """Kenapa frame ini bukan TRACKING (untuk diagnosis)."""
    if out["status"] == "TRACKING":
        return "TRACKING"
    if nl < 3 or nr < 3:
        return f"LED kurang (kiri {nl}, kanan {nr})"
    if out["dist_err"] is not None and out["dist_err"] > 0 and out["rms"] is None:
        return "jarak antar-LED beda dari model"
    return "rms Kabsch terlalu besar"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tol", type=float, default=3.0, help="toleransi beda jarak antar-LED vs model (mm)")
    args = ap.parse_args()

    calib = tc.load_calibration()
    data = dict(np.load(tc.STYLUS_FILE))
    tracker = g.buat_tracker(data["model"], calib=calib, tol_dist_mm=args.tol)
    print("Model jarak antar-LED (dari langkah 4): " +
          ", ".join(f"{k} {v:.1f} mm" for k, v in tracker.model_dist.items()))
    cam = tc.StereoCamera()
    Rs, ts = [], []
    recording = False
    sebab, errs = Counter(), []
    print("Taruh ujung stylus di cekungan. SPASI = mulai/selesai rekam, Q = batal.")

    while True:
        fl, fr, _, _ = cam.read()
        if fl is None:
            continue
        dl, _ = tc.detect_leds(fl, "L")
        dr, _ = tc.detect_leds(fr, "R")
        out = tracker.update(tc.triangulate_all(dl, dr, calib))
        nl, nr = sum(v is not None for v in dl.values()), sum(v is not None for v in dr.values())
        if recording:
            sebab[alasan(out, nl, nr)] += 1
            if out["dist_err"] is not None:
                errs.append(out["dist_err"])
            if out["status"] == "TRACKING":
                Rs.append(out["R"])
                ts.append(out["t"])

        txt = f"{out['status']}  rekam: {len(Rs)} frame" if recording else f"{out['status']}  SPASI = mulai"
        if len(Rs) > 10:
            txt += f"  sudut {g.sebaran_sudut_deg(Rs[::5]):.0f} deg"
        cv2.putText(fl, txt, (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        diag = f"LED kiri {nl}/3  kanan {nr}/3"
        if out["dist_err"] is not None:
            diag += f"  beda jarak vs model {out['dist_err']:.1f} mm (maks {args.tol:.0f})"
        cv2.putText(fl, diag, (30, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 200, 0) if out["status"] == "TRACKING" else (0, 0, 255), 2)
        tc.tampilkan("Kiri", tc.draw_detections(fl, dl, "KIRI"))
        tc.tampilkan("Kanan", tc.draw_detections(fr, dr, "KANAN"))
        k = cv2.waitKey(1) & 0xFF
        if k == ord(" "):
            if recording:
                break
            recording = True
        elif k in (ord("q"), 27):
            cam.release()
            cv2.destroyAllWindows()
            return

    cam.release()
    cv2.destroyAllWindows()

    if len(Rs) < MIN_FRAMES:
        total = sum(sebab.values())
        print(f"Frame valid cuma {len(Rs)} (< {MIN_FRAMES}) dari {total} frame terekam. Penyebab:")
        for k, v in sebab.most_common():
            print(f"  {v:5d} frame : {k}")
        if errs:
            print(f"  beda jarak antar-LED vs model: median {np.median(errs):.1f} mm, min {np.min(errs):.1f} mm")
        if total == 0:
            print("  -> tidak ada frame terekam: tekan SPASI sekali untuk mulai, putar 15-20 s, baru SPASI lagi.")
        elif sebab and sebab.most_common(1)[0][0].startswith("jarak"):
            print("  -> posisi LED berubah sejak langkah 4 (atau warna tertukar). Jalankan ulang")
            print("     4_ukur_model_stylus.py dengan susunan LED yang sekarang.")
        elif sebab and sebab.most_common(1)[0][0].startswith("LED kurang"):
            print("  -> LED hilang dari salah satu kamera. Cek dengan 0_cek_kamera.py --led,")
            print("     atau turunkan BRIGHT_V di config.py (mis. 150).")
        return

    spread = g.sebaran_sudut_deg(Rs)
    p_tip, p_pivot, rms, res = g.kalibrasi_pivot(Rs, ts)

    # buang frame outlier (mis. ujung sempat tergelincir), lalu hitung ulang sekali
    keep = res <= max(3.0 * np.median(res), 0.5)
    if keep.sum() < len(res):
        Rs2 = [R for R, k_ in zip(Rs, keep) if k_]
        ts2 = [t for t, k_ in zip(ts, keep) if k_]
        p_tip, p_pivot, rms, res = g.kalibrasi_pivot(Rs2, ts2)
        print(f"Outlier dibuang: {int((~keep).sum())} frame")

    print("=" * 60)
    print(f"Frame dipakai     : {len(res)}")
    print(f"Sebaran sudut     : {spread:.1f} derajat  (disarankan >= 30)")
    print(f"p_tip (frame LED) : {np.round(p_tip, 2)} mm  | panjang {np.linalg.norm(p_tip):.1f} mm dari pusat LED")
    print(f"p_pivot (kamera)  : {np.round(p_pivot, 2)} mm")
    print(f"RMS residual      : {rms:.3f} mm  (target <= 1.0)")
    print(f"Residual maks     : {res.max():.3f} mm")
    if spread < 30:
        print("PERINGATAN: sudut putar kecil, p_tip kurang akurat di arah sumbu stylus.")

    data.update(p_tip=p_tip, p_pivot=p_pivot, pivot_rms=rms, pivot_n=len(res), pivot_spread=spread)
    arsipkan(tc.STYLUS_FILE)
    np.savez(tc.STYLUS_FILE, **data)
    print(f"\nTersimpan ke {tc.STYLUS_FILE}. Lanjut: python 6_tracking_live.py")


if __name__ == "__main__":
    main()
