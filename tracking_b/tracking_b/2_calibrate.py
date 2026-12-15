"""
2_calibrate.py
==============
Tujuan: dari foto-foto hasil 1_capture.py, hitung:
    - intrinsics tiap kamera (focal length, principal point, distorsi)
    - extrinsics antar kamera (R, T = hubungan kamera kiri ke kanan)
dan simpan semua ke output/stereo_calib.npz

Cara pakai:
    python 2_calibrate.py

Output yang penting dibaca:
    - RMS reprojection error tiap kamera  -> target < 0.5 px (terbaik selama ini ~0.3)
    - RMS stereo reprojection error       -> target < 1.0 px (terbaik selama ini ~0.4)
    - Baseline                            -> harus mendekati jarak kamera di rig (~150 mm)
    Kalau angkanya jauh di atas itu, kalibrasi jelek: ambil ulang foto
    dengan variasi lebih banyak, atau buang foto yang corner-nya salah.
"""

import os as _os
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))  # path relatif (output/, benda_uji.csv) dihitung dari folder paket

import os
import glob
import cv2
import numpy as np
import config as cfg
from arsip import arsipkan


def build_object_points():
    """Koordinat 3D corner checkerboard di dunia (Z=0, satuan mm)."""
    cols, rows = cfg.CHECKERBOARD_COLS, cfg.CHECKERBOARD_ROWS
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp *= cfg.SQUARE_SIZE_MM
    return objp


def load_pairs():
    left = sorted(glob.glob(os.path.join(cfg.SAVE_DIR_LEFT, "*.png")))
    right = sorted(glob.glob(os.path.join(cfg.SAVE_DIR_RIGHT, "*.png")))
    if len(left) != len(right):
        raise RuntimeError(f"Jumlah foto kiri ({len(left)}) != kanan ({len(right)})")
    if len(left) == 0:
        raise RuntimeError("Tidak ada foto. Jalankan 1_capture.py dulu.")
    return list(zip(left, right))


def detect_all(pairs, pattern_size, objp):
    """Deteksi corner di semua pasangan. Buang pasangan yang gagal."""
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    objpoints = []        # 3D points
    imgpoints_l = []      # 2D points kamera kiri
    imgpoints_r = []      # 2D points kamera kanan
    img_shape = None
    used, skipped = 0, 0

    for path_l, path_r in pairs:
        img_l = cv2.imread(path_l)
        img_r = cv2.imread(path_r)
        gray_l = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)
        img_shape = gray_l.shape[::-1]  # (width, height)

        found_l, c_l = cv2.findChessboardCorners(gray_l, pattern_size, None)
        found_r, c_r = cv2.findChessboardCorners(gray_r, pattern_size, None)

        if found_l and found_r:
            c_l = cv2.cornerSubPix(gray_l, c_l, (11, 11), (-1, -1), criteria)
            c_r = cv2.cornerSubPix(gray_r, c_r, (11, 11), (-1, -1), criteria)
            objpoints.append(objp)
            imgpoints_l.append(c_l)
            imgpoints_r.append(c_r)
            used += 1
            print(f"  OK   {os.path.basename(path_l)}")
        else:
            skipped += 1
            print(f"  SKIP {os.path.basename(path_l)} (corner tidak terdeteksi)")

    print(f"\nDipakai: {used} pasang | Dibuang: {skipped} pasang")
    if used < 10:
        raise RuntimeError("Terlalu sedikit pasangan valid (<10). Ambil ulang foto.")
    return objpoints, imgpoints_l, imgpoints_r, img_shape


def main():
    pattern_size = (cfg.CHECKERBOARD_COLS, cfg.CHECKERBOARD_ROWS)
    objp = build_object_points()
    pairs = load_pairs()

    print("=" * 60)
    print("DETEKSI CORNER")
    print("=" * 60)
    objpoints, imgp_l, imgp_r, img_shape = detect_all(pairs, pattern_size, objp)

    # --- Kalibrasi intrinsik tiap kamera ---
    print("\n" + "=" * 60)
    print("KALIBRASI INTRINSIK")
    print("=" * 60)
    rms_l, K_l, dist_l, _, _ = cv2.calibrateCamera(
        objpoints, imgp_l, img_shape, None, None)
    rms_r, K_r, dist_r, _, _ = cv2.calibrateCamera(
        objpoints, imgp_r, img_shape, None, None)
    print(f"Kamera KIRI  RMS reprojection error: {rms_l:.4f} px  (target < 0.5)")
    print(f"Kamera KANAN RMS reprojection error: {rms_r:.4f} px  (target < 0.5)")

    # --- Stereo calibration (cari R, T antar kamera) ---
    print("\n" + "=" * 60)
    print("STEREO CALIBRATION")
    print("=" * 60)
    flags = cv2.CALIB_FIX_INTRINSIC  # pakai intrinsik yang sudah dihitung di atas
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)
    rms_stereo, K_l, dist_l, K_r, dist_r, R, T, E, F = cv2.stereoCalibrate(
        objpoints, imgp_l, imgp_r,
        K_l, dist_l, K_r, dist_r, img_shape,
        criteria=criteria, flags=flags)
    print(f"Stereo RMS reprojection error: {rms_stereo:.4f} px  (target < 1.0)")
    print(f"Baseline (jarak antar kamera): {np.linalg.norm(T):.1f} mm")

    # --- Matriks proyeksi untuk triangulasi ---
    # Kamera kiri = origin dunia.
    P1 = K_l @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = K_r @ np.hstack([R, T])

    # --- Simpan semua ---
    os.makedirs(os.path.dirname(cfg.OUTPUT_FILE), exist_ok=True)
    arsipkan(cfg.OUTPUT_FILE)
    np.savez(
        cfg.OUTPUT_FILE,
        K_l=K_l, dist_l=dist_l,
        K_r=K_r, dist_r=dist_r,
        R=R, T=T, E=E, F=F,
        P1=P1, P2=P2,
        img_shape=np.array(img_shape),
        square_size_mm=cfg.SQUARE_SIZE_MM,
        rms_left=rms_l, rms_right=rms_r, rms_stereo=rms_stereo,
    )
    print("\n" + "=" * 60)
    print(f"TERSIMPAN: {cfg.OUTPUT_FILE}")
    print("=" * 60)

    if rms_stereo > 1.0:
        print("\nPERINGATAN: stereo RMS > 1.0 px. Kalibrasi kurang bagus.")
        print("Saran: ambil ulang foto dgn variasi lebih banyak, atau hapus")
        print("foto yang corner-nya salah deteksi, lalu jalankan ulang.")
    else:
        print("\nKualitas kalibrasi OK. Lanjut ke 3_validate.py untuk cek akurasi.")


if __name__ == "__main__":
    main()
