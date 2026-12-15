"""
3_validate.py
=============
Tujuan: BUKTIKAN kalibrasi-nya akurat sebelum dipakai untuk LED.

Caranya: ambil satu pasang foto checkerboard (boleh dari folder capture),
triangulasi semua corner-nya jadi 3D, lalu ukur jarak antar corner
bersebelahan. Jaraknya HARUS mendekati SQUARE_SIZE_MM.

Kalau SQUARE_SIZE_MM = 25 mm dan hasil triangulasi keluar 25.0 +/- 0.5 mm,
berarti kalibrasi bagus dan satuan mm-nya benar. Kalau keluar 24mm atau
27mm, ada yang salah (square size salah ukur, atau kalibrasi jelek).

Cara pakai:
    python 3_validate.py
"""

import os as _os
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))  # path relatif (output/, benda_uji.csv) dihitung dari folder paket

import os
import glob
import cv2
import numpy as np
import config as cfg


def build_object_points():
    cols, rows = cfg.CHECKERBOARD_COLS, cfg.CHECKERBOARD_ROWS
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp *= cfg.SQUARE_SIZE_MM
    return objp


def triangulate(P1, P2, pts_l, pts_r):
    """pts shape (N,2) -> return (N,3) dalam mm."""
    pts_l = pts_l.reshape(-1, 2).T  # (2,N)
    pts_r = pts_r.reshape(-1, 2).T
    pts4d = cv2.triangulatePoints(P1, P2, pts_l, pts_r)  # (4,N)
    pts3d = (pts4d[:3] / pts4d[3]).T  # (N,3)
    return pts3d


def main():
    if not os.path.exists(cfg.OUTPUT_FILE):
        raise RuntimeError("File kalibrasi belum ada. Jalankan 2_calibrate.py dulu.")

    data = np.load(cfg.OUTPUT_FILE)
    K_l, dist_l = data["K_l"], data["dist_l"]
    K_r, dist_r = data["K_r"], data["dist_r"]
    P1, P2 = data["P1"], data["P2"]

    pattern_size = (cfg.CHECKERBOARD_COLS, cfg.CHECKERBOARD_ROWS)
    objp = build_object_points()

    pairs = list(zip(
        sorted(glob.glob(os.path.join(cfg.SAVE_DIR_LEFT, "*.png"))),
        sorted(glob.glob(os.path.join(cfg.SAVE_DIR_RIGHT, "*.png"))),
    ))
    if not pairs:
        raise RuntimeError("Tidak ada foto untuk divalidasi.")

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    cols, rows = pattern_size

    all_errors = []
    frames_used = 0

    print("=" * 60)
    print("VALIDASI: jarak antar corner harus mendekati", cfg.SQUARE_SIZE_MM, "mm")
    print("=" * 60)

    for path_l, path_r in pairs:
        img_l = cv2.imread(path_l)
        img_r = cv2.imread(path_r)
        gray_l = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)

        f_l, c_l = cv2.findChessboardCorners(gray_l, pattern_size, None)
        f_r, c_r = cv2.findChessboardCorners(gray_r, pattern_size, None)
        if not (f_l and f_r):
            continue

        c_l = cv2.cornerSubPix(gray_l, c_l, (11, 11), (-1, -1), criteria)
        c_r = cv2.cornerSubPix(gray_r, c_r, (11, 11), (-1, -1), criteria)

        # undistort -> normalized -> kembali ke pixel pakai K (P1/P2 sudah pakai K)
        und_l = cv2.undistortPoints(c_l, K_l, dist_l, P=K_l)
        und_r = cv2.undistortPoints(c_r, K_r, dist_r, P=K_r)

        pts3d = triangulate(P1, P2, und_l, und_r)  # (N,3)
        grid = pts3d.reshape(rows, cols, 3)

        # jarak antar corner bersebelahan arah horizontal
        horiz = np.linalg.norm(grid[:, 1:, :] - grid[:, :-1, :], axis=2).ravel()
        # arah vertikal
        vert = np.linalg.norm(grid[1:, :, :] - grid[:-1, :, :], axis=2).ravel()
        dists = np.concatenate([horiz, vert])

        all_errors.append(dists)
        frames_used += 1

    if frames_used == 0:
        raise RuntimeError("Tidak ada frame valid untuk validasi.")

    all_dists = np.concatenate(all_errors)
    mean_d = all_dists.mean()
    std_d = all_dists.std()
    err = all_dists - cfg.SQUARE_SIZE_MM

    print(f"Frame dipakai          : {frames_used}")
    print(f"Jarak terukur (rata2)  : {mean_d:.2f} mm")
    print(f"Standar deviasi        : {std_d:.2f} mm")
    print(f"Seharusnya             : {cfg.SQUARE_SIZE_MM:.2f} mm")
    print(f"Error rata2 (abs)      : {np.abs(err).mean():.2f} mm")
    print(f"Error maksimum         : {np.abs(err).max():.2f} mm")
    print("=" * 60)

    if np.abs(err).mean() < 1.0:
        print("BAGUS. Kalibrasi akurat (<1mm). Siap dipakai untuk tracking LED.")
    elif np.abs(err).mean() < 2.0:
        print("CUKUP. Akurasi 1-2mm, OK untuk PoC tapi bisa diperbaiki.")
    else:
        print("KURANG. Error >2mm. Cek: square size benar? kalibrasi ulang?")


if __name__ == "__main__":
    main()
