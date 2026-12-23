"""
uji_led_hilang.py
=================
Uji led_hilang.py tanpa menyalakan kamera:   python uji_led_hilang.py

  1. Simulasi  : kalibrasi dan model stylus asli, derau piksel buatan. Ujung sebenarnya diketahui.
  2. Papan catur: foto kalibrasi dari dua kamera asli. Tiga sudut papan dipakai sebagai "LED" (merah 100 mm, hijau
     200 mm, kuning 125 mm dari ujung dan 25 mm ke samping, hampir sama dengan stylus T), sudut keempat sebagai ujung.
  3. Gerak terus: kuning tertutup 3 detik sambil stylus digerakkan, untuk melihat galatnya menumpuk atau tidak.
"""

import os as _os
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))

import glob
import os

import cv2
import numpy as np

import config as cfg
import geometri as g
import tracker_core as tc

DERAU = 0.3
NAMA = tc.LED_NAMES                       # red = merah, green = kuning, blue = hijau
KASUS = [("kuning tertutup di dua kamera", "green", (0, 1)), ("kuning tertutup di satu kamera", "green", None),
         ("hijau tertutup di satu kamera", "blue", None), ("merah tertutup di satu kamera", "red", None),
         ("hijau tertutup di dua kamera", "blue", (0, 1)), ("merah tertutup di dua kamera", "red", (0, 1))]


def piksel(X, calib, k):
    R, T = (np.eye(3), np.zeros(3)) if k == 0 else (calib["R"], np.asarray(calib["T"], float).ravel())
    return cv2.projectPoints(np.asarray(X, float).reshape(-1, 1, 3), cv2.Rodrigues(np.asarray(R, float))[0], T,
                             calib["K_l" if k == 0 else "K_r"], calib["dist_l" if k == 0 else "dist_r"])[0].reshape(-1, 2)


def pose_acak(rng, model, ujung):
    """LED menghadap kamera sampai miring 60 derajat, jarak 600-900 mm."""
    n = np.cross(model[1] - model[0], model[2] - model[0])
    n /= np.linalg.norm(n)
    n = -n if n @ (ujung - model[0]) > 0 else n
    while True:
        R = cv2.Rodrigues(rng.normal(size=3) * 2)[0]
        if (R @ n) @ [0, 0, -1] > 0.5:
            return R, np.array([rng.uniform(-90, 90), rng.uniform(-50, 50), rng.uniform(600, 900)])


def goyang(rng, R, t, ujung, derajat, mm):
    """Pose beberapa saat sebelumnya: diputar dan digeser sedikit."""
    w, s = rng.normal(size=3), rng.normal(size=3)
    Rg = cv2.Rodrigues(w / np.linalg.norm(w) * np.radians(derajat))[0]
    return Rg @ R, R @ ujung + t + s / np.linalg.norm(s) * mm - Rg @ R @ ujung


def det(uv):
    return {n: None if p is None else (float(p[0]), float(p[1]), 50.0) for n, p in zip(NAMA, uv)}


def jalankan(trk, dets, calib, lama, dt=0.02):
    """Satu frame setelah pose lama. Return hasil update()."""
    trk.pose_lama = (*lama, 0.0, 0.0)
    dl, dr = (dict(d) for d in dets)
    return trk.update(tc.triangulate_all(dl, dr, calib), dt, (dl, dr))


def baris(nama, galat, n):
    e = np.array(galat)
    ket = f"> 5 mm {100 * np.mean(e > 5):4.1f}%, galat median {np.median(e):5.2f}, p95 {np.percentile(e, 95):5.2f}, maks {e.max():5.2f} mm" if len(e) else "ujung tidak dikeluarkan"
    print(f"  {nama:44s} keluar {100 * len(e) / n:5.1f}%   {ket}")
    return e


def simulasi(calib, model, ujung, n=300, seed=1):
    rng, trk = np.random.default_rng(seed), g.StylusTracker(model, ujung, calib=calib)
    print(f"1. SIMULASI ({n} pose per baris, derau {DERAU} px, sejak pose terakhir berputar 0-8 derajat dan bergeser 0-15 mm)")
    H = {}
    for nama, led, kam in [("3 LED terlihat (cara biasa)", None, ())] + KASUS:
        e = []
        for _ in range(n):
            R, t = pose_acak(rng, model, ujung)
            uv = [piksel(model @ R.T + t, calib, k) + rng.normal(0, DERAU, (3, 2)) for k in (0, 1)]
            tutup = (rng.integers(2),) if kam is None else kam
            dets = [det([None if m == led and k in tutup else uv[k][i] for i, m in enumerate(NAMA)]) for k in (0, 1)]
            o = jalankan(trk, dets, calib, goyang(rng, R, t, ujung, rng.uniform(0, 8), rng.uniform(0, 15)))
            if o["status"] == "TRACKING":
                e.append(np.linalg.norm(o["tip"] - R @ ujung - t))
        H[nama] = baris(nama, e, n)
    # titik terang palsu (pantulan) menggantikan LED yang tertutup, warnanya sama
    for nama, led, dua in (("hijau tertutup 1 kamera + pantulan hijau", "blue", False), ("hijau tertutup 2 kamera + pantulan di 1", "blue", True),
                           ("kuning tertutup 2 kamera + pantulan di 1", "green", True)):
        e = []
        for _ in range(n):
            R, t = pose_acak(rng, model, ujung)
            uv = [piksel(model @ R.T + t, calib, k) + rng.normal(0, DERAU, (3, 2)) for k in (0, 1)]
            k0, i, q = rng.integers(2), NAMA.index(led), rng.uniform(0, 2 * np.pi)
            palsu = uv[k0][i] + rng.uniform(8, 150) * np.array([np.cos(q), np.sin(q)])
            uv = [[None if j == i and (dua or k == k0) else uv[k][j] for j in range(3)] for k in (0, 1)]
            uv[k0][i] = palsu
            o = jalankan(trk, [det(u) for u in uv], calib, goyang(rng, R, t, ujung, rng.uniform(0, 8), rng.uniform(0, 15)))
            if o["status"] == "TRACKING":
                e.append(np.linalg.norm(o["tip"] - R @ ujung - t))
        H[nama] = baris(nama, e, n)
    return H


def papan(calib, seed=2, ulang=6):
    pola = (cfg.CHECKERBOARD_COLS, cfg.CHECKERBOARD_ROWS)
    kotak, H, n_foto = cfg.SQUARE_SIZE_MM, {}, 0
    ident = lambda c, r: r * pola[0] + c                                                                     # noqa: E731
    rng, bidang = np.random.default_rng(seed), []
    for a in sorted(glob.glob(os.path.join(cfg.SAVE_DIR_LEFT, "*"))):
        b = os.path.join(cfg.SAVE_DIR_RIGHT, os.path.basename(a).replace("left", "right"))
        C = []
        for f in (a, b):
            im = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
            ok, c = (False, None) if im is None else cv2.findChessboardCorners(im, pola)
            if ok:
                C.append(cv2.cornerSubPix(im, c, (5, 5), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3)).reshape(-1, 2))
        if len(C) == 2:
            X = np.array([tc.triangulate_point(*p, *q, calib) for p, q in zip(*C)])
            d = np.linalg.norm(X[ident(8, 0)] - X[ident(0, 0)])
            if abs(d - 8 * kotak) < 3:                                    # urutan sudut kiri dan kanan sama
                bidang.append((C, X))
    print(f"2. PAPAN CATUR ({len(bidang)} pasang foto asli, jarak {min(X[:, 2].min() for _, X in bidang):.0f}-{max(X[:, 2].max() for _, X in bidang):.0f} mm)")
    letak = lambda c, r: np.array([c * kotak, r * kotak, 0.0])                                               # noqa: E731
    for nama, led, kam in [("3 LED terlihat (cara biasa)", None, ())] + KASUS:
        e, n = [], 0
        for C, X in bidang:
            for _ in range(ulang):
                r0, arah, sisi = rng.integers(1, 5), rng.integers(2), rng.choice([-1, 1])
                c = lambda x: x if arah == 0 else 8 - x                                                      # noqa: E731
                S = [(c(4), r0), (c(5), r0 + sisi), (c(8), r0)]                                              # merah, kuning, hijau
                M, U = np.array([letak(*s) for s in S]), letak(c(0), r0)
                pusat = M.mean(axis=0)
                M, U = M - pusat, U - pusat
                trk = g.StylusTracker(M, U, calib=calib)
                idx = [ident(*s) for s in S]
                asli = X[ident(c(0), r0)]
                R, t, _, _ = g.kabsch(np.array([letak(i % 9, i // 9) for i in range(54)]) - pusat, X)
                tutup = (rng.integers(2),) if kam is None else kam
                dets = [det([None if m == led and k in tutup else C[k][i] + rng.normal(0, DERAU, 2) for i, m in zip(idx, NAMA)]) for k in (0, 1)]
                o = jalankan(trk, dets, calib, goyang(rng, R, t, U, rng.uniform(0, 8), rng.uniform(0, 15)))
                n += 1
                if o["status"] == "TRACKING":
                    e.append(np.linalg.norm(o["tip"] - asli))
        H[nama] = baris(nama, e, n)
    return H


def gerak(calib, model, ujung, seed=3, ulang=20):
    print(f"3. GERAK TERUS, kuning tertutup 3 detik di dua kamera ({ulang} lintasan, 60 frame/s)")
    rng, E = np.random.default_rng(seed), []
    for _ in range(ulang):
        trk = g.StylusTracker(model, ujung, calib=calib)
        R0, t0 = pose_acak(rng, model, ujung)
        f, a, b = rng.uniform(0.2, 0.7, 3), rng.uniform(5, 20, 3), rng.uniform(10, 40, 3)
        for i in range(200):
            s = np.sin(2 * np.pi * f * i / 60)
            R = cv2.Rodrigues(np.radians(a * s))[0] @ R0
            t = R0 @ ujung + t0 + b * s - R @ ujung
            uv = [piksel(model @ R.T + t, calib, k) + rng.normal(0, DERAU, (3, 2)) for k in (0, 1)]
            dl, dr = (det([None if j == 1 and i >= 20 else u[j] for j in range(3)]) for u in uv)
            o = trk.update(tc.triangulate_all(dl, dr, calib), i / 60, (dl, dr))
            if i >= 20:
                E.append((i, np.linalg.norm(o["tip"] - R @ ujung - t) if o["status"] == "TRACKING" else np.nan))
    E = np.array(E)
    for a, b in ((20, 80), (80, 140), (140, 200)):
        v = E[(E[:, 0] >= a) & (E[:, 0] < b), 1]
        print(f"  detik ke-{(a - 20) // 60 + 1}: keluar {100 * np.mean(np.isfinite(v)):5.1f}%   galat median {np.nanmedian(v):.2f}, p95 {np.nanpercentile(v, 95):.2f} mm")
    return E


if __name__ == "__main__":
    kal, st = tc.load_calibration(), np.load(cfg.STYLUS_FILE)
    if "p_tip" not in st:
        raise SystemExit("Model stylus belum punya letak ujung: jalankan 5_kalibrasi_pivot.py dulu.")
    simulasi(kal, st["model"], st["p_tip"])
    if glob.glob(os.path.join(cfg.SAVE_DIR_LEFT, "*")):
        papan(kal)
    gerak(kal, st["model"], st["p_tip"])
