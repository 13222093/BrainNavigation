"""
uji_cincin.py
=============
Uji pelacak stylus cincin tanpa kamera: gambar dua kamera dibuat dari bentuk manik yang sebenarnya (bola terpotong,
tabung hitam, buram, derau, latar berwarna), lalu dilacak dengan stylus_cincin.py.

    python uji_cincin.py [jumlah pose] [jarak mm] [jarak antar kamera mm] [fokus px]
"""

import sys
import time

import cv2
import numpy as np

import stylus_cincin as s

W, H = 1280, 720
WARNA = {0: (30, 25, 235), 1: (25, 150, 235), 2: (70, 215, 40)}      # BGR merah, kuning (590 nm), hijau (525 nm)


def rig(baseline=200.0, f=1900.0, jarak=1000.0):
    """Dua kamera sedikit menghadap ke dalam, sama dengan bentuk stereo_calib.npz."""
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    th = np.arctan2(baseline, jarak)
    R = cv2.Rodrigues(np.array([0, th, 0.0]))[0]
    T = -R @ np.array([baseline, 0, 0.0])
    d = np.array([-0.05, 0.03, 0, 0, 0.0])
    return {"K_l": K, "dist_l": d, "K_r": K.copy(), "dist_r": d.copy(), "R": R, "T": T, "P1": K @ np.eye(3, 4), "P2": K @ np.c_[R, T]}


def _proyeksi(X, cal, k):
    rv = np.zeros(3) if k == 0 else cv2.Rodrigues(cal["R"])[0]
    t = np.zeros(3) if k == 0 else np.ravel(cal["T"])
    K, d = (cal["K_l"], cal["dist_l"]) if k == 0 else (cal["K_r"], cal["dist_r"])
    return cv2.projectPoints(np.asarray(X, float).reshape(-1, 1, 3), rv, t, K, d)[0].reshape(-1, 2)


def _titik_bola(n=9000):
    i = np.arange(n) + 0.5
    ph, th = np.arccos(1 - 2 * i / n), np.pi * (1 + 5 ** 0.5) * i
    return np.c_[np.cos(ph), np.sin(ph) * np.cos(th), np.sin(ph) * np.sin(th)]


BOLA = _titik_bola()
_cache = {}


def _permukaan(kerapatan):
    """Titik permukaan manik (terang) dan tabung hitam di kedua sisinya, dengan normal dan luas per titik."""
    if kerapatan not in _cache:
        P = BOLA * s.R_MANIK
        P = P[np.abs(P[:, 0]) <= s.H_MANIK]
        x = np.arange(s.H_MANIK + 0.2, 24, 0.35)
        f = np.linspace(0, 2 * np.pi, 110, endpoint=False)
        X, F = np.meshgrid(np.r_[-x, x], f)
        Q = np.c_[X.ravel(), s.R_TABUNG * np.cos(F.ravel()), s.R_TABUNG * np.sin(F.ravel())]
        _cache[kerapatan] = (P, P / s.R_MANIK, Q, Q * [0, 1, 1] / s.R_TABUNG)
    return _cache[kerapatan]


def gambar(cal, k, ujung, arah, rng, terang=0.7, tutup=(), latar=None, letak=s.LETAK, tutup_sebagian=None, kilau=None, putar=0.0):
    """Citra BGR kamera k. arah = arah tunjuk (ke ujung). tutup = nomor manik yang tidak terlihat.
    kilau = fungsi(titik di koordinat manik) -> terang relatif, untuk manik yang tidak rata; putar = putaran stylus (rad)."""
    img = np.full((H, W, 3), 12.0, np.float32) if latar is None else latar.astype(np.float32).copy()
    ekor = -np.asarray(arah, float)
    Rm = s._putar(np.array([1.0, 0, 0]), ekor) @ cv2.Rodrigues(np.array([putar, 0, 0.0]))[0]
    pusat = np.zeros(3) if k == 0 else -cal["R"].T @ np.ravel(cal["T"])
    f = cal["K_l"][0, 0]
    Pb, Nb, Pt, Nt = _permukaan(0)
    S = 4                                                    # tiap manik digambar di petak kecil 4x lebih rapat
    for q in range(3):
        if q in tutup:
            continue
        C = np.asarray(ujung) + ekor * letak[q]
        uv0 = _proyeksi(C, cal, k)[0]
        z = np.linalg.norm(C - pusat)
        r = int(np.ceil(f / z * 26)) + 6
        x0, y0 = int(uv0[0]) - r, int(uv0[1]) - r
        if x0 < 0 or y0 < 0 or x0 + 2 * r >= W or y0 + 2 * r >= H:
            continue
        n = 2 * r * S
        kedalaman, nyala = np.full((n, n), 1e9, np.float32), np.zeros((n, n), np.float32)
        ada = np.zeros((n, n), np.uint8)
        for P, N, L in ((Pt, Nt, np.zeros(len(Pt))), (Pb, Nb, np.ones(len(Pb)) if kilau is None else kilau(Pb))):
            X, Nn = C + P @ Rm.T, N @ Rm.T
            hadap = ((pusat - X) * Nn).sum(axis=1) > 0
            X, L = X[hadap], L[hadap].astype(np.float32)
            uv = _proyeksi(X, cal, k)
            iu, iv = np.floor((uv[:, 0] - x0) * S).astype(int), np.floor((uv[:, 1] - y0) * S).astype(int)
            d = np.linalg.norm(X - pusat, axis=1).astype(np.float32)
            j = 2                                             # tiap titik menutup kotak 5x5 subpiksel
            for du in range(-j, j + 1):
                for dv in range(-j, j + 1):
                    a, b = np.clip(iu + du, 0, n - 1), np.clip(iv + dv, 0, n - 1)
                    dekat = d < kedalaman[b, a] - 0.25
                    kedalaman[b[dekat], a[dekat]] = d[dekat]
                    nyala[b[dekat], a[dekat]] = L[dekat]
                    ada[b[dekat], a[dekat]] = 1
        if tutup_sebagian is not None and tutup_sebagian[0] == q:   # jari menutup sebagian manik (lebar bagian 0-1)
            t = int(n / 2 - (0.5 - tutup_sebagian[1]) * 2 * s.R_MANIK * f / z * S)
            nyala[:, :t], ada[:, :t] = 0, 1
        k_ = (S, S)
        L = cv2.resize(nyala, None, fx=1 / k_[0], fy=1 / k_[1], interpolation=cv2.INTER_AREA)[..., None]
        A = cv2.resize(ada.astype(np.float32), None, fx=1 / S, fy=1 / S, interpolation=cv2.INTER_AREA)[..., None]
        petak = img[y0:y0 + 2 * r, x0:x0 + 2 * r]
        petak[:] = petak * (1 - A) + 14 * (A - L) + L * np.array(WARNA[q], np.float32) * terang
    img = cv2.GaussianBlur(img, (0, 0), 0.9)
    img = np.clip(img + rng.normal(0, 2.5, img.shape), 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1], cv2.IMREAD_COLOR)      # kamera mengirim MJPG


def latar_ruang(rng):
    """Latar sulit: kain hijau dan biru, kulit, kertas putih, lampu putih."""
    img = np.full((H, W, 3), (18, 16, 15), np.float32)
    cv2.rectangle(img, (0, 430), (W, H), (52, 62, 22), -1)                                       # kain hijau tosca
    cv2.rectangle(img, (0, 0), (330, 260), (85, 48, 20), -1)                                     # baju biru
    cv2.ellipse(img, (820, 520), (150, 60), 20, 0, 360, (62, 78, 118), -1)                       # kulit
    cv2.rectangle(img, (980, 90), (1130, 210), (175, 178, 180), -1)                              # kertas
    cv2.circle(img, (450, 60), 14, (250, 252, 255), -1)                                          # lampu
    cv2.circle(img, (1210, 600), 9, (60, 60, 190), -1)                                           # benda merah kecil
    cv2.circle(img, (150, 560), 10, (50, 160, 70), -1)                                           # benda hijau kecil
    return cv2.GaussianBlur(img, (0, 0), 2)


def pose_acak(rng, jarak, miring_maks=70):
    """Ujung di sekitar pusat ruang kerja, ekor ke atas, miring sampai miring_maks derajat ke segala arah."""
    ujung = np.array([rng.uniform(-90, 90), rng.uniform(-10, 100), jarak + rng.uniform(-80, 80)])
    m, a = np.radians(miring_maks) * np.sqrt(rng.random()), rng.uniform(0, 2 * np.pi)
    ekor = np.array([np.sin(m) * np.cos(a), -np.cos(m), np.sin(m) * np.sin(a)])
    return ujung, -ekor


def jalankan(N=60, jarak=1000.0, baseline=200.0, f=1900.0, latar=True, terang=0.7, tutup=(), sebagian=None, benih=1, koreksi=True, kilau=None):
    cal = rig(baseline, f, jarak)
    rng = np.random.default_rng(benih)
    lt = latar_ruang(rng) if latar else None
    p = s.Pelacak(cal)
    if not koreksi:
        p.geser = lambda X, a, k: (np.zeros(3), 1e-9 + s.Pelacak.geser(p, X, a, k)[1])
    galat, duga, n_ok, ms, salah, dilihat = [], [], 0, [], 0, 0
    for _ in range(N):
        ujung, arah = pose_acak(rng, jarak)
        putar = rng.uniform(0, 2 * np.pi)
        fl, fr = (gambar(cal, k, ujung, arah, rng, terang, tutup, lt, tutup_sebagian=sebagian, kilau=kilau, putar=putar) for k in (0, 1))
        dilihat += 1
        t0 = time.perf_counter()
        A, B = s.kandidat(fl), s.kandidat(fr)
        p.lama = None
        pts = p.frame(A, B)
        ms.append((time.perf_counter() - t0) * 1000)
        if pts.pose is None:
            continue
        o = pts.pose
        e = float(np.linalg.norm(o["tip"] - ujung))
        if e > 25:
            salah += 1
            continue
        n_ok += 1
        galat.append(e)
        duga.append(o["duga_mm"])
    galat = np.array(galat) if galat else np.array([np.nan])
    return {"terlacak": n_ok / N, "salah": salah, "median": float(np.median(galat)), "p95": float(np.percentile(galat, 95)),
            "duga": float(np.median(duga)) if duga else None, "ms": float(np.median(ms))}


KASUS = {"latar gelap": dict(latar=False), "latar ruang operasi": {}, "tanpa koreksi kemiringan": dict(koreksi=False), "terang 45%": dict(terang=0.45),
         "terlalu terang": dict(terang=1.3), "hijau tertutup": dict(tutup=(2,)), "merah tertutup": dict(tutup=(0,)), "kuning tertutup": dict(tutup=(1,)),
         "merah tertutup 40%": dict(sebagian=(0, 0.4))}


def _satu(a):
    nama, N, jarak, b, f, o = a
    cv2.setNumThreads(1)
    return nama, jalankan(N, jarak, b, f, **o)


if __name__ == "__main__":
    from multiprocessing import Pool
    a = [float(v) for v in sys.argv[1:]]
    N, jarak, b, f = int(a[0]) if a else 24, a[1] if len(a) > 1 else 1000.0, a[2] if len(a) > 2 else 200.0, a[3] if len(a) > 3 else 1900.0
    with Pool(5) as kerja:
        for nama, r in kerja.imap(_satu, [(n, N, jarak, b, f, o) for n, o in KASUS.items()]):
            print(f"{nama:26s} terlacak {100 * r['terlacak']:4.0f}%  salah {r['salah']}  galat ujung median {r['median']:.2f}  p95 {r['p95']:.2f} mm  "
                  f"dugaan {r['duga'] or float('nan'):.2f}  proses {r['ms']:.1f} ms")
