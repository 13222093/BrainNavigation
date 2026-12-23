"""
kalibrasi_inti.py
=================
Mesin kalibrasi kamera stereo dan stylus, tanpa jendela dan tanpa membuka kamera.
Dipakai halaman Kalibrasi di DwiNOS; bisa juga dipanggil dari script.

    SesiKalibrasi       diberi gambar kiri dan kanan terus-menerus: mencari papan, menunggu diam,
                        memotret sendiri, memberi saran pose, dan berhenti sendiri kalau sudah teliti
    kalibrasi_penuh()   lensa (K, distorsi) dan posisi antar kamera (R, T) dihitung semua
    kalibrasi_cepat()   lensa memakai kalibrasi lama, hanya R dan T yang dihitung
    kalibrasi_ayun()    R dan T dari stylus yang diayun, tanpa papan (jarak antar-LED diketahui)
    ukur_model()        bentuk LED stylus dari banyak frame   (cara 4_ukur_model_stylus.py)
    hitung_pivot()      posisi ujung stylus                   (cara 5_kalibrasi_pivot.py)
    simpan_kalibrasi()  .npz dengan isi yang sama seperti 2_calibrate.py, versi lama diarsipkan

Cara hitung papan: semua sudut papan di kedua kamera dicocokkan sekaligus (bundle adjustment,
Levenberg-Marquardt). Yang dicari 9 angka lensa per kamera, R, T, dan pose papan di tiap foto.
Pose papan dieliminasi (Schur), jadi hitungannya cepat, dan matriks yang sama dipakai untuk
memperkirakan ketelitian 3D (lihat perkiraan_galat).
Ambang dan pilihan model berasal dari diagnosis/uji_jumlah_foto.py (foto asli).
"""

import os

import cv2
import numpy as np

import config as cfg
import geometri as g
from arsip import arsipkan

POLA = (cfg.CHECKERBOARD_COLS, cfg.CHECKERBOARD_ROWS)
UKURAN = (cfg.WIDTH, cfg.HEIGHT)

# urutan parameter: 9 lensa kiri, 9 lensa kanan, 3 rotasi, 3 translasi
#   lensa = fx fy cx cy k1 k2 p1 p2 k3
N_PARAM = 24
DERAU_PX = 0.25               # derau sudut papan yang wajar (px), untuk menimbang lensa lama terhadap foto baru
MODEL_LENSA = {"k1k2": (0, 1, 2, 3, 4, 5),                  # tanpa distorsi tangensial dan k3
               "tanpa_k3": (0, 1, 2, 3, 4, 5, 6, 7),
               "lengkap": (0, 1, 2, 3, 4, 5, 6, 7, 8)}      # 5 koefisien, seperti 2_calibrate.py


# Dari foto asli (6 set, 15 dan 19 Des): lensa sama tergeser <= 1,3 %; ring zoom diputar 2 sampai 18 %
MIN_FOTO_PERIKSA_LENSA = 3
BATAS_GESER_FOKUS = 1.5          # %


class KalibrasiGagal(RuntimeError):
    """Kalibrasi ditolak; pesannya boleh langsung ditampilkan ke pengguna."""


# ---------------------------------------------------------------------------
# PAPAN CATUR
# ---------------------------------------------------------------------------
def titik_papan(kotak_mm=None):
    """Koordinat sudut papan (N, 3), mm, bidang Z = 0."""
    kotak = cfg.SQUARE_SIZE_MM if kotak_mm is None else kotak_mm
    P = np.zeros((POLA[0] * POLA[1], 3))
    P[:, :2] = np.mgrid[0:POLA[0], 0:POLA[1]].T.reshape(-1, 2) * kotak
    return P


def abu(gambar):
    return gambar if gambar.ndim == 2 else cv2.cvtColor(gambar, cv2.COLOR_BGR2GRAY)


def cari_papan(gambar, skala=1.0):
    """Sudut papan (N, 2) dalam piksel gambar penuh, atau None. skala < 1 = cepat (pratinjau)."""
    abu_kecil = abu(gambar)
    if skala != 1.0:
        abu_kecil = cv2.resize(abu_kecil, None, fx=skala, fy=skala, interpolation=cv2.INTER_AREA)
    # tanpa CALIB_CB_FAST_CHECK: di foto asli tes cepat itu menolak 0 sampai 98 % foto yang papannya jelas
    # terlihat (skala 0,3); tanpa tes itu semuanya ketemu, 2 sampai 5 ms, dan 16 sampai 32 ms kalau tidak ada papan
    ada, c = cv2.findChessboardCorners(abu_kecil, POLA, flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ada:
        return None
    return (c.reshape(-1, 2).astype(float) + 0.5) / skala - 0.5


def lebar_kotak_px(sudut):
    """Jarak terkecil antar sudut bersebelahan (piksel)."""
    G = sudut.reshape(POLA[1], POLA[0], 2)
    return float(min(np.linalg.norm(np.diff(G, axis=0), axis=2).min(), np.linalg.norm(np.diff(G, axis=1), axis=2).min()))


def haluskan(gambar, sudut):
    """Sudut subpiksel di gambar penuh. Jendela dibatasi 0,4 kotak supaya sudut tetangga tidak ikut."""
    r = int(np.clip(0.4 * lebar_kotak_px(sudut), 3, 11))
    kriteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    c = cv2.cornerSubPix(abu(gambar), sudut.astype(np.float32).reshape(-1, 1, 2), (r, r), (-1, -1), kriteria)
    return c.reshape(-1, 2).astype(float)


def samakan_urutan(kiri, kanan):
    """Sudut pertama harus sama di kedua gambar; kalau terbalik 180 derajat, urutan kanan dibalik."""
    searah = np.dot(kiri[POLA[0] - 1] - kiri[0], kanan[POLA[0] - 1] - kanan[0]) >= 0
    return kiri, (kanan if searah else kanan[::-1])


# ---------------------------------------------------------------------------
# TRIANGULASI
# ---------------------------------------------------------------------------
def triangulasi(kal, kiri, kanan):
    """Titik 3D (N, 3) dalam mm, frame kamera kiri; cara yang sama dengan tracker_core."""
    a = cv2.undistortPoints(np.asarray(kiri, float).reshape(-1, 1, 2), kal["K_l"], kal["dist_l"], P=kal["K_l"])
    b = cv2.undistortPoints(np.asarray(kanan, float).reshape(-1, 1, 2), kal["K_r"], kal["dist_r"], P=kal["K_r"])
    X = cv2.triangulatePoints(kal["P1"], kal["P2"], a.reshape(-1, 2).T, b.reshape(-1, 2).T)
    return (X[:3] / X[3]).T


def periksa_papan(kal, kiri, kanan, kotak_mm=None):
    """Ukur papan dengan kalibrasi: galat jarak panjang dan kerataan (mm).
    Return dict: panjang (jarak nominal terjauh, mm), galat (array, terukur - nominal), rata (RMS bidang)."""
    kotak = cfg.SQUARE_SIZE_MM if kotak_mm is None else kotak_mm
    X = triangulasi(kal, kiri, kanan)
    G = X.reshape(POLA[1], POLA[0], 3)
    datar = np.linalg.norm(G[:, -1] - G[:, 0], axis=1) - (POLA[0] - 1) * kotak        # 200 mm
    tegak = np.linalg.norm(G[-1] - G[0], axis=1) - (POLA[1] - 1) * kotak              # 125 mm
    rata = np.linalg.svd(X - X.mean(axis=0), compute_uv=False)[-1] / np.sqrt(len(X))
    return {"panjang": (POLA[0] - 1) * kotak, "galat": datar, "galat_tegak": tegak, "rata": float(rata),
            "jarak": float(np.linalg.norm(X.mean(axis=0)))}


def ciri_pose(kiri, kanan, ukuran=UKURAN, fokus=None):
    """Ciri satu foto untuk menilai variasi: [posisi x, posisi y, ukuran, miring kiri-kanan, miring atas-bawah].
    Posisi 0..1 di gambar, ukuran = log(lebar kotak / 50 px), miring dalam derajat (fokus kira-kira cukup)."""
    w, h = ukuran
    f = fokus or 1.6 * w
    x, y = (kiri.mean(axis=0) + kanan.mean(axis=0)) / 2 / [w, h]
    q = _pose_papan(kiri, titik_papan(), np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]]), None)
    n = cv2.Rodrigues(q[:3])[0][:, 2]
    n = n if n[2] > 0 else -n
    return np.array([x, y, np.log(np.sqrt(cv2.contourArea(cv2.convexHull(kiri.astype(np.float32))) / 40) / 50),
                     np.degrees(np.arctan2(n[0], n[2])), np.degrees(np.arctan2(n[1], n[2]))])


SKALA_CIRI = np.array([0.15, 0.15, 0.25, 15.0, 15.0])     # beda sebesar ini = pose yang jelas berbeda


def pilih_beragam(ciri, n):
    """Nomor n foto yang paling berbeda satu sama lain (yang terjauh dari yang sudah terpilih)."""
    C = np.asarray(ciri) / SKALA_CIRI
    pilih = [int(np.argmin(np.linalg.norm(C - np.median(C, axis=0), axis=1)))]
    d = np.linalg.norm(C - C[pilih[0]], axis=1)
    while len(pilih) < min(n, len(C)):
        pilih.append(int(np.argmax(d)))
        d = np.minimum(d, np.linalg.norm(C - C[pilih[-1]], axis=1))
    return pilih


# ---------------------------------------------------------------------------
# HITUNGAN KALIBRASI PAPAN
# ---------------------------------------------------------------------------
def _ke_param(K_l, d_l, K_r, d_r, R, T):
    lensa = lambda K, d: np.r_[K[0, 0], K[1, 1], K[0, 2], K[1, 2], np.ravel(d)[:5]]     # noqa: E731
    return np.r_[lensa(K_l, d_l), lensa(K_r, d_r), cv2.Rodrigues(np.asarray(R, float))[0].ravel(), np.ravel(T)]


def _dari_param(p):
    """Parameter -> dict kalibrasi dengan kunci dan bentuk seperti 2_calibrate.py."""
    def lensa(q):
        return np.array([[q[0], 0, q[2]], [0, q[1], q[3]], [0, 0, 1.0]]), q[4:9].reshape(1, 5).copy()
    K_l, d_l = lensa(p[:9])
    K_r, d_r = lensa(p[9:18])
    R, T = cv2.Rodrigues(p[18:21])[0], p[21:24].reshape(3, 1).copy()
    tx, ty, tz = T.ravel()
    E = np.array([[0, -tz, ty], [tz, 0, -tx], [-ty, tx, 0]]) @ R
    F = np.linalg.inv(K_r).T @ E @ np.linalg.inv(K_l)
    return {"K_l": K_l, "dist_l": d_l, "K_r": K_r, "dist_r": d_r, "R": R, "T": T, "E": E, "F": F / F[2, 2],
            "P1": K_l @ np.hstack([np.eye(3), np.zeros((3, 1))]), "P2": K_r @ np.hstack([R, T])}


def _turunan(p, pose, papan, kiri, kanan):
    """Sisa (proyeksi - terukur) dan turunannya untuk satu foto: r (4N,), Jc (4N, 24), Jp (4N, 6)."""
    kal = _dari_param(p)
    n = len(papan)
    rv, tv = pose[:3], pose[3:]
    a, Ja = cv2.projectPoints(papan, rv, tv, kal["K_l"], kal["dist_l"])
    r2, t2, dr_dr1, dr_dt1, dr_dr2, dr_dt2, dt_dr1, dt_dt1, dt_dr2, dt_dt2 = cv2.composeRT(rv, tv, p[18:21], p[21:24])
    b, Jb = cv2.projectPoints(papan, r2, t2, kal["K_r"], kal["dist_r"])
    r = np.r_[(a.reshape(-1, 2) - kiri).ravel(), (b.reshape(-1, 2) - kanan).ravel()]
    Jc, Jp = np.zeros((4 * n, N_PARAM)), np.empty((4 * n, 6))
    Jc[:2 * n, :9] = Ja[:, 6:15]
    Jp[:2 * n] = Ja[:, :6]
    Jr, Jt = Jb[:, :3], Jb[:, 3:6]
    Jc[2 * n:, 9:18] = Jb[:, 6:15]
    Jc[2 * n:, 18:21] = Jr @ dr_dr2 + Jt @ dt_dr2
    Jc[2 * n:, 21:24] = Jr @ dr_dt2 + Jt @ dt_dt2
    Jp[2 * n:, :3] = Jr @ dr_dr1 + Jt @ dt_dr1
    Jp[2 * n:, 3:] = Jr @ dr_dt1 + Jt @ dt_dt1
    return r, Jc, Jp


def _cocokkan(p, pose, papan, kiri, kanan, bebas, iterasi=40, lama=None):
    """Levenberg-Marquardt. bebas = nomor parameter kamera yang dicari (sisanya tetap).
    lama = (p_lama, bobot 24x24): parameter ditarik ke nilai lama sekuat bobotnya (1/varians).
    Return p, pose, varians piksel (foto, kamera), kovarians parameter bebas."""
    p, pose, bebas = p.copy(), [q.copy() for q in pose], list(bebas)
    p0, B = (p, np.zeros((N_PARAM, N_PARAM))) if lama is None else (lama[0], lama[1] * DERAU_PX ** 2)
    Bb = B[np.ix_(bebas, bebas)]

    def hitung(p, pose):
        blok = [_turunan(p, q, papan, a, b) for q, a, b in zip(pose, kiri, kanan)]
        return blok, sum(float(r @ r) for r, _, _ in blok) + float((p - p0) @ B @ (p - p0))

    blok, biaya = hitung(p, pose)
    lam = 1e-3
    for _ in range(iterasi):
        U, gc, bagian = Bb.copy(), (B @ (p - p0))[bebas], []
        for r, Jc, Jp in blok:
            Jc = Jc[:, bebas]
            V, W, gp = Jp.T @ Jp, Jc.T @ Jp, Jp.T @ r
            U += Jc.T @ Jc
            gc += Jc.T @ r
            bagian.append((V, W, gp))
        turun = False
        while lam < 1e8 and not turun:
            S, h = U + lam * np.diag(np.diag(U)), gc.copy()
            Vi = [np.linalg.inv(V + lam * np.diag(np.diag(V))) for V, _, _ in bagian]
            for (V, W, gp), vi in zip(bagian, Vi):
                S -= W @ vi @ W.T
                h -= W @ vi @ gp
            s = 1.0 / np.sqrt(np.diag(U))
            d = -s * np.linalg.solve(S * np.outer(s, s), s * h)
            p2 = p.copy()
            p2[bebas] += d
            pose2 = [q - vi @ (gp + W.T @ d) for q, (V, W, gp), vi in zip(pose, bagian, Vi)]
            blok2, biaya2 = hitung(p2, pose2)
            if np.isfinite(biaya2) and biaya2 < biaya:
                turun = True
                lam = max(lam / 10, 1e-9)
            else:
                lam *= 10
        if not turun:
            break
        selesai = (biaya - biaya2) < 1e-7 * biaya
        p, pose, blok, biaya = p2, pose2, blok2, biaya2
        if selesai:
            break
    # kovarians: (1) derau piksel acak, (2) galat yang sama di seluruh foto (papan melengkung, bergerak
    # sedikit), dihitung dari sumbangan tiap foto. Dipakai yang lebih besar.
    S, gg = Bb.copy(), np.zeros((len(bebas),) * 2)
    for r, Jc, Jp in blok:
        Jc = Jc[:, bebas]
        A = Jc - Jp @ np.linalg.solve(Jp.T @ Jp, Jp.T @ Jc)
        S += A.T @ A
        gi = A.T @ r
        gg += np.outer(gi, gi)
    s = 1.0 / np.sqrt(np.diag(S))
    Si = np.outer(s, s) * np.linalg.pinv(S * np.outer(s, s))
    n_data, m = sum(len(r) for r, _, _ in blok), len(blok)
    acak = biaya / max(n_data - len(bebas) - 6 * m, 1) * Si
    per_foto = Si @ gg @ Si * (m / max(m - 1, 1))
    per_kamera = np.array([[np.mean(r[:len(r) // 2] ** 2), np.mean(r[len(r) // 2:] ** 2)] for r, _, _ in blok]) * 2
    return p, pose, per_kamera, (acak, per_foto)


def titik_kerja(kal, ukuran=UKURAN, jarak=(500.0, 700.0, 900.0)):
    """Titik uji di ruang kerja yang terlihat kedua kamera: (N, 3) mm."""
    w, h = ukuran
    hasil = []
    for z in jarak:
        for u in (0.2, 0.5, 0.8):
            for v in (0.25, 0.5, 0.75):
                X = z * np.array([(u * w - kal["K_l"][0, 2]) / kal["K_l"][0, 0],
                                  (v * h - kal["K_l"][1, 2]) / kal["K_l"][1, 1], 1.0])
                Y = kal["R"] @ X + kal["T"].ravel()
                x = kal["K_r"] @ (Y / Y[2])
                if Y[2] > 0 and 0 <= x[0] < w and 0 <= x[1] < h:
                    hasil.append(X)
    return np.array(hasil).reshape(-1, 3)


def _kepekaan(p, bebas, ukuran=UKURAN, panjang=100.0):
    """Perubahan panjang ruas uji 100 mm per satuan tiap parameter: (parameter, ruas), atau None.
    Ruas mendatar, tegak, dan ke arah kedalaman di titik_kerja()."""
    kal = _dari_param(p)
    A = titik_kerja(kal, ukuran)
    if len(A) == 0:
        return None
    A = np.repeat(A, 3, axis=0)
    B = A + np.tile(np.eye(3) * panjang, (len(A) // 3, 1))

    def proyeksi(X):
        a = cv2.projectPoints(X, np.zeros(3), np.zeros(3), kal["K_l"], kal["dist_l"])[0].reshape(-1, 2)
        b = cv2.projectPoints(X, p[18:21], p[21:24], kal["K_r"], kal["dist_r"])[0].reshape(-1, 2)
        return a, b

    pa, pb = proyeksi(A), proyeksi(B)

    def ruas(q):
        k = _dari_param(q)
        return np.linalg.norm(triangulasi(k, *pb) - triangulasi(k, *pa), axis=1)

    L0, D = ruas(p), []
    langkah = np.r_[np.full(4, 1e-2), np.full(5, 1e-5), np.full(4, 1e-2), np.full(5, 1e-5), np.full(3, 1e-6), np.full(3, 1e-3)]
    for i in bebas:
        q = p.copy()
        q[i] += langkah[i]
        D.append((ruas(q) - L0) / langkah[i])
    return np.array(D)


def _galat_dari(D, C):
    """Simpangan baku RMS (mm) ruas uji untuk kovarians parameter C."""
    return float(np.sqrt(max(np.mean(np.einsum("ij,ik,kj->j", D, C, D)), 0.0)))


def perkiraan_galat(p, bebas, kovarians, ukuran=UKURAN):
    """Perkiraan simpangan baku (mm) saat mengukur ruas 100 mm di ruang kerja, akibat kalibrasi saja.
    Derau acak dan galat per foto dihitung sendiri-sendiri; diambil yang lebih besar."""
    D = _kepekaan(p, bebas, ukuran)
    return float("inf") if D is None else max(_galat_dari(D, C) for C in kovarians)


def _pose_papan(sudut, papan, K, dist):
    ok, rv, tv = cv2.solvePnP(papan, sudut.reshape(-1, 1, 2), K, dist, flags=cv2.SOLVEPNP_IPPE)
    ok, rv, tv = cv2.solvePnP(papan, sudut.reshape(-1, 1, 2), K, dist, rv, tv, True, cv2.SOLVEPNP_ITERATIVE)
    return np.r_[rv.ravel(), tv.ravel()]


def _awal_lensa(sudut, papan, ukuran):
    """Tebakan awal fokus: coba beberapa nilai, ambil yang pose papannya paling cocok."""
    terbaik = None
    for f in np.geomspace(0.5, 4.0, 16) * ukuran[0]:
        K = np.array([[f, 0, ukuran[0] / 2 - 0.5], [0, f, ukuran[1] / 2 - 0.5], [0, 0, 1.0]])
        pose = [_pose_papan(s, papan, K, None) for s in sudut]
        e = sum(np.sum((cv2.projectPoints(papan, q[:3], q[3:], K, None)[0].reshape(-1, 2) - s) ** 2)
                for q, s in zip(pose, sudut))
        if terbaik is None or e < terbaik[0]:
            terbaik = (e, K, pose)
    return terbaik[1:]


def _awal_stereo(pose_l, pose_r):
    """R, T awal: median dari hubungan pose papan di tiap foto."""
    rv, tv = [], []
    for a, b in zip(pose_l, pose_r):
        Ra, Rb = cv2.Rodrigues(a[:3])[0], cv2.Rodrigues(b[:3])[0]
        R = Rb @ Ra.T
        rv.append(cv2.Rodrigues(R)[0].ravel())
        tv.append(b[3:] - R @ a[3:])
    return cv2.Rodrigues(np.median(rv, axis=0))[0], np.median(tv, axis=0)


def _hasil(p, pose, per_kamera, kov, bebas, ukuran, kotak, cara):
    kal = _dari_param(p)
    kal.update(img_shape=np.array(ukuran), square_size_mm=kotak,
               rms_left=float(np.sqrt(per_kamera[:, 0].mean())), rms_right=float(np.sqrt(per_kamera[:, 1].mean())),
               rms_stereo=float(np.sqrt(per_kamera.mean())))
    info = {"cara": cara, "n_foto": len(pose), "rms_foto": np.sqrt(per_kamera.mean(axis=1)),
            "galat_100mm": perkiraan_galat(p, bebas, kov, ukuran), "baseline": float(np.linalg.norm(kal["T"])),
            "hitungan": (p, list(bebas), kov)}
    if set(range(6)) <= set(bebas):
        i = [bebas.index(k) for k in (*range(6), *range(9, 15))]
        info["kov_lensa"] = (kov[0] + kov[1])[np.ix_(i, i)]
    return kal, info


def kalibrasi_penuh(kiri, kanan, ukuran=UKURAN, model="k1k2", kotak_mm=None):
    """Kalibrasi lengkap dari >= 3 pasang sudut papan (list (N, 2), piksel).
    Return (kal, info): kal = isi stereo_calib.npz, info = jumlah foto, rms tiap foto, perkiraan galat."""
    if len(kiri) < 3:
        raise KalibrasiGagal(f"Baru {len(kiri)} pasang foto papan; kalibrasi penuh butuh minimal 3.")
    kotak = cfg.SQUARE_SIZE_MM if kotak_mm is None else kotak_mm
    papan = titik_papan(kotak)
    (K_l, pose_l), (K_r, pose_r) = (_awal_lensa(s, papan, ukuran) for s in (kiri, kanan))
    R, T = _awal_stereo(pose_l, pose_r)
    p, pose = _ke_param(K_l, np.zeros(5), K_r, np.zeros(5), R, T), pose_l
    # bertahap: fokus dan k1 dulu, baru semua (tebakan awal kasar tidak tersesat)
    awal = [0, 1, 4, 9, 10, 13, *range(18, 24)]
    p, pose, _, _ = _cocokkan(p, pose, papan, kiri, kanan, awal, iterasi=15)
    q = MODEL_LENSA[model]
    bebas = [*q, *[9 + i for i in q], *range(18, 24)]
    p, pose, rms, kov = _cocokkan(p, pose, papan, kiri, kanan, bebas)
    return _hasil(p, pose, rms, kov, bebas, ukuran, kotak, "penuh")


def bobot_lensa(info=None):
    """Seberapa kuat lensa lama dipercaya (24x24, 1/varians). info dari kalibrasi_penuh memakai
    ketelitian lensa yang sebenarnya; tanpa info dipakai nilai umum. Ditambah kelonggaran kecil."""
    B, i = np.zeros((N_PARAM, N_PARAM)), [*range(6), *range(9, 15)]
    longgar = np.tile([4.0, 4.0, 4.0, 4.0, 0.02, 0.15], 2) ** 2
    C = np.diag(np.tile([12.0, 12.0, 30.0, 30.0, 0.08, 0.7], 2) ** 2) if not info or "kov_lensa" not in info else info["kov_lensa"]
    B[np.ix_(i, i)] = np.linalg.inv(C + np.diag(longgar))
    return B


def kalibrasi_cepat(kiri, kanan, lama, info_lama=None, kotak_mm=None, periksa_lensa=True, tetap=False):
    """R dan T dihitung baru, lensa diambil dari kalibrasi lama (dict / npz) dan hanya boleh
    bergeser sedikit (tetap=True: tidak boleh sama sekali). Cukup 3 sampai 5 foto.
    Menolak kalau foto tidak cocok dengan lensa lama (ring zoom atau fokus berubah)."""
    if len(kiri) < 1:
        raise KalibrasiGagal("Belum ada foto papan.")
    kotak = cfg.SQUARE_SIZE_MM if kotak_mm is None else kotak_mm
    papan = titik_papan(kotak)
    ukuran = tuple(int(v) for v in lama["img_shape"]) if "img_shape" in lama else UKURAN
    K_l, d_l, K_r, d_r = (np.asarray(lama[k], float) for k in ("K_l", "dist_l", "K_r", "dist_r"))
    pose_l = [_pose_papan(s, papan, K_l, d_l) for s in kiri]
    pose_r = [_pose_papan(s, papan, K_r, d_r) for s in kanan]
    R, T = _awal_stereo(pose_l, pose_r)
    p0 = _ke_param(K_l, d_l, K_r, d_r, R, T)
    bebas = list(range(18, 24))
    p, pose, rms, kov = _cocokkan(p0, pose_l, papan, kiri, kanan, bebas)
    if periksa_lensa and len(kiri) >= MIN_FOTO_PERIKSA_LENSA:
        q = _cocokkan(p, pose, papan, kiri, kanan, [*range(6), *range(9, 15), *bebas], lama=(p0, bobot_lensa()))[0]
        geser = 100 * max(abs(q[0] / p0[0] - 1), abs(q[9] / p0[9] - 1))
        if geser > BATAS_GESER_FOKUS:
            raise KalibrasiGagal(f"Lensa berubah: panjang fokus bergeser {geser:.1f} % dari kalibrasi lama "
                                 f"(batas {BATAS_GESER_FOKUS} %). Ring zoom atau fokus terputar. Pakai kalibrasi Penuh.")
    if not tetap:
        bebas = [*range(6), *range(9, 15), *bebas]
        p, pose, rms, kov = _cocokkan(p, pose, papan, kiri, kanan, bebas, lama=(p0, bobot_lensa(info_lama)))
    kal, info = _hasil(p, pose, rms, kov, bebas, ukuran, kotak, "cepat")
    return kal, info


def uji_silang(kiri, kanan, fungsi, lipat=4):
    """Galat jarak terjauh papan (RMS, mm) pada foto yang TIDAK ikut dihitung.
    Foto dibagi menjadi lipat kelompok; tiap kelompok diukur dengan kalibrasi dari kelompok lain."""
    n, galat = len(kiri), []
    for k in range(min(lipat, n)):
        latih = [i for i in range(n) if i % lipat != k]
        kal, _ = fungsi([kiri[i] for i in latih], [kanan[i] for i in latih])
        galat += [periksa_papan(kal, kiri[i], kanan[i])["galat"] for i in range(k, n, lipat)]
    return float(np.sqrt(np.mean(np.concatenate(galat) ** 2)))


def posisi_kamera_kanan(kiri, kanan):
    """Posisi x kamera kanan dilihat dari kamera kiri (mm, kira-kira). Negatif = kiri dan kanan tertukar.
    Memakai pose papan, bukan selisih piksel: untuk kamera yang saling menyerong selisih piksel bisa
    berlawanan tanda walaupun urutannya benar."""
    w, h = UKURAN
    K, papan = np.array([[1.6 * w, 0, w / 2], [0, 1.6 * w, h / 2], [0, 0, 1.0]]), titik_papan()
    R, T = _awal_stereo([_pose_papan(kiri, papan, K, None)], [_pose_papan(kanan, papan, K, None)])
    return float((-R.T @ T)[0])


def nilai_mutu(galat_200mm, info):
    """Keputusan dalam kata-kata: ("baik" / "cukup" / "kurang", kalimat)."""
    g200, duga = galat_200mm, info["galat_100mm"]
    if g200 <= 0.6 and duga <= 0.75:
        return "baik", f"Jarak 200 mm terukur dengan galat {g200:.2f} mm pada foto uji. Siap dipakai."
    if g200 <= 1.0 and duga <= 1.5:
        return "cukup", (f"Jarak 200 mm terukur dengan galat {g200:.2f} mm pada foto uji. Boleh dipakai; "
                         "untuk hasil lebih teliti ulangi dengan pose papan lebih beragam.")
    return "kurang", (f"Galat jarak 200 mm {g200:.2f} mm, perkiraan galat di ruang kerja {duga:.2f} mm per 100 mm. "
                      "Ulangi: papan harus rata, diam saat difoto, dan posenya beragam (miring, dekat, jauh, pinggir).")


def file_lensa(path):
    return os.path.splitext(path)[0] + "_lensa.npz"


def simpan_kalibrasi(kal, path=None, info=None):
    """Simpan dengan kunci dan bentuk yang sama seperti 2_calibrate.py; file lama masuk arsip.
    Ketelitian lensa disimpan di file sebelah (_lensa.npz) untuk kalibrasi cepat berikutnya."""
    path = path or cfg.OUTPUT_FILE
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arsipkan(path)
    np.savez(path, **{k: kal[k] for k in ("K_l", "dist_l", "K_r", "dist_r", "R", "T", "E", "F", "P1", "P2", "img_shape",
                                          "square_size_mm", "rms_left", "rms_right", "rms_stereo")})
    if info:
        catatan = {k: info[k] for k in ("cara", "kov_lensa", "galat_100mm", "galat_uji", "mutu") if k in info}
        np.savez(file_lensa(path), K_l=kal["K_l"], K_r=kal["K_r"], T=kal["T"], **catatan)
    return path


def muat_kalibrasi(path=None):
    """(kal, catatan) dari file; catatan None kalau file sebelahnya tidak ada atau milik kalibrasi lain.
    (None, None) kalau belum ada kalibrasi."""
    path = path or cfg.OUTPUT_FILE
    if not os.path.exists(path):
        return None, None
    with np.load(path) as d:
        kal = {k: d[k] for k in d.files}
    if os.path.exists(file_lensa(path)):
        with np.load(file_lensa(path)) as d:
            if all(np.allclose(d[k], kal[k]) for k in ("K_l", "K_r", "T")):
                return kal, {k: (d[k] if d[k].ndim else d[k].item()) for k in d.files}
    return kal, None


# ---------------------------------------------------------------------------
# SESI: memotret sendiri sampai cukup teliti
# ---------------------------------------------------------------------------
KATA_X = {0: "kiri", 1: "tengah", 2: "kanan"}
KATA_Y = {0: "atas", 1: "tengah", 2: "bawah"}
KATA_MIRING = {(0, 0): "papan tegak lurus menghadap kamera", (1, 0): "sisi KANAN papan lebih dekat ke kamera",
               (-1, 0): "sisi KIRI papan lebih dekat ke kamera", (0, 1): "sisi ATAS papan lebih dekat ke kamera",
               (0, -1): "sisi BAWAH papan lebih dekat ke kamera"}
SARAN_AWAL = ("Tunjukkan papan di tengah gambar, menghadap kamera.",
              "Putar papan: sisi KANAN lebih dekat ke kamera (sekitar 25 derajat).",
              "Condongkan papan: sisi ATAS lebih dekat ke kamera (sekitar 25 derajat).")


def saran_pose(info, ukuran=UKURAN, terpakai=()):
    """Pose papan berikutnya yang paling menurunkan perkiraan galat.
    Return dict: teks, kiri, kanan (4 sudut luar papan di gambar, untuk digambar), galat sesudahnya."""
    p, bebas, kov = info["hitungan"]
    kal, D, papan = _dari_param(p), _kepekaan(p, bebas, ukuran), titik_papan()
    if D is None:
        return None
    acuan = kov[0]                               # derau acak: selalu bisa dibalik, juga saat foto masih sedikit
    s = 1 / np.sqrt(np.diag(acuan))
    S0 = np.linalg.pinv(acuan * np.outer(s, s)) * np.outer(s, s)
    w, h = ukuran
    luar = [0, POLA[0] - 1, len(papan) - 1, len(papan) - POLA[0]]
    terbaik = None
    for z in (450.0, 650.0, 850.0):
        for ix, u in enumerate((0.3, 0.5, 0.7)):
            for iy, v in enumerate((0.3, 0.5, 0.7)):
                for (mx, my), kata in KATA_MIRING.items():
                    R = cv2.Rodrigues(np.array([-my, mx, 0.0]) * np.radians(25))[0]
                    c = z * np.array([(u * w - p[2]) / p[0], (v * h - p[3]) / p[1], 1.0])
                    pose = np.r_[cv2.Rodrigues(R)[0].ravel(), c - R @ papan.mean(axis=0)]
                    r, Jc, Jp = _turunan(p, pose, papan, np.zeros((len(papan), 2)), np.zeros((len(papan), 2)))
                    a, b = r[:2 * len(papan)].reshape(-1, 2), r[2 * len(papan):].reshape(-1, 2)
                    if min(a.min(), b.min()) < 15 or max(a[:, 0].max(), b[:, 0].max()) > w - 15 \
                            or max(a[:, 1].max(), b[:, 1].max()) > h - 15:
                        continue
                    if any(np.linalg.norm((ciri_pose(a, b, ukuran) - q) / SKALA_CIRI) < 1.0 for q in terpakai):
                        continue
                    A = Jc[:, bebas]
                    A = A - Jp @ np.linalg.solve(Jp.T @ Jp, Jp.T @ A)
                    S = S0 + A.T @ A / DERAU_PX ** 2
                    s = 1 / np.sqrt(np.diag(S))
                    galat = _galat_dari(D, np.linalg.pinv(S * np.outer(s, s)) * np.outer(s, s))
                    if terbaik is None or galat < terbaik["galat"]:
                        tempat = "tengah" if ix == iy == 1 else f"{KATA_Y[iy]} {KATA_X[ix]}".replace("tengah ", "").replace(" tengah", "")
                        terbaik = {"galat": galat, "kiri": a[luar], "kanan": b[luar],
                                   "teks": f"Geser papan ke {tempat} gambar, jarak sekitar {z / 10:.0f} cm, {kata}."}
    return terbaik


class SesiKalibrasi:
    """Kalibrasi papan yang berjalan sendiri.

        sesi = SesiKalibrasi("penuh")                     # atau "cepat", lama=kalibrasi lama
        k = sesi.umpan(gambar_kiri, gambar_kanan, t)      # tiap frame
        k["pesan"], k["status"], sesi.selesai ... sesi.kal, sesi.info, sesi.mutu

    status: cari (papan belum terlihat), gerak, tahan, mirip, foto (baru saja memotret), selesai.
    Tidak membuka kamera dan tidak menulis file; simpan hasilnya dengan simpan_kalibrasi().
    """
    SKALA = 0.3             # deteksi di gambar kecil; saat memotret sudutnya dihaluskan di gambar penuh
    DIAM_PX = 3.0
    DIAM_DETIK = 0.6
    TARGET_MM = 0.5         # perkiraan galat 100 mm (lihat tabel di diagnosis/hasil_jumlah_foto.md)
    BATAS_FOTO = {"penuh": (8, 15), "cepat": (5, 8)}       # paling sedikit, paling banyak

    def __init__(self, cara="penuh", lama=None, info_lama=None, simpan_gambar=False):
        if cara == "cepat" and lama is None:
            raise KalibrasiGagal("Kalibrasi cepat butuh kalibrasi lama. Jalankan kalibrasi Penuh dulu.")
        self.cara, self.lama, self.info_lama = cara, lama, info_lama
        self.min_foto, self.maks_foto = self.BATAS_FOTO[cara]
        self.kiri, self.kanan, self.ciri, self.gambar = [], [], [], []
        self.simpan_gambar = simpan_gambar
        self.kal = self.info = self.mutu = self.galat_uji = self.saran = None
        self.dibuang = 0
        self.selesai = False
        self._lalu = None                    # sudut di frame sebelumnya
        self._diam_sejak = None
        self._pesan_foto, self._sampai = "", 0.0

    # ------------------------------------------------------------- tiap frame
    def umpan(self, kiri, kanan, t):
        """Satu pasang gambar (BGR / abu, ukuran penuh). Return keadaan untuk ditampilkan."""
        a = cari_papan(kiri, self.SKALA)
        b = cari_papan(kanan, self.SKALA)
        k = {"status": "cari", "sudut_kiri": a, "sudut_kanan": b, "n": len(self.kiri), "kemajuan": 0.0,
             "galat": self.galat, "saran": self.saran}
        lalu, self._lalu = self._lalu, None
        if self.selesai:
            k.update(status="selesai", pesan="Selesai.")
            return k
        if a is None or b is None:
            self._diam_sejak = None
            di = "kedua kamera" if a is None and b is None else ("kamera KIRI" if a is None else "kamera KANAN")
            k["pesan"] = f"Papan belum terlihat utuh di {di}. {self.petunjuk()}"
            return self._pakai_pesan_foto(k, t)
        a, b = samakan_urutan(a, b)
        self._lalu = (a, b)
        gerak = np.inf if lalu is None else max(np.abs(a - lalu[0]).max(), np.abs(b - lalu[1]).max())
        if gerak > self.DIAM_PX:
            self._diam_sejak = None
            k.update(status="gerak", pesan=self.petunjuk())
            return self._pakai_pesan_foto(k, t)
        ciri = ciri_pose(a, b)
        if any(np.linalg.norm((ciri - q) / SKALA_CIRI) < 1.0 for q in self.ciri):
            self._diam_sejak = None
            k.update(status="mirip", pesan="Pose ini sudah difoto. " + self.petunjuk())
            return self._pakai_pesan_foto(k, t)
        if self._diam_sejak is None:
            self._diam_sejak = t
        k["kemajuan"] = min((t - self._diam_sejak) / self.DIAM_DETIK, 1.0)
        if k["kemajuan"] < 1.0:
            k.update(status="tahan", pesan="Bagus, tahan diam...")
            return k
        self._diam_sejak = None
        self.tambah(haluskan(kiri, a), haluskan(kanan, b), ciri)
        if self.simpan_gambar:
            self.gambar.append((kiri.copy(), kanan.copy()))
        self._sampai = t + 1.5
        k.update(status="selesai" if self.selesai else "foto", n=len(self.kiri), galat=self.galat, saran=self.saran,
                 pesan=self._pesan_foto)
        return k

    def _pakai_pesan_foto(self, k, t):
        if t < self._sampai and self._pesan_foto:
            k["pesan"] = self._pesan_foto + " " + self.petunjuk()
        return k

    def petunjuk(self):
        if self.saran is not None:
            return self.saran["teks"]
        return SARAN_AWAL[len(self.kiri) % len(SARAN_AWAL)]

    # --------------------------------------------------------------- hitungan
    @property
    def galat(self):
        return None if self.info is None else self.info["galat_100mm"]

    def hitung(self, kiri, kanan, periksa_lensa=True):
        if self.cara == "cepat":
            return kalibrasi_cepat(kiri, kanan, self.lama, self.info_lama, periksa_lensa=periksa_lensa)
        return kalibrasi_penuh(kiri, kanan)

    def tambah(self, kiri, kanan, ciri=None):
        """Terima satu foto (sudut sudah halus), hitung ulang, putuskan lanjut atau selesai."""
        self.kiri.append(kiri)
        self.kanan.append(kanan)
        self.ciri.append(ciri_pose(kiri, kanan) if ciri is None else ciri)
        self._pesan_foto = f"Foto ke-{len(self.kiri)} tersimpan."
        if len(self.kiri) < (3 if self.cara == "penuh" else 1):
            return
        self.kal, self.info = self.hitung(self.kiri, self.kanan)          # KalibrasiGagal diteruskan ke pemanggil
        rms = self.info["rms_foto"]
        jelek = int(np.argmax(rms))
        if len(rms) >= 5 and rms[jelek] > max(1.0, 3 * np.median(rms)):
            for daftar in (self.kiri, self.kanan, self.ciri, *([self.gambar] if len(self.gambar) == len(rms) else [])):
                del daftar[jelek]
            self.dibuang += 1
            self._pesan_foto = "Satu foto dibuang karena papan bergerak saat difoto."
            self.kal, self.info = self.hitung(self.kiri, self.kanan)
        self.saran = saran_pose(self.info, terpakai=self.ciri)
        n = len(self.kiri)
        if n >= self.min_foto and (self.galat <= self.TARGET_MM or n >= self.maks_foto):
            self.akhiri()

    def akhiri(self):
        """Hitung mutu dan tandai selesai. Boleh dipanggil lebih awal (tombol Selesai)."""
        if self.kal is None or len(self.kiri) < (4 if self.cara == "penuh" else 3):
            raise KalibrasiGagal(f"Baru {len(self.kiri)} foto; belum cukup untuk dihitung.")
        # lensa sudah diperiksa dengan semua foto; dengan sebagian foto saja tes itu bisa salah menolak
        self.galat_uji = uji_silang(self.kiri, self.kanan, lambda a, b: self.hitung(a, b, periksa_lensa=False))
        self.mutu = nilai_mutu(self.galat_uji, self.info)
        self.info.update(galat_uji=self.galat_uji, mutu=self.mutu[0])
        self.selesai = True


class SesiCek(SesiKalibrasi):
    """Cek akurasi cepat: papan diam di 3 pose, jarak 200 mm diukur dengan kalibrasi yang ada."""

    def __init__(self, kal, n_pose=3):
        super().__init__("penuh")
        self.kal, self.n_pose, self.hasil = kal, n_pose, []

    def petunjuk(self):
        return ("Tunjukkan papan di jarak kerja stylus.", "Miringkan papan dan pindahkan ke sisi lain gambar.",
                "Dekatkan atau jauhkan papan, miringkan ke arah lain.")[min(len(self.hasil), 2)]

    def tambah(self, kiri, kanan, ciri=None):
        self.hasil.append(periksa_papan(self.kal, kiri, kanan))
        for daftar, x in ((self.kiri, kiri), (self.kanan, kanan), (self.ciri, ciri)):
            daftar.append(x)
        self._pesan_foto = f"Pose {len(self.hasil)} dari {self.n_pose} terukur."
        if len(self.hasil) >= self.n_pose:
            self.akhiri()

    def akhiri(self):
        if not self.hasil:
            raise KalibrasiGagal("Belum ada pose papan yang terukur.")
        e = np.concatenate([h["galat"] for h in self.hasil])
        self.galat_uji, bias = float(np.sqrt(np.mean(e ** 2))), float(e.mean())
        teks = (f"Jarak {self.hasil[0]['panjang']:.0f} mm terukur dengan galat {self.galat_uji:.2f} mm (rata-rata {bias:+.2f} mm), "
                f"kerataan papan {np.mean([h['rata'] for h in self.hasil]):.2f} mm.")
        nilai = "baik" if self.galat_uji <= 0.6 else ("cukup" if self.galat_uji <= 1.0 else "kurang")
        self.mutu = nilai, teks + ("" if nilai != "kurang" else " Kamera mungkin tergeser: ulangi kalibrasi kamera.")
        self.selesai = True


class SesiKamera:
    """Pastikan kamera kiri memang di kiri: papan ditunjukkan sebentar, posisi kamera dihitung."""
    N = 8

    def __init__(self):
        self.x, self.selesai, self.tertukar = [], False, None

    def umpan(self, kiri, kanan, t):
        a, b = cari_papan(kiri, SesiKalibrasi.SKALA), cari_papan(kanan, SesiKalibrasi.SKALA)
        k = {"status": "cari", "sudut_kiri": a, "sudut_kanan": b, "pesan": "Kedua kamera menyala. Tunjukkan papan catur ke "
             "kedua kamera untuk memeriksa kiri dan kanan."}
        if a is not None and b is not None:
            self.x.append(posisi_kamera_kanan(*samakan_urutan(a, b)))
            k.update(status="tahan", pesan="Papan terlihat, memeriksa kiri dan kanan...")
        k["kemajuan"] = len(self.x) / self.N
        if len(self.x) >= self.N:
            self.tertukar, self.selesai = float(np.median(self.x)) < 0, True
            k.update(status="selesai", pesan="Kiri dan kanan tertukar, sudah ditukar otomatis." if self.tertukar
                     else "Kiri dan kanan sudah benar.")
        return k


# ---------------------------------------------------------------------------
# KALIBRASI AYUN: R dan T dari stylus yang diayun, tanpa papan
# ---------------------------------------------------------------------------
def kalibrasi_ayun(kiri, kanan, t, jarak, lama, derau_px=0.25, derau_jarak=0.15, pakai_awal=True):
    """R dan T dari posisi LED yang bergerak; lensa tetap dari kalibrasi lama.

    kiri, kanan : (frame, LED, 2) piksel, LED yang sama di nomor yang sama; NaN = tidak terlihat
    t           : (frame,) detik
    jarak       : {(i, j): mm} jarak antar-LED yang diketahui (memberi skala)
    pakai_awal  : True = mulai dari R, T lama; False = dari nol (matriks esensial)
    Kamera tidak sinkron: jeda tetap antara kamera kiri dan kanan ikut dicari (dari kecepatan piksel).
    Return (kal, info); info berisi jeda_ms, rms_px, galat_100mm, jumlah frame.
    """
    kiri, kanan, t = (np.asarray(x, float) for x in (kiri, kanan, t))
    F, M = kiri.shape[:2]
    K_l, d_l, K_r, d_r = (np.asarray(lama[k], float) for k in ("K_l", "dist_l", "K_r", "dist_r"))
    norm = lambda x, K, d: cv2.undistortPoints(np.nan_to_num(x).reshape(-1, 1, 2), K, d).reshape(F, M, 2)     # noqa: E731
    ada = np.isfinite(kiri).all(axis=2) & np.isfinite(kanan).all(axis=2)
    a, b = norm(kiri, K_l, d_l), norm(kanan, K_r, d_r)
    pasang = [(i, j, float(v)) for (i, j), v in jarak.items()]
    if (ada.sum(axis=1) >= 2).sum() < 50 or not pasang:
        raise KalibrasiGagal("Ayunan terlalu sedikit: butuh minimal 50 frame dengan 2 LED terlihat di kedua kamera.")
    # kecepatan di gambar kanan (per detik), untuk mencari jeda antar kamera
    v = np.zeros_like(b)
    dt = t[2:] - t[:-2]
    ok = ada[2:] & ada[:-2] & (dt[:, None] < 0.2)
    v[1:-1] = np.where(ok[..., None], (b[2:] - b[:-2]) / np.maximum(dt, 1e-6)[:, None, None], 0.0)

    if pakai_awal:
        R, T = np.asarray(lama["R"], float), np.ravel(lama["T"]).astype(float)
    else:
        E, _ = cv2.findEssentialMat(a[ada], b[ada], np.eye(3), cv2.RANSAC, 0.999, 2.0 / K_l[0, 0])
        _, R, T, _ = cv2.recoverPose(E, a[ada], b[ada], np.eye(3))
        T = T.ravel()

    def titik(R, T):
        X = cv2.triangulatePoints(np.eye(3, 4), np.c_[R, T], a.reshape(-1, 2).T, b.reshape(-1, 2).T)
        return (X[:3] / X[3]).T.reshape(F, M, 3)

    X = titik(R, T)
    if not pakai_awal:                       # skala dari jarak antar-LED
        rasio = [d / np.linalg.norm(X[:, i] - X[:, j], axis=1)[ada[:, i] & ada[:, j]] for i, j, d in pasang]
        T = T * np.median(np.concatenate(rasio))
        X = titik(R, T)
    X[~ada] = [0, 0, 600.0]
    fl, fr, bobot_d = K_l[0, 0], K_r[0, 0], derau_px / derau_jarak
    P, nres = len(pasang), 4 * M + len(pasang)
    c = np.r_[cv2.Rodrigues(R)[0].ravel(), T, 0.0]                       # rotasi, translasi, jeda (detik)

    def hitung(c, X, turunan=False):
        R, dR = cv2.Rodrigues(c[:3])
        Y = X @ R.T + c[3:6]
        r = np.zeros((F, nres))
        r[:, :2 * M] = (fl * (X[..., :2] / X[..., 2:] - a)).reshape(F, -1)
        r[:, 2 * M:4 * M] = (fr * (Y[..., :2] / Y[..., 2:] - (b - c[6] * v))).reshape(F, -1)
        W = np.zeros((F, nres))
        W[:, :4 * M] = np.tile(np.repeat(ada, 2, axis=1), (1, 2))
        for k, (i, j, d) in enumerate(pasang):
            r[:, 4 * M + k] = (np.linalg.norm(X[:, i] - X[:, j], axis=1) - d) * bobot_d
            W[:, 4 * M + k] = ada[:, i] & ada[:, j]
        if not turunan:
            return r, W
        Jx, Jc = np.zeros((F, nres, 3 * M)), np.zeros((F, nres, 7))
        for m in range(M):
            for Q, f, A, off in ((X[:, m], fl, np.eye(3), 0), (Y[:, m], fr, R, 2 * M)):
                G = np.zeros((F, 2, 3))
                G[:, 0, 0] = G[:, 1, 1] = f / Q[:, 2]
                G[:, :, 2] = -f * Q[:, :2] / Q[:, 2:] ** 2
                Jx[:, off + 2 * m:off + 2 * m + 2, 3 * m:3 * m + 3] = G @ A
                if off:
                    dY = np.stack([X[:, m] @ dR[k].reshape(3, 3).T for k in range(3)], axis=2)      # (F, 3, 3)
                    Jc[:, off + 2 * m:off + 2 * m + 2, :3] = G @ dY
                    Jc[:, off + 2 * m:off + 2 * m + 2, 3:6] = G
                    Jc[:, off + 2 * m:off + 2 * m + 2, 6] = fr * v[:, m]
        for k, (i, j, d) in enumerate(pasang):
            u = X[:, i] - X[:, j]
            u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9) * bobot_d
            Jx[:, 4 * M + k, 3 * i:3 * i + 3], Jx[:, 4 * M + k, 3 * j:3 * j + 3] = u, -u
        return r, W, Jx, Jc

    huber = 3 * derau_px
    rugi = lambda r, W: float(np.sum(W * np.where(np.abs(r) < huber, r ** 2, 2 * huber * np.abs(r) - huber ** 2)))   # noqa: E731
    lam, biaya = 1e-3, rugi(*hitung(c, X))
    skala_c = np.array([1e-3, 1e-3, 1e-3, 1.0, 1.0, 1.0, 1e-3])
    jeda_wajar = (derau_px / 0.010) ** 2                                   # jeda biasanya < 10 ms
    for _ in range(50):
        r, W, Jx, Jc = hitung(c, X, True)
        W = W * np.where(np.abs(r) < huber, 1.0, huber / np.maximum(np.abs(r), 1e-9))
        WJ = Jx * W[..., None]
        V = np.einsum("fri,frj->fij", WJ, Jx) + 1e-9 * np.eye(3 * M)
        gx = np.einsum("fri,fr->fi", WJ, r)
        U = np.einsum("fri,fr,frj->ij", Jc, W, Jc)
        gc = np.einsum("fri,fr,fr->i", Jc, W, r)
        U[6, 6] += jeda_wajar
        gc[6] += jeda_wajar * c[6]
        C = np.einsum("fri,frj->fij", WJ, Jc)                                                   # (F, 3M, 7)
        turun = False
        while lam < 1e8 and not turun:
            Vl = V + lam * np.einsum("fii->fi", V)[:, :, None] * np.eye(3 * M)
            VC, Vg = np.linalg.solve(Vl, C), np.linalg.solve(Vl, gx[..., None])[..., 0]
            S = U + lam * np.diag(np.diag(U)) - np.einsum("fki,fkj->ij", C, VC)
            h = gc - np.einsum("fki,fk->i", C, Vg)
            d = -skala_c * np.linalg.solve(S * np.outer(skala_c, skala_c), skala_c * h)
            c2, X2 = c + d, X - (Vg + np.einsum("fki,i->fk", VC, d)).reshape(F, M, 3)
            biaya2 = rugi(*hitung(c2, X2)) + jeda_wajar * c2[6] ** 2
            if np.isfinite(biaya2) and biaya2 < biaya:
                turun, lam = True, max(lam / 10, 1e-9)
            else:
                lam *= 10
        if not turun:
            break
        beres = biaya - biaya2 < 1e-7 * biaya
        c, X, biaya = c2, X2, biaya2
        if beres:
            break
    r, W = hitung(c, X)
    S = U - np.einsum("fki,fkj->ij", C, np.linalg.solve(V, C))
    n_titik = int(ada.sum())
    derajat = max(int(W.sum()) - 3 * n_titik - 7, 1)
    varians = min(float(np.sum(W * np.minimum(np.abs(r), huber) ** 2)) / derajat, 25.0)
    kov = np.zeros((6, 6))
    kov[:] = (varians * np.linalg.inv(S))[:6, :6]
    p = _ke_param(K_l, d_l, K_r, d_r, cv2.Rodrigues(c[:3])[0], c[3:6])
    kal = _dari_param(p)
    px = lambda i: float(np.sqrt(np.sum(W[:, i:i + 2 * M] * r[:, i:i + 2 * M] ** 2) / max(n_titik, 1)))      # noqa: E731
    kal.update(img_shape=np.array(lama["img_shape"]) if "img_shape" in lama else np.array(UKURAN),
               square_size_mm=float(lama.get("square_size_mm", cfg.SQUARE_SIZE_MM)) if isinstance(lama, dict) else cfg.SQUARE_SIZE_MM,
               rms_left=px(0), rms_right=px(2 * M), rms_stereo=float(np.hypot(px(0), px(2 * M)) / np.sqrt(2)))
    info = {"cara": "ayun", "n_frame": int((ada.sum(axis=1) >= 2).sum()), "jeda_ms": 1000 * c[6], "rms_px": kal["rms_stereo"],
            "galat_100mm": perkiraan_galat(p, list(range(18, 24)), [kov]), "baseline": float(np.linalg.norm(c[3:6]))}
    return kal, info


# ---------------------------------------------------------------------------
# STYLUS: bentuk LED dan ujung. Dua fungsi ini satu-satunya tempat yang tahu bentuk stylus.
# ---------------------------------------------------------------------------
MIN_FRAME_MODEL = 60
MAKS_STD_MODEL = 2.0             # mm, sama dengan 4_ukur_model_stylus.py
MIN_FRAME_PIVOT = 150
MIN_SUDUT_PIVOT = 30.0           # derajat
MAKS_RMS_PIVOT = 1.5             # mm; di atas ini ujung TIDAK disimpan


def segaris(model, batas_mm=10.0):
    """True kalau semua LED (hampir) segaris (stylus dengan manik LED sesumbu ujung)."""
    P = np.asarray(model) - np.mean(model, axis=0)
    arah = np.linalg.svd(P)[2][0]
    return float(np.linalg.norm(P - np.outer(P @ arah, arah), axis=1).max()) < batas_mm / 2


def ukur_model(titik, nama):
    """Bentuk LED dari banyak frame: titik (frame, LED, 3) mm, semua LED terlihat; nama = nama LED.
    Return (isi stylus_model.npz, info). Tiap frame disejajarkan dulu, jadi stylus boleh goyang pelan."""
    F = np.asarray(titik, float)
    if len(F) < MIN_FRAME_MODEL:
        raise KalibrasiGagal(f"Baru {len(F)} frame dengan semua LED terlihat; butuh {MIN_FRAME_MODEL}.")

    def rata_bentuk(F):
        acuan = F[0]
        for _ in range(5):
            A, rms = np.empty_like(F), np.empty(len(F))
            for i, P in enumerate(F):
                R, t, rms[i], _ = g.kabsch(P, acuan)
                A[i] = P @ R.T + t
            acuan = A.mean(axis=0)
        return acuan, A, rms

    _, _, rms = rata_bentuk(F)
    pakai = rms <= max(3.0 * float(np.median(rms)), 0.5)
    bentuk, A, rms = rata_bentuk(F[pakai])
    std = float(np.max(np.std(A, axis=0)))
    if std > MAKS_STD_MODEL or pakai.sum() < MIN_FRAME_MODEL // 2:
        raise KalibrasiGagal(f"Bentuk LED tidak stabil (sebaran {std:.1f} mm, batas {MAKS_STD_MODEL:.0f} mm). Sandarkan stylus, "
                             "kurangi pantulan, lalu ulangi. Model lama tetap dipakai.")
    P = dict(zip(nama, bentuk))
    jarak = g.pairwise_distances(P)
    if len(nama) == 3 and not segaris(bentuk):
        model = g.model_from_points(*bentuk)
    else:                                  # sumbu x model = garis LED, pusat = titik berat
        C = bentuk - bentuk.mean(axis=0)
        V = np.linalg.svd(C)[2]
        model = C @ (V * np.array([[1.0], [1.0], [np.linalg.det(V)]])).T
    isi = {"model": model, "names": np.array(nama), "dist_names": np.array(list(jarak)),
           "dist_vals": np.array(list(jarak.values()))}
    return isi, {"n": int(pakai.sum()), "std_mm": std, "jarak": jarak}


def hitung_pivot(titik, model):
    """Posisi ujung dari ayunan dengan ujung diam di satu cekungan.
    titik (frame, LED, 3) mm (NaN = tidak terlihat), model (LED, 3).
    Return (p_tip di koordinat model, info). Menolak hasil yang buruk dengan KalibrasiGagal."""
    model, titik = np.asarray(model, float), np.asarray(titik, float)
    lurus = segaris(model)
    Rs, ts = [], []
    for P in titik:
        ada = np.isfinite(P).all(axis=1)
        if ada.sum() < (2 if lurus else 3):
            continue
        R, t, rms, _ = g.kabsch(model[ada], P[ada])
        if rms <= 1.5:
            Rs.append(R)
            ts.append(t)
    if len(Rs) < MIN_FRAME_PIVOT:
        raise KalibrasiGagal(f"Baru {len(Rs)} frame yang cocok dengan model stylus; butuh {MIN_FRAME_PIVOT}. "
                             "Pastikan semua LED terlihat; kalau LED pernah dipindah, ulangi langkah Model stylus.")
    if lurus:
        # putaran pada sumbu sendiri tidak terlihat, tetapi ujung ada di sumbu itu: yang dicari hanya
        # jarak s sepanjang sumbu.  c_i + s d_i = pivot
        sumbu = np.linalg.svd(model - model.mean(axis=0))[2][0]

        def selesaikan(Rs, ts):
            d = np.array([R @ sumbu for R in Rs])
            c = np.array(ts) + np.array([R @ model.mean(axis=0) for R in Rs])
            A = np.zeros((3 * len(d), 4))
            A[:, 0] = d.ravel()
            A[:, 1:] = np.tile(-np.eye(3), (len(d), 1))
            x = np.linalg.lstsq(A, -c.ravel(), rcond=None)[0]
            res = np.linalg.norm(c + x[0] * d - x[1:], axis=1)
            return model.mean(axis=0) + x[0] * sumbu, x[1:], float(np.sqrt(np.mean(res ** 2))), res
    else:
        selesaikan, sumbu = g.kalibrasi_pivot, None
    p_tip, pivot, rms, res = selesaikan(Rs, ts)
    pakai = res <= max(3.0 * np.median(res), 0.5)
    if not pakai.all():                    # buang frame saat ujung tergelincir, hitung ulang sekali
        Rs, ts = [R for R, k in zip(Rs, pakai) if k], [x for x, k in zip(ts, pakai) if k]
        p_tip, pivot, rms, res = selesaikan(Rs, ts)
    arah = np.array([R @ (sumbu if lurus else p_tip / max(np.linalg.norm(p_tip), 1e-9)) for R in Rs])
    sudut = float(np.degrees(np.arccos(np.clip((arah @ arah.T).min(), -1, 1))))
    info = {"pivot_rms": rms, "pivot_n": len(Rs), "pivot_spread": sudut, "p_pivot": pivot}
    if rms > MAKS_RMS_PIVOT:
        raise KalibrasiGagal(f"Residual pivot {rms:.1f} mm, batasnya {MAKS_RMS_PIVOT} mm. Ujung bergeser dari cekungan atau LED "
                             "goyang. Hasil TIDAK disimpan; ujung lama tetap dipakai.")
    if sudut < MIN_SUDUT_PIVOT:
        raise KalibrasiGagal(f"Sudut putar baru {sudut:.0f} derajat, butuh {MIN_SUDUT_PIVOT:.0f}. Miringkan stylus lebih jauh "
                             "ke semua arah. Hasil TIDAK disimpan.")
    return p_tip, info


def simpan_stylus(isi, path=None):
    """Tulis stylus_model.npz; versi lama masuk arsip."""
    path = path or cfg.STYLUS_FILE
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arsipkan(path)
    np.savez(path, **isi)
    return path


class SesiLed:
    """Dasar untuk langkah yang memakai LED stylus. Deteksi dan pencocokan memakai tracker_core."""
    BATAS_WAKTU = 60.0

    def __init__(self, kal, nama=None):
        import tracker_core
        self.tc, self.kal = tracker_core, kal
        self.nama = list(tracker_core.LED_NAMES) if nama is None else [str(n) for n in nama]
        self.selesai, self.mutu, self._mulai = False, None, None

    def baca_led(self, kiri, kanan):
        """Return keadaan dasar, piksel kiri dan kanan (LED, 2), titik 3D (LED, 3); NaN = tidak terlihat."""
        dl, dr = self.tc.detect_leds(kiri, "L")[0], self.tc.detect_leds(kanan, "R")[0]
        X = self.tc.triangulate_all(dl, dr, self.kal)
        isi = lambda d, n: np.array([np.full(n, np.nan) if d.get(m) is None else np.asarray(d[m][:n], float) for m in self.nama])  # noqa: E731
        k = {"led_kiri": dl, "led_kanan": dr, "status": "cari", "kemajuan": 0.0,
             "n_led": [sum(d.get(m) is not None for m in self.nama) for d in (dl, dr)]}
        return k, isi(dl, 2), isi(dr, 2), isi(X, 3)

    def waktu(self, t):
        """Detik sejak frame pertama; menolak kalau terlalu lama."""
        if self._mulai is None:
            self._mulai = t
        if t - self._mulai > self.BATAS_WAKTU:
            raise KalibrasiGagal(self.alasan_habis())
        return t - self._mulai

    def alasan_habis(self):
        return (f"Waktu {self.BATAS_WAKTU:.0f} detik habis dan LED jarang terlihat lengkap di kedua kamera. "
                "Cek LED menyala, tidak tertutup tangan, dan tidak ada lampu atau pantulan lain.")


class SesiModel(SesiLed):
    """Langkah 3: bentuk LED stylus dari 100 frame."""
    N = 100

    def __init__(self, kal, nama=None):
        super().__init__(kal, nama)
        self.titik = []

    def umpan(self, kiri, kanan, t):
        k, _, _, X = self.baca_led(kiri, kanan)
        self.waktu(t)
        galat = getattr(self.tc, "last_match", {}).get("err_px")
        if np.isfinite(X).all() and (galat is None or galat <= 3.0):
            self.titik.append(X)
            k["status"] = "tahan"
        k["kemajuan"] = len(self.titik) / self.N
        k["pesan"] = ("Merekam bentuk LED. Sandarkan stylus, gerakkan sepelan mungkin." if k["status"] == "tahan" else
                      f"Hadapkan stylus ke kamera. LED terlihat: kiri {k['n_led'][0]}, kanan {k['n_led'][1]} dari {len(self.nama)}.")
        if len(self.titik) >= self.N:
            self.isi, self.info = ukur_model(np.array(self.titik), self.nama)
            self.selesai = True
            jarak = ", ".join(f"{v:.1f}" for v in self.info["jarak"].values())
            self.mutu = ("baik" if self.info["std_mm"] <= 0.5 else "cukup",
                         f"Jarak antar-LED {jarak} mm, sebaran {self.info['std_mm']:.2f} mm. Lanjut ke ujung stylus (pivot).")
            k.update(status="selesai", pesan="Bentuk stylus terekam.")
        return k


class SesiPivot(SesiLed):
    """Langkah 4: posisi ujung. Selesai sendiri saat sudut putar dan jumlah frame cukup."""
    N, SUDUT = 450, 40.0

    def __init__(self, kal, model, nama=None):
        super().__init__(kal, nama)
        self.model, self.titik, self.arah = np.asarray(model, float), [], []
        self.sumbu = np.linalg.svd(self.model - self.model.mean(axis=0))[2][0]

    def urutkan(self, X):
        """Nama LED dari warna bisa tertukar; urutan yang benar = yang jaraknya cocok dengan model."""
        import itertools
        if not np.isfinite(X).all():
            return X
        jarak = lambda P: np.linalg.norm(P[:, None] - P[None], axis=2)                    # noqa: E731
        acuan = jarak(self.model)
        return X[min((list(u) for u in itertools.permutations(range(len(X)))), key=lambda u: np.abs(jarak(X[u]) - acuan).max())]

    def sudut(self):
        A = np.array(self.arah[::5])
        return float(np.degrees(np.arccos(np.clip((A @ A.T).min(), -1, 1)))) if len(A) > 1 else 0.0

    def umpan(self, kiri, kanan, t):
        k, _, _, X = self.baca_led(kiri, kanan)
        X = self.urutkan(X)
        ada = np.isfinite(X).all(axis=1)
        if ada.sum() >= (2 if segaris(self.model) else 3):
            R, _, rms, _ = g.kabsch(self.model[ada], X[ada])
            if rms <= 1.5:
                self.titik.append(X)
                self.arah.append(R @ self.sumbu)
                k["status"] = "tahan"
        lama, sudut = self.waktu(t) if len(self.titik) < MIN_FRAME_PIVOT else t - self._mulai, self.sudut()
        k["kemajuan"] = min(len(self.titik) / self.N, sudut / self.SUDUT, 1.0)
        k["pesan"] = ("Ujung tetap di cekungan. Putar dan miringkan stylus ke semua arah." if k["status"] == "tahan" else
                      f"LED kurang terlihat (kiri {k['n_led'][0]}, kanan {k['n_led'][1]}). Hadapkan LED ke kamera.")
        k["pesan"] += f" Sudut {sudut:.0f} dari {self.SUDUT:.0f} derajat."
        if k["kemajuan"] >= 1.0 or lama > self.BATAS_WAKTU:
            self.p_tip, self.info = hitung_pivot(np.array(self.titik), self.model)      # hasil buruk = KalibrasiGagal
            self.selesai = True
            rms = self.info["pivot_rms"]
            self.mutu = ("baik" if rms <= 1.0 else "cukup",
                         f"Ujung stylus {np.linalg.norm(self.p_tip):.1f} mm dari pusat LED, residual {rms:.2f} mm, "
                         f"sudut {self.info['pivot_spread']:.0f} derajat.")
            k.update(status="selesai", pesan="Ujung stylus terkalibrasi.")
        return k


class SesiAyun(SesiLed):
    """Kalibrasi R dan T dengan mengayunkan stylus; lensa dan bentuk stylus harus sudah ada."""
    DETIK = 20.0

    def __init__(self, kal, model, nama=None):
        super().__init__(kal, nama)
        P = np.asarray(model, float)
        self.jarak = {(i, j): float(np.linalg.norm(P[i] - P[j])) for i in range(len(P)) for j in range(i + 1, len(P))}
        self.data = []

    def umpan(self, kiri, kanan, t):
        k, a, b, _ = self.baca_led(kiri, kanan)
        self.waktu(t)
        ada = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
        if ada.sum() >= 2:
            self.data.append((a, b, t))
            k["status"] = "tahan"
        lama = len(self.data) and self.data[-1][2] - self.data[0][2]
        k["kemajuan"] = min(lama / self.DETIK, 1.0)
        k["pesan"] = ("Ayunkan stylus pelan ke seluruh ruang kerja: kiri, kanan, atas, bawah, dekat, jauh, sambil dimiringkan."
                      if k["status"] == "tahan" else "LED kurang terlihat di salah satu kamera.")
        if k["kemajuan"] >= 1.0:
            a, b, t = (np.array(x) for x in zip(*self.data))
            self.kal, self.info = kalibrasi_ayun(a, b, t, self.jarak, self.kal)
            if self.info["rms_px"] > 1.0 or self.info["galat_100mm"] > 0.5:
                raise KalibrasiGagal(f"Ayunan tidak cocok (sisa {self.info['rms_px']:.1f} px). Bentuk stylus atau lensa sudah berubah, "
                                     "atau ada pantulan. Pakai kalibrasi papan. Hasil TIDAK disimpan.")
            self.info["mutu"] = "cukup"
            self.mutu = ("cukup", f"Posisi kamera diperbarui dari {self.info['n_frame']} frame, sisa {self.info['rms_px']:.2f} px, "
                         f"jeda antar kamera {self.info['jeda_ms']:+.1f} ms. Ketelitian bergantung pada lensa lama: lakukan Cek akurasi.")
            self.selesai = True
            k.update(status="selesai", pesan="Posisi kamera diperbarui.")
        return k
