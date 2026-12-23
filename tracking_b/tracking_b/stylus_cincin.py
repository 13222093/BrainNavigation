"""
stylus_cincin.py
================
Deteksi dan pose untuk stylus cincin: tiga manik menyala yang sesumbu dengan ujung stylus.

    ujung (0) --- HIJAU (42) --- [gagang] --- MERAH (145) --- KUNING (205)     mm dari ujung

Bedanya dengan stylus T (3 LED di satu muka):
    - manik terlihat dari semua sisi, jadi stylus boleh diputar bebas;
    - cukup 2 dari 3 manik terlihat, karena ujung ada di garis yang sama;
    - identitas manik dari jarak (103, 60, 163 mm semuanya beda) dan warna;
    - putaran pada sumbu sendiri tidak diukur dan tidak dibutuhkan.

Alur satu frame: kandidat() per kamera -> cocokkan() pasangan kiri-kanan dan identitas -> pose()
di piksel (5 derajat bebas) dengan koreksi letak titik tengah manik terhadap kemiringan.

Nama slot mengikuti tracker_core (urutan hue): red = merah, green = kuning, blue = hijau.
Ukuran manik sama dengan stylus_hw/cincin/cad/ukuran.py.
"""

import itertools
import os

import cv2
import numpy as np

NAMA = ("red", "green", "blue")
LETAK = np.array([145.0, 205.0, 42.0])        # mm dari ujung, urut NAMA
R_MANIK, H_MANIK, R_TABUNG = 9.0, 6.8, 5.9    # jari-jari bola, setengah panjang yang tampak, jari-jari tabung (mm)

CHROMA_MIN = 38          # selisih kanal terbesar-terkecil (0-255) terendah untuk manik
TOL_JARAK = 5.0          # mm, beda jarak antar-manik dengan model
TOL_EPIPOLAR = 3.0       # px
DERAU_PX = 0.3           # derau titik tengah untuk perkiraan galat ujung
MAKS_DUGA = 5.0          # mm; di atas ini posisi ujung tidak dikeluarkan
UJUNG_KE_KAMERA = 20.0   # derajat; ujung menghadap kamera lebih lurus dari ini = posisi tidak dikeluarkan
RENTANG_Z = (250.0, 3500.0)
HUE_AWAL = np.array([0.0, 18.0, 62.0])        # skala OpenCV, merah di sekitar 0
HUE_TOL = np.array([13.0, 12.0, 28.0])
MAKS_KANDIDAT = 12


# ---------------------------------------------------------------------------
# BENTUK MANIK: letak titik tengah siluet dan luasnya terhadap kemiringan
# ---------------------------------------------------------------------------
def tabel_siluet(R=R_MANIK, h=H_MANIK, rb=R_TABUNG, n=121, langkah=5):
    """Sudut antara sumbu (ke ekor) dan arah kamera -> geser titik tengah siluet (mm, sepanjang bayangan sumbu) dan luas (mm2)."""
    g = (np.arange(n) + 0.5) / n * 2 * R - R
    u, w = np.meshgrid(g, g)
    d = np.sqrt(np.maximum(R * R - u * u - w * w, 0.0))
    bola = u * u + w * w < R * R
    sudut = np.arange(0, 181, langkah)
    geser, luas = [], []
    for th in np.radians(sudut):
        S, C = np.sin(th), np.cos(th)
        s = u * S + d * C                                       # koordinat sumbu titik bola yang menghadap kamera
        tampak = bola & (np.abs(s) <= h)
        # tabung hitam di kedua sisi: |P|^2 - s^2 = rb^2, P = (u, w, z), s = u S + z C
        a, b, c = 1 - C * C, -2 * u * S * C, u * u + w * w - (u * S) ** 2 - rb * rb
        if a > 1e-9:
            disk = b * b - 4 * a * c
            z = np.where(disk > 0, (-b + np.sqrt(np.maximum(disk, 0))) / (2 * a), -1e9)
            tampak &= ~((np.abs(u * S + z * C) > h) & (z > d))
        else:
            tampak &= w * w + u * u > rb * rb
        m = tampak.sum()
        geser.append(float(u[tampak].mean()) if m else 0.0)
        luas.append(float(m) * (2 * R / n) ** 2)
    return sudut.astype(float), np.array(geser), np.array(luas)


_SUDUT, _GESER, _LUAS = tabel_siluet()


# ---------------------------------------------------------------------------
# DETEKSI PER KAMERA
# ---------------------------------------------------------------------------
def _hue(bgr):
    """Hue OpenCV (0-179) dengan merah di sekitar 0 (170 -> -10)."""
    h = float(cv2.cvtColor(np.uint8([[np.clip(bgr, 0, 255)]]), cv2.COLOR_BGR2HSV)[0, 0, 0])
    return h - 180.0 if h >= 150 else h


def _chroma(bgr):
    b, g, r = cv2.split(bgr)
    return cv2.subtract(cv2.max(cv2.max(b, g), r), cv2.min(cv2.min(b, g), r))


TANGGA = (60, 85, 115, 150, 190, 225)       # latar berwarna yang menyatu dengan manik lepas di ambang yang lebih tinggi
_TUTUP = np.ones((3, 3), np.uint8)


def _kotak_manik(c, chroma_min):
    """Kotak (x, y, w, h) gumpalan seukuran manik di citra chroma setengah ukuran."""
    H, W = c.shape
    hasil, antre = [], [(0, 0, W, H, chroma_min)]
    while antre:
        x0, y0, w0, h0, ambang = antre.pop()
        q = c[y0:y0 + h0, x0:x0 + w0]
        m = cv2.morphologyEx((q >= ambang).astype(np.uint8), cv2.MORPH_CLOSE, _TUTUP)
        n, _, st, _ = cv2.connectedComponentsWithStats(m)
        naik = next((t for t in TANGGA if t > ambang), None)
        for x, y, w, h, a in st[1:500].tolist():
            if a < 5:
                continue
            X, Y = x0 + x, y0 + y
            wajar = a <= 3000 and max(w, h) <= 2.6 * min(w, h) and a >= 0.4 * w * h
            tepi = X <= 0 or Y <= 0 or X + w >= W or Y + h >= H             # terpotong tepi gambar: titik tengahnya salah
            if wajar and not tepi:
                hasil.append((X, Y, w, h))
            elif naik is not None and w * h > 60 and q[y:y + h, x:x + w].max() >= naik:
                antre.append((X, Y, w, h, naik))
    return hasil


def _beda_warna(roi, q, dl, ambang_inti, tepi):
    """Bobot 0-1 per piksel: seberapa dekat arah warnanya ke inti manik dibanding ke latar. None kalau latarnya netral."""
    v = roi.astype(np.float32)
    v -= v.min(axis=2, keepdims=True)
    v /= np.sqrt((v * v).sum(axis=2, keepdims=True)) + 1e-3
    inti = v[dl][q[dl] >= ambang_inti]
    berwarna = tepi > 14
    if len(inti) == 0 or berwarna.mean() < 0.08:
        return None
    inti = inti.mean(axis=0)
    inti /= np.linalg.norm(inti)
    sudut = np.degrees(np.arccos(np.clip(v @ inti, -1, 1)))
    s_tepi = np.concatenate((sudut[0], sudut[-1], sudut[:, 0], sudut[:, -1]))[berwarna]
    batas = float(np.percentile(s_tepi, 10))
    if batas < 9.0:                                               # latar sewarna dengan manik: tidak bisa dipisah lewat warna
        return None
    batas = min(batas, 45.0)
    return np.clip((0.85 * batas - sudut) / (0.3 * batas), 0, 1)


def kandidat(frame, chroma_min=CHROMA_MIN, kotak=None):
    """Semua gumpalan berwarna yang bentuknya mungkin manik: (n, 5) kolom u, v, luas px, hue, chroma.

    Dipakai chroma (kanal terbesar dikurangi terkecil), bukan terang: kertas, sarung tangan, dan lampu putih
    punya chroma hampir nol walaupun jauh lebih terang dari manik. kotak = (x0, y0, x1, y1) bagian gambar yang dicari."""
    if kotak is not None:
        X0, Y0 = max(int(kotak[0]) & ~1, 0), max(int(kotak[1]) & ~1, 0)
        frame = frame[Y0:int(kotak[3]), X0:int(kotak[2])]
        if min(frame.shape[:2]) < 24:
            return np.zeros((0, 5))
        K = kandidat(frame, chroma_min)
        K[:, :2] += (X0, Y0)
        return K
    H, W = frame.shape[:2]
    kecil = _chroma(cv2.resize(frame, (W // 2, H // 2), interpolation=cv2.INTER_AREA))
    hasil = []
    for x, y, w, h in _kotak_manik(kecil, chroma_min):
        p = int(0.45 * max(w, h)) + 3
        x0, y0, x1, y1 = max(2 * (x - p), 0), max(2 * (y - p), 0), min(2 * (x + w + p), W), min(2 * (y + h + p), H)
        roi = frame[y0:y1, x0:x1]
        c = _chroma(roi)
        q = c.astype(np.float32)
        dl = (slice(2 * y - y0, 2 * (y + h) - y0), slice(2 * x - x0, 2 * (x + w) - x0))      # kotak gumpalan di dalam roi
        urut = np.sort(q[dl], axis=None)
        atas = float(urut[int(0.9 * (urut.size - 1))])
        tepi = np.concatenate((q[0], q[-1], q[:, 0], q[:, -1]))
        latar = float(np.median(tepi))
        derau = 1.48 * float(np.median(np.abs(tepi - latar)))
        if atas - latar < 0.6 * chroma_min:
            continue
        # latar yang ikut berwarna (kain hijau, kulit) dibuang lewat arah warnanya, supaya tepi manik tidak menyatu dengannya
        beda = _beda_warna(roi, q, dl, latar + 0.6 * (atas - latar), tepi)
        if beda is not None:
            q = q * beda
            latar, derau = 0.0, min(derau, 2.0)
        # ambang rendah: yang dicari siluet utuh. Sisi manik yang jauh dari LED bisa hanya separuh terang puncaknya,
        # dan ambang tinggi (0,7 di mode adaptif) akan menggeser titik tengah ke sisi yang terang
        lo = latar + max(0.10 * (atas - latar), 8.0, 4.0 * derau)
        hi = lo + 0.12 * (atas - latar)
        bobot = np.clip((q - lo) / (hi - lo), 0, 1)
        m = cv2.morphologyEx((bobot > 0).astype(np.uint8), cv2.MORPH_CLOSE, _TUTUP)
        _, lab = cv2.connectedComponents(m)
        isi = np.bincount(lab[dl].ravel())
        isi[0] = 0
        if isi.sum() == 0:
            continue
        m = (lab == int(isi.argmax())).astype(np.uint8)
        bobot *= m
        # inti yang kelewat terang jadi putih (chroma turun): lubang TERANG diisi, lubang gelap (tabung hitam) tidak
        terang = roi.max(axis=2)
        if int(terang[dl].max()) >= 245:
            kontur, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            penuh = np.zeros_like(m)
            cv2.drawContours(penuh, kontur, -1, 1, -1)
            bobot[(cv2.erode(penuh, _TUTUP) > 0) & (terang >= 215)] = 1.0
        M = cv2.moments(bobot)
        if M["m00"] < 8:
            continue
        pilih = (q >= latar + 0.5 * (atas - latar)) & (m > 0)
        if not pilih.any():
            continue
        hasil.append((x0 + M["m10"] / M["m00"], y0 + M["m01"] / M["m00"], M["m00"], _hue(roi[pilih].mean(axis=0)), atas))
    hasil.sort(key=lambda k: -k[4] * np.sqrt(k[2]))
    return np.array(hasil[:MAKS_KANDIDAT], float).reshape(-1, 5)


# ---------------------------------------------------------------------------
# MODEL
# ---------------------------------------------------------------------------
def model_bawaan():
    """Model dari gambar CAD (dipakai selama stylus belum diukur). Return model (3, 3), p_tip (3,)."""
    pusat = LETAK.mean()
    return np.c_[LETAK - pusat, np.zeros((3, 2))], np.array([-pusat, 0.0, 0.0])


def segaris(model, batas_mm=5.0):
    P = np.asarray(model, float) - np.mean(model, axis=0)
    arah = np.linalg.svd(P)[2][0]
    return bool(np.linalg.norm(P - np.outer(P @ arah, arah), axis=1).max() < batas_mm)


def _putar(a, b):
    """Rotasi terkecil yang membawa vektor satuan a ke b."""
    v, c = np.cross(a, b), float(a @ b)
    if c < -0.999999:
        s = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
        s /= np.linalg.norm(s)
        return 2 * np.outer(s, s) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


class Titik(dict):
    """dict nama -> titik 3D (mm) seperti triangulate_all, ditambah pose lengkap kalau stylus dikenali."""
    pose = None


class Pelacak:
    """Satu stylus cincin dilihat dua kamera."""

    def __init__(self, calib, model=None, p_tip=None):
        self.set_model(*(model_bawaan() if model is None else (model, p_tip)))
        self.K = [np.asarray(calib[k], float) for k in ("K_l", "K_r")]
        self.dist = [np.asarray(calib[k], float) for k in ("dist_l", "dist_r")]
        R, T = np.asarray(calib["R"], float), np.ravel(calib["T"]).astype(float)
        self.Rc, self.Tc = [np.eye(3), R], [np.zeros(3), T]
        self.pusat = [np.zeros(3), -R.T @ T]                     # letak kamera di koordinat kamera kiri
        self.f = [float(k[0, 0] + k[1, 1]) / 2 for k in self.K]
        self.hue = [HUE_AWAL.copy(), HUE_AWAL.copy()]
        self.belajar = 0
        self.lama = self.arah_lama = None                         # pose terakhir: titik tengah model dan arah ke ekor
        self.kandidat = None

    def set_model(self, model, p_tip=None):
        model = np.asarray(model, float)
        self.model = model
        self.tengah = model.mean(axis=0)
        e = model[1] - model[2]                                   # hijau -> kuning = ke arah ekor
        self.e = e / np.linalg.norm(e)
        self.s = (model - self.tengah) @ self.e                   # letak manik di sumbu
        self.p_tip = None if p_tip is None else np.asarray(p_tip, float)
        self.s_ujung = 0.0 if p_tip is None else float((self.p_tip - self.tengah) @ self.e)

    # --- pasangan kiri-kanan dan identitas
    def _lurus(self, k, uv):
        return cv2.undistortPoints(np.asarray(uv, float).reshape(-1, 1, 2), self.K[k], self.dist[k]).reshape(-1, 2)

    def pasangan(self, A, B):
        """Titik 3D dari semua pasangan kandidat yang masuk akal: daftar (i, j, X, hue kiri, hue kanan)."""
        if len(A) == 0 or len(B) == 0:
            return []
        a, b = self._lurus(0, A[:, :2]), self._lurus(1, B[:, :2])
        I, J = np.meshgrid(np.arange(len(A)), np.arange(len(B)), indexing="ij")
        I, J = I.ravel(), J.ravel()
        X = cv2.triangulatePoints(np.eye(3, 4), np.c_[self.Rc[1], self.Tc[1]], a[I].T, b[J].T)
        with np.errstate(divide="ignore", invalid="ignore"):
            X = (X[:3] / X[3]).T
            Y = X @ self.Rc[1].T + self.Tc[1]
            e = np.hypot(*(self.f[0] * (X[:, :2] / X[:, 2:] - a[I])).T) + np.hypot(*(self.f[1] * (Y[:, :2] / Y[:, 2:] - b[J])).T)
            rl = np.sqrt(A[I, 2] / np.pi) * X[:, 2] / self.f[0]
            rr = np.sqrt(B[J, 2] / np.pi) * Y[:, 2] / self.f[1]
        baik = (np.isfinite(e) & (e < 2 * TOL_EPIPOLAR) & (X[:, 2] > RENTANG_Z[0]) & (X[:, 2] < RENTANG_Z[1]) & (np.maximum(rl, rr) < 1.45 * R_MANIK)
                & (np.minimum(rl, rr) > 0.4 * R_MANIK) & (np.abs(A[I, 3] - B[J, 3]) < 22))
        return [(int(i), int(j), x, float(A[i, 3]), float(B[j, 3])) for i, j, x in zip(I[baik], J[baik], X[baik])]

    def cocokkan(self, A, B):
        """Pilih pasangan yang jaraknya cocok dengan stylus. Return {nomor manik: (i, j, X)} atau {}."""
        P = self.pasangan(A, B)
        if len(P) < 2:
            return {}
        X = np.array([p[2] for p in P])
        beda = lambda p, m: max(abs(p[3] - self.hue[0][m]), abs(p[4] - self.hue[1][m])) / HUE_TOL[m]      # noqa: E731
        biaya = np.array([[beda(p, m) for m in range(3)] for p in P])
        jarak = np.linalg.norm(X[:, None] - X[None], axis=2)
        terbaik, nilai_terbaik = {}, 1e9
        for m, n in ((0, 1), (0, 2), (1, 2)):
            k = 3 - m - n
            L = abs(self.s[m] - self.s[n])
            for a, b in zip(*np.nonzero(np.abs(jarak - L) < TOL_JARAK)):
                if P[a][0] == P[b][0] or P[a][1] == P[b][1]:
                    continue
                arah = (X[b] - X[a]) / (self.s[n] - self.s[m])
                duga = X[a] + arah * (self.s[k] - self.s[m])
                d3 = np.linalg.norm(X - duga, axis=1)
                d3[[a, b]] = 1e9
                c = int(d3.argmin())
                ada3 = d3[c] < 8.0 and P[c][0] not in (P[a][0], P[b][0]) and P[c][1] not in (P[a][1], P[b][1])
                bw = [biaya[a, m], biaya[b, n]] + ([biaya[c, k]] if ada3 else [])
                # dua manik saja: warnanya harus benar. tiga manik dengan jarak pas: urutan hue saja cukup
                if ada3:
                    h = {m: P[a][3] + P[a][4], n: P[b][3] + P[b][4], k: P[c][3] + P[c][4]}
                    if not h[0] < h[1] < h[2]:
                        continue
                    nilai = -3.0 + 0.4 * min(max(bw), 2.0) + 0.1 * (abs(jarak[a, b] - L) + d3[c])
                else:
                    if max(bw) > 1.0 or (m, n) == (0, 1) and P[b][3] + P[b][4] - P[a][3] - P[a][4] < 8:
                        continue
                    nilai = 0.6 * max(bw) + 0.1 * abs(jarak[a, b] - L)
                if self.lama is not None:                         # dekat dengan pose sebelumnya lebih dipercaya
                    nilai += 0.3 * min(np.linalg.norm(X[a] + arah * (0 - self.s[m]) - self.lama) / 60.0, 1.0)
                if nilai < nilai_terbaik:
                    nilai_terbaik = nilai
                    terbaik = {m: (P[a][0], P[a][1], X[a]), n: (P[b][0], P[b][1], X[b])}
                    if ada3:
                        terbaik[k] = (P[c][0], P[c][1], X[c])
        if len(terbaik) == 3:                                     # pelajari warna manik di kamera ini
            self.belajar += 1
            w = max(1.0 / self.belajar, 0.05)
            for m, (i, j, _) in terbaik.items():
                self.hue[0][m] += w * (A[i, 3] - self.hue[0][m])
                self.hue[1][m] += w * (B[j, 3] - self.hue[1][m])
        return terbaik

    def jendela(self, ukuran, tepi=90):
        """Kotak pencarian per kamera di sekitar pose terakhir, atau None kalau stylus belum terkunci."""
        if self.lama is None or self.arah_lama is None:
            return None, None
        X = self.lama + self.arah_lama * self.s[:, None]
        out = []
        for k in (0, 1):
            Q = cv2.projectPoints(X.reshape(-1, 1, 3), cv2.Rodrigues(self.Rc[k])[0], self.Tc[k], self.K[k], self.dist[k])[0].reshape(-1, 2)
            out.append((max(Q[:, 0].min() - tepi, 0), max(Q[:, 1].min() - tepi, 0), min(Q[:, 0].max() + tepi, ukuran[0]), min(Q[:, 1].max() + tepi, ukuran[1])))
        return out

    def lacak(self, fl, fr):
        """Dua gambar -> Titik. Cari dulu di sekitar posisi terakhir (cepat), baru seluruh gambar kalau kurang dari 3 manik."""
        J = self.jendela((fl.shape[1], fl.shape[0]))
        if J[0] is not None:
            self.kandidat = kandidat(fl, kotak=J[0]), kandidat(fr, kotak=J[1])
            simpan = self.lama, self.arah_lama
            out = self.frame(*self.kandidat)
            if out.pose is not None and out.pose["n_led"] == 3:
                return out
            self.lama, self.arah_lama = simpan
        self.kandidat = kandidat(fl), kandidat(fr)
        return self.frame(*self.kandidat)

    # --- letak titik tengah siluet
    def geser(self, X, a, k):
        """Vektor 3D dari pusat manik X ke titik tengah siluetnya di kamera k, dan luas siluet yang diharapkan (px)."""
        D = self.pusat[k] - X
        jauh = np.linalg.norm(D)
        D = D / jauh
        c = float(np.clip(a @ D, -1, 1))
        U = a - c * D
        n = np.linalg.norm(U)
        th = np.degrees(np.arccos(c))
        z = float((self.Rc[k] @ X + self.Tc[k])[2])
        return (np.interp(th, _SUDUT, _GESER) * U / n if n > 1e-6 else np.zeros(3)), float(np.interp(th, _SUDUT, _LUAS)) * (self.f[k] / z) ** 2

    # --- pose di piksel
    def _cocok(self, amat, c, a):
        """Gauss-Newton di piksel. Return titik tengah, arah, dua sumbu tegak lurusnya, matriks normal, sisa RMS (px)."""
        for _ in range(6):
            e1 = np.cross(a, [0, 0, 1.0] if abs(a[2]) < 0.9 else [1.0, 0, 0])
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(a, e1)
            J, r = np.zeros((2 * len(amat), 5)), np.zeros(2 * len(amat))
            for i, (si, k, uv, _, _) in enumerate(amat):
                Xi = c + a * si
                Q = self.Rc[k] @ (Xi + self.geser(Xi, a, k)[0]) + self.Tc[k]
                f = self.f[k]
                r[2 * i:2 * i + 2] = f * (Q[:2] / Q[2] - uv)
                G = f * np.array([[1 / Q[2], 0, -Q[0] / Q[2] ** 2], [0, 1 / Q[2], -Q[1] / Q[2] ** 2]]) @ self.Rc[k]
                J[2 * i:2 * i + 2] = np.c_[G, G @ np.c_[e1, e2] * si]
            N = J.T @ J
            d = -np.linalg.solve(N + 1e-9 * np.trace(N) * np.eye(5), J.T @ r)
            c = c + d[:3]
            a = a + e1 * d[3] + e2 * d[4]
            a /= np.linalg.norm(a)
            if np.abs(d[:3]).max() < 1e-3 and np.abs(d[3:]).max() < 1e-6:
                break
        return c, a, e1, e2, N, float(np.sqrt(np.mean(r ** 2)))

    def pose(self, A, B, pilih):
        """Titik tengah c dan arah a (5 derajat bebas) yang paling cocok dengan piksel di kedua kamera."""
        m = sorted(pilih, key=lambda q: self.s[q])
        X = np.array([pilih[q][2] for q in m])
        s = self.s[m]
        s0, a = s.mean(), (X[-1] - X[0])
        a = a / np.linalg.norm(a)
        c = X.mean(axis=0)
        amat = []                                                 # (letak di sumbu, kamera, titik lurus, luas)
        for q in m:
            for k, (K, idx) in enumerate(((A, pilih[q][0]), (B, pilih[q][1]))):
                amat.append((self.s[q] - s0, k, self._lurus(k, K[idx, :2])[0], K[idx, 2], q))
        # manik yang tertutup sebagian: titik tengahnya bergeser, dilepas kalau sisanya masih cukup
        rasio = [luas / self.geser(c + a * si, a, k)[1] for si, k, _, luas, _ in amat]
        utuh = {q: min(r for r, o in zip(rasio, amat) if o[4] == q) for q in m}
        tengah = sorted(utuh.values())[1] if len(m) == 3 else 1.0
        if len(m) == 3 and min(utuh.values()) < 0.8 * tengah:
            buang = min(utuh, key=utuh.get)
            amat = [o for o in amat if o[4] != buang]
        c, a, e1, e2, N, rms_px = self._cocok(amat, c, a)
        if len({o[4] for o in amat}) == 3 and rms_px > 0.45:      # satu manik menyatu dengan benda di belakangnya: coba lepas satu
            coba = [(self._cocok([o for o in amat if o[4] != q], c, a), q) for q in m]
            (c1, a1, f1, f2, N1, r1), q = min(coba, key=lambda h: h[0][5])
            if r1 < 0.35 * rms_px:
                c, a, e1, e2, N, rms_px, amat = c1, a1, f1, f2, N1, r1, [o for o in amat if o[4] != q]
        z = float(c[2])
        L = self.s_ujung - s0
        T = np.c_[np.eye(3), e1 * L, e2 * L]
        n = 2 * len(amat)
        sigma = max(DERAU_PX, rms_px * np.sqrt(n / (n - 5)))      # sisa yang besar berarti titik tengahnya tidak bisa dipercaya
        duga = float(np.sqrt(np.trace(T @ np.linalg.solve(N + 1e-12 * np.eye(5), T.T)))) * sigma
        # sumbu hampir menunjuk ke kamera: siluet tinggal sabit tipis, koreksinya kurang pasti
        miring = min(np.degrees(np.arccos(abs(float(a @ (self.pusat[k] - c))) / np.linalg.norm(self.pusat[k] - c))) for k in (0, 1))
        duga = float(np.hypot(duga, 2.0 * max(0.0, (40.0 - miring) / 15.0)))
        # ujung menghadap kamera: gagang menutup manik belakang, galatnya bisa 5-6 mm tanpa ketahuan, jadi dibuang
        if miring < UJUNG_KE_KAMERA and min(float(a @ (self.pusat[k] - c)) for k in (0, 1)) < 0:
            duga = max(duga, 2 * MAKS_DUGA)
        # tinggal dua manik dan luasnya timpang: satu mungkin tertutup sebagian, geserannya terbawa sampai ke ujung
        sisa = sorted(utuh[q] for q in {o[4] for o in amat})
        if len(sisa) == 2 and sisa[0] < 0.82 * sisa[1]:
            lengan = max(abs(self.s_ujung - self.s[q]) for q in {o[4] for o in amat}) / abs(np.ptp([o[0] for o in amat]))
            duga = float(np.hypot(duga, R_MANIK * (1 - sisa[0] / sisa[1]) * lengan))
        R = _putar(self.e, a)
        pusat = c - a * s0                                        # letak self.tengah di koordinat kamera
        return {"R": R, "t": pusat - R @ self.tengah, "tip": c + a * L, "arah": -a, "n_led": len({o[4] for o in amat}), "rms_px": rms_px,
                "rms": rms_px * z / self.f[0], "duga_mm": duga, "rasio": {NAMA[q]: round(float(v), 2) for q, v in utuh.items()}, "tertutup": [NAMA[q] for q in m if utuh[q] < 0.72 * max(tengah, 0.7)]}

    def frame(self, A, B):
        """Kandidat dua kamera -> Titik (3D per manik, sudah dikoreksi kemiringan) dengan .pose."""
        out = Titik({n: None for n in NAMA})
        out.pasangan, out.piksel = {}, {}
        pilih = self.cocokkan(A, B)
        if not pilih:
            self.lama = self.arah_lama = None
            return out
        p = self.pose(A, B, pilih)
        a = -p["arah"]
        for q, (i, j, X) in pilih.items():
            uv, px = [], []
            for k, (K, idx) in enumerate(((A, i), (B, j))):
                Q0, Q1 = (self.Rc[k] @ V + self.Tc[k] for V in (X, X + self.geser(X, a, k)[0]))
                d = Q1[:2] / Q1[2] - Q0[:2] / Q0[2]
                uv.append(self._lurus(k, K[idx, :2])[0] - d)
                px.append(K[idx, :2] - d * [self.K[k][0, 0], self.K[k][1, 1]])
            Y = cv2.triangulatePoints(np.eye(3, 4), np.c_[self.Rc[1], self.Tc[1]], uv[0].reshape(2, 1), uv[1].reshape(2, 1)).ravel()
            out[NAMA[q]] = Y[:3] / Y[3]
            out.pasangan[NAMA[q]], out.piksel[NAMA[q]] = (i, j), px
        out.pose = p
        self.lama, self.arah_lama = p["t"] + p["R"] @ self.tengah, a
        return out


# ---------------------------------------------------------------------------
# PENGGANTI detect_leds / triangulate_all DI tracker_core (LED_DETECT = "manik")
# ---------------------------------------------------------------------------
_terakhir = {}          # kamera -> (dict deteksi, kandidat)
_pelacak = {}           # satu Pelacak per kalibrasi


def deteksi(frame, cam="L"):
    """Sama bentuknya dengan tracker_core.detect_leds: nama dari hue terdekat, dan jumlah gumpalan.

    Kalau stylus sudah terkunci di frame sebelumnya, yang dicari hanya kotak di sekitarnya (lebih cepat);
    triangulasi() mengulang di seluruh gambar kalau hasilnya kurang dari tiga manik."""
    k = 0 if cam == "L" else 1
    p = next(iter(_pelacak.values()), None)
    kotak = p.jendela((frame.shape[1], frame.shape[0]))[k] if p is not None else None
    K = kandidat(frame, kotak=kotak)
    hue = HUE_AWAL if p is None else p.hue[k]
    dets, bebas = {n: None for n in NAMA}, list(range(len(K)))
    for q in np.argsort([min([abs(K[i, 3] - hue[m]) / HUE_TOL[m] for i in bebas] or [9.0]) for m in range(3)]):
        cocok = [i for i in bebas if abs(K[i, 3] - hue[q]) <= HUE_TOL[q]]
        if cocok:
            i = min(cocok)                                        # kandidat sudah urut dari yang paling meyakinkan
            dets[NAMA[q]] = tuple(K[i, :3])
            bebas.remove(i)
    _terakhir[cam] = (dets, K, frame if kotak is not None else None)
    return dets, {n: (0 if dets[n] is None else (2 if len(K) > 3 else 1)) for n in NAMA}


def pakai_model(calib, model=None, p_tip=None):
    """Pasang model stylus (hasil ukur) untuk kalibrasi ini."""
    _pelacak.clear()
    _terakhir.clear()
    p = _pelacak[id(calib)] = Pelacak(calib, model, p_tip)
    p.calib = calib                                               # id() hanya unik selama objeknya masih ada
    return p


def triangulasi(det_l, det_r, calib):
    """Pengganti triangulate_all. dict deteksi yang diberikan diperbaiki di tempat: isinya jadi manik yang benar-benar
    cocok, dengan piksel PUSAT manik (geseran siluet karena kemiringan sudah dibuang)."""
    p = _pelacak.get(id(calib)) or pakai_model(calib)
    baru = [_terakhir.get(c) for c in "LR"]
    asli = [t is not None and t[0] is d for t, d in zip(baru, (det_l, det_r))]
    A, B = (t[1] if ok else _dari_dict(d) for t, ok, d in zip(baru, asli, (det_l, det_r)))
    simpan = p.lama, p.arah_lama
    out = p.frame(A, B)
    if (out.pose is None or out.pose["n_led"] < 3) and all(asli) and any(t[2] is not None for t in baru):
        A, B = (t[1] if t[2] is None else kandidat(t[2]) for t in baru)
        p.lama, p.arah_lama = simpan
        out = p.frame(A, B)
    if out.pose is not None:
        for n in NAMA:
            i, j = out.pasangan.get(n, (None, None))
            det_l[n] = det_r[n] = None
            if i is not None:
                (ul, ur) = out.piksel[n]
                det_l[n], det_r[n] = (ul[0], ul[1], A[i, 2]), (ur[0], ur[1], B[j, 2])
    return out


def _dari_dict(d):
    return np.array([(*d[n][:3], HUE_AWAL[q], 100.0) for q, n in enumerate(NAMA) if d.get(n) is not None], float).reshape(-1, 5)


class TrackerCincin:
    """Pengganti geometri.StylusTracker untuk model segaris; bentuk hasil update() sama."""

    def __init__(self, model, p_tip=None, max_rms_mm=1.5):
        self.model = np.asarray(model, float)
        self.p_tip = None if p_tip is None else np.asarray(p_tip, float)
        self.max_rms = max_rms_mm
        self.last_tip = self.last_ok_time = None

    def update(self, pts, t_now=None, dets=None):               # dets hanya dipakai stylus T
        ada = [n for n in NAMA if pts.get(n) is not None and np.all(np.isfinite(pts[n]))]
        out = {"status": "PARTIAL" if len(ada) else "LOST", "R": None, "t": None, "tip": None, "rms": None, "n_led": len(ada),
               "dist_err": None, "duga_mm": None}
        p = getattr(pts, "pose", None)
        if p is None and len(ada) >= 2:                           # titik 3D saja (tanpa piksel): garis lurus lewat titik
            p = self._dari_titik({n: np.asarray(pts[n], float) for n in ada})
        if p is None:
            return out
        P = {n: pts[n] for n in ada}
        out["dist_err"] = max([abs(np.linalg.norm(P[a] - P[b]) - np.linalg.norm(self.model[NAMA.index(a)] - self.model[NAMA.index(b)]))
                               for a, b in itertools.combinations(ada, 2)] or [0.0])
        out.update(R=p["R"], t=p["t"], rms=p["rms"], duga_mm=p.get("duga_mm"), n_led=p.get("n_led", len(ada)))
        if p["rms"] > self.max_rms or not np.isfinite(p["rms"]) or (p.get("duga_mm") or 0.0) > MAKS_DUGA:
            return dict(out, status="PARTIAL")
        out["status"] = "TRACKING"
        if self.p_tip is not None:
            out["tip"] = p["R"] @ self.p_tip + p["t"]
            self.last_tip, self.last_ok_time = out["tip"], t_now
        return out

    def _dari_titik(self, P):
        q = sorted((NAMA.index(n) for n in P), key=lambda i: (self.model[i] - self.model[2]) @ (self.model[1] - self.model[2]))
        M, X = self.model[q], np.array([P[NAMA[i]] for i in q])
        e = (self.model[1] - self.model[2]) / np.linalg.norm(self.model[1] - self.model[2])
        s = (M - M.mean(axis=0)) @ e
        a = ((X - X.mean(axis=0)) * s[:, None]).sum(axis=0)
        a /= np.linalg.norm(a)
        R = _putar(e, a)
        t = X.mean(axis=0) - R @ M.mean(axis=0)
        sisa = np.linalg.norm(M @ R.T + t - X, axis=1)
        if np.abs(np.linalg.norm(X[-1] - X[0]) - abs(s[-1] - s[0])) > TOL_JARAK:
            return None
        return {"R": R, "t": t, "rms": float(np.sqrt(np.mean(sisa ** 2)))}
