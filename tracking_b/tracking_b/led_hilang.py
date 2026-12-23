"""
led_hilang.py
=============
Ujung stylus T saat satu LED tertutup. Dipakai geometri.StylusTracker kalau cara biasa (3 LED terlihat di
kedua kamera) gagal, dan hanya kalau stylus masih terkunci <= UMUR_MAKS_S yang lalu.

    Kuning tertutup          : merah + hijau hampir segaris dengan ujung, jadi ujung tetap bisa dihitung.
    Satu LED tertutup di
    satu kamera saja         : kamera satunya masih melihatnya; pose dicocokkan ke 5 titik piksel yang ada.
    Hijau / merah tertutup
    di DUA kamera            : putaran di garis dua LED yang tersisa tidak terlihat, ujung TIDAK dikeluarkan.

Aturan terakhir tidak ditulis khusus: perkiraan galat ujung (duga_mm) otomatis membesar jadi puluhan mm, lalu
ditolak oleh MAKS_DUGA_MM. Matikan semuanya dengan LED_HILANG = 0 di config.py.
"""

import itertools

import cv2
import numpy as np

NAMA = ("red", "green", "blue")
FISIK = {"red": "merah", "green": "kuning", "blue": "hijau"}      # slot -> warna LED stylus T
UMUR_MAKS_S = 0.3         # lebih lama hilang dari ini: tunggu 3 LED lagi (sama dengan batas Kalman)
TOL_JARAK_MM = 3.0        # jarak dua LED harus cocok dengan model (sama dengan StylusTracker)
DERAU_PX = 0.3            # derau titik tengah LED, piksel
MAKS_PX = 1.0             # sisa pencocokan terbesar, piksel RMS (foto papan catur kamera asli: 99% di bawah 0,41)
MAKS_DUGA_MM = 3.0        # perkiraan galat ujung terbesar yang masih dikeluarkan
PUTAR_BEBAS = np.radians(30.0)       # ketidakpastian putaran di garis dua LED kalau tidak ada LED ketiga
GERBANG_PX = 60.0         # titik terang sejauh ini dari tempat LED terakhir masih dianggap LED yang sama
LOMPAT_PUTAR, LOMPAT_GESER = (30.0, 720.0), (30.0, 2000.0)        # batas gerak tangan: dasar + laju x waktu (derajat, mm)
PUTAR_GARIS = 8.0         # batas putaran di garis dua LED sejak pose terakhir (derajat); lebih dari ini dianggap pantulan
MAKS_SEBAGIAN_S = 1.0     # LED ketiga dari satu kamera hanya dipercaya selama ini sejak 3 LED terakhir terlihat (rekaman 15 Des: maks 0,79 s)
KEMBAR = (20.0, 300.0)    # jawaban lain sedekat ini (derajat + derajat/s x waktu) juga mungkin benar: jangan memilih
BEDA_UJUNG_MM = 3.0       # dua jawaban yang sama-sama cocok tapi ujungnya sejauh ini: ragu, tidak dikeluarkan


def _rot(w):
    return cv2.Rodrigues(np.asarray(w, float))[0]


def _rot_terkecil(a, b):
    """Rotasi terkecil yang membawa arah a ke arah b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v = np.cross(a, b)
    s = np.linalg.norm(v)
    if s < 1e-9:
        return np.eye(3) if a @ b > 0 else None
    return _rot(v / s * np.arctan2(s, a @ b))


def _sudut(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))


class LedHilang:
    def __init__(self, model, p_tip, calib):
        self.M = dict(zip(NAMA, np.asarray(model, float)))
        self.ujung = np.asarray(p_tip, float)
        self.K = [np.asarray(calib[k], float) for k in ("K_l", "K_r")]
        self.dist = [calib["dist_l"], calib["dist_r"]]
        self.Rc = [np.eye(3), np.asarray(calib["R"], float)]
        self.Tc = [np.zeros(3), np.asarray(calib["T"], float).ravel()]
        self.P = [np.c_[R, T] for R, T in zip(self.Rc, self.Tc)]
        self.f = float(np.mean([K[i, i] for K in self.K for i in (0, 1)]))

    # --- kamera (titik disimpan "lurus": distorsi dibuang, satuan z = 1)
    def _lurus(self, k, d):
        return cv2.undistortPoints(np.array([[[d[0], d[1]]]], float), self.K[k], self.dist[k]).ravel()

    def _lihat(self, k, X):
        Q = self.Rc[k] @ X + self.Tc[k]
        return Q[:2] / Q[2]

    def _tri(self, a, b):
        X = cv2.triangulatePoints(self.P[0], self.P[1], a.reshape(2, 1), b.reshape(2, 1)).ravel()
        return X[:3] / X[3] if abs(X[3]) > 1e-12 else np.full(3, np.nan)

    # --- LED mana titik ini?
    def _label(self, titik, R0, t0):
        """Dua dugaan: dari warna, dan dari tempat LED terakhir terlihat. Keduanya diuji dengan jarak dan piksel."""
        dekat = []
        for k in (0, 1):
            duga = {n: self._lihat(k, R0 @ m + t0) for n, m in self.M.items()}
            pasang = sorted((np.linalg.norm(uv - duga[n]) * self.f, n, w) for w, uv in titik[k].items() for n in NAMA)
            lab, pakai = {}, set()
            for d, n, w in pasang:
                if d <= GERBANG_PX and n not in lab and w not in pakai:
                    lab[n] = titik[k][w]
                    pakai.add(w)
            dekat.append(lab)
        return dekat, titik

    # --- pose dari piksel
    def _cocokkan(self, amat, R, t, sumbu=None):
        """Gauss-Newton 6 derajat bebas. sumbu = garis dua LED: putaran di situ ditahan (tidak ada LED ketiga)."""
        kunci = 0.0 if sumbu is None else (DERAU_PX / PUTAR_BEBAS) ** 2
        for _ in range(8):
            J, r = np.zeros((2 * len(amat), 6)), np.zeros(2 * len(amat))
            for i, (n, k, uv) in enumerate(amat):
                v = R @ self.M[n]
                Q = self.Rc[k] @ (v + t) + self.Tc[k]
                if Q[2] < 50.0:
                    return None
                r[2 * i:2 * i + 2] = self.f * (Q[:2] / Q[2] - uv)
                G = self.f * np.array([[1 / Q[2], 0, -Q[0] / Q[2] ** 2], [0, 1 / Q[2], -Q[1] / Q[2] ** 2]]) @ self.Rc[k]
                J[2 * i:2 * i + 2, :3] = -G @ np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
                J[2 * i:2 * i + 2, 3:] = G
            N = J.T @ J
            if sumbu is not None:
                N[:3, :3] += kunci * np.outer(sumbu, sumbu)
            try:
                d = -np.linalg.solve(N, J.T @ r)
            except np.linalg.LinAlgError:
                return None
            if not np.all(np.isfinite(d)) or np.linalg.norm(d[:3]) > 1.0:
                return None
            R, t = _rot(d[:3]) @ R, t + d[3:]
            if np.abs(d[:3]).max() < 1e-6 and np.abs(d[3:]).max() < 1e-4:
                break
        rms = float(np.sqrt(np.mean(r ** 2)))
        bebas = 2 * len(amat) - (6 if sumbu is None else 5)
        v = R @ self.ujung
        T = np.c_[-np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]), np.eye(3)]
        skala = max(1.0, rms * np.sqrt(2 * len(amat) / bebas) / DERAU_PX)
        try:
            duga = DERAU_PX * skala * float(np.sqrt(np.trace(T @ np.linalg.solve(N, T.T))))
        except np.linalg.LinAlgError:
            return None
        return {"R": R, "t": t, "tip": v + t, "rms_px": rms, "duga_mm": duga}

    def _bagus(self, p, R0, t0, dt):
        """Cocok di piksel, galatnya kecil, dan gerakannya masuk akal untuk tangan."""
        return (p is not None and np.isfinite(p["duga_mm"]) and p["rms_px"] <= MAKS_PX and p["duga_mm"] <= MAKS_DUGA_MM
                and _sudut(p["R"] @ R0.T) <= LOMPAT_PUTAR[0] + LOMPAT_PUTAR[1] * dt
                and np.linalg.norm(p["tip"] - R0 @ self.ujung - t0) <= LOMPAT_GESER[0] + LOMPAT_GESER[1] * dt)

    def _satu(self, lab, warna, R0, t0, dt, umur3):
        dua = [n for n in NAMA if n in lab[0] and n in lab[1]]
        if len(dua) != 2:                                 # 3 LED tapi ditolak StylusTracker, atau kurang dari 2 LED
            return None
        a, b = dua
        c = next(n for n in NAMA if n not in dua)
        pa, pb = (self._tri(lab[0][n], lab[1][n]) for n in dua)
        if not (np.all(np.isfinite(pa)) and np.all(np.isfinite(pb))) or \
                abs(np.linalg.norm(pb - pa) - np.linalg.norm(self.M[b] - self.M[a])) > TOL_JARAK_MM:
            return None
        R = _rot_terkecil(R0 @ (self.M[b] - self.M[a]), pb - pa)
        if R is None:
            return None
        R = R @ R0
        t = (pa + pb) / 2 - R @ ((self.M[a] + self.M[b]) / 2)
        s = (pb - pa) / np.linalg.norm(pb - pa)
        amat = [(n, k, lab[k][n]) for n in dua for k in (0, 1)]
        # LED ketiga masih terlihat di satu kamera (warnanya harus cocok): itu yang menentukan putarannya
        k = next((k for k in (0, 1) if c in lab[k] and warna[k].get(c) is lab[k][c]), None)
        if k is not None and umur3 <= MAKS_SEBAGIAN_S:
            tengah, v = (pa + pb) / 2, R @ self.M[c] + t - (pa + pb) / 2
            sudut = np.radians(np.arange(-90.0, 91.0, 3.0))
            jauh = np.array([np.linalg.norm(self._lihat(k, tengah + _rot(s * q) @ v) - lab[k][c]) for q in sudut])
            jawab = []
            for i in range(len(sudut)):
                if jauh[i] <= jauh[max(i - 1, 0)] and jauh[i] <= jauh[min(i + 1, len(sudut) - 1)]:
                    Rq = _rot(s * sudut[i])
                    p = self._cocokkan(amat + [(c, k, lab[k][c])], Rq @ R, tengah + Rq @ (t - tengah))
                    if p is not None and p["rms_px"] <= MAKS_PX and _sudut(p["R"] @ R.T) <= KEMBAR[0] + KEMBAR[1] * dt:
                        jawab.append(p)
            # satu kamera sering punya dua jawaban (LED di depan atau di belakang bidang): kalau dua-duanya mungkin, jangan pilih
            if jawab and all(np.linalg.norm(p["tip"] - jawab[0]["tip"]) <= BEDA_UJUNG_MM for p in jawab[1:]):
                p = min(jawab, key=lambda q: q["rms_px"])
                if _sudut(p["R"] @ R.T) <= PUTAR_GARIS and self._bagus(p, R0, t0, dt):
                    return dict(p, hilang=FISIK[c], sebagian=True)
        p = self._cocokkan(amat, R, t, s)
        return dict(p, hilang=FISIK[c], sebagian=False) if self._bagus(p, R0, t0, dt) else None

    def cari(self, dets, R0, t0, dt, umur3):
        """dets = (deteksi kiri, deteksi kanan) dari detect_leds; R0, t0 = pose terakhir, dt detik yang lalu;
        umur3 = detik sejak ketiga LED terakhir terlihat di kedua kamera.
        Return dict R, t, tip, rms (mm), rms_px, duga_mm, hilang (nama LED), sebagian (True = kamera satunya
        masih melihatnya), atau None kalau ujungnya tidak bisa dipastikan."""
        if not 0.0 <= dt <= UMUR_MAKS_S:
            return None
        titik = [{n: self._lurus(k, d) for n, d in dets[k].items() if d is not None} for k in (0, 1)]
        dekat, warna = self._label(titik, R0, t0)
        hasil = [p for p in (self._satu(lab, warna, R0, t0, dt, umur3) for lab in (dekat, warna)) if p is not None]
        if not hasil or any(np.linalg.norm(p["tip"] - q["tip"]) > BEDA_UJUNG_MM for p, q in itertools.combinations(hasil, 2)):
            return None
        p = min(hasil, key=lambda h: h["duga_mm"])
        p["rms"] = p["rms_px"] * float(p["tip"][2]) / self.f
        return p


def buat(model, p_tip, calib):
    """LedHilang, atau None kalau dimatikan di config.py / kalibrasi atau pivot belum ada."""
    import config as cfg
    if not getattr(cfg, "LED_HILANG", 1) or calib is None or p_tip is None or not np.any(p_tip):
        return None
    return LedHilang(model, p_tip, calib)
