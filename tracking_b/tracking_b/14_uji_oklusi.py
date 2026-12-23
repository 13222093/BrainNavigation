"""
14_uji_oklusi.py
================
Uji oklusi: LED mana yang paling sering hilang waktu stylus dipakai seperti aslinya.

Kenapa perlu: bentuk T hanya bisa menolong kalau KUNING yang hilang (hijau + merah
masih segaris dengan ujung, putaran ditahan dari frame terakhir). Kalau yang paling
sering hilang HIJAU atau MERAH, bentuk T tidak menolong: solusinya posisi kamera
(lebih tinggi, melihat dari atas tangan) atau IMU nanti. Skrip ini mengukurnya.

Identitas LED dari GEOMETRI, bukan warna:
    Model 3 LED (hasil 4_ukur_model_stylus.py): pasangan terpanjang = hijau-merah,
    terpendek = hijau-kuning. Tiap frame, pose stylus terakhir diproyeksikan ke tiap
    kamera dan blob dicocokkan ke proyeksi LED terdekat. Pose diperbarui dari 3 LED
    (Kabsch), dari 2 LED (arah pasangan + putaran terakhir; kalau LED ketiga terlihat
    di satu kamera, putarannya dikoreksi dari situ) atau dari 1 LED (posisi saja), jadi
    label tetap benar selama oklusi. LED yang proyeksinya di luar gambar dicatat
    "luar frame", bukan oklusi. Frame dicatat "tak pasti" (tidak menebak) kalau
    putaran stylus tidak terukur > 0,5 s, atau blob yang ada tidak cocok lagi dengan
    pose lama (stylus pindah jauh / keluar pandangan) sampai 3 LED terlihat lagi.
    Uji sintetis (kalibrasi asli, gerak sampai 1 m/s, roll 60 deg/s, pantulan, keluar
    frame): 0 LED tercatat hilang padahal terlihat, 0 tercatat terlihat padahal tertutup.

Prosedur:
    1. 4_ukur_model_stylus.py harus sudah dijalankan untuk stylus T (bukan marker lama).
    2. python 14_uji_oklusi.py --nama genggam_normal
    3. Tunggu tulisan POSE OK (3 LED terlihat), lalu SPASI = mulai rekam.
    4. Pakai stylus seperti prosedur asli: tunjuk titik-titik di phantom, miringkan,
       putar, pindah posisi tangan. JANGAN sengaja menutup LED atau menghadapkannya
       ke kamera.
    5. Q = selesai. Ringkasan dicetak dan disimpan.
    Ulangi untuk tiap posisi kamera / cara genggam / orang (pakai --nama berbeda).

Tombol: SPASI rekam/jeda, Q atau Esc selesai.
Output: output/oklusi/<nama>_<tanggal-jam>/
    frame.csv     per frame: status sistem, tiap LED per kamera (1 terlihat, 0 hilang,
                  -1 luar frame, kosong = tak pasti), sudut deck ke tiap kamera
    kejadian.csv  tiap kejadian LED hilang: kamera, LED, mulai, lama, sudut
    foto/         kiri+kanan di awal kejadian (maks 60): lihat apa yang menutupi
    ringkasan.txt
"""

import os as _os
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))  # path relatif (output/) dihitung dari folder paket

import argparse
import csv
import itertools
import os
import time
from collections import Counter

import cv2
import numpy as np

import tracker_core as tc
import geometri as g

FISIK = ("hijau", "merah", "kuning")
HURUF = {"hijau": "H", "merah": "M", "kuning": "K"}
WARNA = {"hijau": (0, 220, 0), "merah": (60, 60, 255), "kuning": (0, 220, 255)}
KAMERA = ("L", "R")
NAMA_KAM = {"L": "kiri", "R": "kanan", "3D": "3D"}
# jarak desain stylus T (titik LED CAD di stylus_hw: hijau 125,0 / merah 225,0 / kuning 150,30 mm)
JARAK_DESAIN = {"hijau-merah": 100.0, "hijau-kuning": 39.05, "merah-kuning": 80.78}
TOL_DESAIN_MM = 5.0      # model beda lebih dari ini dari desain -> kemungkinan masih marker lama
TOL_PASANGAN_MM = 5.0    # 2 LED dianggap pasangan tertentu kalau jaraknya sedekat ini dengan model
MAKS_RMS_MM = 1.5        # sama dengan StylusTracker
# 3 titik 3D yang ditolak StylusTracker (bentuk meleset > 3 mm / rms > 1,5 mm, sering terjadi saat
# dek stylus dilihat miring) tetap dipakai untuk pose PELABELAN kalau konsisten di dua kamera dan
# bentuk segitiganya sedekat ini dengan model. Pantulan / titik salah membuat segitiga meleset puluhan mm.
TOL_3D_LONGGAR_MM = 8.0
MAKS_ERR_STEREO_PX = 3.0  # sama dengan 4_ukur_model_stylus
SUMBER_DITOLAK = "3 LED (ditolak tracker)"
UMUR_POSE_MAKS = 0.5     # s; pose lebih lama dari ini -> label per kamera tak pasti
# pose dari 2 LED ditolak kalau lompatannya tidak mungkin untuk tangan (label LED tertukar,
# biasanya saat stylus keluar pandangan): batas = dasar + kecepatan x selang waktu
LOMPAT_PUTAR = (30.0, 720.0)      # derajat, derajat/s
LOMPAT_GESER = (30.0, 2000.0)     # mm, mm/s
TEPI_PX = 10             # LED yang proyeksinya sedekat ini dengan tepi gambar dianggap luar frame
TEPI_3D_PX = 20          # blob sedekat ini dengan tepi tidak dipakai menghitung pose (bisa terpotong)
MAKS_FOTO = 60
JEDA_FOTO_S = 1.0        # foto kejadian yang sama (kamera + LED) paling sering tiap 1 s


# ---------------------------------------------------------------------------
# GEOMETRI
# ---------------------------------------------------------------------------
# 4_ukur_model_stylus menyimpan baris model berurutan slot red/green/blue = hue terkecil/tengah/
# terbesar saat ketiga LED terlihat. Untuk LED merah/kuning/hijau urutan hue itu selalu
# merah < kuning < hijau, apa pun letak LED-nya di stylus.
SLOT_FISIK = {"merah": 0, "kuning": 1, "hijau": 2}


def identitas_fisik(model):
    """Slot model -> nama fisik (dari urutan warna, bukan dari letak), plus jarak antar-LED terukur.
    Sengaja tidak menebak dari jarak: stylus rakitan bisa berbeda dari CAD (mis. merah dan hijau
    tertukar tempat), dan tebakan jarak akan menukar nama di laporan."""
    idx = dict(SLOT_FISIK)
    p = {n: np.asarray(model[i], float) for n, i in idx.items()}
    ukur = {k: float(np.linalg.norm(p[a] - p[b]))
            for k, (a, b) in {"hijau-merah": ("hijau", "merah"), "hijau-kuning": ("hijau", "kuning"),
                              "merah-kuning": ("merah", "kuning")}.items()}
    return idx, ukur


def rotasi_sumbu(sumbu, sudut):
    s = np.asarray(sumbu, float)
    return cv2.Rodrigues(s / np.linalg.norm(s) * sudut)[0]


def rotasi_minimal(a, b):
    """Rotasi terkecil yang membawa arah a ke arah b."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    b = np.asarray(b, float) / np.linalg.norm(b)
    v = np.cross(a, b)
    s, c = float(np.linalg.norm(v)), float(np.dot(a, b))
    if s < 1e-9:
        if c > 0:
            return np.eye(3)
        p = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(p) < 1e-6:
            p = np.cross(a, [0.0, 1.0, 0.0])
        return rotasi_sumbu(p, np.pi)
    return rotasi_sumbu(v, np.arctan2(s, c))


def pose_dua_led(R0, ma, mb, pa, pb):
    """Pose dari 2 LED: arah pasangan dari pengukuran, putaran di sekitar pasangan ditahan dari R0."""
    R = rotasi_minimal(R0 @ (mb - ma), pb - pa) @ R0
    t = (pa + pb) / 2.0 - R @ ((ma + mb) / 2.0)
    return R, t


def beda_sudut_deg(Ra, Rb):
    c = (np.trace(Ra @ Rb.T) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


class Kamera:
    """Proyeksi titik (koordinat kamera kiri, mm) ke gambar kiri/kanan dengan distorsi."""

    def __init__(self, calib, w, h):
        self.calib = calib
        self.R = {"L": np.eye(3), "R": np.asarray(calib["R"], float)}
        self.T = {"L": np.zeros(3), "R": np.asarray(calib["T"], float).ravel()}
        self.K = {"L": calib["K_l"], "R": calib["K_r"]}
        self.D = {"L": calib["dist_l"], "R": calib["dist_r"]}
        self.pusat = {c: -self.R[c].T @ self.T[c] for c in KAMERA}
        self.w, self.h = w, h

    def proyeksi(self, X, cam):
        """X (N,3) -> uv (N,2) dan flag di-depan-kamera-dan-wajar (N,)."""
        X = np.asarray(X, float).reshape(-1, 3)
        Xc = X @ self.R[cam].T + self.T[cam]
        rv = cv2.Rodrigues(self.R[cam])[0]
        uv = cv2.projectPoints(X.reshape(-1, 1, 3), rv, self.T[cam], self.K[cam], self.D[cam])[0].reshape(-1, 2)
        # penjaga: distorsi polinomial bisa "melipat" titik jauh di luar gambar ke dalam
        z = np.maximum(Xc[:, 2], 1e-6)
        K = self.K[cam]
        u0 = K[0, 0] * Xc[:, 0] / z + K[0, 2]
        v0 = K[1, 1] * Xc[:, 1] / z + K[1, 2]
        wajar = (Xc[:, 2] > 50.0) & (u0 > -0.5 * self.w) & (u0 < 1.5 * self.w) & \
                (v0 > -0.5 * self.h) & (v0 < 1.5 * self.h)
        return uv, wajar

    def kelas_tepi(self, uv, wajar):
        """Per titik: 'dalam' (jelas di gambar), 'tepi' (dekat/di luar tepi tapi masih bisa
        terdeteksi), 'luar'."""
        out = []
        for (u, v), ok in zip(uv, wajar):
            if not ok:
                out.append("luar")
            elif TEPI_PX <= u < self.w - TEPI_PX and TEPI_PX <= v < self.h - TEPI_PX:
                out.append("dalam")
            elif -TEPI_PX <= u < self.w + TEPI_PX and -TEPI_PX <= v < self.h + TEPI_PX:
                out.append("tepi")
            else:
                out.append("luar")
        return out


def cocokkan(blob, pred, gerbang):
    """
    blob: list (u, v) terdeteksi; pred: dict nama -> (u, v) proyeksi LED.
    Return dict nama -> indeks blob. Dipilih pemetaan dengan pasangan terbanyak
    (jarak <= gerbang px), lalu total jarak terkecil. Blob sisa (pantulan) diabaikan.
    """
    nama = list(pred)
    terbaik, skor_terbaik = {}, (0, 0.0)
    for pilih in itertools.product(list(range(len(blob))) + [None], repeat=len(nama)):
        dipakai = [i for i in pilih if i is not None]
        if len(dipakai) != len(set(dipakai)):
            continue
        cocok, total, sah = {}, 0.0, True
        for n, i in zip(nama, pilih):
            if i is None:
                continue
            d = float(np.hypot(blob[i][0] - pred[n][0], blob[i][1] - pred[n][1]))
            if d > gerbang:
                sah = False
                break
            cocok[n] = i
            total += d
        if sah and (len(cocok), -total) > skor_terbaik:
            terbaik, skor_terbaik = cocok, (len(cocok), -total)
    return terbaik


# ---------------------------------------------------------------------------
# PENCATAT: satu frame -> LED mana terlihat di kamera mana
# ---------------------------------------------------------------------------
class PencatatOklusi:
    def __init__(self, calib, model, w, h, gerbang=60.0):
        self.calib = calib
        self.kam = Kamera(calib, w, h)
        self.idx, self.jarak_model = identitas_fisik(np.asarray(model, float))
        self.M = {n: np.asarray(model[self.idx[n]], float) for n in FISIK}
        self.MM = np.vstack([self.M[n] for n in FISIK])
        self.gerbang = gerbang
        nrm = np.cross(self.M["merah"] - self.M["hijau"], self.M["kuning"] - self.M["hijau"])
        self.normal = nrm / np.linalg.norm(nrm)
        self.n_atas = None          # normal deck yang menghadap kamera (frame model)
        self.R = self.t = self.t_pose = self.t_geser = None
        self.yakin = False          # False: pose lama tidak cocok lagi dengan blob, tunggu pose baru
        self.sumber = "-"

    # -- pose ---------------------------------------------------------------
    def _set_pose(self, R, t, waktu, sumber):
        """Pose penuh (putaran + posisi). t_pose = waktu putaran terakhir diukur."""
        self.R, self.t, self.sumber = np.asarray(R, float), np.asarray(t, float), sumber
        self.t_pose = self.t_geser = waktu
        if self.n_atas is None and sumber.startswith("3 LED"):
            pusat = self.MM.mean(axis=0) @ self.R.T + self.t
            arah = self.kam.pusat["L"] - pusat
            self.n_atas = self.normal if float(np.dot(self.R @ self.normal, arah)) >= 0 else -self.normal

    def segar(self, waktu):
        return self.R is not None and (waktu - self.t_pose) <= UMUR_POSE_MAKS

    def _pose_tiga_longgar(self, tri):
        """Pose dari 3 titik 3D pipeline yang ditolak StylusTracker. None kalau tidak 3 titik,
        tidak konsisten di dua kamera, atau bentuk segitiganya jauh dari model."""
        err = tc.last_match.get("err_px")
        P = [np.asarray(tri[n], float) for n in tc.LED_NAMES if tri.get(n) is not None]
        if err is None or err > MAKS_ERR_STEREO_PX or len(P) != 3 or not all(np.all(np.isfinite(p)) for p in P):
            return None
        best = None
        for perm in itertools.permutations(range(3)):
            Q = np.vstack([P[i] for i in perm])          # Q[k] dipasangkan dengan self.MM[k] (urutan FISIK)
            e = max(abs(float(np.linalg.norm(Q[a] - Q[b])) - float(np.linalg.norm(self.MM[a] - self.MM[b])))
                    for a, b in itertools.combinations(range(3), 2))
            if best is None or e < best[0]:
                best = (e, Q)
        if best[0] > TOL_3D_LONGGAR_MM:
            return None
        R, t, rms, _ = g.kabsch(self.MM, best[1])
        return (R, t) if rms <= TOL_3D_LONGGAR_MM else None

    def _masuk_akal(self, R, t, waktu):
        """Pose baru dari 2 LED wajar dibanding pose terakhir? (cegah label tertukar)"""
        dt = max(waktu - self.t_pose, 0.0)
        putar = beda_sudut_deg(R, self.R)
        pusat = self.MM.mean(axis=0)
        geser = float(np.linalg.norm((R @ pusat + t) - (self.R @ pusat + self.t)))
        return putar <= LOMPAT_PUTAR[0] + LOMPAT_PUTAR[1] * dt and geser <= LOMPAT_GESER[0] + LOMPAT_GESER[1] * dt

    def _label(self, blob):
        """Proyeksikan pose sekarang, cocokkan blob. Return (lab, kelas, uv) per kamera."""
        X = self.MM @ self.R.T + self.t
        lab, kelas, uvs = {}, {}, {}
        for c in KAMERA:
            uv, wajar = self.kam.proyeksi(X, c)
            k = self.kam.kelas_tepi(uv, wajar)
            pred = {n: tuple(uv[i]) for i, n in enumerate(FISIK) if k[i] != "luar"}
            lab[c] = cocokkan(blob[c], pred, self.gerbang)
            kelas[c] = dict(zip(FISIK, k))
            uvs[c] = {n: tuple(uv[i]) for i, n in enumerate(FISIK)}
        return lab, kelas, uvs

    def _dekat_tepi(self, uv):
        return not (TEPI_3D_PX <= uv[0] < self.kam.w - TEPI_3D_PX and TEPI_3D_PX <= uv[1] < self.kam.h - TEPI_3D_PX)

    def _triangulasi(self, det_uv, lab):
        """Titik 3D LED berlabel di kedua kamera. Blob yang terpotong tepi gambar tidak dipakai
        (titik tengahnya bergeser), tapi tetap dihitung 'terlihat' di klasifikasi."""
        pts = {}
        for n in FISIK:
            if n in lab["L"] and n in lab["R"]:
                a, b = det_uv["L"][lab["L"][n]], det_uv["R"][lab["R"][n]]
                if self._dekat_tepi(a) or self._dekat_tepi(b):
                    continue
                X = tc.triangulate_point(a[0], a[1], b[0], b[1], self.calib)
                if np.all(np.isfinite(X)):
                    pts[n] = X
        return pts

    def _koreksi_putaran(self, a, b, ketiga, uv_ketiga, cam):
        """LED ketiga terlihat di satu kamera saja: cari putaran di sekitar pasangan a-b
        yang membuat proyeksinya pas dengan blob itu (pilih yang paling dekat putaran lama)."""
        pa, pb = self.R @ self.M[a] + self.t, self.R @ self.M[b] + self.t
        sumbu, mid = pb - pa, (pa + pb) / 2.0
        x3 = self.R @ self.M[ketiga] + self.t
        sudut = np.radians(np.arange(-90.0, 90.5, 1.0))
        Rs = [rotasi_sumbu(sumbu, s) for s in sudut]
        cand = np.array([Rk @ (x3 - mid) + mid for Rk in Rs])
        uv, wajar = self.kam.proyeksi(cand, cam)
        d = np.hypot(uv[:, 0] - uv_ketiga[0], uv[:, 1] - uv_ketiga[1])
        d[~wajar] = np.inf
        skor = d + 0.2 * np.abs(np.degrees(sudut))       # 0,2 px per derajat: pilih putaran terdekat
        k = int(np.argmin(skor))
        if d[k] > self.gerbang:
            return
        Rk = Rs[k]
        self.R = Rk @ self.R
        self.t = Rk @ (self.t - mid) + mid

    def _perbarui_dari_label(self, det_uv, lab, waktu):
        """Return 'putar' (pose penuh dari >= 2 LED), 'geser' (1 LED: posisi saja, putaran
        ditahan; umur pose tidak di-reset) atau None."""
        pts = self._triangulasi(det_uv, lab)
        if len(pts) == 3:
            P = np.vstack([pts[n] for n in FISIK])
            R, t, rms, _ = g.kabsch(self.MM, P)
            if rms <= MAKS_RMS_MM:
                self._set_pose(R, t, waktu, "3 LED (label)")
                return "putar"
            return None
        if len(pts) == 2:
            a, b = [n for n in FISIK if n in pts]
            d = float(np.linalg.norm(pts[a] - pts[b]))
            if abs(d - float(np.linalg.norm(self.M[a] - self.M[b]))) > TOL_PASANGAN_MM:
                return None
            R, t = pose_dua_led(self.R, self.M[a], self.M[b], pts[a], pts[b])
            if not self._masuk_akal(R, t, waktu):
                return None
            self._set_pose(R, t, waktu, "2 LED")
            ketiga = [n for n in FISIK if n not in pts][0]
            kam_ketiga = [c for c in KAMERA if ketiga in lab[c]]
            if len(kam_ketiga) == 1:
                c = kam_ketiga[0]
                self._koreksi_putaran(a, b, ketiga, det_uv[c][lab[c][ketiga]], c)
                self.sumber = "2 LED + putaran 1 kamera"
            return "putar"
        if len(pts) == 1:
            n = next(iter(pts))
            geser = pts[n] - (self.R @ self.M[n] + self.t)
            dt = max(waktu - self.t_geser, 0.0)
            if np.linalg.norm(geser) > LOMPAT_GESER[0] + LOMPAT_GESER[1] * dt:
                return None
            self.t = self.t + geser
            self.t_geser = waktu
            self.sumber = "1 LED (geser)"
            return "geser"
        return None

    def _perbarui_dari_jarak(self, tri, waktu):
        """Cadangan: titik 3D sistem, identitas pasangan dari jaraknya (100 / 39 / 81 mm beda jauh)."""
        P = [np.asarray(p, float) for p in tri.values() if p is not None and np.all(np.isfinite(p))]
        for p1, p2 in itertools.combinations(P, 2):
            d = float(np.linalg.norm(p1 - p2))
            for a, b in itertools.combinations(FISIK, 2):
                if abs(d - float(np.linalg.norm(self.M[a] - self.M[b]))) > TOL_PASANGAN_MM:
                    continue
                pilihan = [pose_dua_led(self.R, self.M[a], self.M[b], pa, pb) for pa, pb in ((p1, p2), (p2, p1))]
                R, t = min(pilihan, key=lambda rt: beda_sudut_deg(rt[0], self.R))
                if not self._masuk_akal(R, t, waktu):
                    continue
                self._set_pose(R, t, waktu, "2 LED (jarak)")
                return True
        return False

    # -- per frame ----------------------------------------------------------
    def proses(self, det, tri, out, waktu):
        """
        det : {"L": dets, "R": dets} dari tc.detect_leds
        tri : hasil tc.triangulate_all (titik 3D sistem, nama = slot warna)
        out : hasil StylusTracker.update
        Return catatan frame (dict).
        """
        det_uv = {c: [(d[0], d[1]) for d in det[c].values() if d is not None] for c in KAMERA}
        jenis = None
        pose3 = None if out["status"] == "TRACKING" else self._pose_tiga_longgar(tri)
        if out["status"] == "TRACKING" and out["R"] is not None:
            self._set_pose(out["R"], out["t"], waktu, "3 LED")
            jenis = "putar"
        elif pose3 is not None:
            # ketiga LED terlihat di dua kamera; tracker menolak karena akurasi, bukan oklusi
            self._set_pose(pose3[0], pose3[1], waktu, SUMBER_DITOLAK)
            jenis = "putar"
        else:
            if self.yakin and self.segar(waktu):
                lab, _, _ = self._label(det_uv)
                jenis = self._perbarui_dari_label(det_uv, lab, waktu)
            if jenis != "putar" and self.R is not None and self._perbarui_dari_jarak(tri, waktu):
                jenis = "putar"
        if jenis == "putar":
            self.yakin = True

        cat = {"status": out["status"], "n_led": out["n_led"], "sumber": self.sumber,
               "umur_ms": None if self.R is None else (waktu - self.t_pose) * 1000.0,
               "lihat": {c: {n: None for n in FISIK} for c in KAMERA},
               "uv": {}, "sudut": {c: None for c in KAMERA}, "jarak": None}
        if not (self.yakin and self.segar(waktu)):
            return cat
        lab, kelas, uvs = self._label(det_uv)
        if jenis is None and any(det_uv[c] for c in KAMERA) and not any(lab[c] for c in KAMERA):
            # ada blob tapi tidak satu pun cocok dengan pose lama: stylus sudah pindah jauh,
            # pose tidak bisa dipercaya lagi sampai 3 LED (atau 2 LED dari jarak) terlihat
            self.yakin = False
            cat["sumber"] = self.sumber = "pose lepas"
            return cat
        for c in KAMERA:
            for n in FISIK:
                if n in lab[c]:
                    cat["lihat"][c][n] = 1
                elif kelas[c][n] == "dalam":
                    cat["lihat"][c][n] = 0
                else:
                    cat["lihat"][c][n] = -1
        cat["uv"] = uvs
        pusat = self.MM.mean(axis=0) @ self.R.T + self.t
        cat["jarak"] = float(np.linalg.norm(pusat))
        if self.n_atas is not None:
            nrm = self.R @ self.n_atas
            for c in KAMERA:
                v = self.kam.pusat[c] - pusat
                cat["sudut"][c] = float(np.degrees(np.arccos(np.clip(np.dot(nrm, v / np.linalg.norm(v)), -1, 1))))
        return cat


# ---------------------------------------------------------------------------
# STATISTIK
# ---------------------------------------------------------------------------
def kategori_3d(cat):
    """'tak pasti' / 'luar frame' / tuple LED yang hilang (terhalang) di minimal satu kamera."""
    L = cat["lihat"]
    nilai = [L[c][n] for c in KAMERA for n in FISIK]
    if any(v is None for v in nilai):
        return "tak pasti"
    hilang = tuple(n for n in FISIK if any(L[c][n] == 0 for c in KAMERA))
    if not hilang and any(v == -1 for v in nilai):
        return "luar frame"
    return hilang


class Statistik:
    def __init__(self):
        self.n = 0
        self.t0 = None
        self.t_prev = None          # None setelah jeda, supaya waktu jeda tidak ikut terhitung
        self.durasi = 0.0           # lama rekam bersih (s)
        self.status = Counter()
        self.per_kam = {(c, n): Counter() for c in KAMERA + ("3D",) for n in FISIK}
        self.kategori = Counter()
        self.ditolak = 0            # frame: 3 LED terlihat di dua kamera tapi ditolak StylusTracker
        self.kejadian = []
        self.aktif = {}

    def _nilai(self, cat, c, n):
        if c != "3D":
            return cat["lihat"][c][n]
        v = [cat["lihat"][k][n] for k in KAMERA]
        if any(x is None for x in v):
            return None
        return 0 if 0 in v else (1 if all(x == 1 for x in v) else -1)

    def tambah(self, cat, waktu):
        """Return list (kamera, LED) yang kejadian hilangnya MULAI di frame ini."""
        self.n += 1
        self.t0 = waktu if self.t0 is None else self.t0
        if self.t_prev is not None:
            self.durasi += waktu - self.t_prev
        self.t_prev = waktu
        self.status[cat["status"]] += 1
        self.ditolak += cat["sumber"] == SUMBER_DITOLAK
        self.kategori[kategori_3d(cat)] += 1
        mulai = []
        for c in KAMERA + ("3D",):
            for n in FISIK:
                v = self._nilai(cat, c, n)
                self.per_kam[(c, n)][v] += 1
                key = (c, n)
                if v == 0 and key not in self.aktif:
                    sud = cat["sudut"].get(c) if c != "3D" else None
                    self.aktif[key] = {"kamera": c, "led": n, "mulai": waktu, "sudut": sud, "jarak": cat["jarak"]}
                    if c != "3D":
                        mulai.append(key)
                elif v != 0 and key in self.aktif:
                    self._tutup(key, waktu)
        return mulai

    def _tutup(self, key, waktu):
        e = self.aktif.pop(key)
        e["lama"] = waktu - e["mulai"]
        self.kejadian.append(e)

    def tutup_semua(self, waktu):
        """Dipanggil saat jeda / selesai: kejadian yang masih berjalan ditutup."""
        for key in list(self.aktif):
            self._tutup(key, waktu)
        self.t_prev = None

    def ringkasan(self, nama):
        if self.n == 0:
            return ["Tidak ada frame terekam."]
        dur = self.durasi
        pct = lambda k: 100.0 * k / self.n
        s = [f"RINGKASAN UJI OKLUSI: {nama}",
             f"Rekam {dur:.1f} s, {self.n} frame ({self.n / max(dur, 1e-9):.0f} fps)",
             "Status sistem sekarang: " + " | ".join(f"{k} {pct(self.status[k]):.1f}%"
                                                     for k in ("TRACKING", "PARTIAL", "LOST")),
             f"Frame tak pasti (pose belum ada / lepas): {pct(self.kategori['tak pasti']):.1f}%   "
             f"luar frame: {pct(self.kategori['luar frame']):.1f}%",
             f"3 LED terlihat di dua kamera tapi DITOLAK tracker (segitiga meleset > 3 mm / rms > 1,5 mm): "
             f"{pct(self.ditolak):.1f}%  -> masalah akurasi, bukan oklusi",
             "",
             "LED terhalang per kamera: % frame | jumlah kejadian | lama median / maks (s)"]
        s.append(f"{'':8s}" + "".join(f"{NAMA_KAM[c]:>34s}" for c in KAMERA + ("3D",)))
        for n in FISIK:
            baris = f"{n:8s}"
            for c in KAMERA + ("3D",):
                cnt = self.per_kam[(c, n)]
                tahu = sum(v for k, v in cnt.items() if k is not None)
                p = 100.0 * cnt[0] / tahu if tahu else 0.0
                lama = [e["lama"] for e in self.kejadian if e["kamera"] == c and e["led"] == n]
                ls = f"{np.median(lama):.2f}/{max(lama):.2f}" if lama else "-"
                baris += f"{p:12.1f}% {len(lama):5d}x {ls:>13s}"
            s.append(baris)
        s += ["", "Kasus di 3D (LED terhalang di minimal satu kamera):"]
        satu = {n: self.kategori[(n,)] for n in FISIK}
        dua = sum(v for k, v in self.kategori.items() if isinstance(k, tuple) and len(k) >= 2)
        s.append(f"  {'semua terlihat':16s} {pct(self.kategori[()]):6.1f}%  -> TRACKING")
        s.append(f"  {'kuning saja':16s} {pct(satu['kuning']):6.1f}%  -> bisa ditolong cadangan Cara C (belum ada di kode)")
        s.append(f"  {'hijau saja':16s} {pct(satu['hijau']):6.1f}%  -> tidak bisa tanpa IMU")
        s.append(f"  {'merah saja':16s} {pct(satu['merah']):6.1f}%  -> tidak bisa tanpa IMU")
        s.append(f"  {'2-3 LED':16s} {pct(dua):6.1f}%  -> tidak bisa")
        s.append("")
        tot1 = sum(satu.values())
        if tot1 == 0:
            s.append("Kesimpulan: tidak ada kasus 1 LED terhalang di sesi ini.")
        else:
            top = max(satu, key=satu.get)
            bagian = 100.0 * satu[top] / tot1
            if top == "kuning":
                s.append(f"Kesimpulan: dari kasus 1 LED terhalang, terbanyak KUNING ({bagian:.0f}%). "
                         f"Cadangan Cara C akan menambah {pct(satu['kuning']):.1f}% frame TRACKING.")
            else:
                s.append(f"Kesimpulan: dari kasus 1 LED terhalang, terbanyak {top.upper()} ({bagian:.0f}%). "
                         "Bentuk T tidak menolong kasus ini: ubah posisi kamera (lebih tinggi, "
                         "melihat dari atas tangan) lalu uji ulang.")
        s.append("Catatan: 1-2 frame hilang bisa juga karena deteksi, bukan tangan. Cek foto/.")
        return s


# ---------------------------------------------------------------------------
# TAMPILAN
# ---------------------------------------------------------------------------
def gambar(frame, cam, cat):
    uv = cat["uv"].get(cam)
    if not uv:
        return
    for n in FISIK:
        v = cat["lihat"][cam][n]
        u0, v0 = int(round(uv[n][0])), int(round(uv[n][1]))
        if v == 1:
            cv2.circle(frame, (u0, v0), 16, WARNA[n], 2)
            cv2.putText(frame, HURUF[n], (u0 + 18, v0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, WARNA[n], 2)
        elif v == 0:
            cv2.line(frame, (u0 - 14, v0 - 14), (u0 + 14, v0 + 14), (0, 0, 255), 3)
            cv2.line(frame, (u0 - 14, v0 + 14), (u0 + 14, v0 - 14), (0, 0, 255), 3)
            cv2.putText(frame, HURUF[n] + " hilang", (u0 + 18, v0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)


def teks_led(cat, cam):
    sim = {1: "+", 0: "X", -1: ".", None: "?"}
    return " ".join(f"{HURUF[n]}{sim[cat['lihat'][cam][n]]}" for n in FISIK)


def cek_model(jarak_model):
    print("Jarak antar-LED model (mm): " + ", ".join(
        f"{k} {jarak_model[k]:.1f} (desain {JARAK_DESAIN[k]:.1f})" for k in JARAK_DESAIN))
    # bentuk segitiga dibandingkan dari jarak yang diurutkan: tidak peduli LED mana di posisi mana
    beda = [a - b for a, b in zip(sorted(jarak_model.values()), sorted(JARAK_DESAIN.values()))]
    dekat = "merah" if jarak_model["merah-kuning"] < jarak_model["hijau-kuning"] else "hijau"
    if dekat != "hijau":
        print("Catatan: LED kuning paling dekat ke MERAH (di CAD dekat hijau): merah dan hijau bertukar tempat.")
        print("         Nama LED di laporan diambil dari warna, jadi tetap benar.")
    if max(abs(v) for v in beda) > TOL_DESAIN_MM:
        print("PERINGATAN: model ini BUKAN stylus T (beda > "
              f"{TOL_DESAIN_MM:.0f} mm dari desain). Jalankan 4_ukur_model_stylus.py dengan stylus T dulu,")
        print("            kalau tidak, LED tidak akan pernah cocok dan hasilnya tak pasti semua.")
        return False
    return True


def main():
    ap = argparse.ArgumentParser(description="Uji oklusi: LED mana yang paling sering hilang")
    ap.add_argument("--nama", default="uji", help="nama sesi, mis. genggam_normal / kamera_tinggi")
    ap.add_argument("--durasi", type=float, default=0.0, help="lama rekam (s), 0 = sampai Q")
    ap.add_argument("--gerbang", type=float, default=60.0,
                    help="jarak maks blob ke proyeksi LED (px); naikkan kalau stylus digerakkan cepat")
    args = ap.parse_args()

    calib = tc.load_calibration()
    data = np.load(tc.STYLUS_FILE)
    model = data["model"]
    tracker = g.buat_tracker(model, data["p_tip"] if "p_tip" in data else None, calib)
    _, jarak_model = identitas_fisik(np.asarray(model, float))
    cek_model(jarak_model)

    folder = os.path.join("output", "oklusi", f"{args.nama}_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(os.path.join(folder, "foto"), exist_ok=True)
    f_frame = open(os.path.join(folder, "frame.csv"), "w", newline="")
    w_frame = csv.writer(f_frame)
    w_frame.writerow(["t", "status", "n_led", "sumber_pose", "umur_pose_ms",
                      *[f"{c}_{n}" for c in KAMERA for n in FISIK], "sudut_L", "sudut_R", "jarak_mm"])

    cam = tc.StereoCamera()
    pencatat, stat = None, Statistik()
    rekam, t_rekam, foto_n, foto_akhir = False, 0.0, 0, {}
    print("SPASI = mulai/jeda rekam, Q = selesai.")

    while True:
        fl, fr, t_cap, _ = cam.read()
        if fl is None:
            continue
        dl, _ = tc.detect_leds(fl, "L")
        dr, _ = tc.detect_leds(fr, "R")
        tri = tc.triangulate_all(dl, dr, calib)
        out = tracker.update(tri, t_cap)
        if pencatat is None:
            pencatat = PencatatOklusi(calib, model, fl.shape[1], fl.shape[0], args.gerbang)
        cat = pencatat.proses({"L": dl, "R": dr}, tri, out, t_cap)

        gambar(fl, "L", cat)
        gambar(fr, "R", cat)
        mulai = []
        if rekam:
            mulai = stat.tambah(cat, t_cap)
            w_frame.writerow([f"{t_cap:.4f}", cat["status"], cat["n_led"], cat["sumber"],
                              "" if cat["umur_ms"] is None else f"{cat['umur_ms']:.0f}",
                              *["" if cat["lihat"][c][n] is None else cat["lihat"][c][n]
                                for c in KAMERA for n in FISIK],
                              *["" if cat["sudut"][c] is None else f"{cat['sudut'][c]:.1f}" for c in KAMERA],
                              "" if cat["jarak"] is None else f"{cat['jarak']:.0f}"])
            for key in mulai:
                if foto_n < MAKS_FOTO and t_cap - foto_akhir.get(key, -1e9) >= JEDA_FOTO_S:
                    foto_n += 1
                    foto_akhir[key] = t_cap
                    gab = cv2.resize(np.hstack([fl, fr]), None, fx=0.5, fy=0.5)
                    nama = f"{foto_n:02d}_{NAMA_KAM[key[0]]}_{key[1]}_t{t_cap - stat.t0:.1f}s.jpg"
                    cv2.imwrite(os.path.join(folder, "foto", nama), gab)
            t_rekam = stat.durasi

        pose_ok = pencatat.segar(t_cap)
        warna = (0, 200, 0) if pose_ok else (0, 0, 255)
        info = (f"{'REKAM ' + format(t_rekam, '.0f') + ' s' if rekam else 'JEDA (SPASI = rekam)'} | "
                f"{cat['status']} | {'POSE OK' if pose_ok else 'POSE BELUM ADA: tunjukkan 3 LED'}")
        cv2.putText(fl, info, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, warna, 2)
        cv2.putText(fl, "kiri:  " + teks_led(cat, "L"), (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(fr, "kanan: " + teks_led(cat, "R"), (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        tc.tampilkan("Kiri", fl)
        tc.tampilkan("Kanan", fr)

        k = cv2.waitKey(1) & 0xFF
        if k == ord(" "):
            rekam = not rekam
            if not rekam:
                stat.tutup_semua(t_cap)
            print("Rekam" if rekam else "Jeda")
        elif k in (ord("q"), 27):
            break
        if rekam and args.durasi > 0 and t_rekam >= args.durasi:
            break

    if stat.t_prev is not None:
        stat.tutup_semua(stat.t_prev)
    cam.release()
    cv2.destroyAllWindows()
    f_frame.close()
    with open(os.path.join(folder, "kejadian.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kamera", "led", "mulai_s", "lama_s", "sudut_deg", "jarak_mm"])
        for e in sorted(stat.kejadian, key=lambda e: e["mulai"]):
            w.writerow([NAMA_KAM[e["kamera"]], e["led"], f"{e['mulai'] - stat.t0:.3f}", f"{e['lama']:.3f}",
                        "" if e["sudut"] is None else f"{e['sudut']:.1f}",
                        "" if e["jarak"] is None else f"{e['jarak']:.0f}"])
    teks = stat.ringkasan(args.nama)
    with open(os.path.join(folder, "ringkasan.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(teks) + "\n")
    print("=" * 72)
    print("\n".join(teks))
    print(f"Tersimpan di {folder}")


if __name__ == "__main__":
    main()
