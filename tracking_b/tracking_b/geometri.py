"""
geometri.py
===========
Matematika inti bagian B (hanya NumPy, tidak butuh kamera):

    kabsch()          : fit rigid body R, t dari dua set titik (Arun et al. 1987)
                        -> dipakai untuk pose stylus DAN registrasi titik.
    frame_stylus()    : definisi frame lokal stylus dari 3 LED.
    kalibrasi_pivot() : cari posisi ujung stylus dari banyak pose (least squares).
    StylusTracker     : satu frame 3D LED -> status + posisi ujung stylus.

Model matematis singkat
-----------------------
Pose stylus  : p_cam = R · p_stylus + t
Kabsch       : min_{R,t} Σ || R·m_i + t − p_i ||²
               H = Σ (m_i − m̄)(p_i − p̄)^T,  H = U S V^T,
               R = V · diag(1, 1, det(V U^T)) · U^T,  t = p̄ − R·m̄
Pivot        : untuk setiap frame i: R_i · p_tip + t_i = p_pivot
               [R_i  −I] [p_tip; p_pivot] = −t_i   (ditumpuk, least squares)
Ujung stylus : tip_cam = R · p_tip + t
Registrasi   : cari R, t yang memetakan titik terukur (kamera) ke titik model
               (CAD/DICOM) dengan kabsch(); FRE = RMS residual di fiducial,
               TRE = jarak di titik target yang TIDAK dipakai untuk registrasi.
"""

import itertools
import numpy as np


def kabsch(A, B):
    """
    Cari R (3x3), t (3,) yang meminimalkan Σ ||R·A_i + t − B_i||².
    A, B: array (N, 3), N >= 3, titik bersesuaian.
    Return R, t, rms (mm), residual per titik (N,).
    """
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    ca, cb = A.mean(axis=0), B.mean(axis=0)
    H = (A - ca).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])          # cegah refleksi (det = -1)
    R = Vt.T @ D @ U.T
    t = cb - R @ ca
    res = np.linalg.norm((A @ R.T + t) - B, axis=1)
    return R, t, float(np.sqrt(np.mean(res ** 2))), res


def apply(R, t, P):
    return np.asarray(P) @ R.T + t


def pairwise_distances(pts):
    """pts: dict nama -> (3,) . Return dict 'a-b' -> jarak mm."""
    names = [n for n in pts if pts[n] is not None]
    out = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            out[f"{a}-{b}"] = float(np.linalg.norm(pts[a] - pts[b]))
    return out


def frame_stylus(p_red, p_green, p_blue):
    """
    Frame lokal stylus dari 3 LED (dalam koordinat kamera):
        origin = titik berat 3 LED
        x      = arah merah -> hijau
        z      = normal bidang 3 LED
        y      = z × x
    Return R_frame (kolom = sumbu x,y,z dalam koordinat kamera), origin.
    """
    c = (p_red + p_green + p_blue) / 3.0
    x = p_green - p_red
    x /= np.linalg.norm(x)
    z = np.cross(p_green - p_red, p_blue - p_red)
    z /= np.linalg.norm(z)
    y = np.cross(z, x)
    return np.column_stack([x, y, z]), c


def model_from_points(p_red, p_green, p_blue):
    """Koordinat 3 LED dalam frame lokal stylus -> array (3,3) urut red, green, blue."""
    Rf, c = frame_stylus(p_red, p_green, p_blue)
    P = np.vstack([p_red, p_green, p_blue])
    return (P - c) @ Rf          # = Rf^T (p - c)


def kalibrasi_pivot(Rs, ts):
    """
    Rs: list (3,3), ts: list (3,) pose stylus saat ujungnya diam di satu titik.
    Return p_tip (frame stylus), p_pivot (frame kamera), rms (mm), residual (N,).
    """
    n = len(Rs)
    A = np.zeros((3 * n, 6))
    b = np.zeros(3 * n)
    for i, (R, t) in enumerate(zip(Rs, ts)):
        A[3 * i:3 * i + 3, :3] = R
        A[3 * i:3 * i + 3, 3:] = -np.eye(3)
        b[3 * i:3 * i + 3] = -np.asarray(t)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    p_tip, p_pivot = x[:3], x[3:]
    res = np.array([np.linalg.norm(R @ p_tip + t - p_pivot) for R, t in zip(Rs, ts)])
    return p_tip, p_pivot, float(np.sqrt(np.mean(res ** 2))), res


def sebaran_sudut_deg(Rs):
    """Sudut terbesar antar sumbu-z stylus (derajat). Pivot butuh variasi sudut besar."""
    z = np.array([R[:, 2] for R in Rs])
    cosmin = np.clip((z @ z.T).min(), -1.0, 1.0)
    return float(np.degrees(np.arccos(cosmin)))


class StylusTracker:
    """
    Satu frame titik 3D LED -> status, pose, posisi ujung.

    Status:
        TRACKING : 3 LED ada, jarak antar-LED cocok dengan model, residual kecil
        PARTIAL  : hanya 2 LED, ATAU geometri tidak cocok (kemungkinan warna
                   tertukar / pantulan). Posisi ujung TIDAK dikeluarkan.
        LOST     : <= 1 LED
    Satu LED tertutup: kalau dets (hasil detect_leds kiri dan kanan) ikut dikirim ke update() dan calib
    dipasang, ujung dicoba dihitung dari LED yang tersisa (led_hilang.py). Hasilnya tetap TRACKING dengan
    "estimasi": True dan "hilang": warna LED yang tertutup. Jangan dipakai untuk registrasi / kalibrasi.
    Posisi valid terakhir disimpan di self.last_tip (+ waktu), supaya UI bisa
    menahannya sambil menampilkan peringatan.
    """

    def __init__(self, model, p_tip=None, tol_dist_mm=3.0, max_rms_mm=1.5, calib=None):
        import led_hilang
        self.led_hilang = led_hilang.buat(model, p_tip, calib)       # None = cara lama saja
        self.pose_lama = None                        # (R, t, waktu, waktu 3 LED terakhir)
        self.model = np.asarray(model)               # (3,3) red, green, blue
        self.p_tip = None if p_tip is None else np.asarray(p_tip)
        self.tol = tol_dist_mm
        self.max_rms = max_rms_mm
        names = ("red", "green", "blue")
        self.model_dist = pairwise_distances(dict(zip(names, self.model)))
        self.last_tip = None
        self.last_ok_time = None

    def update(self, pts, t_now=None, dets=None):
        out = self._tiga_led(pts)
        out.update(estimasi=False, hilang=None, duga_mm=None)
        if out["status"] != "TRACKING" and None not in (dets, t_now, self.led_hilang, self.pose_lama):
            R, t, t_lama, t_tiga = self.pose_lama
            p = self.led_hilang.cari(dets, R, t, t_now - t_lama, t_now - t_tiga)
            if p is not None:
                out.update(status="TRACKING", estimasi=True, **{k: p[k] for k in ("R", "t", "tip", "rms", "hilang", "duga_mm")})
        if out["status"] == "TRACKING":
            if t_now is not None:
                self.pose_lama = (out["R"], out["t"], t_now, self.pose_lama[3] if out["estimasi"] else t_now)
            if out["tip"] is not None:
                self.last_tip = out["tip"]
                self.last_ok_time = t_now
        return out

    def _tiga_led(self, pts):
        """Cara biasa: pose dari 3 titik 3D."""
        names = ("red", "green", "blue")
        # titik NaN/inf (triangulasi gagal, mis. pasangan kiri-kanan salah) dianggap tidak terlihat
        visible = [n for n in names if pts.get(n) is not None and np.all(np.isfinite(pts[n]))]
        out = {"status": "LOST", "R": None, "t": None, "tip": None, "rms": None,
               "n_led": len(visible), "dist_err": None}
        if len(visible) < 3:
            out["status"] = "PARTIAL" if len(visible) == 2 else "LOST"
            return out

        # identitas LED dicek dari GEOMETRI, bukan cuma warna: coba semua
        # urutan 3 titik, ambil yang jarak antar-LED-nya paling cocok dengan model
        # (warna yang tertukar karena white balance / sudut LED jadi tidak masalah)
        best = None
        for perm in itertools.permutations(names):
            cand = {n: pts[m] for n, m in zip(names, perm)}
            d = pairwise_distances(cand)
            e = max(abs(d[k] - self.model_dist[k]) for k in self.model_dist)
            if best is None or e < best[0]:
                best = (e, cand, perm)
        err, pts = best[0], best[1]
        out["relabel"] = tuple(best[2]) != names
        out["dist_err"] = err
        if err > self.tol:
            out["status"] = "PARTIAL"
            return out

        P = np.vstack([pts[n] for n in names])
        R, t, rms, _ = kabsch(self.model, P)
        out.update(R=R, t=t, rms=rms)
        if rms > self.max_rms:
            out["status"] = "PARTIAL"
            return out

        out["status"] = "TRACKING"
        if self.p_tip is not None:
            out["tip"] = R @ self.p_tip + t
        return out


def buat_tracker(model, p_tip=None, calib=None, **kw):
    """StylusTracker untuk stylus T, atau TrackerCincin kalau ketiga LED di model segaris (stylus cincin)."""
    import stylus_cincin
    if not stylus_cincin.segaris(model):
        return StylusTracker(model, p_tip, calib=calib, **kw)
    if calib is not None:                             # deteksi ikut memakai bentuk hasil ukur, bukan bentuk CAD
        stylus_cincin.pakai_model(calib, model, p_tip)
    return stylus_cincin.TrackerCincin(model, p_tip)


class KalmanCV:
    """
    Filter Kalman 3D model kecepatan konstan untuk posisi ujung stylus.
        state x = [px, py, pz, vx, vy, vz]   (mm, mm/s)
        prediksi : p += v·dt ; v tetap (+ noise percepatan q)
        update   : ukur posisi (noise r)
    Gunanya:
        - meredam jitter (noise pengukuran) tanpa rata-rata bergerak yang bikin lag besar
        - memprediksi posisi beberapa ms ke depan (kompensasi latensi)
        - menjembatani oklusi sangat singkat (prediksi saat LED hilang)
    Tuning:
        r  = noise ukur (mm)        ~ jitter statik terukur (tombol J di 6_tracking_live)
        q  = noise percepatan (mm/s^2): besar = responsif tapi kurang halus,
             kecil = halus tapi tertinggal saat stylus berbelok cepat
    """

    def __init__(self, r_mm=0.3, q_mm_s2=200.0, gate_mm=15.0):
        self.r, self.q, self.gate = r_mm, q_mm_s2, gate_mm
        self.x = None
        self.P = None
        self.t = None

    def reset(self):
        self.x = self.P = self.t = None

    def _F_Q(self, dt):
        F = np.eye(6)
        F[:3, 3:] = np.eye(3) * dt
        # noise percepatan putih (model diskret)
        G = np.vstack([np.eye(3) * 0.5 * dt * dt, np.eye(3) * dt])
        Q = G @ G.T * self.q ** 2
        return F, Q

    def predict(self, t):
        if self.x is None:
            return None
        dt = max(t - self.t, 1e-4)
        F, Q = self._F_Q(dt)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.t = t
        return self.x[:3].copy()

    def update(self, z, t):
        """z: posisi terukur (3,) pada waktu t (detik). Return posisi tersaring."""
        z = np.asarray(z, dtype=float)
        if self.x is None:
            self.x = np.r_[z, 0, 0, 0]
            self.P = np.diag([self.r ** 2] * 3 + [500.0 ** 2] * 3)
            self.t = t
            return z.copy()
        self.predict(t)
        H = np.hstack([np.eye(3), np.zeros((3, 3))])
        y = z - H @ self.x
        if np.linalg.norm(y) > self.gate:
            # lompatan terlalu besar (mis. setelah oklusi lama): mulai ulang
            self.reset()
            return self.update(z, t)
        S = H @ self.P @ H.T + np.eye(3) * self.r ** 2
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(6) - K @ H) @ self.P
        return self.x[:3].copy()

    def ahead(self, dt_ahead):
        """Posisi diprediksi dt_ahead detik ke depan (kompensasi latensi)."""
        if self.x is None:
            return None
        return self.x[:3] + self.x[3:] * dt_ahead
