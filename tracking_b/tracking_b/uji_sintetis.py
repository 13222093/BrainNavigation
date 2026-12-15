"""
uji_sintetis.py
===============
Uji semua matematika tanpa kamera, pakai data buatan yang jawabannya
sudah diketahui. Jalankan dulu sebelum tes di hardware:

    python uji_sintetis.py

Kalau semua baris "OK", kode Kabsch, pivot, triangulasi, dan registrasi
benar; error yang muncul saat tes nyata berasal dari hardware/kalibrasi.
"""

import os as _os
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))  # path relatif (output/, benda_uji.csv) dihitung dari folder paket

import numpy as np
import cv2

import geometri as g

rng = np.random.default_rng(0)


def rot_acak(max_deg=180):
    ax = rng.normal(size=3)
    ax /= np.linalg.norm(ax)
    ang = np.radians(rng.uniform(-max_deg, max_deg))
    R, _ = cv2.Rodrigues(ax * ang)
    return R


def cek(nama, ok, detail=""):
    print(f"[{'OK ' if ok else 'GAGAL'}] {nama} {detail}")
    return ok


semua = True

# 1. Kabsch memulihkan R, t yang diketahui
A = rng.uniform(-50, 50, size=(6, 3))
R0, t0 = rot_acak(), rng.uniform(-200, 200, 3)
R, t, rms, _ = g.kabsch(A, A @ R0.T + t0)
semua &= cek("Kabsch tanpa noise", np.allclose(R, R0, atol=1e-9) and np.allclose(t, t0, atol=1e-6), f"rms={rms:.2e}")

# 2. Model stylus dari 3 LED + StylusTracker
led = {"red": np.array([0.0, 0, 0]), "green": np.array([50.8, 0, 0]), "blue": np.array([10.2, 40.6, 0])}
model = g.model_from_points(led["red"], led["green"], led["blue"])
p_tip_true = np.array([5.0, -20.0, -110.0])           # ujung ~11 cm dari pusat LED
trk = g.StylusTracker(model, p_tip_true)
R0, t0 = rot_acak(60), np.array([20.0, -30.0, 700.0])
pts = {n: R0 @ m + t0 for n, m in zip(("red", "green", "blue"), model)}
out = trk.update(pts)
semua &= cek("Tracker status TRACKING", out["status"] == "TRACKING")
semua &= cek("Tracker posisi ujung", np.allclose(out["tip"], R0 @ p_tip_true + t0, atol=1e-6))

# warna tertukar -> identitas dibetulkan dari geometri, posisi ujung tetap benar
swap = dict(pts)
swap["red"], swap["blue"] = pts["blue"], pts["red"]
o2 = trk.update(swap)
semua &= cek("Warna tertukar dibetulkan dari geometri", o2["status"] == "TRACKING" and o2["relabel"]
             and np.allclose(o2["tip"], R0 @ p_tip_true + t0, atol=1e-6))
# benda lain (geometri beda dari model) -> PARTIAL, bukan posisi salah
asing = dict(pts)
asing["blue"] = pts["blue"] + np.array([15.0, 0, 0])
semua &= cek("Geometri asing ditolak", trk.update(asing)["status"] == "PARTIAL")
semua &= cek("2 LED -> PARTIAL", trk.update({"red": pts["red"], "green": pts["green"], "blue": None})["status"] == "PARTIAL")


# Kalman: (a) stylus diam + noise 0,3 mm -> jitter turun, (b) gerak 100 mm/s -> tidak tertinggal jauh
rng_k = np.random.default_rng(7)
kf = g.KalmanCV(r_mm=0.3, q_mm_s2=200.0)
raw, filt = [], []
for i in range(300):
    z = np.array([10.0, 20.0, 600.0]) + rng_k.normal(0, 0.3, 3)
    raw.append(z); filt.append(kf.update(z, i / 30.0))
j_raw = np.sqrt(np.mean(np.sum((np.array(raw[50:]) - [10, 20, 600]) ** 2, axis=1)))
j_kf = np.sqrt(np.mean(np.sum((np.array(filt[50:]) - [10, 20, 600]) ** 2, axis=1)))
semua &= cek("Kalman meredam jitter statik", j_kf < 0.85 * j_raw, f"mentah {j_raw:.3f} mm -> Kalman {j_kf:.3f} mm")
kf = g.KalmanCV(r_mm=0.3, q_mm_s2=200.0)
lag = []
for i in range(150):
    t = i / 30.0
    truth = np.array([100.0 * t, 0.0, 600.0])
    est = kf.update(truth + rng_k.normal(0, 0.3, 3), t)
    if i > 30:
        lag.append(np.linalg.norm(est - truth))
semua &= cek("Kalman mengikuti gerak 100 mm/s", np.mean(lag) < 1.0, f"error rata2 {np.mean(lag):.3f} mm")

# 3. Pivot: 300 pose, ujung diam di p_pivot, noise LED 0,15 mm
p_pivot_true = np.array([30.0, 10.0, 650.0])
Rs, ts = [], []
for _ in range(300):
    Ri = rot_acak(35) @ rot_acak(5)
    ti = p_pivot_true - Ri @ p_tip_true
    noisy = (model @ Ri.T + ti) + rng.normal(0, 0.15, size=(3, 3))
    Re, te, _, _ = g.kabsch(model, noisy)
    Rs.append(Re)
    ts.append(te)
p_tip, p_piv, rms, _ = g.kalibrasi_pivot(Rs, ts)
err_tip = np.linalg.norm(p_tip - p_tip_true)
semua &= cek("Pivot (noise 0,15 mm)", err_tip < 1.0, f"error p_tip {err_tip:.3f} mm, rms {rms:.3f} mm, sudut {g.sebaran_sudut_deg(Rs):.0f} deg")

# 4. Triangulasi DLT dengan kamera stereo sintetis (baseline 375 mm, 1280x720)
K = np.array([[1200.0, 0, 640], [0, 1200.0, 360], [0, 0, 1]])
dist = np.zeros(5)
ang = np.radians(-12)
Rlr = np.array([[np.cos(ang), 0, np.sin(ang)], [0, 1, 0], [-np.sin(ang), 0, np.cos(ang)]])
Tlr = np.array([[-375.0], [0], [0]])
calib = {"K_l": K, "dist_l": dist, "K_r": K, "dist_r": dist,
         "P1": K @ np.hstack([np.eye(3), np.zeros((3, 1))]), "P2": K @ np.hstack([Rlr, Tlr])}
import tracker_core as tc
X = np.array([150.0, -40.0, 700.0])
uvL = calib["P1"] @ np.append(X, 1)
uvR = calib["P2"] @ np.append(X, 1)
uvL, uvR = uvL[:2] / uvL[2], uvR[:2] / uvR[2]
Xe = tc.triangulate_point(*uvL, *uvR, calib)
semua &= cek("Triangulasi DLT tanpa noise", np.linalg.norm(Xe - X) < 1e-3, f"error {np.linalg.norm(Xe - X):.2e} mm")
errs = []
for _ in range(500):
    nl, nr = rng.normal(0, 0.2, 2), rng.normal(0, 0.2, 2)
    errs.append(np.linalg.norm(tc.triangulate_point(*(uvL + nl), *(uvR + nr), calib) - X))
print(f"      noise centroid 0,2 px -> error 3D rata2 {np.mean(errs):.3f} mm (Z = 700 mm)")

# 5. Registrasi pada balok uji: noise ujung stylus 0,5 mm
benda = {}
for r in open("benda_uji.csv").read().strip().splitlines()[1:]:
    i, x, y, z = r.split(",")
    benda[int(i)] = np.array([float(x), float(y), float(z)])
Rcb, tcb = rot_acak(), np.array([-50.0, 20.0, 650.0])     # benda -> kamera
ukur = {i: Rcb @ p + tcb + rng.normal(0, 0.5, 3) for i, p in benda.items()}
fid = [1, 2, 7, 6]
R, t, fre, _ = g.kabsch(np.array([ukur[f] for f in fid]), np.array([benda[f] for f in fid]))
tre = [np.linalg.norm(g.apply(R, t, ukur[i]) - benda[i]) for i in benda if i not in fid]
semua &= cek("Registrasi balok uji (noise 0,5 mm)", max(tre) < 2.5,
             f"FRE {fre:.2f} mm, TRE rata2 {np.mean(tre):.2f} mm, maks {max(tre):.2f} mm")

# 5b. Titik LED rusak (NaN) dari triangulasi: tracker tidak boleh crash
tr = g.StylusTracker(model, p_tip_true)
pts_nan = {"red": np.array([np.nan, 0.0, 600.0]), "green": model[1] + 600.0, "blue": model[2] + 600.0}
try:
    st = tr.update(pts_nan, 0.0)["status"]
    semua &= cek("Titik LED NaN tidak membuat crash", st in ("PARTIAL", "LOST"), f"status {st}")
except Exception as e:
    semua &= cek("Titik LED NaN tidak membuat crash", False, f"{type(e).__name__}: {e}")

# 6. Antarmuka data B -> C: kirim lewat UDP ke diri sendiri, cek format final
import json
import socket
import kirim_data
rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
rx.bind(("127.0.0.1", 0))
rx.settimeout(1.0)
tx = kirim_data.PengirimUDP("127.0.0.1", rx.getsockname()[1])
tx.kirim_pose(0.0, "LOST", None)                       # belum pernah valid -> null
tx.kirim_pose(0.1, "TRACKING", [1.0, 2.0, 600.0])
tx.kirim_pose(0.2, "PARTIAL", None)                    # tidak valid -> posisi terakhir ditahan
tx.kirim_pose(0.3, "TRACKING", [np.nan, 2.0, 600.0])   # hasil hitung rusak -> LOST, JSON tetap sah
try:
    raw = [rx.recvfrom(4096)[0].decode() for _ in range(4)]
    m = [json.loads(r) for r in raw]
    ok = (set(m[1]) == {"x", "y", "z", "status", "t", "frame"}
          and m[0]["x"] is None
          and [m[1][k] for k in "xyz"] == [1.0, 2.0, 600.0]
          and m[2]["status"] == "PARTIAL" and [m[2][k] for k in "xyz"] == [1.0, 2.0, 600.0]
          and m[3]["status"] == "LOST" and "NaN" not in raw[3])
    detail = "{x, y, z, status, t, frame}, posisi ditahan saat tidak TRACKING, tanpa NaN"
except (socket.timeout, OSError) as e:
    ok, detail = False, f"tidak ada pesan diterima ({e})"
tx.tutup()
rx.close()
semua &= cek("Format kirim data ke C (UDP loopback)", ok, detail)

print("\nSEMUA OK" if semua else "\nADA YANG GAGAL")
