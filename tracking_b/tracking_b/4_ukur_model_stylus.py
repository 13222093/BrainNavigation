"""
4_ukur_model_stylus.py
======================
Ukur geometri 3 LED pada stylus uji (sekali saja per stylus).

Caranya: stylus dihadapkan ke kedua kamera (sebaiknya disandarkan; goyang
sedikit tidak apa-apa), lalu 100 frame direkam. Tiap frame disejajarkan
(Kabsch) ke bentuk rata-rata, jadi yang dirata-rata hanya bentuk segitiga
LED. Hasilnya disimpan sebagai "model" stylus dalam frame lokalnya sendiri,
dipakai oleh Kabsch untuk menghitung pose di setiap frame.

Cara pakai:
    python 4_ukur_model_stylus.py
    -> SPASI untuk mulai rekam, Q untuk keluar

Output: output/stylus_model.npz  (model, jarak antar-LED)
Cek yang dicetak:
    - std bentuk tiap LED < 0.3 mm  -> deteksi dan triangulasi stabil
    - tiga jarak antar-LED berbeda minimal ~5 mm satu sama lain
"""

import os as _os
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))  # path relatif (output/, benda_uji.csv) dihitung dari folder paket

import os
import cv2
import numpy as np

import tracker_core as tc
from arsip import arsipkan
import geometri as g

N_FRAMES = 100
# Frame dibuang kalau error proyeksi ulang stereo (rata2 per LED, kiri+kanan) di atas ini:
# tanda salah satu titik bukan LED (pantulan / lampu latar) atau LED tertukar.
MAKS_ERR_PX = 3.0
# Stylus boleh sedikit goyang (dipegang / tertarik kabel): tiap frame disejajarkan (Kabsch) ke bentuk
# rata-rata, jadi yang dirata-rata hanya BENTUK segitiga LED, bukan posisinya di depan kamera.
# Std bentuk (setelah disejajarkan) di atas ini -> deteksi / triangulasi terlalu noisy, model tidak
# disimpan (model lama tidak tertimpa). Target < 0,3 mm.
MAKS_STD_MM = 2.0
# Frame yang bentuknya meleset > BUANG_RMS_KALI x median (min BUANG_RMS_MIN_MM) dari bentuk rata-rata
# dibuang: biasanya stylus bergerak cepat saat dua kamera tidak memotret di saat yang persis sama.
BUANG_RMS_KALI = 3.0
BUANG_RMS_MIN_MM = 0.5


def rata_bentuk(F):
    """F: (N, 3, 3) titik 3D per frame (urutan tc.LED_NAMES).
    Return (bentuk rata-rata (3, 3) di koordinat frame pertama, titik tiap frame setelah
    disejajarkan (N, 3, 3), rms tiap frame ke bentuk rata-rata (N,))."""
    ref = F[0]
    for _ in range(5):
        A = np.empty_like(F)
        rms = np.empty(len(F))
        for i, P in enumerate(F):
            R, t, rms[i], _ = g.kabsch(P, ref)
            A[i] = P @ R.T + t
        ref = A.mean(axis=0)
    return ref, A, rms


def main():
    calib = tc.load_calibration()
    cam = tc.StereoCamera()
    samples = {n: [] for n in tc.LED_NAMES}
    recording = False
    dibuang = 0
    print("Letakkan stylus diam di depan kamera. SPASI = mulai rekam, Q = keluar.")

    while True:
        fl, fr, _, _ = cam.read()
        if fl is None:
            continue
        dl, _ = tc.detect_leds(fl, "L")
        dr, _ = tc.detect_leds(fr, "R")
        pts = tc.triangulate_all(dl, dr, calib)

        lengkap = all(pts[n] is not None for n in tc.LED_NAMES)
        err = tc.last_match["err_px"] if lengkap else None
        bagus = lengkap and err is not None and err <= MAKS_ERR_PX
        if recording and lengkap and not bagus:
            dibuang += 1
        if recording and bagus:
            for n in tc.LED_NAMES:
                samples[n].append(pts[n])
            if len(samples["red"]) >= N_FRAMES:
                break

        info = f"rekam {len(samples['red'])}/{N_FRAMES} (dibuang {dibuang})" if recording else "SPASI = mulai rekam"
        cv2.putText(fl, info, (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        if not lengkap:
            status, warna = "3 LED belum terlihat di kedua kamera", (0, 0, 255)
        elif bagus:
            status, warna = f"OK  error {err:.1f} px", (0, 255, 0)
        else:
            status, warna = f"error {err:.1f} px > {MAKS_ERR_PX:.0f}: ada titik bukan LED", (0, 165, 255)
        cv2.putText(fl, status, (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.0, warna, 2)
        tc.tampilkan("Kiri", tc.draw_detections(fl, dl, "KIRI"))
        tc.tampilkan("Kanan", tc.draw_detections(fr, dr, "KANAN"))
        k = cv2.waitKey(1) & 0xFF
        if k == ord(" "):
            recording = True
        elif k in (ord("q"), 27):
            cam.release()
            cv2.destroyAllWindows()
            return

    cam.release()
    cv2.destroyAllWindows()

    F = np.stack([np.vstack([samples[n][i] for n in tc.LED_NAMES]) for i in range(len(samples["red"]))])
    gerak = float(np.max(np.std(F.mean(axis=1), axis=0)))      # std posisi pusat segitiga (info saja)
    _, _, rms = rata_bentuk(F)
    batas = max(BUANG_RMS_KALI * float(np.median(rms)), BUANG_RMS_MIN_MM)
    pakai = rms <= batas
    bentuk, A, rms = rata_bentuk(F[pakai])
    mean = {n: bentuk[k] for k, n in enumerate(tc.LED_NAMES)}

    print("=" * 60)
    print(f"Frame terekam {N_FRAMES}, dibuang {dibuang} (error proyeksi ulang > {MAKS_ERR_PX} px)")
    print(f"Stylus bergeser selama rekam: std pusat {gerak:.1f} mm (boleh, tiap frame disejajarkan dulu)")
    print(f"Frame dipakai {int(pakai.sum())}, dibuang {int((~pakai).sum())} (bentuk meleset > {batas:.2f} mm,"
          f" biasanya gerak cepat)")
    for k, n in enumerate(tc.LED_NAMES):
        print(f"{n:6s}: std bentuk xyz {np.round(np.std(A[:, k], axis=0), 3)} mm")
    print(f"rms bentuk per frame: median {np.median(rms):.2f} mm, maks {np.max(rms):.2f} mm")
    dist = g.pairwise_distances(mean)
    for k, v in dist.items():
        print(f"jarak {k:13s}: {v:.2f} mm")

    std_maks = max(float(np.max(np.std(A[:, k], axis=0))) for k in range(3))
    if pakai.sum() < N_FRAMES // 2 or std_maks > MAKS_STD_MM:
        print(f"GAGAL: bentuk segitiga LED tidak stabil (std maks {std_maks:.1f} mm > {MAKS_STD_MM:.0f} mm"
              f" atau frame dipakai < {N_FRAMES // 2}).")
        print("       Model TIDAK disimpan (model lama tetap dipakai). Gerakkan stylus lebih pelan / sandarkan, ulangi.")
        return

    vals = sorted(dist.values())
    if min(np.diff(vals)) < 5.0:
        print("PERINGATAN: dua jarak antar-LED hampir sama (< 5 mm). Identitas LED")
        print("            lebih sulit dicek dari geometri. Sebaiknya geser satu LED.")
    if vals[0] < 30.0:
        print("PERINGATAN: ada LED yang berjarak < 30 mm. Orientasi akan lebih noisy.")

    # cek segaris: tinggi segitiga dari LED terjauh ke garis dua LED lainnya
    P = np.array([mean["red"], mean["green"], mean["blue"]])
    luas2 = np.linalg.norm(np.cross(P[1] - P[0], P[2] - P[0]))
    tinggi = luas2 / max(dist and max(dist.values()), 1e-6)
    print(f"Tinggi segitiga LED  : {tinggi:.1f} mm  (minimal ~20 mm; makin besar makin baik)")
    if tinggi < 10.0:
        print("GAGAL: ketiga LED (hampir) SEGARIS. Pose stylus tidak bisa dihitung.")
        print("       Geser satu LED ke samping (3-4 cm dari garis dua LED lain), lalu ukur ulang.")
        return
    if tinggi < 20.0:
        print("PERINGATAN: segitiga LED pipih, orientasi akan noisy. Disarankan geser satu LED lebih jauh.")

    model = g.model_from_points(mean["red"], mean["green"], mean["blue"])
    os.makedirs("output", exist_ok=True)
    arsipkan(tc.STYLUS_FILE)
    np.savez(tc.STYLUS_FILE, model=model, names=np.array(tc.LED_NAMES),
             dist_names=np.array(list(dist.keys())), dist_vals=np.array(list(dist.values())))
    print(f"\nTersimpan: {tc.STYLUS_FILE}")
    print("Lanjut: python 5_kalibrasi_pivot.py")


if __name__ == "__main__":
    main()
