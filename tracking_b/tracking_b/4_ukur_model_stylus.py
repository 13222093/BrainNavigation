"""
4_ukur_model_stylus.py
======================
Ukur geometri 3 LED pada stylus uji (sekali saja per stylus).

Caranya: stylus diletakkan DIAM (dijepit / disandarkan) menghadap kedua
kamera, lalu posisi 3D tiap LED dirata-rata dari 100 frame. Hasilnya
disimpan sebagai "model" stylus dalam frame lokalnya sendiri, dipakai oleh
Kabsch untuk menghitung pose di setiap frame.

Cara pakai:
    python 4_ukur_model_stylus.py
    -> SPASI untuk mulai rekam (stylus harus diam), Q untuk keluar

Output: output/stylus_model.npz  (model, jarak antar-LED)
Cek yang dicetak:
    - std posisi tiap LED < 0.3 mm  -> stylus benar-benar diam, deteksi stabil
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
# Target std tiap LED < 0,3 mm (stylus diam). Di atas ini stylus jelas bergerak / tersenggol saat
# rekam: rata-rata posisinya tidak berarti, jadi model tidak disimpan (model lama tidak tertimpa).
MAKS_STD_MM = 2.0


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

    mean = {n: np.mean(samples[n], axis=0) for n in tc.LED_NAMES}
    print("=" * 60)
    print(f"Frame dipakai {N_FRAMES}, dibuang {dibuang} (error proyeksi ulang > {MAKS_ERR_PX} px)")
    for n in tc.LED_NAMES:
        s = np.std(samples[n], axis=0)
        print(f"{n:6s}: rata2 {np.round(mean[n], 2)} mm | std xyz {np.round(s, 3)} mm")
    dist = g.pairwise_distances(mean)
    for k, v in dist.items():
        print(f"jarak {k:13s}: {v:.2f} mm")

    std_maks = max(float(np.max(np.std(samples[n], axis=0))) for n in tc.LED_NAMES)
    if std_maks > MAKS_STD_MM:
        print(f"GAGAL: stylus bergerak saat rekam (std maks {std_maks:.1f} mm > {MAKS_STD_MM:.0f} mm).")
        print("       Model TIDAK disimpan (model lama tetap dipakai). Sandarkan / jepit stylus sampai diam, ulangi.")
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
