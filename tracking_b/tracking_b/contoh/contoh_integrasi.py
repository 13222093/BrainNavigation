"""
contoh_integrasi.py  (untuk bagian C)
=====================================
Contoh memakai pelacak_stylus.PelacakStylus dari program lain. Jendela OpenCV di sini
hanya pengganti UI: di software final, ganti dengan widget GUI pilihan C.

    python contoh/contoh_integrasi.py --simulasi     # tanpa kamera (untuk mengembangkan UI)
    python contoh/contoh_integrasi.py                # kamera sungguhan (butuh kalibrasi + model stylus)
    python contoh/contoh_integrasi.py --simulasi --udp 127.0.0.1:5005   # sekaligus kirim UDP

Tombol (di jendela preview):
    R : rekam titik fiducial (ujung diam, rata-rata 30 frame TRACKING) -> titik_fiducial.csv
    K : Kalman on/off
    Q : keluar

Pola yang ditunjukkan (sama untuk Tkinter / Qt / web):
    1. p.mulai() sekali saat aplikasi dibuka (beri tahu pengguna: "membuka kamera...").
    2. Timer GUI (~30 ms): p.posisi() untuk angka/status, p.gambar() untuk preview.
    3. Rekam fiducial tanpa membekukan GUI: rekam_titik_mulai() lalu cek rekam_titik_hasil()
       di timer yang sama, tampilkan rekam_titik_progres() sebagai progress bar.
    4. Cek p.info()["galat"] berkala: kalau tidak None, kamera berhenti (tampilkan ke pengguna).
    5. p.berhenti() saat aplikasi ditutup.
"""

import argparse
import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pelacak_stylus import PelacakStylus  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulasi", action="store_true", help="tanpa kamera")
    ap.add_argument("--udp", default=None, help="host:port untuk sekaligus mengirim UDP, mis. 127.0.0.1:5005")
    args = ap.parse_args()
    udp = None
    if args.udp:
        host, port = args.udp.rsplit(":", 1)
        udp = (host, int(port))

    p = PelacakStylus(simulasi=args.simulasi, kirim_udp=udp)
    print("Membuka kamera..." if not args.simulasi else "Mode simulasi...")
    p.mulai()
    info = p.info()
    print(f"Siap. Mode {info['mode']}, yang dilacak: {info['yang_dilacak']}")
    print(f"Kalibrasi: {info['kalibrasi']}")
    print("R = rekam titik, K = Kalman, Q = keluar")

    titik = []
    try:
        while True:
            d = p.posisi()
            kiri, kanan = p.gambar(skala=0.5)
            if kiri is not None:
                prog = p.rekam_titik_progres()
                if prog is not None:
                    cv2.putText(kiri, f"merekam titik {prog[0]}/{prog[1]} - tahan diam", (10, kiri.shape[0] - 15),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.imshow("Preview bagian B (contoh)", np.hstack([kiri, kanan]))

            hasil, sebaran = p.rekam_titik_hasil()
            if hasil is not None:
                titik.append([len(titik) + 1, *np.round(hasil, 3), round(sebaran, 3)])
                peringatan = "  <- sebaran besar, sebaiknya ulang" if sebaran > 0.5 else ""
                print(f"[TITIK {len(titik)}] x {hasil[0]:+.2f}  y {hasil[1]:+.2f}  z {hasil[2]:+.2f} mm"
                      f" | sebaran {sebaran:.3f} mm{peringatan}")

            galat = p.info()["galat"]
            if galat:
                print(f"Pelacak berhenti: {galat}")
                break

            k = cv2.waitKey(30) & 0xFF
            if k == ord("r"):
                p.rekam_titik_mulai(30)
                print(f"Merekam... (status sekarang {d['status']})")
            elif k == ord("k"):
                p.set_kalman(not p.kalman)
                print(f"Kalman {'ON' if p.kalman else 'OFF'}")
            elif k in (ord("q"), 27):
                break
    finally:
        p.berhenti()
        cv2.destroyAllWindows()

    if titik:
        with open("titik_fiducial.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "x", "y", "z", "sebaran_mm"])
            w.writerows(titik)
        print(f"{len(titik)} titik tersimpan di titik_fiducial.csv")


if __name__ == "__main__":
    main()
