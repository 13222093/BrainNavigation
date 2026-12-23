"""
cek_terang.py
=============
Ukur terang manik stylus cincin (atau LED apa pun yang berwarna) di kamera, sebelum semua bagian dirakit.

Taruh satu manik menyala 1 m dari kamera, lalu putar pelan satu putaran penuh. Angka yang dipakai adalah
chroma (kanal warna terbesar dikurangi terkecil, 0-255), sama dengan yang dipakai pelacak manik.
    di bawah 55  : REDUP, pelacak mulai sering kehilangan manik
    55 sampai 80 : PAS-PASAN
    di atas 80   : CUKUP
    putih di tengah: TERLALU TERANG, warna hilang
Batas 55 berasal dari simulasi uji_cincin.py: chroma sekitar 46 = 72 dari 80 pose terlacak, sekitar 54 = 79 dari 80.

Cara pakai:
    python cek_terang.py            kamera kiri
    python cek_terang.py kanan      kamera kanan
Klik manik di gambar kalau kotaknya menempel di benda lain (klik kanan = cari di seluruh gambar).
Tombol: + lebih terang (exposure lebih lama), - lebih gelap, R ulangi catatan terendah,
        S simpan exposure untuk laptop ini, Q keluar
"""
import os as _os
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))

import sys

import cv2
import numpy as np

REDUP, CUKUP = 55, 80
LEBAR = (5, 170)          # px, ukuran gumpalan yang masih mungkin satu manik (18 mm pada 0,3 sampai 3 m)


def ukur(frame, dekat=None):
    """Gumpalan berwarna paling besar: dict(kotak, terang, putih, lebar) atau None.
    terang = chroma persentil 90 di gumpalan, putih = bagian gumpalan yang semua kanalnya hampir mentok.
    dekat = (u, v): hanya gumpalan yang memuat titik ini."""
    c = frame.max(axis=2).astype(int) - frame.min(axis=2)
    halus = cv2.GaussianBlur(c.astype(np.float32), (0, 0), 1.5)
    pilih = None
    for ambang in (20, 35, 55, 80, 120):          # latar berwarna yang menyatu dengan manik lepas di ambang yang lebih tinggi
        n, lab, st, _ = cv2.connectedComponentsWithStats((halus > ambang).astype(np.uint8))
        for i in range(1, n):
            x, y, w, h = (int(v) for v in st[i, :4])
            if not (LEBAR[0] <= max(w, h) <= LEBAR[1] and min(w, h) >= 0.4 * max(w, h) and st[i, 4] >= 0.4 * w * h):
                continue
            if dekat is not None and not (x - 15 <= dekat[0] <= x + w + 15 and y - 15 <= dekat[1] <= y + h + 15):
                continue
            skor = float(np.percentile(halus[y:y + h, x:x + w], 75)) * min(max(w, h), 40)
            if pilih is None or skor > 1.15 * pilih[0]:
                pilih = (skor, (x, y, w, h), lab == i)
    if pilih is None:
        return None
    (x, y, w, h), m = pilih[1:]
    isi = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)).astype(bool)
    return {"kotak": (x, y, w, h), "terang": float(np.percentile(c[m], 90)), "lebar": max(w, h),
            "putih": float((frame.min(axis=2)[isi] >= 235).mean())}


def nilai(h):
    if h is None:
        return "TIDAK TERLIHAT"
    if h["putih"] > 0.15:
        return "TERLALU TERANG"
    return "REDUP" if h["terang"] < REDUP else "PAS-PASAN" if h["terang"] < CUKUP else "CUKUP"


def main():
    import setelan_lokal
    import tracker_core as tc
    kanan = len(sys.argv) > 1 and sys.argv[1].lower().startswith("ka")
    cap = tc.setup_camera(tc.RIGHT_CAMERA_INDEX if kanan else tc.LEFT_CAMERA_INDEX)
    eks, rendah, klik = tc.EXPOSURE, None, [None]

    def tetikus(kejadian, x, y, *_):
        if kejadian == cv2.EVENT_LBUTTONDOWN:
            klik[0] = (x, y)
        elif kejadian == cv2.EVENT_RBUTTONDOWN:
            klik[0] = None

    cv2.namedWindow("Cek terang manik")
    cv2.setMouseCallback("Cek terang manik", tetikus)
    warna = {"CUKUP": (0, 200, 0), "PAS-PASAN": (0, 200, 255)}
    try:
        while True:
            ok, f = cap.read()
            if not ok:
                continue
            h = ukur(f, klik[0])
            v = nilai(h)
            if h is not None:
                rendah = h["terang"] if rendah is None else min(rendah, h["terang"])
                x, y, w, t = h["kotak"]
                cv2.rectangle(f, (x - 6, y - 6), (x + w + 6, y + t + 6), warna.get(v, (0, 0, 255)), 1)
            teks = f"{v}  terang {0 if h is None else h['terang']:.0f}  terendah {0 if rendah is None else rendah:.0f}  exposure {eks}"
            cv2.putText(f, teks, (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, warna.get(v, (0, 0, 255)), 2)
            cv2.putText(f, "Klik manik   + / - exposure   R ulang   S simpan   Q keluar", (16, f.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            cv2.imshow("Cek terang manik", f)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k in (ord("+"), ord("="), ord("-")):
                eks = int(np.clip(eks + (-1 if k == ord("-") else 1), -10, -4))
                tc.apply_manual(cap, eks, tc.GAIN)
                rendah = None
            if k == ord("r"):
                rendah = None
            if k == ord("s"):
                setelan_lokal.simpan(EXPOSURE=eks)
                print(f"Exposure {eks} disimpan untuk laptop ini.")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
