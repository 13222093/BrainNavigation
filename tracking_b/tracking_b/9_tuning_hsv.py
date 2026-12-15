"""
9_tuning_hsv.py
===============
HANYA untuk mode LED_DETECT = "hsv" (config.py). Mode default "rank" tidak butuh ini.

Setel rentang warna HSV tiap LED sambil melihat langsung hasil deteksi
di KEDUA kamera. Dipakai kalau 0_cek_kamera.py --led menunjukkan
"blob ganda" atau warna tidak terdeteksi.

Cara pakai:
    python 9_tuning_hsv.py
    (nyalakan stylus/LED di depan kedua kamera, posisi seperti saat dipakai)

Tombol (klik jendela kamera dulu):
    1 / 2 / 3 : pilih warna yang disetel (merah / hijau / biru)
    S         : simpan semua rentang ke output/hsv.json (dipakai otomatis oleh semua script)
    R         : kembalikan warna terpilih ke nilai default
    Q         : keluar

Slider di jendela "Kontrol":
    H min / H max : rentang hue. Untuk merah, H min > H max (mis. 170..10) = membungkus.
    S min         : saturasi minimum. NAIKKAN kalau pinggiran putih/oranye LED lain ikut terdeteksi.
    V min         : kecerahan minimum. NAIKKAN kalau pantulan redup ikut terdeteksi.

Target: tiap warna tepat 1 blob di kedua kamera ("x1" di layar), stabil saat
stylus digerakkan pelan dan dimiringkan.
"""

import os as _os
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))  # path relatif (output/, benda_uji.csv) dihitung dari folder paket

import json
import os
import cv2
import numpy as np

import tracker_core as tc

NAMES = list(tc.LED_NAMES)
KEYS = {ord("1"): "red", ord("2"): "green", ord("3"): "blue"}
WIN = "Kontrol"


def set_trackbars(rng):
    for name, v in zip(("H min", "H max", "S min", "V min"), rng):
        cv2.setTrackbarPos(name, WIN, int(v))


def read_trackbars():
    return [cv2.getTrackbarPos(n, WIN) for n in ("H min", "H max", "S min", "V min")]


def annotate(frame, ranges, selected):
    masks = tc.color_masks(frame, ranges)
    y = 40
    for name in NAMES:
        blobs = tc._blobs(masks[name])
        col = tc.DISPLAY_COLORS[name]
        areas = sorted((cv2.contourArea(c) for c in blobs), reverse=True)
        for c in blobs:
            cv2.drawContours(frame, [c], -1, col, 2 if name == selected else 1)
        status = "OK" if len(blobs) == 1 else ("HILANG" if not blobs else "GANDA")
        txt = f"{name:6s} x{len(blobs)} {status}  luas {', '.join(f'{a:.0f}' for a in areas[:3])}"
        cv2.putText(frame, txt, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
        y += 34
    return frame, masks[selected]


def main():
    ranges = tc.load_hsv()
    selected = "blue"
    cam = tc.StereoCamera()

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 500, 220)
    cv2.createTrackbar("H min", WIN, 0, 179, lambda v: None)
    cv2.createTrackbar("H max", WIN, 0, 179, lambda v: None)
    cv2.createTrackbar("S min", WIN, 0, 255, lambda v: None)
    cv2.createTrackbar("V min", WIN, 0, 255, lambda v: None)
    set_trackbars(ranges[selected])
    print("Mengedit:", selected, ranges[selected])

    while True:
        fl, fr, _, _ = cam.read()
        if fl is None:
            continue
        ranges[selected] = read_trackbars()

        fl, ml = annotate(fl, ranges, selected)
        fr, mr = annotate(fr, ranges, selected)
        head = f"Edit: {selected.upper()}  {ranges[selected]}   1/2/3 pilih, S simpan, R reset, Q keluar"
        for f in (fl, fr):
            cv2.putText(f, head, (20, f.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        small = lambda img: cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2))
        tc.tampilkan("Kiri", fl)
        tc.tampilkan("Kanan", fr)
        cv2.imshow(f"Mask {selected} (kiri | kanan)", np.hstack([small(ml), small(mr)]))

        k = cv2.waitKey(1) & 0xFF
        if k in KEYS:
            cv2.destroyWindow(f"Mask {selected} (kiri | kanan)")
            selected = KEYS[k]
            set_trackbars(ranges[selected])
            print("Mengedit:", selected, ranges[selected])
        elif k == ord("r"):
            ranges[selected] = list(tc.HSV_DEFAULT[selected])
            set_trackbars(ranges[selected])
        elif k == ord("s"):
            os.makedirs("output", exist_ok=True)
            with open(tc.HSV_FILE, "w") as f:
                json.dump(ranges, f, indent=2)
            print(f"Tersimpan ke {tc.HSV_FILE}: {ranges}")
        elif k in (ord("q"), 27):
            break

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
