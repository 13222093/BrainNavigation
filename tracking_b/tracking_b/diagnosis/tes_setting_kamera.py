"""
tes_setting_kamera.py
Membandingkan setting driver kamera KIRI dan KANAN berdampingan, lalu
mengukur ukuran & kecerahan LED di kedua kamera.

Cara pakai:
    python diagnosis/tes_setting_kamera.py             # tabel setting + ukur LED (nyalakan LED di depan kamera)
    python diagnosis/tes_setting_kamera.py --dialog    # + buka dialog driver KEDUA kamera bergantian
Hasil: baris yang ditandai <== BEDA adalah setting yang tidak sama di dua kamera.
"""
import os as _os
import sys as _sys
_PAKET = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # folder tracking_b
_sys.path.insert(0, _PAKET)
_os.chdir(_PAKET)

import sys
import time
import cv2
import numpy as np
import tracker_core as tc

PROPS = [("exposure", cv2.CAP_PROP_EXPOSURE), ("gain", cv2.CAP_PROP_GAIN),
         ("brightness", cv2.CAP_PROP_BRIGHTNESS), ("contrast", cv2.CAP_PROP_CONTRAST),
         ("saturation", cv2.CAP_PROP_SATURATION), ("hue", cv2.CAP_PROP_HUE),
         ("sharpness", cv2.CAP_PROP_SHARPNESS), ("gamma", cv2.CAP_PROP_GAMMA),
         ("backlight", cv2.CAP_PROP_BACKLIGHT), ("auto_exposure", cv2.CAP_PROP_AUTO_EXPOSURE),
         ("auto_wb", cv2.CAP_PROP_AUTO_WB), ("wb_temperature", cv2.CAP_PROP_WB_TEMPERATURE),
         ("focus", cv2.CAP_PROP_FOCUS), ("zoom", cv2.CAP_PROP_ZOOM), ("iris", cv2.CAP_PROP_IRIS)]


def ukur_led(frame):
    """3 blob paling terang: luas (px), puncak, jumlah piksel jenuh (>=250)."""
    v = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 2]
    mask = (v > tc.cfg.BRIGHT_V).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
    blobs = sorted([(st[i, cv2.CC_STAT_AREA], i) for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 6], reverse=True)[:3]
    out = []
    for area, i in blobs:
        px = v[lab == i]
        out.append((int(area), int(px.max()), int((px >= 250).sum())))
    halo = int(((v > 40) & (v <= tc.cfg.BRIGHT_V)).sum())       # piksel "pendaran" di sekitar LED
    return out, halo, float(v.mean())


def main():
    il, ir = tc.LEFT_CAMERA_INDEX, tc.RIGHT_CAMERA_INDEX
    print(f"KIRI = index {il}, KANAN = index {ir}  (tutup satu lensa untuk tahu kamera fisik yang mana)")
    caps = {"KIRI": tc.setup_camera(il), "KANAN": tc.setup_camera(ir)}
    for _ in range(10):
        for c in caps.values():
            c.read()

    print(f"\n{'setting':16s}{'KIRI':>12s}{'KANAN':>12s}")
    for nama, p in PROPS:
        a, b = caps["KIRI"].get(p), caps["KANAN"].get(p)
        beda = "  <== BEDA" if abs(a - b) > 1e-6 else ""
        print(f"{nama:16s}{a:12.2f}{b:12.2f}{beda}")

    print("\nUkur LED (rata-rata 30 frame). Nyalakan LED, breadboard diam, hadap ke tengah kedua kamera.")
    hasil = {k: [] for k in caps}
    for _ in range(30):
        for k, c in caps.items():
            ok, f = c.read()
            if ok:
                hasil[k].append(ukur_led(f))
    for k, h in hasil.items():
        if not h:
            print(f"  {k}: gagal baca")
            continue
        led = h[-1][0]
        halo = np.mean([x[1] for x in h]); terang = np.mean([x[2] for x in h])
        teks = " | ".join(f"luas {a} px, puncak {m}, jenuh {s}" for a, m, s in led) or "LED tidak terdeteksi"
        print(f"  {k:5s}: {teks}")
        print(f"         piksel pendaran (redup di sekitar LED): {halo:.0f} | kecerahan rata2 gambar {terang:.1f}")

    if "--dialog" in sys.argv:
        for k, c in caps.items():
            print(f"\nDialog driver kamera {k} dibuka. Samakan setting dengan kamera satunya, tutup dialog,")
            print("lalu tekan Q di jendela preview untuk lanjut.")
            c.set(cv2.CAP_PROP_SETTINGS, 1)
            while True:
                ok, f = c.read()
                if ok:
                    tc.tampilkan(k.capitalize(), f)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            cv2.destroyAllWindows()
    for c in caps.values():
        c.release()


if __name__ == "__main__":
    main()
