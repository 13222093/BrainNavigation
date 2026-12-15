"""
arsip.py
Sebelum file hasil (.npz) ditimpa, salinan lamanya disimpan ke output/arsip/
dengan nama berisi tanggal-jam file itu dibuat, mis.
    output/arsip/stereo_calib_20261125_100412.npz
Jadi hasil kalibrasi yang bagus tidak hilang kalau tidak sengaja menjalankan ulang.
Untuk memakai hasil lama: copy file dari arsip ke output/ dengan nama aslinya.
"""
import os
import shutil
import time


def arsipkan(path):
    if not os.path.exists(path):
        return None
    folder = os.path.join(os.path.dirname(path) or ".", "arsip")
    os.makedirs(folder, exist_ok=True)
    nama, ext = os.path.splitext(os.path.basename(path))
    waktu = time.strftime("%Y%m%d_%H%M%S", time.localtime(os.path.getmtime(path)))
    tujuan = os.path.join(folder, f"{nama}_{waktu}{ext}")
    shutil.copy2(path, tujuan)
    print(f"[arsip] versi lama disimpan: {tujuan}")
    return tujuan
