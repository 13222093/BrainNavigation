"""
setelan_lokal.py
================
Setelan yang berbeda di tiap komputer (index kamera, exposure), disimpan di setelan_lokal.json
di samping config.py. Isi file itu menimpa config.py, jadi config.py tidak perlu diedit tangan.

Kunci: LEFT_CAMERA_INDEX, RIGHT_CAMERA_INDEX, EXPOSURE, STYLUS_CINCIN (0 = stylus T, 1 = stylus cincin).
Jangan ikut git (tiap komputer beda).
"""

import json
import os
import sys

import cv2
import numpy as np

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "setelan_lokal.json")
KUNCI = ("LEFT_CAMERA_INDEX", "RIGHT_CAMERA_INDEX", "EXPOSURE", "STYLUS_CINCIN")
KAMERA_VIRTUAL = ("droidcam", "obs", "virtual", "camo", "manycam", "xsplit", "snap camera", "nvidia broadcast", "iriun",
                  "epoccam", "ndi", "vcam", "splitcam", "youcam", "e2esoft", "camtwist", "mmhmm", "streamlabs", "vmix")


def baca(path=FILE):
    try:
        with open(path, encoding="utf-8") as f:
            return {k: int(v) for k, v in json.load(f).items() if k in KUNCI}
    except (OSError, ValueError, AttributeError, TypeError):
        return {}


def simpan(path=FILE, **nilai):
    """Tambah atau ganti beberapa kunci, sisanya tetap."""
    isi = {**baca(path), **{k: int(v) for k, v in nilai.items() if k in KUNCI}}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(isi, f, indent=2)
    return isi


def terapkan(nilai):
    """Pakai setelan baru tanpa menutup program: modul yang sudah terlanjur di-import ikut diperbarui."""
    for nama in ("config", "tracker_core"):
        modul = sys.modules.get(nama)
        for k, v in nilai.items():
            if modul is not None and hasattr(modul, k):
                setattr(modul, k, v)
    cfg, tc = sys.modules.get("config"), sys.modules.get("tracker_core")
    if cfg is not None and "STYLUS_CINCIN" in nilai:
        cfg.pasang_stylus(nilai["STYLUS_CINCIN"])
        if tc is not None:
            tc.LED_DETECT, tc.STYLUS_FILE = cfg.LED_DETECT, cfg.STYLUS_FILE


def nama_kamera():
    """Nama kamera per index (butuh pygrabber); list kosong kalau tidak tersedia."""
    try:
        from pygrabber.dshow_graph import FilterGraph
        return FilterGraph().get_input_devices()
    except Exception:  # noqa: BLE001
        return []


def pindai(maks_index=6, kabar=lambda teks: None):
    """Buka index 0..maks_index-1 satu per satu. Return list {index, nama} kamera fisik yang mengirim gambar."""
    import config as cfg
    backend = cv2.CAP_MSMF if cfg.BACKEND.upper() == "MSMF" else cv2.CAP_DSHOW
    nama, hasil = nama_kamera(), []
    for i in range(len(nama) if nama else maks_index):
        n = nama[i] if i < len(nama) else ""
        if any(v in n.lower() for v in KAMERA_VIRTUAL):
            continue
        kabar(f"Mencari kamera: index {i} {n}")
        cap = cv2.VideoCapture(i, backend)
        gambar = [g for ok, g in (cap.read() for _ in range(8)) if ok] if cap.isOpened() else []
        cap.release()
        # kamera asli selalu berderau; gambar beku = kamera virtual
        if len(gambar) >= 2 and float(np.mean(cv2.absdiff(gambar[-1], gambar[-2]))) > 0.02:
            hasil.append({"index": i, "nama": n})
    return hasil


def pilih_dua(kamera, sekarang=()):
    """Dua index untuk rig stereo: yang namanya kembar, atau yang sekarang dipakai, atau dua terakhir."""
    for a in kamera:
        kembar = [k["index"] for k in kamera if k["nama"] and k["nama"] == a["nama"]]
        if len(kembar) == 2:
            return tuple(sekarang) if set(kembar) == set(sekarang) else tuple(kembar)
    ada = [k["index"] for k in kamera]
    if len(sekarang) == 2 and all(i in ada for i in sekarang):
        return tuple(sekarang)
    return tuple(ada[-2:]) if len(ada) >= 2 else None
