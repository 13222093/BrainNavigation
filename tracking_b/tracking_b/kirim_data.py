"""
kirim_data.py
=============
Antarmuka data bagian B -> bagian C (format FINAL, disepakati 26 Nov 2026).

Posisi ujung stylus dikirim lewat UDP, SATU pesan JSON per frame (UTF-8, satu pesan
per datagram). Bisa dibaca dari bahasa apa pun (Python, C++, C#/Unity, MATLAB, ...).
Satu laptop: host 127.0.0.1. Beda laptop: IP laptop C, keduanya di jaringan yang sama.

FORMAT PESAN (tiap frame)
-------------------------
{"x": 12.345, "y": -3.21, "z": 612.4, "status": "TRACKING", "t": 12.345678, "frame": 1234}

  x, y, z : posisi UJUNG stylus, mm, sistem koordinat kamera KIRI
            (x ke kanan, y ke bawah, z menjauhi kamera).
  status  : "TRACKING" = data valid (3 LED terlihat, geometri cocok)
            "PARTIAL"  = hanya 2 LED / geometri tidak cocok  -> TIDAK valid
            "LOST"     = <= 1 LED                             -> TIDAK valid
  t       : detik, time.perf_counter() di laptop B saat frame diambil.
            Jam monoton dengan titik nol sembarang: hanya SELISIH-nya yang bermakna.
  frame   : nomor urut frame (opsional bagi C, berguna untuk cek paket hilang).

Aturan:
  - Data dipakai hanya kalau status == "TRACKING".
  - Saat tidak valid, x, y, z = posisi valid TERAKHIR (ditahan).
  - Sebelum pernah ada posisi valid sama sekali, x, y, z = null.
  - Kalau filter Kalman aktif di program B (tombol K), x, y, z = hasil Kalman.
  - Semua angka dijamin terhingga (tidak ada NaN/Infinity), jadi JSON-nya sah untuk parser
    mana pun. Posisi yang tidak terhingga dianggap tidak valid (status dikirim "LOST").

Tambahan opsional (config.KIRIM_LENGKAP = True), C boleh mengabaikan:
  "n_led": jumlah LED terlihat, "rms": residual pencocokan 3 LED (mm),
  "dir": [dx, dy, dz] vektor satuan arah tunjuk stylus (pusat LED -> ujung).

Titik sampel (config.KIRIM_SAMPEL = True, default MATI):
  Tombol S di 6_tracking_live.py merata-rata 30 frame TRACKING. Kalau dikirim, pesannya
  punya kunci "type" sehingga mudah dibedakan dari pesan per frame:
  {"type": "sample", "id": 1, "x": .., "y": .., "z": .., "std": 0.08, "n": 30, "t": 12.9}
  Sesuai kesepakatan, registrasi fiducial dikerjakan di C dengan merata-rata +-30 frame
  TRACKING sendiri, jadi pesan ini hanya bantuan.
"""

import json
import socket

import numpy as np


def _r(v, n=3):
    return round(float(v), n)


def _terhingga(v):
    """True kalau v ada dan semua elemennya terhingga (bukan NaN/inf)."""
    return v is not None and bool(np.all(np.isfinite(np.asarray(v, dtype=float))))


class PengirimUDP:
    def __init__(self, host="127.0.0.1", port=5005, lengkap=False, kirim_sampel=False):
        self.addr = (host, int(port))
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.lengkap = lengkap
        self.kirim_sampel = kirim_sampel
        self.frame = 0
        self.n_sample = 0
        self.terakhir = None          # posisi valid terakhir (ditahan saat tidak TRACKING)

    def _kirim(self, msg):
        try:
            self.sock.sendto(json.dumps(msg, allow_nan=False).encode("utf-8"), self.addr)
        except (OSError, ValueError):
            pass    # penerima belum jalan / jaringan putus / angka tak terhingga: jangan hentikan tracking

    def kirim_pose(self, t, status, xyz, n_led=None, rms=None, arah=None):
        """
        t      : waktu frame diambil (detik, perf_counter)
        status : "TRACKING" / "PARTIAL" / "LOST"
        xyz    : posisi ujung (3,) mm kalau TRACKING, selain itu None
        """
        self.frame += 1
        if status == "TRACKING":
            if _terhingga(xyz):
                self.terakhir = np.asarray(xyz, dtype=float).ravel()
            else:
                status = "LOST"           # hasil hitung rusak (NaN/inf): jangan kirim sebagai valid
        p = self.terakhir
        msg = {
            "x": None if p is None else _r(p[0]),
            "y": None if p is None else _r(p[1]),
            "z": None if p is None else _r(p[2]),
            "status": status,
            "t": _r(t, 6),
            "frame": self.frame,
        }
        if self.lengkap:
            ok = status == "TRACKING"
            msg["n_led"] = None if n_led is None else int(n_led)
            msg["rms"] = _r(rms, 4) if (ok and _terhingga(rms)) else None
            msg["dir"] = [_r(a, 5) for a in np.ravel(arah)] if (ok and _terhingga(arah)) else None
        self._kirim(msg)

    def kirim_sample(self, t, tips):
        """tips: array (N,3) posisi ujung selama perekaman. Return (id, rata2, sebaran)."""
        P = np.asarray(tips, dtype=float)
        m = P.mean(axis=0)
        s = float(np.sqrt(np.mean(np.sum((P - m) ** 2, axis=1))))
        self.n_sample += 1
        if self.kirim_sampel and _terhingga(m) and np.isfinite(s):
            self._kirim({"type": "sample", "id": self.n_sample,
                         "x": _r(m[0]), "y": _r(m[1]), "z": _r(m[2]),
                         "std": _r(s, 4), "n": int(len(P)), "t": _r(t, 6)})
        return self.n_sample, m, s

    def tutup(self):
        self.sock.close()


def arah_tunjuk(R, p_tip):
    """Vektor satuan arah tunjuk stylus di frame kamera (pusat LED -> ujung)."""
    if R is None or p_tip is None or np.linalg.norm(p_tip) < 1e-9:
        return None
    return np.asarray(R) @ (np.asarray(p_tip, dtype=float) / np.linalg.norm(p_tip))
