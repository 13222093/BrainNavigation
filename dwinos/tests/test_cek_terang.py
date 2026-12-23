"""Alat ukur terang manik: nilainya harus naik mengikuti terang manik dan tidak tertipu latar ruangan."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tracking_b" / "tracking_b"))

import cek_terang as c  # noqa: E402
import uji_cincin as u  # noqa: E402


@pytest.mark.parametrize("latar", [False, True])
def test_terang_manik(latar):
    cal, ujung, arah = u.rig(200.0, 1900.0, 1000.0), np.array([0, 60.0, 1000]), np.array([0.1, 1, 0.1])
    lt = u.latar_ruang(np.random.default_rng(5)) if latar else None
    # (letak manik hijau di gambar, dari manik yang terang)
    acuan = c.ukur(u.gambar(cal, 0, ujung, arah, np.random.default_rng(1), terang=0.9, tutup=(0, 1)))["kotak"]
    dekat = (acuan[0] + acuan[2] / 2, acuan[1] + acuan[3] / 2) if latar else None          # di ruangan ramai pemakai mengklik maniknya
    lalu, hasil = 0, {}
    for t in (0.2, 0.4, 0.7, 1.0):
        h = c.ukur(u.gambar(cal, 0, ujung, arah, np.random.default_rng(1), terang=t, tutup=(0, 1), latar=lt), dekat)
        assert h is not None and abs(h["kotak"][0] + h["kotak"][2] / 2 - acuan[0] - acuan[2] / 2) < 8
        assert h["terang"] > lalu
        lalu, hasil[t] = h["terang"], c.nilai(h)
    assert hasil == {0.2: "REDUP", 0.4: "PAS-PASAN", 0.7: "CUKUP", 1.0: "CUKUP"}


def test_tanpa_manik():
    gelap = np.random.default_rng(1).normal(6, 2, (720, 1280, 3)).clip(0, 255).astype(np.uint8)
    assert c.nilai(c.ukur(gelap)) == "TIDAK TERLIHAT"
