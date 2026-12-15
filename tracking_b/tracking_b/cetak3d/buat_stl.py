"""
buat_stl.py
===========
Membuat file STL untuk dicetak 3D:
    1. balok_uji.stl     : balok 3 tingkat dengan 9 cekungan kerucut (uji TRE + akurasi tracking)
    2. blok_pivot.stl    : blok kecil dengan cekungan untuk kalibrasi pivot
    3. stylus_uji.stl    : stylus bentuk Y dengan 3 dudukan LED 5 mm (pose estimation)

Semua satuan mm. Koordinat cekungan balok uji = benda_uji.csv (titik terdalam kerucut).

Cara pakai:
    python -m pip install trimesh manifold3d
    python buat_stl.py
"""

import os
import numpy as np
import trimesh
from trimesh.creation import box, cylinder, cone, icosphere

OUT = os.path.dirname(os.path.abspath(__file__))


def kotak(x0, y0, z0, x1, y1, z1):
    b = box(extents=[x1 - x0, y1 - y0, z1 - z0])
    b.apply_translation([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2])
    return b


def silinder(x, y, z0, z1, r, n=64):
    c = cylinder(radius=r, height=z1 - z0, sections=n)
    c.apply_translation([x, y, (z0 + z1) / 2])
    return c


def kerucut_lubang(x, y, z_puncak, sudut_deg=90.0, tinggi=6.0, n=64):
    """Kerucut terbalik (lubang): puncak di z_puncak, membuka ke atas."""
    r = tinggi * np.tan(np.radians(sudut_deg / 2))
    c = cone(radius=r, height=tinggi, sections=n)       # alas di z=0, puncak di z=tinggi
    c.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))  # puncak ke bawah
    c.apply_translation([x, y, z_puncak + tinggi])
    return c


def batang(p, q, lebar, z0, z1):
    """Batang lurus dari titik p ke q (2D) dengan lebar tertentu."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = q - p
    L = np.linalg.norm(d)
    b = box(extents=[L, lebar, z1 - z0])
    ang = np.arctan2(d[1], d[0])
    T = trimesh.transformations.rotation_matrix(ang, [0, 0, 1])
    b.apply_transform(T)
    m = (p + q) / 2
    b.apply_translation([m[0], m[1], (z0 + z1) / 2])
    return b


# font bitmap 3x5 untuk nomor titik (digrafir)
FONT = {
    "1": ["010", "110", "010", "010", "111"], "2": ["111", "001", "111", "100", "111"],
    "3": ["111", "001", "111", "001", "111"], "4": ["101", "101", "111", "001", "001"],
    "5": ["111", "100", "111", "001", "111"], "6": ["111", "100", "111", "101", "111"],
    "7": ["111", "001", "010", "010", "010"], "8": ["111", "101", "111", "101", "111"],
    "9": ["111", "101", "111", "001", "111"], "0": ["111", "101", "101", "101", "111"],
}


def grafir_angka(teks, x, y, z_permukaan, px=1.0, dalam=0.6):
    bagian = []
    lebar = len(teks) * 4 * px - px
    x0 = x - lebar / 2
    for k, ch in enumerate(teks):
        for r, baris in enumerate(FONT[ch]):
            for c, bit in enumerate(baris):
                if bit == "1":
                    xa = x0 + (k * 4 + c) * px
                    ya = y + (4 - r) * px
                    bagian.append(kotak(xa - 0.02, ya - 0.02, z_permukaan - dalam, xa + px + 0.02, ya + px + 0.02, z_permukaan + 1))
    return bagian


def simpan(mesh, nama):
    mesh.merge_vertices()
    path = os.path.join(OUT, nama)
    mesh.export(path)
    print(f"{nama:18s} {mesh.bounds[1] - mesh.bounds[0]} mm | watertight={mesh.is_watertight} | volume {mesh.volume / 1000:.1f} cm3")
    return mesh


# ---------------------------------------------------------------------------
# 1. BALOK UJI (TRE + akurasi tracking)
# ---------------------------------------------------------------------------
def balok_uji():
    KEDALAMAN = 2.5
    titik = [(1, 15, 15, 10), (2, 15, 65, 10), (3, 35, 40, 10),
             (4, 55, 15, 25), (5, 55, 65, 25), (6, 70, 40, 25),
             (7, 90, 15, 40), (8, 90, 65, 40), (9, 105, 40, 40)]
    badan = trimesh.boolean.union([kotak(0, 0, 0, 40, 80, 10), kotak(40, 0, 0, 80, 80, 25),
                                   kotak(80, 0, 0, 120, 80, 40)], engine="manifold")
    potong = []
    for pid, x, y, zs in titik:
        potong.append(kerucut_lubang(x, y, zs - KEDALAMAN, 90, KEDALAMAN + 2))
        potong += grafir_angka(str(pid), x, y + 5.5, zs)
    # penanda origin: takik 45 derajat di rusuk vertikal (0,0)
    takik = box(extents=[6, 6, 100])
    takik.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 4, [0, 0, 1]))
    potong.append(takik)
    m = trimesh.boolean.difference([badan, trimesh.boolean.union(potong, engine="manifold")], engine="manifold")
    return simpan(m, "balok_uji.stl")


# ---------------------------------------------------------------------------
# 2. BLOK PIVOT
# ---------------------------------------------------------------------------
def blok_pivot():
    P, L, T = 80.0, 40.0, 15.0
    badan = kotak(0, 0, 0, P, L, T)
    potong = [
        kerucut_lubang(15, 20, T - 4.0, 90, 6),   # kerucut 90 derajat, dalam 4 mm (ujung runcing)
        kerucut_lubang(40, 20, T - 5.0, 60, 7),   # kerucut 60 derajat, dalam 5 mm (lebih "mengunci")
    ]
    bola = icosphere(subdivisions=4, radius=2.0)   # cekungan setengah bola R2 untuk ujung bola Ø4 mm
    bola.apply_translation([65, 20, T])
    potong.append(bola)
    for x, y in [(5, 5), (75, 5), (5, 35), (75, 35)]:   # lubang baut/sekrup M4 untuk dikunci ke meja
        potong.append(silinder(x, y, -1, T + 1, 2.2))
    potong += grafir_angka("1", 15, 29, T) + grafir_angka("2", 40, 29, T) + grafir_angka("3", 65, 29, T)
    m = trimesh.boolean.difference([badan] + potong, engine="manifold")
    return simpan(m, "blok_pivot.stl")


# ---------------------------------------------------------------------------
# 3. STYLUS UJI (bentuk Y, 3 LED 5 mm)
# ---------------------------------------------------------------------------
LED = {"C": (0.0, 110.0), "A": (-30.0, 160.0), "B": (38.0, 145.0)}   # mm, dicetak rebah (bidang XY)


def stylus_uji():
    TEBAL = 8.0
    bag = []
    # batang utama (pegangan) dari y=0 sampai LED C
    bag.append(kotak(-6, 0, 0, 6, LED["C"][1], TEBAL))
    # lengan segitiga A-B-C (kaku)
    for p, q in [("C", "A"), ("C", "B"), ("A", "B")]:
        bag.append(batang(LED[p], LED[q], 8, 0, TEBAL))
    # dudukan LED (bos bulat)
    for x, y in LED.values():
        bag.append(silinder(x, y, 0, TEBAL, 7.0))
    # leher ujung: ujung batang dibuat meruncing
    bag.append(batang((0, 1.0), (0, -6), 8, 1, TEBAL - 1))
    badan = trimesh.boolean.union(bag, engine="manifold")

    potong = []
    for x, y in LED.values():
        potong.append(silinder(x, y, -1, TEBAL + 1, 2.6))           # lubang LED 5 mm (Ø5,2)
        potong.append(silinder(x, y, TEBAL - 1.2, TEBAL + 1, 3.05))  # dudukan flens LED (Ø6,1, dalam 1,2)
    # lubang ujung: batang logam Ø3 (paku/baut M3 diasah), sepanjang sumbu, dalam 30 mm
    lub = cylinder(radius=1.65, height=36, sections=48)
    lub.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    lub.apply_translation([0, 30 - 18, TEBAL / 2])
    potong.append(lub)
    # alur kabel di sisi bawah (z=0..2,5), lebar 3 mm: dari LED C ke ujung pegangan dan ke A, B
    for p, q in [((0, LED["C"][1]), (0, 40)), (LED["C"], LED["A"]), (LED["C"], LED["B"])]:
        potong.append(batang(p, q, 3.0, -1, 2.5))
    m = trimesh.boolean.difference([badan, trimesh.boolean.union(potong, engine="manifold")], engine="manifold")
    return simpan(m, "stylus_uji.stl")


def info_stylus():
    P = {k: np.array(v) for k, v in LED.items()}
    d = {"A-B": np.linalg.norm(P["A"] - P["B"]), "A-C": np.linalg.norm(P["A"] - P["C"]),
         "B-C": np.linalg.norm(P["B"] - P["C"])}
    c = (P["A"] + P["B"] + P["C"]) / 3
    print("Jarak antar-LED (desain):", {k: round(v, 1) for k, v in d.items()})
    ujung = np.array([0.0, -6.0 - 15.0])   # batang logam menonjol 15 mm dari ujung plastik (y = -6)
    print(f"Pusat 3 LED ke ujung (batang menonjol 15 mm): {np.linalg.norm(c - ujung):.1f} mm, "
          f"lebar segitiga maks {max(d.values()):.1f} mm, rasio {np.linalg.norm(c - ujung) / max(d.values()):.1f}x")


if __name__ == "__main__":
    balok_uji()
    blok_pivot()
    stylus_uji()
    info_stylus()
