"""
uji_jumlah_foto.py
==================
Berapa pasang foto checkerboard yang cukup? Diuji pada foto asli.

Tiap ulangan: 5 pasang disisihkan untuk menguji, sisanya dipakai kalibrasi dengan 3..20 pasang.
Yang diukur di 5 pasang uji (tidak ikut kalibrasi):
    galat 200 mm : beda jarak antara sudut paling kiri dan paling kanan papan (RMS, mm)
    rata         : RMS sudut papan ke bidang datar (mm)
    beda bentuk  : beda titik 3D dengan kalibrasi semua foto, setelah disejajarkan (RMS, mm)
Yang dibandingkan: jumlah foto, foto acak atau dipilih beragam, model distorsi, kalibrasi cepat
(lensa dari kalibrasi lain dengan zoom dan fokus sama), dan cara 2_calibrate.py (OpenCV dua tahap).

    python diagnosis/uji_jumlah_foto.py --set nama=FOLDER [--set ...] [--cepat a,b,c] [--ulang 30]

FOLDER berisi left/ dan right/. --cepat = nama set yang zoom dan fokusnya sama.
Hasil: hasil_jumlah_foto.csv dan .md di folder ini (atau --keluar).
"""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"          # tiap proses satu inti; paralelnya dari multiprocessing

import argparse  # noqa: E402
import csv  # noqa: E402
import glob  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

SINI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(SINI))
sys.dont_write_bytecode = True
import geometri as g  # noqa: E402
import kalibrasi_inti as ki  # noqa: E402

JUMLAH = (3, 4, 5, 6, 8, 10, 12, 15, 20)
JUMLAH_CEPAT = (1, 2, 3, 5, 8, 12)
N_UJI = 5
KOLOM = ["galat200_mm", "rata_mm", "beda_bentuk_mm", "perkiraan_100mm", "detik"]
DATA = {}


def sudut_foto(path):
    cv2.setNumThreads(1)
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    c = ki.cari_papan(img)
    return None if c is None else ki.haluskan(img, c)


def siapkan(data):
    cv2.setNumThreads(1)
    DATA.update(data)


def opencv_dua_tahap(kiri, kanan):
    """Cara 2_calibrate.py: calibrateCamera (5 koefisien) lalu stereoCalibrate dengan lensa tetap."""
    papan = [ki.titik_papan().astype(np.float32)] * len(kiri)
    a, b = ([s.astype(np.float32).reshape(-1, 1, 2) for s in x] for x in (kiri, kanan))
    _, K_l, d_l, _, _ = cv2.calibrateCamera(papan, a, ki.UKURAN, None, None)
    _, K_r, d_r, _, _ = cv2.calibrateCamera(papan, b, ki.UKURAN, None, None)
    _, K_l, d_l, K_r, d_r, R, T, _, _ = cv2.stereoCalibrate(papan, a, b, K_l, d_l, K_r, d_r, ki.UKURAN,
                                                            criteria=(3, 100, 1e-5), flags=cv2.CALIB_FIX_INTRINSIC)
    return ki._dari_param(ki._ke_param(K_l, d_l, K_r, d_r, R, T))


def ukur(kal, uji, acuan):
    d = [ki.periksa_papan(kal, a, b) for a, b in uji]
    X = np.vstack([ki.triangulasi(kal, a, b) for a, b in uji])
    Y = np.vstack([ki.triangulasi(acuan, a, b) for a, b in uji])
    _, _, beda, _ = g.kabsch(X, Y)
    return [float(np.sqrt(np.mean(np.concatenate([q["galat"] for q in d]) ** 2))),
            float(np.mean([q["rata"] for q in d])), beda]


def satu_ulangan(tugas):
    nama, ulang, sumber_cepat, dengan_lama = tugas
    kiri, kanan, ciri, acuan, _ = DATA[nama]
    rng = np.random.default_rng([ulang, len(kiri), sum(map(ord, nama))])
    urut = rng.permutation(len(kiri))
    uji, latih = [(kiri[i], kanan[i]) for i in urut[:N_UJI]], urut[N_UJI:]
    baris = []

    def jalankan(cara, pilih, n, fungsi):
        a, b = [kiri[i] for i in pilih], [kanan[i] for i in pilih]
        t = time.perf_counter()
        try:
            hasil = fungsi(a, b)
        except (np.linalg.LinAlgError, cv2.error, ki.KalibrasiGagal):
            baris.append([nama, cara, n, ulang, np.nan, np.nan, np.nan, np.nan, np.nan])
            return
        dt = time.perf_counter() - t
        kal, info = hasil if isinstance(hasil, tuple) else (hasil, {})
        baris.append([nama, cara, n, ulang, *ukur(kal, uji, acuan), info.get("galat_100mm", np.nan), dt])

    for n in JUMLAH:
        if n > len(latih):
            continue
        for model in ki.MODEL_LENSA:
            jalankan(f"penuh acak {model}", latih[:n], n, lambda a, b, m=model: ki.kalibrasi_penuh(a, b, model=m))
        beragam = [latih[i] for i in ki.pilih_beragam(ciri[latih], n)]
        jalankan("penuh beragam k1k2", beragam, n, ki.kalibrasi_penuh)
        if dengan_lama and n in (10, 15, 20):
            jalankan("opencv dua tahap (cara lama)", latih[:n], n, opencv_dua_tahap)
    for lain in sumber_cepat:
        for n in JUMLAH_CEPAT:
            for cara, tetap in (("cepat, lensa tetap", True), ("cepat, lensa lama + geser kecil", False)):
                jalankan(f"{cara} ({lain})", latih[:n], n, lambda a, b, t=tetap: ki.kalibrasi_cepat(
                    a, b, DATA[lain][3], DATA[lain][4], periksa_lensa=False, tetap=t))
    return baris


def tulis_csv(path, judul, baris):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(judul)
        w.writerows(baris)


def ringkas(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return "-"
    return f"{np.median(x):.2f} ({np.percentile(x, 5):.2f} - {np.percentile(x, 95):.2f})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", required=True, help="nama=folder")
    ap.add_argument("--cepat", default="", help="nama set dengan zoom dan fokus sama, dipisah koma")
    ap.add_argument("--ulang", type=int, default=6, help="6 = sekitar satu menit")
    ap.add_argument("--ulang-lama", type=int, default=2, help="ulangan untuk cara OpenCV dua tahap (lambat)")
    ap.add_argument("--keluar", default=SINI)
    ap.add_argument("--mentah", help="simpan juga semua baris hasil ke CSV ini")
    args = ap.parse_args()
    t0 = time.time()
    proses = max(os.cpu_count() - 2, 1)
    data = {}
    with Pool(proses) as pool:
        for s in args.set:
            nama, folder = s.split("=", 1)
            L, R = (sorted(glob.glob(os.path.join(folder, x, "*.png"))) for x in ("left", "right"))
            a, b = pool.map(sudut_foto, L), pool.map(sudut_foto, R)
            pas = [ki.samakan_urutan(p, q) for p, q in zip(a, b) if p is not None and q is not None]
            kiri, kanan = [p for p, _ in pas], [q for _, q in pas]
            acuan, info = ki.kalibrasi_penuh(kiri, kanan)
            data[nama] = (kiri, kanan, np.array([ki.ciri_pose(p, q) for p, q in pas]), acuan, info)
            print(f"{nama}: {len(pas)} pasang, f {acuan['K_l'][0, 0]:.0f} / {acuan['K_r'][0, 0]:.0f} px, "
                  f"baseline {info['baseline']:.1f} mm, rms {acuan['rms_stereo']:.2f} px")
    sama = [x for x in args.cepat.split(",") if x]
    tugas = [(nama, u, [x for x in sama if x != nama] if nama in sama else [], u < args.ulang_lama)
             for u in range(args.ulang) for nama in data]
    with Pool(proses, siapkan, (data,)) as pool:
        baris = [b for hasil in pool.imap_unordered(satu_ulangan, tugas) for b in hasil]
    baris.sort(key=lambda b: (b[0], b[1], b[2], b[3]))
    if args.mentah:
        tulis_csv(args.mentah, ["set", "cara", "n", "ulangan", *KOLOM], [[*b[:4], *(f"{x:.4f}" for x in b[4:])] for b in baris])
    kunci = sorted({(b[0], b[1], b[2]) for b in baris})
    isi = []
    for k in kunci:
        A = np.array([b[4:] for b in baris if (b[0], b[1], b[2]) == k])
        q = np.nanpercentile(A, (5, 50, 95), axis=0)
        isi.append([*k, len(A), *(f"{v:.3f}" for v in q.T.ravel())])
    tulis_csv(os.path.join(args.keluar, "hasil_jumlah_foto.csv"),
              ["set", "cara", "n", "ulangan", *(f"{c}_{p}" for c in KOLOM for p in ("p5", "median", "p95"))], isi)
    tulis_ringkasan(baris, data, args)
    print(f"selesai dalam {time.time() - t0:.0f} s, {len(baris)} kalibrasi")


def tulis_ringkasan(baris, data, args):
    out = ["# Berapa pasang foto yang cukup?", "",
           f"Dibuat oleh uji_jumlah_foto.py. {args.ulang} ulangan per set, 5 pasang uji yang tidak ikut kalibrasi.",
           "Angka: median (rentang 90 %) dalam mm.", ""]
    for nama in [*data, "semua"]:
        for judul, kol in (("Galat jarak 200 mm", 4), ("Beda bentuk dengan kalibrasi semua foto", 6)):
            pakai = [[b[0], b[1].split(" (1")[0], *b[2:]] for b in baris if (nama == "semua" or nama == b[0])]
            cara = sorted({b[1] for b in pakai})
            n_ada = sorted({b[2] for b in pakai})
            out += [f"## {nama}: {judul}", "", "| cara | " + " | ".join(f"n={n}" for n in n_ada) + " |",
                    "|---" * (len(n_ada) + 1) + "|"]
            for c in cara:
                out.append(f"| {c} | " + " | ".join(ringkas([b[kol] for b in pakai if b[1] == c and b[2] == n])
                                                    for n in n_ada) + " |")
            out.append("")
    out += ["## Perkiraan galat (galat_100mm) dibanding galat terukur di foto uji", "",
            "Dasar ambang berhenti otomatis di SesiKalibrasi.", "",
            "| perkiraan (mm) | jumlah | galat 200 mm: median, p95 | beda bentuk: median, p95 |", "|---|---|---|---|"]
    A = np.array([b[4:8] for b in baris if "k1k2" in b[1] or "geser" in b[1]])
    for lo, hi in ((0, 0.3), (0.3, 0.5), (0.5, 0.75), (0.75, 1.0), (1.0, 2.0), (2.0, 1e9)):
        m = A[(A[:, 3] >= lo) & (A[:, 3] < hi)]
        if len(m):
            p = [np.percentile(m[:, k], q) for k in (0, 2) for q in (50, 95)]
            out.append(f"| {lo} - {'' if hi > 1e8 else hi} | {len(m)} | {p[0]:.2f}, {p[1]:.2f} | {p[2]:.2f}, {p[3]:.2f} |")
    with open(os.path.join(args.keluar, "hasil_jumlah_foto.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(out))


if __name__ == "__main__":
    main()
