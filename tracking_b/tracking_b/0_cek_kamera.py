"""
0_cek_kamera.py
===============
Cek apakah dua kamera layak untuk tracking (resolusi, exposure, fokus, FPS, deteksi LED).

Yang dicek per kamera:
    K1  Resolusi 1280x720 benar-benar tercapai
    K2  Exposure manual berpengaruh (gambar benar-benar jadi gelap/terang)
    K3  Exposure stabil (tidak diam-diam kembali ke auto)
    K4  Fokus stabil (tidak "hunting" / autofocus mati)
    K5  FPS kamera sendirian >= 25
Lalu dua kamera bersamaan:
    K6  FPS saat dua kamera dibaca bersamaan >= 25 (bandwidth USB)
    K7  Jeda pengambilan frame kiri -> kanan (info, untuk sinkronisasi)
Opsional (--led, stylus/LED menyala di depan kamera):
    K8  Tiap warna LED terdeteksi >= 95% frame, tanpa blob palsu

Cara pakai:
    python 0_cek_kamera.py --scan          # cari index kamera
    python 0_cek_kamera.py --lihat         # tampilkan tiap index satu per satu (SPASI = berikutnya)
                                           # kamera virtual (DroidCam, OBS, ...) dilewati; --semua = tampilkan semua
    python 0_cek_kamera.py --kiri-kanan    # tampilkan KIRI & KANAN (sesuai config) berdampingan
    python 0_cek_kamera.py                 # cek kamera kiri & kanan (index dari tracker_core.py)
    python 0_cek_kamera.py --led           # + uji deteksi LED (nyalakan LED di depan kamera)
    python 0_cek_kamera.py --left 1 --right 2
    python 0_cek_kamera.py --backend msmf          # coba backend lain (kalau mentok YUY2/10 fps)
    python 0_cek_kamera.py --res 640x480           # coba resolusi lebih kecil

PENTING selama tes:
    - Kamera diam, arahkan ke pemandangan yang DIAM dan bertekstur (rak buku,
      poster, checkerboard), ruangan terang biasa. Jangan ada yang lewat.
    - Tes K2-K4 butuh sekitar 20 detik per kamera.

Hasil disimpan ke output/laporan_cek_kamera.txt
"""

import os as _os
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))  # path relatif (output/, benda_uji.csv) dihitung dari folder paket

import argparse
import os
import time
import cv2
import numpy as np

import tracker_core as tc

LINES = []


def log(s=""):
    print(s)
    LINES.append(s)


def open_cam(index):
    cap = cv2.VideoCapture(index, tc.BACKEND_ID)
    if not cap.isOpened():
        return None
    mjpg = cv2.VideoWriter_fourcc(*"MJPG")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, tc.WIDTH)  # urutan: lebar, tinggi, FPS,
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, tc.HEIGHT)  # FOURCC paling akhir
    cap.set(cv2.CAP_PROP_FPS, getattr(tc.cfg, "FPS", 30))  # (kalau FOURCC duluan: YUY2 10 fps)
    cap.set(cv2.CAP_PROP_FOURCC, mjpg)
    return cap


def nama_device():
    """Nama kamera DirectShow per index (butuh: python -m pip install pygrabber)."""
    try:
        from pygrabber.dshow_graph import FilterGraph
        return FilterGraph().get_input_devices()
    except Exception:
        return None


def gambar_hidup(frames):
    """Kamera asli selalu punya noise antar-frame. Selisih ~0 = gambar beku/virtual."""
    if len(frames) < 2:
        return 0.0
    g = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames]
    return float(np.mean([np.abs(g[i + 1] - g[i]).mean() for i in range(len(g) - 1)]))


def read_n(cap, n):
    frames = []
    for _ in range(n):
        ok, f = cap.read()
        if ok:
            frames.append(f)
    return frames


def mean_gray(frame):
    return float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())


def sharpness(frame):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def measure_fps(cap, n=90, warmup=15):
    read_n(cap, warmup)
    t0 = time.perf_counter()
    got = len(read_n(cap, n))
    dt = time.perf_counter() - t0
    return got / dt if dt > 0 else 0.0


def fourcc_str(v):
    v = int(v)
    return "".join(chr((v >> 8 * i) & 0xFF) for i in range(4))


# ---------------------------------------------------------------------------
def scan(max_index=6, semua=False):
    names = nama_device()
    log("Scan index kamera:")
    if names is None:
        log("  (nama device tidak tersedia; pasang dengan: python -m pip install pygrabber)")
    for i in range(max_index):
        nama = names[i] if names and i < len(names) else "?"
        if not semua and kamera_virtual(nama):
            log(f"  index {i}: dilewati (kamera virtual) | {nama}")
            continue
        cap = open_cam(i)
        if cap is None:
            log(f"  index {i}: -")
            continue
        frames = read_n(cap, 20)
        if not frames:
            log(f"  index {i}: terbuka tapi tidak mengirim frame | {nama}")
            cap.release()
            continue
        fps = measure_fps(cap, n=30, warmup=5)
        hidup = gambar_hidup(frames[-10:])
        fmt = fourcc_str(cap.get(cv2.CAP_PROP_FOURCC))
        h, w = frames[-1].shape[:2]
        catatan = "GAMBAR BEKU/VIRTUAL?" if hidup < 0.05 else "ok"
        if hidup < 0.05 and not semua:
            log(f"  index {i}: dilewati (gambar beku, kemungkinan kamera virtual) | {nama}")
            cap.release()
            continue
        log(f"  index {i}: {w}x{h} {fmt} {fps:4.1f} fps | noise antar-frame {hidup:.2f} ({catatan}) | {nama}")
        cap.release()
    log("")
    log("Cara memastikan index: cabut satu kamera, scan lagi, lihat index mana yang hilang.")
    log("Kamera virtual (DroidCam, OBS, Camo, dsb.) dilewati. Pakai --semua untuk menampilkan semuanya.")


# Kamera virtual (aplikasi, bukan kamera fisik) yang dilewati saat --scan / --lihat
KAMERA_VIRTUAL = ("droidcam", "obs", "virtual", "camo", "manycam", "xsplit", "snap camera",
                  "nvidia broadcast", "iriun", "epoccam", "ndi", "vcam", "splitcam",
                  "youcam", "e2esoft", "camtwist", "mmhmm", "streamlabs", "vmix")


def kamera_virtual(nama):
    n = (nama or "").lower()
    return any(k in n for k in KAMERA_VIRTUAL)


def lewati_kamera(i, nama, cap, semua):
    """Return alasan kalau kamera index i sebaiknya dilewati (virtual/beku), else None."""
    if semua:
        return None
    if kamera_virtual(nama):
        return "kamera virtual"
    if nama in (None, "?"):
        # nama tidak diketahui: kenali dari gambarnya (kamera virtual yang tidak aktif = gambar beku)
        frames = read_n(cap, 10)
        if frames and gambar_hidup(frames) < 0.05:
            return "gambar beku, kemungkinan kamera virtual"
    return None


def peran(index):
    """KIRI/KANAN menurut config.py, untuk label di layar."""
    if index == tc.LEFT_CAMERA_INDEX:
        return "KIRI (config)"
    if index == tc.RIGHT_CAMERA_INDEX:
        return "KANAN (config)"
    return "tidak dipakai"


def tulis_label(frame, baris, warna=(0, 255, 0)):
    """Tulis beberapa baris teks dengan latar hitam supaya terbaca di gambar terang/gelap."""
    y = 40
    for i, teks in enumerate(baris):
        skala = 1.0 if i == 0 else 0.6
        tebal = 2 if i == 0 else 1
        (w, h), _ = cv2.getTextSize(teks, cv2.FONT_HERSHEY_SIMPLEX, skala, tebal)
        cv2.rectangle(frame, (15, y - h - 8), (25 + w, y + 8), (0, 0, 0), -1)
        cv2.putText(frame, teks, (20, y), cv2.FONT_HERSHEY_SIMPLEX, skala,
                    warna if i == 0 else (255, 255, 255), tebal)
        y += h + 22


def lihat_satu_per_satu(max_index=6, semua=False):
    """Buka index 0..max_index-1 satu per satu dan tampilkan gambarnya dengan label."""
    names = nama_device()
    print("SPASI / N = index berikutnya | Q / ESC = berhenti")
    for i in range(max_index):
        nama = names[i] if names and i < len(names) else "?"
        cap = open_cam(i)
        if cap is None:
            print(f"  index {i}: tidak ada kamera")
            continue
        ok, _ = cap.read()
        if not ok:
            print(f"  index {i}: terbuka tapi tidak mengirim gambar | {nama}")
            cap.release()
            continue
        alasan = lewati_kamera(i, nama, cap, semua)
        if alasan:
            print(f"  index {i}: dilewati ({alasan}) | {nama}")
            cap.release()
            continue
        print(f"  index {i}: tampil | {nama} | {peran(i)}")
        judul = f"Index {i}"
        berhenti = False
        while True:
            ok, f = cap.read()
            if not ok:
                print(f"  index {i}: gambar terputus")
                break
            h, w = f.shape[:2]
            tulis_label(f, [f"INDEX {i}  |  {peran(i)}",
                            f"{nama}  |  {w}x{h}",
                            "SPASI/N = berikutnya, Q = berhenti"])
            cv2.imshow(judul, f)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord(" "), ord("n")):
                break
            if k in (ord("q"), 27):
                berhenti = True
                break
        cap.release()
        cv2.destroyWindow(judul)
        if berhenti:
            break
    cv2.destroyAllWindows()


def lihat_kiri_kanan(il, ir):
    """Tampilkan kamera KIRI dan KANAN (sesuai config) berdampingan dalam satu jendela."""
    names = nama_device()
    cl, cr = open_cam(il), open_cam(ir)
    if cl is None or cr is None:
        print(f"Gagal membuka kamera (kiri index {il}: {'ok' if cl else 'GAGAL'}, "
              f"kanan index {ir}: {'ok' if cr else 'GAGAL'}). Cek dengan --lihat.")
        return
    print(f"KIRI = index {il}, KANAN = index {ir} (dari config.py)")
    print("Tes: tutup lensa kamera yang secara FISIK di kiri (dilihat dari belakang kamera).")
    print("     Panel KIRI harus jadi gelap. Kalau panel KANAN yang gelap -> tukar index di config.py.")
    print("Q / ESC = selesai")
    while True:
        okl, fl = cl.read()
        okr, fr = cr.read()
        if not (okl and okr):
            print("Gagal membaca salah satu kamera.")
            break
        panel = []
        for f, idx, label, warna in ((fl, il, "KIRI", (0, 255, 0)), (fr, ir, "KANAN", (0, 200, 255))):
            f = cv2.resize(f, (640, int(640 * f.shape[0] / f.shape[1])))
            nama = names[idx] if names and idx < len(names) else "?"
            tulis_label(f, [f"{label}  (index {idx})", nama], warna)
            panel.append(f)
        cv2.imshow("KIRI | KANAN  (Q = selesai)", np.hstack(panel))
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
    cl.release()
    cr.release()
    cv2.destroyAllWindows()


def cek_satu_kamera(index, nama):
    hasil = {}
    log("=" * 64)
    log(f"KAMERA {nama} (index {index})")
    log("=" * 64)
    cap = open_cam(index)
    if cap is None:
        log("  GAGAL dibuka.")
        return None

    names = nama_device()
    if names and index < len(names):
        log(f"  Nama device: {names[index]}")

    # K0 gambar hidup (bukan kamera virtual / frame beku)
    fr = read_n(cap, 20)
    hidup = gambar_hidup(fr[-10:])
    log(f"  Noise antar-frame: {hidup:.3f}  (~0 = gambar beku: kemungkinan kamera virtual / salah index)")
    hasil["K0"] = hidup >= 0.05

    # K1 resolusi
    w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    real = fr[-1].shape[:2][::-1] if fr else (0, 0)
    log(f"  Resolusi diminta {tc.WIDTH}x{tc.HEIGHT}, dilaporkan {int(w)}x{int(h)}, frame asli {real[0]}x{real[1]}")
    fmt = fourcc_str(cap.get(cv2.CAP_PROP_FOURCC))
    log(f"  Format: {fmt}" + ("" if fmt == "MJPG" else "  (bukan MJPG: 720p tanpa kompresi biasanya mentok 5-10 fps)"))
    hasil["K1"] = tuple(real) == (tc.WIDTH, tc.HEIGHT)

    # K5 fps
    fps = measure_fps(cap)
    log(f"  FPS terukur (sendirian): {fps:.1f}")
    hasil["K5"] = fps >= 25
    hasil["fps"] = fps

    # K4 fokus
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    af = cap.get(cv2.CAP_PROP_AUTOFOCUS)
    log(f"  Autofocus setelah dimatikan dilaporkan = {af}  (-1/0 = mati/tidak didukung, umum di kamera fixed-focus)")
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, tc.AUTO_EXPOSURE_MANUAL)
    cap.set(cv2.CAP_PROP_EXPOSURE, -5)
    read_n(cap, 20)
    sh = [sharpness(f) for f in read_n(cap, 90)]
    cv_sh = float(np.std(sh) / max(np.mean(sh), 1e-6))
    log(f"  Ketajaman (var Laplacian) rata2 {np.mean(sh):.0f}, variasi {cv_sh*100:.1f}%  (> 15% = fokus kemungkinan berubah-ubah)")
    hasil["K4"] = cv_sh <= 0.15

    # K2 exposure manual berpengaruh
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, tc.AUTO_EXPOSURE_MANUAL)
    cap.set(cv2.CAP_PROP_EXPOSURE, -4)
    read_n(cap, 20)
    terang = np.mean([mean_gray(f) for f in read_n(cap, 15)])
    cap.set(cv2.CAP_PROP_EXPOSURE, -9)
    read_n(cap, 20)
    gelap = np.mean([mean_gray(f) for f in read_n(cap, 15)])
    rasio = terang / max(gelap, 1e-3)
    log(f"  Kecerahan exposure -4: {terang:.1f}  |  exposure -9: {gelap:.1f}  |  rasio {rasio:.1f}x")
    hasil["K2"] = rasio >= 1.5

    # K3 exposure stabil (tidak merayap kembali seperti auto)
    cap.set(cv2.CAP_PROP_EXPOSURE, tc.EXPOSURE)
    t0 = time.perf_counter()
    seri = []
    while time.perf_counter() - t0 < 8.0:
        ok, f = cap.read()
        if ok:
            seri.append((time.perf_counter() - t0, mean_gray(f)))
    awal = np.mean([g for t, g in seri if 0.5 <= t <= 1.5])
    akhir = np.mean([g for t, g in seri if t >= 6.5])
    drift = abs(akhir - awal) / max(awal, 5.0)   # lantai 5: gambar hampir hitam jangan dihitung persen
    log(f"  Exposure {tc.EXPOSURE}: kecerahan detik ke-1 {awal:.1f} -> detik ke-7 {akhir:.1f}  (drift {drift*100:.1f}%, > 15% = auto exposure masih aktif)")
    log(f"  Exposure dilaporkan driver: {cap.get(cv2.CAP_PROP_EXPOSURE)}")
    hasil["K3"] = drift <= 0.15

    cap.release()
    return hasil


def cek_dua_kamera(il, ir):
    log("=" * 64)
    log("DUA KAMERA BERSAMAAN")
    log("=" * 64)
    try:
        cam = tc.StereoCamera(il, ir)
    except RuntimeError as e:
        log(f"  GAGAL: {e}")
        return {"K6": False}
    for _ in range(15):
        cam.read()
    gaps, n, t0 = [], 0, time.perf_counter()
    while n < 120:
        fl, fr, _, gap = cam.read()
        if fl is not None:
            n += 1
            gaps.append(gap)
    fps = n / (time.perf_counter() - t0)
    cam.release()
    gaps = np.array(gaps)
    log(f"  FPS pasangan frame: {fps:.1f}")
    log(f"  Jeda grab kiri->kanan: median {np.median(gaps):.1f} ms, maks {gaps.max():.1f} ms")
    log("  (Jeda ini batas atas selisih waktu dua frame. Stylus bergerak 100 mm/s")
    log(f"   x {np.median(gaps):.0f} ms = pergeseran ~{0.1*np.median(gaps):.1f} mm antar kamera.)")
    return {"K6": fps >= 25, "K7_ms": float(np.median(gaps)), "fps2": fps}


def cek_led(il, ir, n=90):
    log("=" * 64)
    log("DETEKSI LED (stylus menyala, diam di depan kedua kamera)")
    log("=" * 64)
    cam = tc.StereoCamera(il, ir)
    for _ in range(15):
        cam.read()
    rate = {s: {c: 0 for c in tc.LED_NAMES} for s in ("kiri", "kanan")}
    extra = {s: {c: 0 for c in tc.LED_NAMES} for s in ("kiri", "kanan")}
    got = 0
    while got < n:
        fl, fr, _, _ = cam.read()
        if fl is None:
            continue
        got += 1
        for s, f in (("kiri", fl), ("kanan", fr)):
            dets, counts = tc.detect_leds(f, "L" if s == "kiri" else "R")
            for c in tc.LED_NAMES:
                rate[s][c] += dets[c] is not None
                extra[s][c] += counts[c] > 1
    cam.release()
    ok = True
    for s in ("kiri", "kanan"):
        for c in tc.LED_NAMES:
            r = rate[s][c] / n
            e = extra[s][c] / n
            log(f"  {s:5s} {c:6s}: terdeteksi {r*100:5.1f}% frame, blob ganda {e*100:5.1f}% frame")
            ok &= (r >= 0.95) and (e <= 0.05)
    return {"K8": ok}


def kesimpulan(hk, hd, hl):
    log("=" * 64)
    log("KESIMPULAN")
    log("=" * 64)
    nama = {
        "K0": "Gambar hidup (bukan virtual/beku)",
        "K1": "Resolusi 1280x720",
        "K2": "Exposure manual berpengaruh",
        "K3": "Exposure stabil (bukan auto)",
        "K4": "Fokus stabil",
        "K5": "FPS sendirian >= 25",
    }
    gagal_kamera = []
    for sisi, h in hk.items():
        if h is None:
            gagal_kamera.append(f"{sisi}: tidak bisa dibuka")
            continue
        for k, label in nama.items():
            status = "LULUS" if h[k] else "GAGAL"
            log(f"  [{status}] {sisi:5s} {k} {label}")
            if not h[k]:
                gagal_kamera.append(f"{sisi} {k} {label}")
    if hd:
        log(f"  [{'LULUS' if hd['K6'] else 'GAGAL'}] K6 FPS dua kamera bersamaan >= 25")
    if hl:
        log(f"  [{'LULUS' if hl['K8'] else 'GAGAL'}] K8 Deteksi LED stabil")
    log("")

    beku = [g for g in gagal_kamera if "K0" in g]
    kritis = [g for g in gagal_kamera if any(k in g for k in ("K2", "K3", "K4"))]
    if beku:
        log("REKOMENDASI: CEK INDEX DULU. Ada index yang bukan kamera fisik")
        log("  (gambar beku / kamera virtual). Hasil tes kamera itu tidak berarti.")
        log("  Jalankan: python 0_cek_kamera.py --scan  -> cari index dua kamera USB")
        log("  yang benar, isi di config.py, matikan OBS Virtual Camera dsb., lalu tes ulang.")
    elif kritis:
        log("REKOMENDASI: kamera BELUM layak untuk tracking.")
        log("  Coba dulu atur manual lewat dialog driver (python 0_cek_kamera.py --dialog),")
        log("  lalu ulangi tes. Kalau tetap gagal: ganti kamera yang exposure-nya bisa")
        log("  dikunci dan fokusnya tetap (fixed focus / autofocus bisa dimatikan).")
    elif gagal_kamera:
        log("REKOMENDASI: kamera bisa dipakai dengan kompromi.")
        log("  Gagal di resolusi/FPS -> coba resolusi 640x480 dulu; beli baru hanya jika")
        log("  akurasi uji grid nanti tidak masuk target.")
    elif hd and not hd["K6"]:
        log("REKOMENDASI: kamera OK, masalahnya bandwidth USB.")
        log("  Colok kedua kamera ke port USB berbeda (idealnya beda controller, mis.")
        log("  satu kiri satu kanan laptop), jangan lewat hub yang sama. Belum perlu beli.")
    else:
        log("REKOMENDASI: TIDAK PERLU BELI KAMERA BARU. Lanjut ke tracking.")
    if hl and not hl["K8"]:
        log("  Catatan LED: turunkan EXPOSURE atau sempitkan rentang HSV di tracker_core.py,")
        log("  dan pastikan tidak ada benda berwarna merah/hijau/biru terang di latar.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--lihat", action="store_true", help="tampilkan tiap index satu per satu")
    ap.add_argument("--semua", action="store_true", help="--scan/--lihat: jangan lewati kamera virtual")
    ap.add_argument("--kiri-kanan", action="store_true", help="tampilkan KIRI & KANAN berdampingan")
    ap.add_argument("--left", type=int, default=tc.LEFT_CAMERA_INDEX)
    ap.add_argument("--right", type=int, default=tc.RIGHT_CAMERA_INDEX)
    ap.add_argument("--led", action="store_true", help="uji deteksi LED juga")
    ap.add_argument("--dialog", action="store_true", help="buka dialog setting driver kamera kiri")
    ap.add_argument("--res", default=None, help="coba resolusi lain, mis. 640x480")
    ap.add_argument("--backend", default=None, choices=["dshow", "msmf"], help="coba backend lain")
    args = ap.parse_args()

    if args.res:
        tc.WIDTH, tc.HEIGHT = (int(v) for v in args.res.lower().split("x"))
    if args.backend:
        tc.BACKEND_ID = cv2.CAP_MSMF if args.backend == "msmf" else cv2.CAP_DSHOW
    log(f"Setting tes: {tc.WIDTH}x{tc.HEIGHT}, backend {'MSMF' if tc.BACKEND_ID == cv2.CAP_MSMF else 'DSHOW'}, exposure {tc.EXPOSURE}")

    if args.scan:
        scan(semua=args.semua)
        return
    if args.lihat:
        lihat_satu_per_satu(semua=args.semua)
        return
    if args.kiri_kanan:
        lihat_kiri_kanan(args.left, args.right)
        return
    if args.dialog:
        cap = open_cam(args.left)
        cap.set(cv2.CAP_PROP_SETTINGS, 1)
        print("Dialog driver dibuka. Matikan auto exposure/focus/white balance, tekan Q di jendela kamera untuk selesai.")
        while True:
            ok, f = cap.read()
            if ok:
                cv2.imshow("kamera", f)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
        cap.release()
        cv2.destroyAllWindows()
        return

    hk = {"kiri": cek_satu_kamera(args.left, "KIRI"),
          "kanan": cek_satu_kamera(args.right, "KANAN")}
    hd = cek_dua_kamera(args.left, args.right) if all(hk.values()) else None
    hl = cek_led(args.left, args.right) if (args.led and hd) else None
    kesimpulan(hk, hd, hl)

    os.makedirs("output", exist_ok=True)
    with open("output/laporan_cek_kamera.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(LINES))
    print("\nLaporan tersimpan: output/laporan_cek_kamera.txt")


if __name__ == "__main__":
    main()
