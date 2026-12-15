"""
penerima_contoh.py  (untuk bagian C)
====================================
Contoh menerima posisi ujung stylus dari bagian B. Hanya butuh Python + NumPy, tanpa kamera.

Format pesan dari B (satu JSON per frame, UDP, lengkapnya di kirim_data.py):
    {"x": 12.345, "y": -3.21, "z": 612.4, "status": "TRACKING", "t": 12.345678, "frame": 1234}
    mm, koordinat kamera kiri. Valid hanya kalau status == "TRACKING".
    Saat tidak valid, x/y/z = posisi valid terakhir (null kalau belum pernah valid).

Cara pakai
----------
1) Uji tanpa kamera (mengirim data palsu ke diri sendiri, berhenti sendiri ~8 s):
       python contoh/penerima_contoh.py --uji

2) Bersama program B:
       python contoh/penerima_contoh.py --port 5005
   Di laptop B: config.py -> KIRIM_DATA = True, KIRIM_HOST = IP laptop ini (atau 127.0.0.1
   kalau satu laptop), lalu jalankan 6_tracking_live.py.

   Titik fiducial: sentuhkan ujung stylus ke titik, tahan DIAM, lalu tekan ENTER di terminal
   ini. Program merata-rata 30 frame TRACKING berikutnya (sesuai kesepakatan: rata-rata
   dilakukan di C) dan menyimpannya ke sampel_dari_B.csv. Ketik q lalu ENTER untuk keluar.

Pakai di program C sendiri
--------------------------
    from penerima_contoh import PenerimaPosisi
    rx = PenerimaPosisi(port=5005)
    while True:
        d = rx.terima()                 # dict pesan terbaru, atau None kalau belum ada
        if d and d["status"] == "TRACKING":
            x, y, z = d["x"], d["y"], d["z"]
    ...
    titik, sebaran = rx.rata_rata(30)   # rata-rata 30 frame TRACKING (blocking), untuk fiducial
"""

import argparse
import csv
import json
import os
import queue
import socket
import sys
import threading
import time

import numpy as np

# supaya --uji bisa meng-import kirim_data.py dari folder induk (tracking_b/)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class PenerimaPosisi:
    """Penerima UDP non-blocking untuk pesan posisi dari bagian B."""

    def __init__(self, port=5005, host="0.0.0.0"):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((host, port))
        self.sock.setblocking(False)
        self.terakhir = None              # pesan per frame terakhir
        self.n_diterima = 0
        self.frame_hilang = 0             # perkiraan paket hilang (dari loncatan nomor frame)
        self.sampel_b = []                # pesan "type": "sample" dari B (kalau B mengirimnya)

    def _proses(self, data):
        msg = json.loads(data.decode("utf-8"))
        if msg.get("type") == "sample":
            self.sampel_b.append(msg)
            return None
        if self.terakhir is not None and "frame" in msg and "frame" in self.terakhir:
            loncat = msg["frame"] - self.terakhir["frame"] - 1
            if loncat > 0:
                self.frame_hilang += loncat
        self.terakhir = msg
        self.n_diterima += 1
        return msg

    def terima(self):
        """Kosongkan antrean socket, kembalikan pesan per frame TERBARU (atau None)."""
        baru = None
        while True:
            try:
                data, _ = self.sock.recvfrom(65535)
            except (BlockingIOError, socket.timeout):
                break
            except OSError:               # Windows: WSAECONNRESET dll., abaikan
                break
            m = self._proses(data)
            if m is not None:
                baru = m
        return baru

    def rata_rata(self, n=30, batas_waktu=10.0):
        """
        Tunggu n frame TRACKING berikutnya, kembalikan (titik rata2 (3,), sebaran RMS mm).
        Hanya frame TRACKING yang dihitung. Kalau sampai batas_waktu belum cukup -> (None, None).
        Data lama yang masih antre di socket dibuang dulu, supaya yang dirata-rata benar-benar
        posisi SETELAH fungsi ini dipanggil (bukan posisi stylus beberapa saat sebelumnya).
        """
        self.terima()                     # buang antrean lama
        buf, t0 = [], time.perf_counter()
        while len(buf) < n:
            if time.perf_counter() - t0 > batas_waktu:
                return None, None
            try:
                data, _ = self.sock.recvfrom(65535)
            except (BlockingIOError, socket.timeout, OSError):
                time.sleep(0.001)
                continue
            m = self._proses(data)
            if m is not None and m["status"] == "TRACKING" and m["x"] is not None:
                buf.append([m["x"], m["y"], m["z"]])
        P = np.array(buf)
        rata = P.mean(axis=0)
        return rata, float(np.sqrt(np.mean(np.sum((P - rata) ** 2, axis=1))))

    def tutup(self):
        self.sock.close()


# ---------------------------------------------------------------------------
# Simulasi bagian B (untuk --uji)
# ---------------------------------------------------------------------------
def kirim_palsu(port, durasi=6.0, fps=60):
    """Stylus palsu bergerak melingkar, dengan oklusi singkat di detik 2-2,5 (status LOST)."""
    import kirim_data
    k = kirim_data.PengirimUDP("127.0.0.1", port)
    t0 = time.perf_counter()
    while (t := time.perf_counter() - t0) < durasi:
        if 2.0 <= t < 2.5:
            k.kirim_pose(t, "LOST", None)                      # LED tertutup
        elif 4.0 <= t < 5.0:
            k.kirim_pose(t, "TRACKING", [10.0, 5.0, 600.0])    # ujung diam (untuk uji rata-rata)
        else:
            k.kirim_pose(t, "TRACKING", [20 * np.cos(t), 10 * np.sin(t), 600.0])
        time.sleep(1 / fps)
    k.tutup()


def simpan_csv(rows, path="sampel_dari_B.csv"):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "x", "y", "z", "sebaran_mm"])
        for r in rows:
            w.writerow(r)
    print(f"Tersimpan: {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5005)
    ap.add_argument("--uji", action="store_true", help="kirim data palsu ke diri sendiri (tanpa kamera B)")
    ap.add_argument("--n", type=int, default=30, help="jumlah frame TRACKING untuk rata-rata titik fiducial")
    args = ap.parse_args()

    rx = PenerimaPosisi(args.port)
    print(f"Menunggu data di port UDP {args.port} ...")
    sampel = []

    if args.uji:
        threading.Thread(target=kirim_palsu, args=(args.port,), daemon=True).start()
        t0, t_print = time.perf_counter(), 0.0
        while time.perf_counter() - t0 < 8.0:
            now = time.perf_counter() - t0
            if 4.1 <= now and not sampel:                       # ujung palsu sedang diam
                p, sd = rx.rata_rata(args.n)
                if p is not None:
                    sampel.append([1, *np.round(p, 4), round(sd, 4)])
                    print(f"[TITIK 1] x {p[0]:+.2f}  y {p[1]:+.2f}  z {p[2]:+.2f} mm | sebaran {sd:.3f} mm ({args.n} frame TRACKING)")
            d = rx.terima()
            if d is not None and now - t_print > 0.25:
                cetak(d)
                t_print = now
            time.sleep(0.002)
    else:
        print("ENTER = rekam titik fiducial (rata-rata frame TRACKING), q + ENTER = keluar")
        perintah = queue.Queue()

        def baca_keyboard():
            while True:
                try:
                    perintah.put(input())
                except EOFError:
                    perintah.put("q")
                    return

        threading.Thread(target=baca_keyboard, daemon=True).start()
        t_print = 0.0
        try:
            while True:
                try:
                    c = perintah.get_nowait().strip().lower()
                    if c == "q":
                        break
                    print(f"Merekam {args.n} frame TRACKING... tahan ujung stylus DIAM")
                    p, sd = rx.rata_rata(args.n)
                    if p is None:
                        print("Gagal: frame TRACKING kurang dalam 10 s (LED tertutup / B belum mengirim?)")
                    else:
                        sampel.append([len(sampel) + 1, *np.round(p, 4), round(sd, 4)])
                        print(f"[TITIK {len(sampel)}] x {p[0]:+.2f}  y {p[1]:+.2f}  z {p[2]:+.2f} mm | sebaran {sd:.3f} mm"
                              f"{'  <- besar, sebaiknya ulang' if sd > 0.5 else ''}")
                except queue.Empty:
                    pass
                d = rx.terima()
                now = time.perf_counter()
                if d is not None and now - t_print > 0.5:          # cetak 2x per detik saja
                    cetak(d)
                    t_print = now
                time.sleep(0.002)
        except KeyboardInterrupt:
            pass

    print(f"Total pesan diterima: {rx.n_diterima}, perkiraan frame hilang: {rx.frame_hilang}, "
          f"titik direkam: {len(sampel)}")
    if sampel:
        simpan_csv(sampel)
    rx.tutup()


def cetak(d):
    if d["x"] is None:
        pos = "belum ada posisi valid"
    else:
        pos = f"{d['x']:+8.2f} {d['y']:+8.2f} {d['z']:+8.2f} mm"
        if d["status"] != "TRACKING":
            pos += "  (posisi terakhir, ditahan)"
    print(f"[frame {d.get('frame', '-'):>6}] {d['status']:8s} {pos}")


if __name__ == "__main__":
    main()
