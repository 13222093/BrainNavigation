"""
pelacak_stylus.py
=================
API bagian B untuk diintegrasikan ke software final (UI bagian C).

Satu kelas, PelacakStylus, yang menjalankan seluruh pipeline bagian B di thread
terpisah: kamera stereo -> deteksi 3 LED -> triangulasi -> pose stylus -> ujung stylus
(-> Kalman opsional). Tidak membuka jendela OpenCV dan tidak membaca keyboard, jadi
bisa dipanggil dari GUI apa pun (Tkinter, PyQt/PySide, web server, dsb.).

Pemakaian minimal
-----------------
    from pelacak_stylus import PelacakStylus

    p = PelacakStylus()              # PelacakStylus(simulasi=True) = tanpa kamera
    p.mulai()                        # buka kamera (beberapa detik), lalu jalan di background
    ...
    d = p.posisi()                   # panggil kapan saja (mis. tiap 30 ms dari timer GUI)
    if d["status"] == "TRACKING":
        x, y, z = d["x"], d["y"], d["z"]      # mm, frame kamera kiri
    ...
    kiri, kanan = p.gambar()         # gambar kamera terbaru (BGR, numpy) untuk preview
    titik, sebaran = p.rekam_titik() # rata-rata 30 frame TRACKING (fiducial registrasi)
    ...
    p.berhenti()

Atau: `with PelacakStylus() as p: ...` (mulai/berhenti otomatis).

Isi p.posisi()  (format sama dengan pesan UDP di kirim_data.py, plus beberapa tambahan)
--------------
    x, y, z  : posisi UJUNG stylus, mm, frame kamera kiri (x kanan, y bawah, z menjauhi kamera).
               Saat status bukan TRACKING: posisi valid terakhir (ditahan). None sebelum pernah valid.
    status   : "TRACKING" (valid) / "PARTIAL" (2 LED / bentuk tidak cocok) / "LOST" (<= 1 LED)
               / "BELUM_MULAI" (sebelum frame pertama)
    t        : detik (time.perf_counter()) saat frame diambil
    frame    : nomor urut frame
    n_led    : jumlah LED yang terlihat
    rms      : residual pencocokan 3 LED (mm), indikator kualitas; None kalau tidak TRACKING
    dir      : vektor satuan arah tunjuk stylus [dx, dy, dz]; None kalau tidak TRACKING
    duga_mm  : perkiraan galat ujung (mm): stylus cincin, atau stylus T saat satu LED tertutup; selain itu None
    estimasi : True kalau satu LED tertutup dan ujungnya dihitung dari LED yang tersisa (led_hilang.py).
               Boleh untuk navigasi, jangan untuk registrasi / kalibrasi.
    hilang   : LED yang tertutup saat estimasi ("merah" / "kuning" / "hijau"), selain itu None
    hilang_s : sudah berapa detik tidak TRACKING (0 kalau sedang TRACKING)

Catatan thread
--------------
- posisi(), gambar(), info() aman dipanggil dari thread GUI kapan saja (dikunci).
- rekam_titik() MENUNGGU (blocking) sampai n frame TRACKING terkumpul. Di GUI, panggil dari
  thread terpisah supaya jendela tidak macet, atau pakai rekam_titik_mulai() + rekam_titik_hasil().
- saat_pose (callback) dipanggil dari thread pelacak, bukan thread GUI: jangan mengubah widget
  langsung dari sana (kebanyakan toolkit GUI tidak thread-safe). Simpan datanya, lalu baca dari GUI.
"""

import os
import sys
import threading
import time

import numpy as np

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

import config as cfg      # noqa: E402
import geometri as g      # noqa: E402

STATUS_WARNA = {"TRACKING": (0, 200, 0), "PARTIAL": (0, 165, 255), "LOST": (0, 0, 255),
                "BELUM_MULAI": (160, 160, 160)}
LED_WARNA = {"red": (0, 0, 255), "green": (0, 255, 0), "blue": (255, 80, 0)}
MANIK_WARNA = {"red": (0, 0, 255), "green": (0, 200, 255), "blue": (0, 255, 0)}      # stylus cincin: merah, kuning, hijau


def warna_led(nama):
    return (MANIK_WARNA if cfg.STYLUS_CINCIN else LED_WARNA).get(nama, (255, 255, 255))


class PelacakStylus:
    def __init__(self, simulasi=False, kalman=False, kirim_udp=None, saat_pose=None, fps_simulasi=60):
        """
        simulasi     : True = tanpa kamera. Stylus palsu bergerak melingkar, sesekali tertutup
                       (LOST), lengkap dengan gambar kamera buatan. Untuk mengembangkan UI.
        kalman       : True = posisi dihaluskan filter Kalman (bisa diubah dengan set_kalman()).
        kirim_udp    : (host, port) untuk sekaligus mengirim posisi lewat UDP (format kirim_data.py),
                       atau None.
        saat_pose    : fungsi callback(dict_posisi) yang dipanggil tiap frame (dari thread pelacak).
        fps_simulasi : kecepatan frame mode simulasi.
        """
        self.simulasi = simulasi
        self._kalman_aktif = kalman
        self._kirim_udp = kirim_udp
        self._saat_pose = saat_pose
        self._fps_sim = fps_simulasi

        self._kunci = threading.Lock()
        self._cv_rekam = threading.Condition(self._kunci)
        self._thread = None
        self._jalan = False
        self._siap = threading.Event()
        self.galat = None                 # pesan error terakhir dari thread pelacak (None = aman)

        self._posisi = self._posisi_kosong()
        self._frame_l = self._frame_r = None
        self._overlay = {}                # data untuk menggambar overlay di gambar()
        self._rekam = None                # list titik saat rekam_titik berjalan
        self._rekam_n = 0
        self._hasil_rekam = None
        self._proc_ms = []
        self._fps = 0.0
        self._info_kalibrasi = {}
        self._ada_pivot = False
        self._kf_reset = False

    # ------------------------------------------------------------------ publik
    def mulai(self, batas_waktu=20.0):
        """Buka kamera dan mulai melacak di background. Menunggu sampai frame pertama siap.
        RuntimeError kalau kamera / file kalibrasi bermasalah."""
        if self._jalan:
            return self
        self.galat = None
        self._siap.clear()
        self._jalan = True
        target = self._loop_simulasi if self.simulasi else self._loop_kamera
        self._thread = threading.Thread(target=self._jalankan, args=(target,), daemon=True,
                                        name="PelacakStylus")
        self._thread.start()
        if not self._siap.wait(batas_waktu):
            self.berhenti()
            raise RuntimeError(f"Pelacak tidak siap dalam {batas_waktu:.0f} s (kamera lambat terbuka?)")
        if self.galat:
            pesan = self.galat
            self.berhenti()
            raise RuntimeError(pesan)
        return self

    def berhenti(self):
        """Hentikan thread dan tutup kamera."""
        self._jalan = False
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=5.0)
        self._thread = None
        with self._cv_rekam:
            self._cv_rekam.notify_all()

    @property
    def berjalan(self):
        return self._jalan and self._thread is not None and self._thread.is_alive()

    def posisi(self):
        """Posisi terbaru (dict, salinan). Lihat docstring modul untuk isinya."""
        with self._kunci:
            d = dict(self._posisi)
        if d["status"] != "TRACKING" and d.get("_t_hilang") is not None:
            d["hilang_s"] = round(time.perf_counter() - d["_t_hilang"], 3)
        d.pop("_t_hilang", None)
        return d

    def gambar(self, overlay=True, skala=1.0):
        """(kiri, kanan): salinan gambar kamera terbaru (BGR uint8), atau (None, None).
        overlay=True menggambar lingkaran LED, titik ujung, dan status."""
        import cv2
        with self._kunci:
            if self._frame_l is None:
                return None, None
            kiri, kanan = self._frame_l.copy(), self._frame_r.copy()
            ov = dict(self._overlay)
            pos = dict(self._posisi)
        if overlay:
            for img, det in ((kiri, ov.get("det_l", {})), (kanan, ov.get("det_r", {}))):
                for nama, d in det.items():
                    if d is not None:
                        cv2.circle(img, (int(d[0]), int(d[1])), 9, warna_led(nama), 2)
            if ov.get("ujung_px") is not None and pos["status"] == "TRACKING":
                cv2.circle(kiri, tuple(int(v) for v in ov["ujung_px"]), 7, (255, 0, 255), -1)
            teks = f"{pos['status']} ({pos['n_led']} LED)  {self._fps:.0f} fps"
            if pos["estimasi"]:
                teks += f"  PERKIRAAN, {pos['hilang']} tertutup"
            if pos["x"] is not None:
                teks += f"  ujung {pos['x']:+.1f} {pos['y']:+.1f} {pos['z']:+.1f} mm"
            cv2.putText(kiri, teks, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        STATUS_WARNA.get(pos["status"], (255, 255, 255)), 2)
            if self.simulasi:
                cv2.putText(kiri, "SIMULASI", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        if skala != 1.0:
            kiri = cv2.resize(kiri, None, fx=skala, fy=skala, interpolation=cv2.INTER_AREA)
            kanan = cv2.resize(kanan, None, fx=skala, fy=skala, interpolation=cv2.INTER_AREA)
        return kiri, kanan

    def gambar_led(self):
        """(kiri, kanan, led_kiri, led_kanan) dari frame yang sama, tanpa tulisan. led = [(u, v), ...] piksel, hanya
        LED yang terlihat kamera itu. Gambarnya tidak disalin: jangan diubah. (None, None, [], []) sebelum frame pertama."""
        with self._kunci:
            if self._frame_l is None:
                return None, None, [], []
            kiri, kanan, ov = self._frame_l, self._frame_r, self._overlay
        led = [[(float(d[0]), float(d[1])) for d in ov.get(k, {}).values() if d is not None] for k in ("det_l", "det_r")]
        return kiri, kanan, led[0], led[1]

    def rekam_titik(self, n=30, batas_waktu=10.0):
        """Rata-rata n frame TRACKING BERIKUTNYA (ujung stylus harus diam di titik).
        Return (titik (3,) mm, sebaran RMS mm), atau (None, None) kalau batas_waktu habis.
        Sebaran > 0,5 mm biasanya berarti tangan goyang: ulangi."""
        self.rekam_titik_mulai(n)
        akhir = time.perf_counter() + batas_waktu
        with self._cv_rekam:
            while self._hasil_rekam is None and self._jalan:
                sisa = akhir - time.perf_counter()
                if sisa <= 0:
                    break
                self._cv_rekam.wait(sisa)
        return self.rekam_titik_hasil(batal_kalau_belum=True)

    def rekam_titik_mulai(self, n=30):
        """Versi tanpa menunggu: mulai merekam, lalu cek rekam_titik_hasil() berkala (mis. dari timer GUI)."""
        with self._kunci:
            self._rekam, self._rekam_n, self._hasil_rekam = [], int(n), None

    def rekam_titik_progres(self):
        """(jumlah terkumpul, target), atau None kalau tidak sedang merekam."""
        with self._kunci:
            return None if self._rekam is None else (len(self._rekam), self._rekam_n)

    def rekam_titik_hasil(self, batal_kalau_belum=False):
        """(titik, sebaran) kalau rekaman selesai, (None, None) kalau belum / batal."""
        with self._kunci:
            hasil = self._hasil_rekam
            if hasil is not None:
                self._hasil_rekam = None
                return hasil
            if batal_kalau_belum:
                self._rekam = None
            return None, None

    def set_kalman(self, aktif):
        with self._kunci:
            self._kalman_aktif = bool(aktif)
            self._kf_reset = True

    @property
    def kalman(self):
        return self._kalman_aktif

    def info(self):
        """Ringkasan keadaan: mode, fps, latensi proses, kalibrasi, pivot, Kalman, galat."""
        with self._kunci:
            proc = list(self._proc_ms)
        return {
            "mode": "simulasi" if self.simulasi else "kamera",
            "berjalan": self.berjalan,
            "fps": round(self._fps, 1),
            "latensi_proses_ms": round(float(np.mean(proc)), 1) if proc else None,
            "kalibrasi": dict(self._info_kalibrasi),
            "ada_pivot": self._ada_pivot,
            "yang_dilacak": "ujung stylus" if self._ada_pivot else "PUSAT 3 LED (pivot belum dikalibrasi)",
            "kalman": self._kalman_aktif,
            "udp": None if not self._kirim_udp else f"{self._kirim_udp[0]}:{self._kirim_udp[1]}",
            "galat": self.galat,
        }

    def __enter__(self):
        return self.mulai()

    def __exit__(self, *a):
        self.berhenti()

    # ------------------------------------------------------------------ internal
    @staticmethod
    def _posisi_kosong():
        return {"x": None, "y": None, "z": None, "status": "BELUM_MULAI", "t": None, "frame": 0,
                "n_led": 0, "rms": None, "dir": None, "duga_mm": None, "estimasi": False, "hilang": None,
                "hilang_s": 0.0, "_t_hilang": None}

    def _jalankan(self, target):
        try:
            target()
        except Exception as e:                       # jangan biarkan thread mati diam-diam
            self.galat = f"{type(e).__name__}: {e}"
            print(f"[PelacakStylus] berhenti karena galat: {self.galat}")
        finally:
            self._jalan = False
            self._siap.set()
            with self._cv_rekam:
                self._cv_rekam.notify_all()

    def _muat_model(self):
        if cfg.LED_DETECT == "manik" and not os.path.exists(cfg.STYLUS_FILE):
            import stylus_cincin
            self._ada_pivot = True                  # ujung dari gambar CAD: cukup untuk mulai, tetap ukur di halaman Kalibrasi
            print("[PelacakStylus] stylus cincin belum diukur: memakai ukuran dari gambar CAD.")
            return stylus_cincin.model_bawaan()
        if not os.path.exists(cfg.STYLUS_FILE):
            raise FileNotFoundError(f"Model stylus belum ada: {cfg.STYLUS_FILE} "
                                    "(jalankan 4_ukur_model_stylus.py lalu 5_kalibrasi_pivot.py)")
        data = np.load(cfg.STYLUS_FILE)
        if "p_tip" in data:
            self._ada_pivot = True
            return data["model"], data["p_tip"]
        self._ada_pivot = False
        print("[PelacakStylus] p_tip belum ada: yang dilacak PUSAT 3 LED (jalankan 5_kalibrasi_pivot.py).")
        return data["model"], np.zeros(3)

    def _proses(self, pts, t_cap, tracker, kf, p_tip, kirim, det_l, det_r, frame_l, frame_r, proj_ujung):
        """Satu frame: pose -> Kalman -> simpan posisi -> UDP -> rekam titik -> callback."""
        out = tracker.update(pts, t_cap, (det_l, det_r))
        estimasi = bool(out.get("estimasi"))
        st = out["status"]
        with self._kunci:
            if self._kf_reset:
                kf.reset()
                self._kf_reset = False
            pakai_kf = self._kalman_aktif
        xyz = None
        if st == "TRACKING":
            xyz = out["tip"]
            if pakai_kf:
                xyz = kf.update(out["tip"], t_cap)
        elif kf.x is not None and t_cap - kf.t > 0.3:
            kf.reset()                                # hilang > 0,3 s: jangan tebak terlalu jauh
        if xyz is not None and not np.all(np.isfinite(xyz)):
            xyz, st = None, "LOST"
        arah = None
        if st == "TRACKING" and out["R"] is not None and np.linalg.norm(p_tip) > 1e-9:
            arah = out["R"] @ (p_tip / np.linalg.norm(p_tip))

        with self._kunci:
            lama = self._posisi
            pos = {"x": lama["x"], "y": lama["y"], "z": lama["z"], "status": st, "t": round(t_cap, 6),
                   "frame": lama["frame"] + 1, "n_led": int(out["n_led"]),
                   "rms": None, "dir": None, "duga_mm": None, "estimasi": estimasi and st == "TRACKING",
                   "hilang": out.get("hilang"), "hilang_s": 0.0, "_t_hilang": None}
            if st == "TRACKING":
                pos["x"], pos["y"], pos["z"] = (round(float(v), 3) for v in xyz)
                pos["rms"] = None if out["rms"] is None else round(float(out["rms"]), 4)
                pos["duga_mm"] = None if out.get("duga_mm") is None else round(float(out["duga_mm"]), 2)
                pos["dir"] = None if arah is None else [round(float(a), 5) for a in arah]
            else:
                pos["_t_hilang"] = lama["_t_hilang"] if lama["status"] != "TRACKING" and lama["_t_hilang"] else time.perf_counter()
            self._posisi = pos
            self._frame_l, self._frame_r = frame_l, frame_r
            self._overlay = {"det_l": det_l, "det_r": det_r,
                             "ujung_px": proj_ujung(xyz) if xyz is not None else None}
            if self._rekam is not None and st == "TRACKING" and not estimasi:
                self._rekam.append([pos["x"], pos["y"], pos["z"]])
                if len(self._rekam) >= self._rekam_n:
                    P = np.array(self._rekam)
                    m = P.mean(axis=0)
                    self._hasil_rekam = (m, float(np.sqrt(np.mean(np.sum((P - m) ** 2, axis=1)))))
                    self._rekam = None
                    self._cv_rekam.notify_all()
        if kirim is not None:
            kirim.kirim_pose(t_cap, st, xyz, n_led=out["n_led"], rms=out["rms"], arah=arah)
        if self._saat_pose is not None:
            try:
                self._saat_pose(self.posisi())
            except Exception as e:
                print(f"[PelacakStylus] galat di callback saat_pose: {e}")

    def _catat_waktu(self, t_cap, t_fps, n_fps):
        now = time.perf_counter()
        with self._kunci:
            self._proc_ms.append((now - t_cap) * 1000.0)
            if len(self._proc_ms) > 120:
                self._proc_ms.pop(0)
        n_fps += 1
        if now - t_fps >= 1.0:
            self._fps, n_fps, t_fps = n_fps / (now - t_fps), 0, now
        return t_fps, n_fps

    def _buat_pengirim(self):
        if not self._kirim_udp:
            return None
        import kirim_data
        return kirim_data.PengirimUDP(self._kirim_udp[0], self._kirim_udp[1],
                                      lengkap=getattr(cfg, "KIRIM_LENGKAP", False))

    # --- kamera sungguhan ---
    def _loop_kamera(self):
        import cv2
        import tracker_core as tc
        calib = tc.load_calibration()
        d = np.load(cfg.OUTPUT_FILE)
        self._info_kalibrasi = {
            "file": cfg.OUTPUT_FILE,
            "rms_kiri_px": round(float(d["rms_left"]), 3) if "rms_left" in d else None,
            "rms_kanan_px": round(float(d["rms_right"]), 3) if "rms_right" in d else None,
            "rms_stereo_px": round(float(d["rms_stereo"]), 3) if "rms_stereo" in d else None,
            "baseline_mm": round(float(np.linalg.norm(d["T"])), 1),
            "resolusi": [int(v) for v in d["img_shape"]] if "img_shape" in d else None,
        }
        if self._info_kalibrasi["resolusi"] and self._info_kalibrasi["resolusi"] != [cfg.WIDTH, cfg.HEIGHT]:
            raise RuntimeError(f"Resolusi kalibrasi {self._info_kalibrasi['resolusi']} beda dengan config "
                               f"{[cfg.WIDTH, cfg.HEIGHT]}: kalibrasi ulang atau samakan config.py")
        model, p_tip = self._muat_model()
        tracker, kf = g.buat_tracker(model, p_tip, calib), g.KalmanCV()
        kirim = self._buat_pengirim()

        def proj(p):
            img, _ = cv2.projectPoints(np.asarray(p, float).reshape(1, 3), np.zeros(3), np.zeros(3),
                                       calib["K_l"], calib["dist_l"])
            return img.ravel()

        cam = tc.StereoCamera()
        gagal, t_fps, n_fps = 0, time.perf_counter(), 0
        try:
            while self._jalan:
                fl, fr, t_cap, _ = cam.read()
                if fl is None:
                    gagal += 1
                    if gagal > 200:
                        raise RuntimeError("Kamera tidak memberi gambar (kabel lepas / kamera dipakai program lain?)")
                    time.sleep(0.005)
                    continue
                gagal = 0
                dl, _ = tc.detect_leds(fl, "L")
                dr, _ = tc.detect_leds(fr, "R")
                pts = tc.triangulate_all(dl, dr, calib)
                self._proses(pts, t_cap, tracker, kf, p_tip, kirim, dl, dr, fl, fr, proj)
                self._siap.set()
                t_fps, n_fps = self._catat_waktu(t_cap, t_fps, n_fps)
        finally:
            cam.release()
            if kirim is not None:
                kirim.tutup()

    # --- simulasi (tanpa kamera) ---
    def _loop_simulasi(self):
        import cv2
        W, H = cfg.WIDTH, cfg.HEIGHT
        K = np.array([[1400.0, 0, W / 2], [0, 1400.0, H / 2], [0, 0, 1]])
        B = 150.0                                         # baseline simulasi (mm)
        self._info_kalibrasi = {"file": "(simulasi)", "rms_kiri_px": None, "rms_kanan_px": None,
                                "rms_stereo_px": None, "baseline_mm": B, "resolusi": [W, H]}
        # geometri stylus uji (cetak3d/stylus_uji.stl): LED di C(0,110), A(-30,160), B(38,145) mm,
        # ujung di (0,0). y dibalik supaya LED tampak DI ATAS ujung (sumbu y kamera ke bawah).
        led = np.array([[-30.0, -160.0, 0], [0.0, -110.0, 0], [38.0, -145.0, 0]])
        pusat = led.mean(axis=0)
        model, p_tip = led - pusat, -pusat
        if cfg.STYLUS_CINCIN:                             # tiga manik di satu garis, ujung di bawah
            import stylus_cincin
            led = np.c_[np.zeros(3), -stylus_cincin.LETAK, np.zeros(3)]
            model, p_tip = led - led.mean(axis=0), -led.mean(axis=0)
        self._ada_pivot = True
        tracker, kf = g.buat_tracker(model, p_tip), g.KalmanCV()
        kirim = self._buat_pengirim()
        rng = np.random.default_rng(0)
        nama = ("red", "green", "blue")

        def proj(p, geser=0.0):
            p = np.asarray(p, float) - [geser, 0, 0]
            return np.array([K[0, 0] * p[0] / p[2] + K[0, 2], K[1, 1] * p[1] / p[2] + K[1, 2]])

        t0 = time.perf_counter()
        t_fps, n_fps = t0, 0
        periode = 1.0 / self._fps_sim
        while self._jalan:
            t_cap = time.perf_counter()
            ts = t_cap - t0
            # gerak: lingkaran 40 mm, diam 2 s tiap 10 s (untuk mencoba rekam titik), tertutup 0,6 s tiap 7 s
            if ts % 10.0 < 2.0:
                ujung = np.array([0.0, 20.0, 600.0])
            else:
                ujung = np.array([40 * np.cos(0.8 * ts), 20 + 25 * np.sin(0.8 * ts), 600 + 20 * np.sin(0.3 * ts)])
            sudut = np.radians(15 * np.sin(0.5 * ts))
            R = cv2.Rodrigues(np.array([0.3 + 0.1 * np.sin(0.4 * ts), sudut, 0.0]))[0]
            t = ujung - R @ p_tip
            led_kam = model @ R.T + t + rng.normal(0, 0.08, (3, 3))
            tertutup = (ts % 7.0) > 6.4
            pts = {n: (None if (tertutup and i > 0) else led_kam[i]) for i, n in enumerate(nama)}
            fl = np.full((H, W, 3), 18, np.uint8)
            fr = fl.copy()
            det_l, det_r = {}, {}
            for i, n in enumerate(nama):
                if pts[n] is None:
                    det_l[n] = det_r[n] = None
                    continue
                ul, ur = proj(led_kam[i]), proj(led_kam[i], B)
                det_l[n], det_r[n] = (ul[0], ul[1], 50.0), (ur[0], ur[1], 50.0)
                for img, u in ((fl, ul), (fr, ur)):
                    cv2.circle(img, (int(u[0]), int(u[1])), 6, warna_led(n), -1)
                    cv2.circle(img, (int(u[0]), int(u[1])), 3, (255, 255, 255), -1)
            self._proses(pts, t_cap, tracker, kf, p_tip, kirim, det_l, det_r, fl, fr, proj)
            self._siap.set()
            t_fps, n_fps = self._catat_waktu(t_cap, t_fps, n_fps)
            sisa = periode - (time.perf_counter() - t_cap)
            if sisa > 0:
                time.sleep(sisa)
        if kirim is not None:
            kirim.tutup()


if __name__ == "__main__":
    # uji cepat: python pelacak_stylus.py [--simulasi]
    sim = "--simulasi" in sys.argv
    with PelacakStylus(simulasi=sim) as p:
        print(p.info())
        for _ in range(10):
            time.sleep(0.5)
            print(p.posisi())
