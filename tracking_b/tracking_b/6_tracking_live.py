"""
6_tracking_live.py
==================
Tracking ujung stylus real-time + status oklusi + pengukuran jitter.

Tampilan:
    - titik ujung stylus diproyeksikan ke kamera kiri (cek visual akurasi)
    - status TRACKING / PARTIAL / LOST
    - saat tidak TRACKING: posisi valid terakhir ditahan + lama hilangnya
Tombol:
    (layar juga menampilkan latensi proses rata-rata; ringkasan dicetak saat keluar)
    S  : TITIK SAMPEL: rata-rata 30 frame TRACKING (ujung diam), dicetak + disimpan ke
         output/sampel_titik.csv; dikirim ke C hanya kalau KIRIM_SAMPEL = True
    K  : filter Kalman on/off (titik hijau = hasil Kalman, ungu = mentah)
    P  : cetak rincian waktu tiap tahap (profiling) 300 frame terakhir
    H  : hitung ujung saat satu LED tertutup, on/off (untuk membandingkan dengan cara lama)
    J  : ukur jitter 10 detik (stylus harus DIAM, mis. ujung di cekungan)
    L  : mulai/stop log CSV ke output/log_tracking.csv
    Q  : keluar
Console juga mencetak setiap kali tracking pulih: berapa lama hilang dan
berapa lama dari LED terlihat lagi sampai kembali TRACKING (SP2).

Kirim data ke bagian C (KIRIM_DATA = True di config.py): tiap frame satu pesan JSON
{"x","y","z","status","t","frame"} lewat UDP, format lengkap di kirim_data.py.
Kalau Kalman aktif (K), yang dikirim adalah posisi hasil Kalman.
"""

import os as _os
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))  # path relatif (output/, benda_uji.csv) dihitung dari folder paket

import csv
import os
import time
import cv2
import numpy as np

import config as cfg
import tracker_core as tc
import geometri as g

STATUS_COLOR = {"TRACKING": (0, 200, 0), "PARTIAL": (0, 165, 255), "LOST": (0, 0, 255)}
JITTER_SEC = 10.0
SAMPEL_CSV = "output/sampel_titik.csv"


def simpan_sampel(sid, t, m, sd, n):
    """Tambahkan satu titik sampel (tombol S) ke output/sampel_titik.csv."""
    os.makedirs("output", exist_ok=True)
    baru = not os.path.exists(SAMPEL_CSV)
    with open(SAMPEL_CSV, "a", newline="") as f:
        w = csv.writer(f)
        if baru:
            w.writerow(["waktu", "id", "t", "x", "y", "z", "sebaran_mm", "n"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), sid, f"{t:.4f}",
                    *[f"{v:.4f}" for v in m], f"{sd:.4f}", n])


def project_left(p, calib):
    img, _ = cv2.projectPoints(p.reshape(1, 3), np.zeros(3), np.zeros(3), calib["K_l"], calib["dist_l"])
    return tuple(int(v) for v in img.ravel())


def cetak_profil(prof, fps):
    """Rincian waktu tiap tahap (ms): rata-rata dan p95."""
    keys = ["grab", "decode", "deteksi", "triangulasi", "pose", "kalman", "tampilan", "total"]
    print("=" * 60)
    print(f"PROFIL {len(prof)} frame terakhir | fps {fps:.1f} (periode {1000 / max(fps, 1e-6):.1f} ms)")
    print(f"{'tahap':12s} {'rata2':>8s} {'p95':>8s}")
    for k in keys:
        v = np.array([r.get(k, 0.0) for r in prof])
        print(f"{k:12s} {v.mean():8.2f} {np.percentile(v, 95):8.2f}")
    kerja = np.mean([r["total"] - r["grab"] for r in prof])
    print(f"Waktu kerja program per frame (tanpa menunggu kamera): {kerja:.1f} ms")
    print("  grab besar & kerja < periode frame -> program menunggu kamera (kamera yang membatasi)")
    print("  grab kecil & kerja >= periode frame -> program yang lambat, frame mengantre (komputasi membatasi)")


def main():
    calib = tc.load_calibration()
    data = np.load(tc.STYLUS_FILE)
    if "p_tip" in data:
        p_tip = data["p_tip"]
    else:
        # belum ada ujung stylus (mis. marker breadboard): lacak PUSAT 3 LED
        print("p_tip belum ada -> yang dilacak adalah PUSAT 3 LED (marker tanpa ujung).")
        p_tip = np.zeros(3)
    tracker = g.StylusTracker(data["model"], p_tip, calib=calib)
    cam = tc.StereoCamera()

    jitter_buf, jitter_until = None, 0.0
    log_file, log_writer = None, None
    prev_status, lost_since, seen3_since = "LOST", None, None
    t_fps, n_fps, fps = time.perf_counter(), 0, 0.0
    proc_ms = []          # latensi proses: grab -> pose/ujung siap (ms)
    prof = []             # rincian waktu per tahap per frame (ms)
    kf, use_kf = g.KalmanCV(), False
    cadangan = None       # tombol H: tempat menyimpan led_hilang selama dimatikan
    kirim = None
    if getattr(cfg, "KIRIM_DATA", False):
        import kirim_data
        kirim = kirim_data.PengirimUDP(cfg.KIRIM_HOST, cfg.KIRIM_PORT,
                                       lengkap=getattr(cfg, "KIRIM_LENGKAP", False),
                                       kirim_sampel=getattr(cfg, "KIRIM_SAMPEL", False))
        print(f"Mengirim posisi ujung ke bagian C: UDP {cfg.KIRIM_HOST}:{cfg.KIRIM_PORT} "
              f"(format {{x, y, z, status, t, frame}})")
    else:
        print("KIRIM_DATA = False: posisi TIDAK dikirim ke bagian C.")
    sample_buf = None     # perekaman titik sampel (tombol S)
    n_sampel = 0

    while True:
        fl, fr, t_cap, gap = cam.read()
        if fl is None:
            continue
        ta = time.perf_counter()
        dl, _ = tc.detect_leds(fl, "L")
        dr, _ = tc.detect_leds(fr, "R")
        tb = time.perf_counter()
        pts = tc.triangulate_all(dl, dr, calib)
        tcc = time.perf_counter()
        out = tracker.update(pts, t_cap, (dl, dr))
        estimasi = bool(out.get("estimasi"))          # satu LED tertutup: ujung dihitung dari LED yang tersisa
        td = time.perf_counter()
        tip_kf = None
        if out["status"] == "TRACKING":
            tip_kf = kf.update(out["tip"], t_cap)
        elif kf.x is not None and t_cap - kf.t > 0.3:
            kf.reset()                      # hilang > 0,3 s: jangan tebak terlalu jauh
        te = time.perf_counter()
        now = te
        proc_ms.append((now - t_cap) * 1000.0)
        st = out["status"]
        if kirim is not None:
            xyz = None
            if st == "TRACKING":
                xyz = tip_kf if (use_kf and tip_kf is not None) else out["tip"]
            kirim.kirim_pose(t_cap, st, xyz, n_led=out["n_led"], rms=out["rms"],
                             arah=kirim_data.arah_tunjuk(out["R"], p_tip) if st == "TRACKING" else None)
        if sample_buf is not None and st == "TRACKING" and not estimasi:
            sample_buf.append(tip_kf if (use_kf and tip_kf is not None) else out["tip"])
            if len(sample_buf) >= 30:
                if kirim is not None:
                    sid, m, sd = kirim.kirim_sample(t_cap, sample_buf)
                    terkirim = kirim.kirim_sampel
                else:
                    n_sampel += 1
                    sid, m = n_sampel, np.mean(sample_buf, axis=0)
                    sd = float(np.sqrt(np.mean(np.sum((np.array(sample_buf) - m) ** 2, axis=1))))
                    terkirim = False
                simpan_sampel(sid, t_cap, m, sd, len(sample_buf))
                print(f"[SAMPLE {sid}] ujung {np.round(m, 2)} mm | sebaran {sd:.3f} mm"
                      f"{' | dikirim ke C' if terkirim else ''} | disimpan ke {SAMPEL_CSV}")
                sample_buf = None
        row = dict(cam.timing)
        row.update(deteksi=(tb - ta) * 1000, triangulasi=(tcc - tb) * 1000,
                   pose=(td - tcc) * 1000, kalman=(te - td) * 1000)

        # --- catat transisi untuk uji oklusi (SP2) ---
        # seen3_since = sejak kapan 3 LED terlihat lagi tapi belum TRACKING
        if prev_status == "TRACKING" and st != "TRACKING":
            lost_since = now
        if st != "TRACKING":
            if out["n_led"] == 3 and seen3_since is None:
                seen3_since = now
            elif out["n_led"] < 3:
                seen3_since = None
        elif prev_status != "TRACKING" and lost_since is not None:
            reacq = (now - seen3_since) if seen3_since else 0.0
            print(f"[PULIH] hilang {now - lost_since:.2f} s | LED terlihat -> TRACKING {reacq*1000:.0f} ms")
            lost_since, seen3_since = None, None
        prev_status = st

        # --- jitter ---
        if jitter_buf is not None:
            if st == "TRACKING" and not estimasi:
                jitter_buf.append(tip_kf if (use_kf and tip_kf is not None) else out["tip"])
            if now >= jitter_until:
                J = np.array(jitter_buf)
                if len(J) > 10:
                    s = J.std(axis=0)
                    r = np.sqrt(np.mean(np.sum((J - J.mean(axis=0)) ** 2, axis=1)))
                    print(f"[JITTER{' KALMAN' if use_kf else ''}] {len(J)} frame | std x {s[0]:.3f}  y {s[1]:.3f}  z {s[2]:.3f} mm | RMS 3D {r:.3f} mm")
                else:
                    print("[JITTER] frame TRACKING terlalu sedikit.")
                jitter_buf = None

        # --- log ---
        if log_writer is not None:
            tip = out["tip"] if out["tip"] is not None else [np.nan] * 3
            tk = tip_kf if tip_kf is not None else [np.nan] * 3
            log_writer.writerow([f"{t_cap:.4f}", st, out["n_led"], *[f"{v:.3f}" for v in tip],
                                 *[f"{v:.3f}" for v in tk],
                                 f"{out['rms']:.3f}" if out["rms"] is not None else "", f"{gap:.1f}",
                                 out.get("hilang") or ""])

        # --- tampilan ---
        n_fps += 1
        if now - t_fps >= 1.0:
            fps, n_fps, t_fps = n_fps / (now - t_fps), 0, now
        tc.draw_detections(fl, dl, "KIRI")
        tc.draw_detections(fr, dr, "KANAN")
        color = (0, 220, 220) if estimasi else STATUS_COLOR[st]
        recent = proc_ms[-30:]
        cv2.putText(fl, f"{st}  ({out['n_led']} LED)  {fps:.0f} fps  proses {np.mean(recent):.0f} ms",
                    (30, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
        if estimasi:
            cv2.putText(fl, f"PERKIRAAN: {out['hilang']} tertutup, galat kira-kira {out['duga_mm']:.1f} mm", (30, 215),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        if st == "TRACKING":
            tip = out["tip"]
            cv2.circle(fl, project_left(tip, calib), 7, (255, 0, 255), -1)
            if use_kf and tip_kf is not None:
                cv2.circle(fl, project_left(tip_kf, calib), 7, (0, 255, 0), 2)
                tip = tip_kf
            cv2.putText(fl, f"tip{' (Kalman)' if use_kf else ''}: {tip[0]:+7.1f} {tip[1]:+7.1f} {tip[2]:+7.1f} mm  rms {out['rms']:.2f}",
                        (30, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        elif tracker.last_tip is not None:
            tip = tracker.last_tip
            ago = now - lost_since if lost_since else 0.0
            cv2.putText(fl, f"POSISI TERAKHIR (hilang {ago:.1f} s): {tip[0]:+.1f} {tip[1]:+.1f} {tip[2]:+.1f}",
                        (30, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        if jitter_buf is not None:
            cv2.putText(fl, f"UKUR JITTER... {jitter_until - now:.0f} s", (30, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        if log_writer is not None:
            cv2.putText(fl, "LOG", (tc.WIDTH - 110, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        tc.tampilkan("Kiri", fl)
        tc.tampilkan("Kanan", fr)
        k = cv2.waitKey(1) & 0xFF
        row["tampilan"] = (time.perf_counter() - te) * 1000
        row["total"] = (time.perf_counter() - t_cap) * 1000
        prof.append(row)
        if len(prof) > 300:
            prof.pop(0)

        if k == ord("p"):
            cetak_profil(prof, fps)
        elif k == ord("k"):
            use_kf = not use_kf
            kf.reset()
            print(f"Kalman {'ON' if use_kf else 'OFF'}")
        elif k == ord("h") and hasattr(tracker, "led_hilang"):
            tracker.led_hilang, cadangan = cadangan, tracker.led_hilang
            print(f"Hitung ujung saat satu LED tertutup: {'ON' if tracker.led_hilang is not None else 'OFF'}")
        elif k == ord("s"):
            sample_buf = []
            print("Merekam titik sampel... tahan ujung stylus DIAM")
        elif k == ord("j"):
            jitter_buf, jitter_until = [], now + JITTER_SEC
        elif k == ord("l"):
            if log_writer is None:
                os.makedirs("output", exist_ok=True)
                log_file = open("output/log_tracking.csv", "w", newline="")
                log_writer = csv.writer(log_file)
                log_writer.writerow(["t", "status", "n_led", "tip_x", "tip_y", "tip_z",
                                     "kf_x", "kf_y", "kf_z", "rms", "grab_gap_ms", "led_tertutup"])
            else:
                log_file.close()
                log_file, log_writer = None, None
                print("Log tersimpan: output/log_tracking.csv")
        elif k in (ord("q"), 27):
            break

    if log_file:
        log_file.close()
    if prof:
        cetak_profil(prof, fps)
    if len(proc_ms) > 30:
        P = np.array(proc_ms[10:])
        print(f"[LATENSI PROSES] grab -> posisi ujung: rata2 {P.mean():.1f} ms, p95 {np.percentile(P, 95):.1f} ms, "
              f"maks {P.max():.1f} ms ({len(P)} frame)")
        print("  (belum termasuk exposure + transfer USB + antrean driver + layar: ukur dengan 12_uji_latensi.py)")
    if kirim is not None:
        kirim.tutup()
    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
