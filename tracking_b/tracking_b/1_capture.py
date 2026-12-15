"""
1_capture.py
============
Tujuan: ambil 20-30 pasang foto checkerboard dari kamera kiri & kanan.

Cara pakai:
    python 1_capture.py

Yang terjadi:
    - Dua window muncul (Left & Right).
    - Pegang checkerboard di DEPAN dua kamera.
    - Kalau checkerboard kebaca utuh di KEDUA kamera, corner-nya akan
      digambar warna-warni dan border window jadi HIJAU + tulisan "READY".
    - Kalau belum kebaca di salah satu kamera, border MERAH + "NOT READY".
    - Border KUNING "TAHAN DIAM..." = papan terbaca tapi masih bergerak.
    - Border HIJAU "DIAM" = boleh tekan SPACE. (Dua kamera tidak sinkron, jadi papan
      yang bergerak membuat foto kiri dan kanan diambil di posisi berbeda.)
    - Foto yang posisinya hampir sama dengan foto sebelumnya ditolak.
    - Mode AUTO (default nyala, tombol A): foto diambil SENDIRI saat papan diam
      dan posisinya cukup beda dari foto sebelumnya. Tinggal pindah-pindahkan papan
      (atau rig), diamkan +-1 detik, pindah lagi.
    - Mode manual: tekan SPACE untuk simpan (hanya bisa saat DIAM).
    - Tekan Q atau ESC untuk selesai.

Tips ambil foto (WAJIB variasi):
    - Miring kiri, miring kanan, condong depan, condong belakang
    - Dekat ke kamera, jauh dari kamera
    - Di pojok kiri frame, kanan, atas, bawah, tengah
    - Checkerboard harus TERLIHAT PENUH di kedua kamera tiap capture
"""

import os as _os
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)))  # path relatif (output/, benda_uji.csv) dihitung dari folder paket

import os
import shutil
import time
import cv2
import numpy as np
import config as cfg
import tracker_core as tc

EXP_KALIB = getattr(cfg, "EXPOSURE_KALIBRASI", cfg.EXPOSURE)
PREVIEW_SCALE = 0.3   # deteksi preview di gambar diperkecil supaya tidak lag
STABIL_PX = 3.0       # papan dianggap DIAM kalau sudut kotak bergeser < ini (px) antar frame; naikkan kalau tidak pernah hijau
STABIL_DETIK = 0.7    # ... selama sekian detik berturut-turut, baru boleh simpan
AUTO_DEFAULT = True   # True = foto diambil otomatis saat papan diam & posisinya baru (tanpa tekan SPASI)
MIRIP_PX = 25.0       # tolak foto yang posisinya hampir sama dengan foto terakhir (rata-rata geser < ini)


def setup_camera(index):
    """Pakai setup kamera yang SAMA dengan tracking (tracker_core.py), supaya
    format, FPS, exposure, gain, white balance saat kalibrasi = saat tracking."""
    cap = tc.setup_camera(index, exposure=EXP_KALIB)
    if not cfg.USE_MANUAL_EXPOSURE:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)   # DSHOW: 0.75 = auto exposure
    return cap


def find_corners(gray, pattern_size):
    """Return (found, corners). Cepat dulu, refine kalau ketemu."""
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK
    found, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
    return found, corners


def main():
    os.makedirs(cfg.SAVE_DIR_LEFT, exist_ok=True)
    os.makedirs(cfg.SAVE_DIR_RIGHT, exist_ok=True)

    pattern_size = (cfg.CHECKERBOARD_COLS, cfg.CHECKERBOARD_ROWS)

    cap_left = setup_camera(cfg.LEFT_CAMERA_INDEX)
    cap_right = setup_camera(cfg.RIGHT_CAMERA_INDEX)

    print("=" * 60)
    print("CAPTURE CHECKERBOARD")
    print("=" * 60)
    print(f"Pattern inner corner : {pattern_size[0]} x {pattern_size[1]}")
    print(f"Target pasang foto   : {cfg.NUM_PAIRS_TARGET}")
    print("SPACE = simpan (hanya saat READY) | Q/ESC = selesai")
    print("=" * 60)

    print(f"Exposure capture: {EXP_KALIB} ({1000 * 2 ** EXP_KALIB:.0f} ms per frame). Tracking tetap pakai EXPOSURE = {cfg.EXPOSURE}.")
    if cfg.USE_MANUAL_EXPOSURE and EXP_KALIB > -5:
        print("  Exposure panjang: papan WAJIB diam (dudukan/sandaran, jangan dipegang). Tunggu border HIJAU.")
    # Foto lama dipindah ke arsip (TIDAK dihapus), supaya tidak tercampur dengan sesi baru.
    lama = [f for d in (cfg.SAVE_DIR_LEFT, cfg.SAVE_DIR_RIGHT) for f in os.listdir(d) if f.endswith(".png")]
    if lama:
        arsip = os.path.join(os.path.dirname(cfg.SAVE_DIR_LEFT), "arsip", time.strftime("%Y%m%d_%H%M%S"))
        for d in (cfg.SAVE_DIR_LEFT, cfg.SAVE_DIR_RIGHT):
            tujuan = os.path.join(arsip, os.path.basename(d))
            os.makedirs(tujuan, exist_ok=True)
            for f in os.listdir(d):
                if f.endswith(".png"):
                    shutil.move(os.path.join(d, f), os.path.join(tujuan, f))
        print(f"{len(lama) // 2} pasang foto lama dipindah ke {arsip} (tidak dihapus). Sesi baru mulai dari 00.png.")

    count = 0
    prev_l = prev_r = None
    stabil_sejak = None
    terakhir_l = terakhir_r = None
    pesan, pesan_sampai = "", 0.0
    auto = AUTO_DEFAULT
    print(f"Mode AUTO {'NYALA' if auto else 'MATI'} (tekan A untuk ganti). AUTO = foto diambil sendiri saat papan diam.")
    while True:
        # grab dua kamera dulu, baru retrieve: pasangan frame sedekat mungkin waktunya
        ok_l = cap_left.grab()
        ok_r = cap_right.grab()
        if not ok_l or not ok_r:
            print("Gagal baca salah satu kamera.")
            break
        _, frame_l = cap_left.retrieve()
        _, frame_r = cap_right.retrieve()

        # Deteksi untuk PREVIEW saja, di gambar setengah ukuran (jauh lebih cepat).
        # Foto yang disimpan tetap resolusi penuh; corner presisi dicari di 2_calibrate.py.
        gray_l = cv2.cvtColor(cv2.resize(frame_l, None, fx=PREVIEW_SCALE, fy=PREVIEW_SCALE), cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(cv2.resize(frame_r, None, fx=PREVIEW_SCALE, fy=PREVIEW_SCALE), cv2.COLOR_BGR2GRAY)

        found_l, corners_l = find_corners(gray_l, pattern_size)
        found_r, corners_r = find_corners(gray_r, pattern_size)
        if found_l:
            corners_l = corners_l / PREVIEW_SCALE
        if found_r:
            corners_r = corners_r / PREVIEW_SCALE

        # --- papan diam? (dua kamera tidak sinkron, jadi papan HARUS diam saat disimpan) ---
        now = time.perf_counter()
        if found_l and found_r and prev_l is not None and prev_r is not None:
            geser = max(np.abs(corners_l - prev_l).max(), np.abs(corners_r - prev_r).max())
            if geser < STABIL_PX:
                stabil_sejak = stabil_sejak or now
            else:
                stabil_sejak = None
        else:
            stabil_sejak = None
        prev_l = corners_l if found_l else None
        prev_r = corners_r if found_r else None
        stabil = stabil_sejak is not None and now - stabil_sejak >= STABIL_DETIK

        disp_l = frame_l.copy()
        disp_r = frame_r.copy()

        if found_l:
            cv2.drawChessboardCorners(disp_l, pattern_size, corners_l, found_l)
        if found_r:
            cv2.drawChessboardCorners(disp_r, pattern_size, corners_r, found_r)

        ready = found_l and found_r and stabil
        if ready:
            color, label = (0, 255, 0), "DIAM - ambil foto" if auto else "DIAM - tekan SPACE"
        elif found_l and found_r:
            color, label = (0, 200, 255), "TAHAN DIAM..."
        else:
            color, label = (0, 0, 255), "NOT READY"

        for disp, name in ((disp_l, "LEFT"), (disp_r, "RIGHT")):
            # border status
            cv2.rectangle(disp, (0, 0), (cfg.WIDTH - 1, cfg.HEIGHT - 1), color, 8)
            cv2.putText(disp, f"{name} | {label}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
            cv2.putText(disp, f"Tersimpan: {count}/{cfg.NUM_PAIRS_TARGET}  |  AUTO {'ON' if auto else 'OFF'} (A)", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            if now < pesan_sampai:
                cv2.putText(disp, pesan, (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)

        tc.tampilkan("LEFT", disp_l)
        tc.tampilkan("RIGHT", disp_r)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            break
        if key == ord("a"):
            auto = not auto
            print(f"Mode AUTO {'NYALA' if auto else 'MATI'}")

        mau_simpan = (key == ord(" ")) or (auto and ready)
        if key == ord(" ") and not ready:
            pesan, pesan_sampai = "Belum diam / papan belum terbaca", now + 1.5
        if mau_simpan and ready and terakhir_l is not None:
            mirip = max(np.abs(corners_l - terakhir_l).mean(), np.abs(corners_r - terakhir_r).mean())
            if mirip < MIRIP_PX:
                if key == ord(" "):
                    pesan, pesan_sampai = "Terlalu mirip foto sebelumnya - pindah/miringkan papan", now + 2.0
                    print("  (ditolak: posisi hampir sama dengan foto sebelumnya)")
                mau_simpan = False
        if mau_simpan and ready:
            terakhir_l, terakhir_r = corners_l.copy(), corners_r.copy()
            path_l = os.path.join(cfg.SAVE_DIR_LEFT, f"{count:02d}.png")
            path_r = os.path.join(cfg.SAVE_DIR_RIGHT, f"{count:02d}.png")
            # simpan frame ASLI (tanpa gambar corner), supaya kalibrasi bersih
            cv2.imwrite(path_l, frame_l)
            cv2.imwrite(path_r, frame_r)
            count += 1
            pesan, pesan_sampai = f"TERSIMPAN #{count} - pindah ke posisi berikutnya", now + 1.5
            print(f"[{count}] tersimpan: {path_l} & {path_r}")
            if count >= cfg.NUM_PAIRS_TARGET:
                print("Target tercapai. Boleh lanjut (atau ambil lebih banyak).")

    cap_left.release()
    cap_right.release()
    cv2.destroyAllWindows()
    print(f"\nSelesai. Total {count} pasang foto tersimpan.")
    if count < 15:
        print("PERINGATAN: < 15 pasang. Disarankan minimal 20 untuk hasil bagus.")


if __name__ == "__main__":
    main()
