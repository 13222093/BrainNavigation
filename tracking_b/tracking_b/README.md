
## 1. Kebutuhan

**Hardware**
- 2× kamera **ELP Global Shutter AR0234** (USB, lensa varifocal 5–50 mm), kaku di satu batang (baseline ±15 cm), satu tripod.
- Colok **langsung ke port USB laptop**, sebaiknya di sisi berbeda. Lewat satu USB hub, kamera kedua gagal dibuka.
- Stylus dengan 3 LED (merah, hijau, biru) membentuk segitiga tidak sama sisi (`cetak3d/stylus_uji.stl`).
- Papan checkerboard 10×7 kotak (9×6 inner corner), kotak 25 mm, rata di alas kaku (`cetak3d/checkerboard_10x7_25mm_A4.pdf`).
- Opsional: Arduino/ESP32 untuk uji latensi (`arduino_latensi/`).

**Software**: Windows (backend DirectShow), Python 3.10 atau lebih baru.

```bash
pip install -r requirements.txt      # numpy, opencv-python, pyserial, pygrabber
python uji_sintetis.py               # harus keluar "SEMUA OK" (tanpa kamera)
python pelacak_stylus.py --simulasi  # API jalan tanpa kamera
```

Semua script bisa dijalankan dari folder mana pun (path dihitung dari folder paket).

---

## 2. Struktur folder

```
tracking_b/
├── README.md               ← dokumen ini
├── HANDOVER.md             ← untuk bagian C: integrasi, API, UI, format data, status
├── requirements.txt
├── config.py               ← SEMUA setting (kamera, LED, checkerboard, path, kirim data)
│
├── pelacak_stylus.py       ← API untuk software final / UI (thread, tanpa jendela OpenCV, ada mode simulasi)
├── tracker_core.py         ← kamera stereo, deteksi LED, triangulasi
├── geometri.py             ← Kabsch, model stylus, pivot, StylusTracker, Kalman (hanya NumPy)
├── kirim_data.py           ← pengirim UDP/JSON {x, y, z, status, t, frame}
├── arsip.py                ← salin hasil lama ke output/arsip/ sebelum ditimpa
├── uji_sintetis.py         ← uji matematika + format data tanpa kamera
│
├── 0_cek_kamera.py … 14_uji_oklusi.py   ← alur kerja bagian B (kalibrasi, stylus, uji)
├── benda_uji.csv           ← koordinat 9 cekungan balok uji (pengganti DICOM saat uji TRE)
│
├── contoh/
│   ├── contoh_integrasi.py ← contoh memakai pelacak_stylus.py dari program lain
│   └── penerima_contoh.py  ← contoh menerima data lewat UDP (program terpisah / bahasa lain)
├── diagnosis/              ← script cek driver kamera (tes_*.py), hanya kalau kamera bermasalah
├── docs/kalibrasi.md       ← panduan kalibrasi kamera
├── cetak3d/                ← STL balok uji, blok pivot, stylus uji, checkerboard PDF + panduan cetak
├── arduino_latensi/        ← sketch untuk uji latensi
└── output/
    ├── stereo_calib.npz    ← hasil kalibrasi stereo (2_calibrate.py)
    └── stylus_model.npz    ← geometri 3 LED (+ p_tip setelah 5_kalibrasi_pivot.py)
```

`output/` berisi hasil kalibrasi yang dipakai semua program. **Jangan dihapus atau ditimpa sembarangan.**
Hasil lama otomatis disimpan ke `output/arsip/` setiap kali kalibrasi diulang.

---

## 3. Alur pakai dari nol (bagian B)

### Langkah 1: Pastikan kamera kiri/kanan benar

```bash
python 0_cek_kamera.py --scan          # daftar kamera dan index-nya
python 0_cek_kamera.py --kiri-kanan    # tutup lensa kamera KIRI -> panel KIRI harus gelap
```

Kalau terbalik, tukar `LEFT_CAMERA_INDEX` dan `RIGHT_CAMERA_INDEX` di `config.py`.

### Langkah 2: Kalibrasi stereo (sekali, selama kamera tidak digeser)

```bash
python 1_capture.py      # mode AUTO: simpan otomatis saat papan diam. Target 25–30 pasang.
python 2_calibrate.py    # -> output/stereo_calib.npz
python 3_validate.py     # cek jarak antar-corner = 25 mm
```

Target RMS per kamera < 0,5 px, stereo < 1 px, baseline ±150 mm, komponen x dari `T` negatif. Detail: `docs/kalibrasi.md`.

**Kalibrasi ulang wajib kalau:** kamera digeser/diputar di rig, ring zoom atau fokus diputar, resolusi diganti, lensa ditukar.
Mengganti exposure **tidak** perlu kalibrasi ulang.

### Langkah 3: Siapkan stylus

```bash
python 13_tuning_led.py         # atur potensio tiap LED: puncak 200–240, piksel jenuh = 0, di KEDUA kamera
python 4_ukur_model_stylus.py   # stylus DIAM 100 frame -> geometri 3 LED
python 5_kalibrasi_pivot.py     # ujung di cekungan, putar kepala stylus 15–20 s -> p_tip
```

Pivot: ujung stylus di cekungan blok pivot (kerucut 60°), SPASI, putar kepala stylus melingkar ±30–45° pelan, SPASI.
Target RMS ≤ 1 mm, ulangi 3×. **Tanpa pivot, yang dilacak adalah pusat 3 LED, bukan ujung stylus.**

### Langkah 4: Tracking

Untuk software final: pakai `pelacak_stylus.py` (lihat `HANDOVER.md`). Untuk uji dan pengukuran bagian B:

```bash
python 6_tracking_live.py
```

| Tombol | Fungsi |
|---|---|
| S | Titik sampel: rata-rata 30 frame TRACKING, dicetak + disimpan ke `output/sampel_titik.csv` |
| K | Filter Kalman on/off |
| H | Hitung ujung saat satu LED tertutup, on/off (untuk membandingkan dengan cara lama) |
| J | Ukur jitter 10 s (stylus harus diam) |
| P | Profiling waktu per tahap |
| L | Mulai/stop log CSV ke `output/log_tracking.csv` |
| Q | Keluar |

Console mencetak `[PULIH] hilang x s | LED terlihat -> TRACKING y ms` tiap kali tracking kembali setelah oklusi.
Kalau `KIRIM_DATA = True` di `config.py`, posisi juga dikirim lewat UDP tiap frame.

**Satu LED tertutup (stylus T, `led_hilang.py`).** Status tetap `TRACKING` dengan tulisan `PERKIRAAN` kalau:

| Yang tertutup | Ujung |
|---|---|
| Kuning, di satu atau dua kamera | Dihitung dari merah dan hijau, yang hampir segaris dengan ujung |
| Merah atau hijau, di satu kamera saja | Dihitung dari piksel yang tersisa, paling lama 1 s sejak 3 LED terakhir terlihat |
| Merah atau hijau, di dua kamera | Tidak dikeluarkan (`PARTIAL`): putaran di garis dua LED yang tersisa tidak terlihat |

Posisi perkiraan tidak dipakai untuk titik sampel, jitter, dan registrasi. Matikan dengan `LED_HILANG = 0` di
`config.py`. Uji tanpa kamera: `python uji_led_hilang.py`. Batas yang diketahui: hijau tertutup di dua kamera
sambil ada pantulan hijau di dekatnya masih bisa lolos dan ujungnya meleset belasan mm.

---

## 4. Daftar script

| No | Script | Fungsi |
|---|---|---|
| 0 | `0_cek_kamera.py` | Cek kamera. Opsi: `--scan`, `--lihat`, `--kiri-kanan`, `--semua`, `--led`, `--backend`, `--res`, `--dialog` |
| 1 | `1_capture.py` | Ambil foto checkerboard pasangan kiri/kanan (mode AUTO, tolak foto kembar) |
| 2 | `2_calibrate.py` | Kalibrasi intrinsik + stereo → `output/stereo_calib.npz` |
| 3 | `3_validate.py` | Validasi kalibrasi (jarak corner hasil triangulasi) |
| 4 | `4_ukur_model_stylus.py` | Ukur geometri 3 LED → `output/stylus_model.npz` |
| 5 | `5_kalibrasi_pivot.py` | Kalibrasi pivot → `p_tip` di `stylus_model.npz`. Opsi `--tol` |
| 6 | `6_tracking_live.py` | Tracking live untuk uji (jitter, profiling, log, oklusi) |
| 7 | `7_uji_registrasi.py` | Uji FRE/TRE di balok uji (`--fiducial 1,2,7,6`, `--dari-file`) |
| 8 | `8_uji_akurasi_jarak.py` | Error jarak antar-titik (`--checkerboard` atau `--benda benda_uji.csv`) |
| 9 | `9_tuning_hsv.py` | Hanya untuk `LED_DETECT = "hsv"` (tidak dipakai) |
| 10 | `10_uji_translasi.py` | Geser marker tiap N mm (samping/kedalaman), bandingkan dengan penggaris |
| 11 | `11_cek_jarak_led.py` | Diagnosis jarak antar-LED dan warna tertukar |
| 12 | `12_uji_latensi.py` | Latensi end-to-end dengan Arduino (`--port COM5`) |
| 13 | `13_tuning_led.py` | Tuning kecerahan LED dengan potensiometer |
| 14 | `14_uji_oklusi.py` | LED mana yang paling sering terhalang saat stylus dipakai, per kamera (`--nama`, `--durasi`). Hasil + foto kejadian di `output/oklusi/` |
| – | `pelacak_stylus.py` | API untuk software final. `python pelacak_stylus.py --simulasi` = uji cepat |
| – | `uji_sintetis.py` | Uji matematika + format data tanpa kamera |
| – | `contoh/contoh_integrasi.py` | Contoh pemakaian API (`--simulasi` tanpa kamera) |
| – | `contoh/penerima_contoh.py` | Contoh penerima UDP (`--uji` tanpa kamera) |
| – | `diagnosis/tes_*.py` | Cek setting driver, waktu buka kamera, MJPG, lag capture |

---

## 5. Setting penting di `config.py`

| Setting | Nilai | Catatan |
|---|---|---|
| `LEFT/RIGHT_CAMERA_INDEX` | 0 / 1 | Bisa berubah tiap colok ulang. Cek dengan `0_cek_kamera.py --kiri-kanan` |
| `WIDTH, HEIGHT, FPS` | 1280×720, 90 | Harus sama dengan saat kalibrasi (API menolak jalan kalau beda) |
| `BACKEND` | `"DSHOW"` | MSMF butuh ±45 s per kamera untuk membuka |
| `EXPOSURE` | −6 | Nilai Windows = 2^n detik. −6 ≈ 60 fps maks, −7 ≈ 90 fps |
| `EXPOSURE_KALIBRASI` | −4 | Hanya untuk `1_capture.py` |
| `WB_TEMPERATURE` | 4600 | Kunci white balance supaya warna LED konsisten |
| `LED_DETECT`, `BRIGHT_V` | `"rank"`, 180 | Turunkan `BRIGHT_V` kalau LED tidak terdeteksi |
| `SQUARE_SIZE_MM` | 25,0 | Ukur ulang kotak checkerboard dengan jangka sorong |
| `OUTPUT_FILE`, `STYLUS_FILE` | `output/…` | Path absolut, dihitung dari folder paket |
| `KIRIM_DATA`, `KIRIM_HOST`, `KIRIM_PORT` | False, 127.0.0.1, 5005 | Kirim UDP dari `6_tracking_live.py` |
| `KIRIM_LENGKAP` | False | Tambah `n_led`, `rms`, `dir` di pesan UDP |
| `KIRIM_SAMPEL` | False | Tombol S di script 6 ikut mengirim `{"type": "sample", ...}` |

---

## 6. Cara kerja

Per frame:
1. **Deteksi LED** (mode `rank`): piksel terang (V > `BRIGHT_V`), 3 blob paling terang, titik tengah berbobot
   intensitas (subpiksel), dinamai dari urutan hue (merah < hijau < biru).
2. **Triangulasi**: undistort lalu DLT. Kalau 3 LED terlihat di kedua kamera, keenam pasangan kiri-kanan dicoba dan
   dipilih yang error proyeksi ulangnya terkecil.
3. **Pose stylus** (Kabsch/SVD): identitas LED dicek dari **jarak antar-LED** (toleransi 3 mm), bukan hanya warna.
   Status `TRACKING` (3 LED, bentuk cocok), `PARTIAL` (2 LED / bentuk tidak cocok), `LOST` (≤ 1 LED).
   Satu LED tertutup bisa tetap `TRACKING`, lihat `led_hilang.py`.
   Titik hasil triangulasi yang rusak (NaN/inf) dianggap LED tidak terlihat.
4. **Ujung stylus**: `tip = R · p_tip + t`, `p_tip` dari kalibrasi pivot.
5. **Kalman** kecepatan konstan (opsional): meredam jitter acak; tidak memperbaiki error sistematik (kalibrasi).

```
Proyeksi pinhole : s·[u v 1]^T = K [R | t] [X Y Z 1]^T
Triangulasi DLT  : A·X = 0 dari dua kamera, diselesaikan dengan SVD
Pose stylus      : min Σ ||R·m_i + t − p_i||²        (Kabsch/Arun)
Pivot            : [R_i  −I] [p_tip; p_pivot] = −t_i   (least squares)
Ujung stylus     : tip = R·p_tip + t
Registrasi (C)   : Kabsch antara titik terukur (kamera) dan titik citra/CAD
```

Error teoretis: kedalaman δZ ≈ Z²·δd / (f·B), lateral δX ≈ Z·δu / f.

---

## 7. Target angka bagian B

| Uji | Script | Target |
|---|---|---|
| Kalibrasi | `2_calibrate.py`, `3_validate.py` | RMS < 0,5 px, error jarak < 1 mm |
| Jitter ujung saat diam | `6` tombol J | ≤ 0,3 mm |
| Residual pivot | `5` | ≤ 1,0 mm |
| Akurasi jarak (samping & kedalaman) | `8`, `10` | ≤ 1,0 mm |
| Pulih dari oklusi | `6` baris `[PULIH]` | ≤ 1 s setelah LED terlihat lagi |
| LED terhalang saat dipakai | `14` | Belum ada target. Penentu: kuning paling sering → buat cadangan Cara C; hijau/merah → ubah posisi kamera |
| Latensi kamera → koordinat | `12`, `6` tombol P | ≤ 50 ms (sistem SP6 ≤ 100 ms) |
| TRE sistem (bersama C) | `7` | ≤ 2,0 mm (SP1), internal ≤ 1,5 mm |

---

## 8. Masalah yang sering muncul

| Gejala | Penyebab / solusi |
|---|---|
| Kamera kedua "tidak bisa dibuka" | Dua kamera lewat satu USB hub. Colok langsung ke laptop. |
| FPS mentok 10 atau 20 | Auto exposure di ruang gelap, atau urutan set driver salah (sudah ditangani `tracker_core.setup_camera`). |
| Kamera lama sekali terbuka | `BACKEND = "MSMF"`. Ganti ke `"DSHOW"`. |
| Baseline hasil kalibrasi jauh dari ±150 mm | Zoom kedua lensa beda. Samakan ring focal length (posisi W). |
| RMS kalibrasi besar | Papan tidak rata, dipegang tangan (blur, kamera tidak sinkron), foto kurang variasi. |
| Status sering `PARTIAL` saat bergerak | Kamera tidak sinkron hardware. Gerak lebih pelan. |
| LED salah warna / salah nama | `11_cek_jarak_led.py`. Identitas tetap dibenarkan oleh geometri. |
| Satu kamera melihat LED jenuh besar / streak | Iris beda atau lensa kotor. Samakan iris, bersihkan, cek `13_tuning_led.py`. |
| Driver kamera aneh | Script di `diagnosis/`. |
