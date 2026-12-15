# Kalibrasi stereo kamera (bagian B)

Kalibrasi mengubah dua kamera dari "kotak yang memberi piksel" menjadi "alat ukur 3D dalam milimeter".
Hasilnya `output/stereo_calib.npz`, dipakai semua script tracking.

Kalibrasi cukup **sekali**, selama ini tidak berubah: posisi kamera di rig, ring zoom (focal length), ring fokus, resolusi.
Mengganti exposure **tidak** perlu kalibrasi ulang.

## Persiapan

1. **Kamera di rig final**: kedua kamera kaku di satu batang, satu tripod. Jangan memutar kamera satu per satu setelah
   kalibrasi; kalau perlu mengarahkan, putar seluruh rig lewat ball head.
2. **Lensa ELP**: ring focal length di posisi **W** (5 mm) di kedua kamera, iris sama, fokus ±55–60 cm. Kunci ring
   (sekrup + selotip).
3. **Kiri/kanan benar**: `python 0_cek_kamera.py --kiri-kanan`, tutup lensa kamera kiri, panel KIRI harus gelap.
   Kalau terbalik, tukar `LEFT_CAMERA_INDEX` / `RIGHT_CAMERA_INDEX` di `config.py`.
4. **Checkerboard**: cetak `cetak3d/checkerboard_10x7_25mm_A4.pdf` dengan skala **100% / actual size** (bukan "fit to page"),
   tempel **rata** di alas kaku (akrilik, ACP, kaca, clipboard; jangan kardus, mudah melengkung).
   Ukur 5 kotak dengan jangka sorong, bagi 5, isi ke `SQUARE_SIZE_MM` di `config.py`.
5. Pasang papan di dudukan (ball head + tripod) atau sandarkan. **Jangan dipegang tangan**: dua kamera tidak sinkron,
   papan yang bergerak membuat foto kiri dan kanan diambil di posisi berbeda.

## Urutan

```bash
python 1_capture.py      # ambil 25–30 pasang foto
python 2_calibrate.py    # hitung kalibrasi -> output/stereo_calib.npz
python 3_validate.py     # cek jarak antar-corner = SQUARE_SIZE_MM
```

**`1_capture.py`**
- Mode **AUTO** (default, tombol A): foto diambil sendiri saat papan diam dan posisinya cukup beda dari foto sebelumnya.
  Mode manual: SPASI.
- Border MERAH = papan belum terbaca di salah satu kamera, KUNING = terbaca tapi masih bergerak, HIJAU = diam, siap.
- Variasikan: miring kiri/kanan/atas/bawah ±30–45°, dekat/jauh, di semua pojok dan pinggir frame. Papan harus terlihat
  penuh di kedua kamera. Foto kembar otomatis ditolak.
- Exposure pakai `EXPOSURE_KALIBRASI` (papan perlu terang). Lag tampilan wajar (`findChessboardCorners` lambat).
- Foto lama otomatis dipindah ke `calibration_images/arsip/`.

**`2_calibrate.py`**: target RMS per kamera < 0,5 px, stereo < 1 px (hasil terbaik selama ini ±0,3 / ±0,4 px).
Hasil lama otomatis disalin ke `output/arsip/` sebelum ditimpa.

**Cek hasil**: baseline (`|T|`) harus mendekati jarak kamera di rig (±150 mm), dan komponen x dari `T` **negatif**.
Kalau positif, kiri/kanan tertukar.

## Isi `output/stereo_calib.npz`

| Key | Isi |
|-----|-----|
| `K_l`, `K_r` | Matriks intrinsik kamera kiri dan kanan |
| `dist_l`, `dist_r` | Koefisien distorsi lensa |
| `R`, `T` | Rotasi dan translasi kamera kiri → kanan (T dalam mm) |
| `E`, `F` | Matriks essential dan fundamental |
| `P1`, `P2` | Matriks proyeksi (dipakai triangulasi) |
| `img_shape` | Resolusi saat kalibrasi |
| `square_size_mm` | Ukuran kotak checkerboard |
| `rms_left`, `rms_right`, `rms_stereo` | Error kalibrasi (px) |

Dipakai oleh `tracker_core.load_calibration()` dan `tracker_core.triangulate_point()`.
Koordinat 3D hasil triangulasi ada di **frame kamera kiri** (x kanan, y bawah, z menjauhi kamera), satuan mm.

## Troubleshooting

| Gejala | Penyebab / solusi |
|---|---|
| Border merah terus | Papan kurang terang (naikkan `EXPOSURE_KALIBRASI`, tambah lampu, buka iris) atau sebagian papan keluar frame |
| RMS besar (> 1 px) | Papan tidak rata, papan dipegang tangan, foto kurang variasi, atau ada foto blur |
| Baseline jauh dari ±150 mm | Ring zoom kedua lensa beda. Samakan di posisi W, kalibrasi ulang |
| `T` x positif | Kiri/kanan tertukar. Tukar index di `config.py`, kalibrasi ulang |
| Jarak validasi meleset (mis. 24 mm untuk kotak 25 mm) | `SQUARE_SIZE_MM` salah ukur atau cetakan tidak 100%. Ukur ulang, jalankan 2 dan 3 lagi |
| "Jumlah foto kiri != kanan" | Ada file terhapus sebagian. Kosongkan kedua folder `calibration_images`, capture ulang |
