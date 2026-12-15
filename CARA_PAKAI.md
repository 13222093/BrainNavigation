# DwiNOS 3.65-ex: cara pakai dari nol

Folder ini berisi semua yang dibutuhkan untuk menjalankan sistem navigasi utuh di komputer
mana pun: program DwiNOS (bagian Adam), program pelacakan tracking_b (bagian Rofi), dan dua
citra uji. Salin **seluruh folder** ke komputer lain; jangan pisahkan isinya.

Versi: DwiNOS 3.65-ex cabang VTK (disalin 12 Desember 2026) + tracking_b dari
`Neuronav product\tracking_b` (versi 6 Desember 2026).

---

## 1. Isi folder

```
DwiNOS 3.65-ex\
  CARA_PAKAI.md              <- file ini
  1_pasang_paket.bat         <- sekali per komputer: pasang paket Python
  2_jalankan_dwinos.bat      <- jalankan DwiNOS dengan stylus asli
  3_coba_tanpa_kamera.bat    <- jalankan DwiNOS tanpa kamera (stylus = mouse)
  4_buat_exe.bat             <- buat file .exe (opsional)
  dwinos\                    <- kode DwiNOS (11 file .py), uji otomatis, file build exe
  tracking_b\tracking_b\     <- kode tracking_b + hasil kalibrasi (folder output\)
  data\balok_uji\            <- citra DICOM balok uji + divots.csv (titik divot)
  data\phantom_kepala_v3\    <- citra DICOM kepala MR + points\ (titik marker)
```

DwiNOS mencari tracking_b sendiri di `tracking_b\tracking_b` di folder ini, jadi tidak ada
path yang perlu diatur. File kalibrasi dibaca dari `tracking_b\tracking_b\output\`.

**Aturan berbagi:**
- Yang boleh mengubah isi `tracking_b\` hanya Rofi (kalibrasi, `config.py`, kode).
- Yang boleh mengubah isi `dwinos\` hanya Adam.
- Folder `tracking_b\tracking_b\output\` **selalu ikut** saat folder disalin atau di-zip:
  isinya hasil kalibrasi rig.
- `tracking_b\tracking_b\calibration_images\` (foto checkerboard, bisa besar) boleh tidak
  ikut di-zip; hanya diperlukan kalau kalibrasi mau dihitung ulang dari foto yang sama.
- Folder `dwinos\build\` dan `dwinos\dist\` (hasil build exe, ±1 GB) jangan ikut di-zip.

---

## 2. Persiapan komputer (sekali saja)

1. **Pasang Python 3.11 atau 3.12, 64-bit** dari https://www.python.org/downloads/windows/.
   Saat memasang, **centang "Add python.exe to PATH"**.
2. Cek di Command Prompt / PowerShell:
   ```
   python --version
   ```
   Harus muncul `Python 3.11.x` atau `Python 3.12.x`.
3. **Pasang paket**: klik ganda `1_pasang_paket.bat` (perlu internet, ±5 menit). Atau ketik:
   ```
   cd "C:\...\DwiNOS 3.65-ex"
   python -m pip install --upgrade pip
   python -m pip install -r dwinos\requirements.txt pyserial pygrabber
   ```
   Paket yang terpasang: numpy, pydicom, PyQt5, vtk, opencv-python, pytest (untuk DwiNOS dan
   tracking_b), pyserial dan pygrabber (dipakai beberapa script tracking_b).
   Jangan memasang `opencv-contrib-python` bersamaan dengan `opencv-python` (bentrok).
4. Kamera: colokkan **kedua kamera langsung ke port USB laptop**, bukan lewat hub.

---

## 3. Menjalankan DwiNOS

Klik ganda salah satu file .bat, atau dari terminal di folder ini:

| Tujuan | Klik ganda | Perintah terminal |
|---|---|---|
| Navigasi dengan stylus asli | `2_jalankan_dwinos.bat` | `python dwinos\main.py` |
| Coba tanpa kamera (stylus = mouse) | `3_coba_tanpa_kamera.bat` | `python dwinos\main.py --source mouse --dicom data\balok_uji\dicom` |
| Simulasi tracking_b (tanpa kamera) | | `python dwinos\main.py --source tracker_sim` |
| Lintasan stylus sintetis | | `python dwinos\main.py --source sweep --dicom data\balok_uji\dicom` |
| Langsung membuka citra | | tambahkan `--dicom FOLDER`, misal `--dicom data\phantom_kepala_v3\dicom` |
| Mencoba versi ringkas (tanpa alat uji) | | tambahkan `--lean` |

Sumber stylus juga bisa diganti di dalam program: **Pengaturan > Stylus**.
Saat DwiNOS dibuka dengan stylus asli, kamera butuh beberapa detik untuk terbuka (status
MENUNGGU, lalu TERLACAK atau HILANG).

### Alur singkat pemakaian

1. **Beranda > Muat DICOM**: pilih `data\balok_uji\dicom` (atau citra lain).
2. Kartu **Stylus** di Beranda harus hijau **TERLACAK** saat stylus terlihat kedua kamera.
3. **Registrasi > Impor titik**: `data\balok_uji\divots.csv` (pilih `apex`) atau
   `data\phantom_kepala_v3\points\markers.csv`. Titik juga bisa ditambah dengan klik kanan
   permukaan 3D (pilih dulu "menambah titik registrasi di sana").
4. Pilih baris, letakkan ujung stylus di titik itu, tekan **F2** dan tahan diam ±0,5 s.
   Ulangi untuk minimal 4 titik.
5. **Hitung registrasi**. FRE dan galat tiap titik muncul; titik bertanda "rekam ulang" direkam lagi.
6. **Penampil**: tampilan 3D dan tiga irisan mengikuti ujung stylus.

Halaman **Panduan** di dalam program berisi langkah yang sama.

---

## 4. Setelah Rofi melakukan kalibrasi (PENTING)

### 4.1 File apa saja yang menyimpan kalibrasi

Semua ada di `tracking_b\tracking_b\`. Semua script tracking_b menulis ke folder ini sendiri,
dari folder mana pun script dijalankan.

| File | Dibuat oleh | Isi | Kapan berubah |
|---|---|---|---|
| `config.py` | diedit manual | index kamera kiri/kanan, resolusi, exposure, ukuran kotak checkerboard | kamera dicolok ke port/komputer lain, kiri/kanan tertukar |
| `output\stereo_calib.npz` | `2_calibrate.py` | kalibrasi intrinsik + stereo kedua kamera | kamera digeser/diputar, ring zoom/fokus diputar, resolusi diganti |
| `output\stylus_model.npz` | `4_ukur_model_stylus.py` lalu `5_kalibrasi_pivot.py` | posisi 3 LED pada stylus + posisi ujung (`p_tip`) | stylus baru, LED dipindah, ujung diganti |
| `output\hsv.json` (jika ada) | `9_tuning_hsv.py` | rentang warna LED (hanya untuk `LED_DETECT = "hsv"`) | lampu ruangan berubah |

### 4.2 Cara yang disarankan: kalibrasi langsung di folder ini

Kalibrasi dilakukan pada komputer yang tersambung ke rig, **di dalam folder ini**. Hasilnya
langsung dipakai DwiNOS; tidak ada file yang perlu disalin. Urutannya (detail lengkap di
`tracking_b\tracking_b\README.md` dan `docs\kalibrasi.md`):

```
cd "C:\...\DwiNOS 3.65-ex\tracking_b\tracking_b"

python 0_cek_kamera.py --scan          # daftar kamera dan index-nya
python 0_cek_kamera.py --kiri-kanan    # tutup lensa KIRI -> panel KIRI harus gelap
#   kalau terbalik / salah: ubah LEFT_CAMERA_INDEX dan RIGHT_CAMERA_INDEX di config.py
#   ukur kotak checkerboard dengan jangka sorong, isi SQUARE_SIZE_MM di config.py

python 1_capture.py                    # 25-30 pasang foto checkerboard
python 2_calibrate.py                  # -> output\stereo_calib.npz  (RMS < 0,5 px, baseline +-150 mm)
python 3_validate.py                   # jarak antar-corner harus = SQUARE_SIZE_MM

python 13_tuning_led.py                # atur terang tiap LED di KEDUA kamera
python 4_ukur_model_stylus.py          # stylus diam -> geometri 3 LED
python 5_kalibrasi_pivot.py            # ujung di cekungan blok pivot, putar 15-20 s -> p_tip (RMS <= 1 mm)

python 6_tracking_live.py              # cek: status TRACKING, posisi masuk akal
```

**DwiNOS harus ditutup** selama script kalibrasi berjalan (kamera hanya bisa dipakai satu program).

### 4.3 Setelah kalibrasi: cek di DwiNOS

1. **Tutup lalu buka lagi DwiNOS.** Nilai di `config.py` hanya dibaca saat program mulai.
   (Kalau hanya file `.npz` yang berubah, **Pengaturan > Stylus > Mulai ulang sumber** juga cukup.)
2. **Beranda**: peringatan merah "Ujung stylus BELUM dikalibrasi pivot" harus **hilang**.
   Kalau masih ada, `stylus_model.npz` belum berisi `p_tip`: ulangi `5_kalibrasi_pivot.py`.
3. **Pengaturan > Kamera**: pratinjau dua kamera dengan tanda LED, fps sekitar 60-90, nama file
   kalibrasi, RMS stereo (< 1 px) dan baseline (±150-160 mm) sesuai hasil `2_calibrate.py`.
   Buka **Penampil** lalu kembali ke tab Kamera: fps tidak boleh turun jauh.
4. **Uji penggaris**: geser stylus 100 mm lurus di sepanjang penggaris sambil melihat baris
   **Posisi (kamera / citra)** di **Pengaturan > Stylus** (tiga angka pertama = posisi kamera, mm).
   Jarak antara posisi awal dan akhir harus ±100 mm.
5. **Registrasi** pada balok uji dengan minimal 4 divot. FRE beberapa mm padahal sentuhan
   sudah hati-hati = ada yang salah di kalibrasi (satuan, kamera kiri/kanan tertukar, rig bergeser).

### 4.4 Kalau kalibrasi dikerjakan di salinan tracking_b lain

Salin file berikut dari salinan itu ke folder ini, menimpa yang lama:

| Dari salinan lain | Ke folder ini |
|---|---|
| `tracking_b\output\stereo_calib.npz` | `tracking_b\tracking_b\output\stereo_calib.npz` |
| `tracking_b\output\stylus_model.npz` | `tracking_b\tracking_b\output\stylus_model.npz` |
| `tracking_b\output\hsv.json` (jika ada) | `tracking_b\tracking_b\output\hsv.json` |
| `tracking_b\config.py` (jika diubah) | `tracking_b\tracking_b\config.py` |

Lalu lakukan pengecekan 4.3. Simpan salinan lama `output\` dulu (misal `output_lama_TANGGAL\`)
kalau ingin bisa kembali.

### 4.5 Kalau kode tracking_b diperbarui Rofi

Ganti isi `tracking_b\tracking_b\` dengan versi baru, **tetapi pertahankan `output\`** (kecuali
Rofi sengaja mengirim kalibrasi baru). Menjalankan dari kode (`python dwinos\main.py`) tidak
perlu langkah lain. File .exe juga tidak perlu dibuat ulang, **kecuali** kode baru memakai
library Python baru: tambahkan nama library itu ke daftar `TRACKING_B_NEEDS` di
`dwinos\DwiNOS.spec`, lalu jalankan `4_buat_exe.bat` lagi.

### 4.6 Pindah ke komputer lain

Kalibrasi milik **rig**, bukan komputer: selama kamera tidak digeser, `output\` tetap berlaku.
Yang sering berubah antar komputer adalah **index kamera** (webcam laptop bisa jadi index 0).
Jalankan `python 0_cek_kamera.py --scan` dan `--kiri-kanan`, lalu sesuaikan `config.py`.

### 4.7 Kapan wajib kalibrasi ulang

- Kamera digeser, diputar, atau rig dibongkar.
- Ring zoom, fokus, atau iris lensa diputar (sebaiknya ring dilakban).
- Resolusi di `config.py` diganti.
- Stylus baru atau LED dipindah: ulangi `4_ukur_model_stylus.py` dan `5_kalibrasi_pivot.py`.

Mengganti exposure **tidak** perlu kalibrasi ulang.
Setelah registrasi, **balok/kepala dan rig kamera tidak boleh bergeser** (tidak ada marker
referensi pada objek); kalau bergeser, ulangi registrasi.

---

## 5. Membuat file .exe (opsional)

Klik ganda `4_buat_exe.bat` (5-15 menit). Hasil:

| File | Isi |
|---|---|
| `dwinos\dist\DwiNOS_Uji\DwiNOS_Uji.exe` | lengkap, dengan tab Pengujian dan sumber uji |
| `dwinos\dist\DwiNOS\DwiNOS.exe` | versi ringkas untuk dipakai, tanpa alat uji |

- Jalankan .exe **di tempatnya** (di dalam folder ini). .exe mencari tracking_b dengan naik dari
  foldernya sendiri; kalau .exe dipindah ke luar folder ini, tracking_b tidak ditemukan.
- Jangan memindahkan .exe saja; folder `_internal` di sebelahnya wajib ikut.
- tracking_b **tidak** dimasukkan ke dalam .exe, jadi kalibrasi baru langsung terpakai tanpa build ulang.
- .exe tidak punya jendela konsol; pesan error ditulis ke `dwinos.log` di folder user
  (`C:\Users\NAMA\dwinos.log`).

---

## 6. Uji otomatis

```
cd dwinos
python -m pytest -q
```

Hasil yang benar: `22 passed`. Uji ini memeriksa pembacaan DICOM, registrasi, alat uji, dan
menjalankan simulasi tracking_b lewat DwiNOS sambil memastikan tidak ada satu file tracking_b
pun yang berubah.

---

## 7. Masalah yang sering muncul

| Gejala | Penyebab / solusi |
|---|---|
| `'python' is not recognized` | Python belum masuk PATH: pasang ulang dan centang "Add python.exe to PATH" |
| `ModuleNotFoundError: No module named 'vtk'` (atau PyQt5, pydicom, cv2) | Jalankan `1_pasang_paket.bat` |
| Status GALAT "Kamera index 0 tidak bisa dibuka" | Kamera belum tercolok, index salah di `config.py`, atau kamera sedang dipakai program lain (tutup script tracking_b / aplikasi kamera) |
| Hanya satu kamera terbuka | Colok langsung ke laptop, jangan lewat hub; coba port lain |
| Peringatan merah pivot di Beranda | `5_kalibrasi_pivot.py` belum dijalankan (bagian 4.2) |
| Status sering HILANG walau stylus terlihat | Kurang dari 3 LED di salah satu kamera: atur terang LED (`13_tuning_led.py`), kurangi pantulan/lampu, gerak lebih pelan |
| Posisi melompat saat stylus bergerak cepat | Dua kamera tidak sinkron hardware: gerakkan stylus pelan, rekam titik saat diam |
| FRE besar (beberapa mm) | Rig/objek bergeser setelah registrasi, kamera kiri/kanan tertukar, atau kalibrasi lama: cek bagian 4.3 |
| Tampilan sangat kecil / sangat besar | Atur Scale di Windows Display settings; DwiNOS mengikuti skala Windows |
| Program tidak bisa dibuka setelah build exe | Lihat `C:\Users\NAMA\dwinos.log` |

Masalah khusus pelacakan: lihat juga tabel di `tracking_b\tracking_b\README.md` bagian 8.
