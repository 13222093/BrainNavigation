

## 1. Ringkasnya

- Pintu masuk untuk software final: **`pelacak_stylus.py`**, kelas `PelacakStylus`. Ia menjalankan kamera dan seluruh
  perhitungan di thread sendiri. UI cukup memanggil `posisi()` dan `gambar()` dari timer.
- **Bisa dikembangkan tanpa kamera**: `PelacakStylus(simulasi=True)` memberi stylus palsu yang bergerak, berhenti,
  dan sesekali tertutup, lengkap dengan gambar kamera buatan.
- Keluaran: **posisi ujung stylus (x, y, z) dalam mm, di frame kamera kiri** + status `TRACKING` / `PARTIAL` / `LOST`.
- **Registrasi kamera → DICOM dan semua tampilan adalah bagian C.** B menyediakan rekam titik fiducial
  (rata-rata 30 frame) dan fungsi Kabsch.
- Kalau UI bukan Python (Unity, 3D Slicer, web), data yang sama tersedia lewat **UDP/JSON**.

```
                      ┌──────────── program bagian B (folder ini) ─────────────┐
 2 kamera ELP ──USB──►│ tracker_core ─► geometri ─► pelacak_stylus.PelacakStylus │
                      └───────────────────────────┬──────────────┬─────────────┘
                                                  │ import        │ UDP JSON (opsional)
                                                  ▼               ▼
                                   UI Python (Tkinter/Qt/...)   UI bahasa lain
                                   └── registrasi + visualisasi DICOM (bagian C) ──┘
```

---

## 2. Coba dalam 2 menit (tanpa kamera)

```bash
pip install -r requirements.txt
python uji_sintetis.py                          # harus "SEMUA OK"
python contoh/contoh_integrasi.py --simulasi    # jendela preview + posisi; R = rekam titik, K = Kalman, Q = keluar
```

---

## 3. Pilih cara integrasi

| | A. Import langsung (disarankan kalau UI Python) | B. Proses terpisah + UDP |
|---|---|---|
| Cara | `from pelacak_stylus import PelacakStylus` di program UI | Program B (`6_tracking_live.py` atau `PelacakStylus(kirim_udp=...)`) mengirim, UI menerima di port 5005 |
| Cocok untuk | Tkinter, PyQt/PySide, Dear PyGui, Streamlit, dsb. | Unity, 3D Slicer, C#, web, atau laptop berbeda |
| Preview kamera | Ada (`gambar()`) | Tidak (hanya angka) |
| Rekam fiducial | `rekam_titik()` | Rata-rata sendiri (contoh: `contoh/penerima_contoh.py`, `PenerimaPosisi.rata_rata()`) |
| Contoh | `contoh/contoh_integrasi.py` | `contoh/penerima_contoh.py` |

Keduanya memakai format posisi yang sama, jadi bisa ganti cara tanpa mengubah logika registrasi.

---

## 4. API `PelacakStylus` (cara A)

```python
from pelacak_stylus import PelacakStylus

p = PelacakStylus(simulasi=False, kalman=False, kirim_udp=None)
p.mulai()                        # buka kamera (±2–5 s), RuntimeError kalau gagal
d = p.posisi()                   # dict posisi terbaru (lihat tabel di bawah)
kiri, kanan = p.gambar(skala=0.5)        # BGR uint8 (numpy) dengan overlay LED/ujung/status
titik, sebaran = p.rekam_titik(30)       # blocking: rata-rata 30 frame TRACKING berikutnya
p.set_kalman(True)
p.info()                         # mode, fps, latensi, info kalibrasi, ada_pivot, galat
p.berhenti()
```

| Metode | Keterangan |
|---|---|
| `PelacakStylus(simulasi, kalman, kirim_udp, saat_pose)` | `simulasi=True` tanpa kamera; `kirim_udp=("127.0.0.1", 5005)` sekaligus kirim UDP; `saat_pose=f` callback tiap frame (dari thread pelacak) |
| `mulai(batas_waktu=20)` | Mulai thread, menunggu frame pertama. Galat (kamera, file kalibrasi, resolusi beda) dilempar sebagai `RuntimeError` dengan pesan jelas |
| `berhenti()` | Tutup kamera dan thread. Panggil saat aplikasi ditutup |
| `posisi()` | Salinan posisi terbaru. Aman dipanggil dari thread mana pun |
| `gambar(overlay=True, skala=1.0)` | Salinan gambar kiri/kanan terbaru, atau `(None, None)` sebelum frame pertama. Untuk Tkinter/Qt: ubah BGR → RGB dulu |
| `rekam_titik(n=30, batas_waktu=10)` | Rata-rata n frame TRACKING **setelah** dipanggil → `(titik (3,), sebaran mm)`, atau `(None, None)` kalau waktu habis. **Blocking** |
| `rekam_titik_mulai(n)` / `rekam_titik_progres()` / `rekam_titik_hasil()` | Versi tanpa blocking untuk GUI: mulai, tampilkan progres `(k, n)`, ambil hasil saat sudah ada |
| `set_kalman(bool)`, `kalman` | Filter Kalman on/off (posisi lebih halus, tidak mengubah akurasi) |
| `info()` | `mode`, `berjalan`, `fps`, `latensi_proses_ms`, `kalibrasi` (file, RMS, baseline, resolusi), `ada_pivot`, `yang_dilacak`, `kalman`, `udp`, `galat` |
| `galat` | Pesan error kalau thread berhenti sendiri (kabel kamera lepas, dsb.), `None` kalau aman |
| `with PelacakStylus() as p:` | `mulai()` dan `berhenti()` otomatis |

### Isi `posisi()`

| Kunci | Arti |
|---|---|
| `x`, `y`, `z` | Posisi **ujung stylus**, mm, frame kamera kiri |
| `status` | `TRACKING` = valid. `PARTIAL` (2 LED / bentuk tidak cocok), `LOST` (≤ 1 LED) = tidak valid. `BELUM_MULAI` sebelum frame pertama |
| `estimasi`, `hilang` | `True` dan warna LED yang tertutup kalau ujung dihitung dari LED yang tersisa. Tampilkan, tapi jangan dipakai untuk registrasi |
| `t` | Detik (`time.perf_counter()`) saat frame diambil. Hanya selisihnya yang bermakna |
| `frame` | Nomor urut frame |
| `n_led` | Jumlah LED terlihat (berguna untuk pesan "LED tertutup") |
| `rms` | Kualitas pencocokan 3 LED (mm). Kecil = bagus. `None` kalau tidak TRACKING |
| `dir` | Vektor satuan arah tunjuk stylus, untuk menggambar batang stylus di citra. `None` kalau tidak TRACKING |
| `hilang_s` | Sudah berapa detik tidak TRACKING (0 kalau TRACKING) |

**Aturan penting:**
1. Pakai posisi untuk navigasi **hanya kalau `status == "TRACKING"`**.
2. Saat tidak TRACKING, `x, y, z` = posisi valid terakhir (ditahan), supaya tampilan tidak loncat.
   **Jangan menampilkannya seolah posisi sekarang**: beri tanda jelas (warna lain, "posisi terakhir, hilang 1,2 s").
3. Sebelum pernah TRACKING, `x, y, z` = `None`.
4. Tidak pernah ada NaN/inf. Frame dengan hitungan rusak dilaporkan sebagai `LOST`.

### Catatan thread untuk UI
- Panggil `posisi()` dan `gambar()` dari timer GUI (mis. tiap 30 ms). Kamera berjalan ±90 fps di thread sendiri;
  UI tidak perlu secepat itu.
- `rekam_titik()` menunggu sampai 30 frame terkumpul (±0,3–1 s). Di GUI, pakai `rekam_titik_mulai()` +
  `rekam_titik_hasil()` di timer yang sama supaya jendela tidak macet (contoh di `contoh/contoh_integrasi.py`).
- Callback `saat_pose` dipanggil dari thread pelacak. Jangan mengubah widget dari sana (Tkinter/Qt tidak thread-safe).
- `mulai()` membuka kamera beberapa detik. Tampilkan "membuka kamera..." atau jalankan di thread terpisah.

---

## 5. Format UDP (cara B)

Satu pesan JSON per frame ke `KIRIM_HOST:KIRIM_PORT` (default `127.0.0.1:5005`):

```json
{"x": 12.345, "y": -3.21, "z": 612.4, "status": "TRACKING", "t": 12.345678, "frame": 1234}
```

Arti dan aturannya sama dengan `posisi()` di atas (format disepakati B–C 26 Nov). Tambahan opsional:
`KIRIM_LENGKAP = True` → `n_led`, `rms`, `dir`; `KIRIM_SAMPEL = True` → tombol S di script 6 mengirim
`{"type": "sample", ...}`. Spesifikasi lengkap di docstring `kirim_data.py`.

Mengirim:
- dari script uji B: `config.py` → `KIRIM_DATA = True`, lalu `python 6_tracking_live.py`
- dari API: `PelacakStylus(kirim_udp=("127.0.0.1", 5005))`

Menerima: `contoh/penerima_contoh.py` (kelas `PenerimaPosisi`, hanya butuh NumPy). Uji tanpa kamera:
`python contoh/penerima_contoh.py --uji`. Beda laptop: izinkan UDP 5005 di Windows Firewall laptop penerima,
pastikan satu jaringan (Wi-Fi kampus kadang memblokir antar-perangkat; pakai hotspot atau kabel LAN).

---

## 6. Alur layar yang dibutuhkan dari sisi B (masukan untuk desain UI)

Ini kebutuhan minimum dari sisi pelacakan. Desain dan urutan akhirnya keputusan C.

**a. Persiapan / status kamera**
- Tombol "Hubungkan kamera" (`mulai()`), dengan indikator sedang membuka. Tampilkan pesan `RuntimeError` apa adanya
  kalau gagal (misalnya kamera tidak terdeteksi, kalibrasi tidak ada, resolusi beda).
- Preview kiri dan kanan (`gambar()`), untuk mengecek stylus terlihat di kedua kamera.
- Info dari `info()`: tanggal/kualitas kalibrasi (RMS, baseline), fps.
  **Peringatan mencolok kalau `ada_pivot == False`**: "ujung stylus belum dikalibrasi, posisi = pusat LED".

**b. Registrasi (fiducial)**
- Daftar titik fiducial (di balok uji: 1, 2, 7, 6). Tiap titik punya tombol "Rekam" dengan progres
  (`rekam_titik_progres()`), lalu hasil dan sebaran. Sebaran > 0,5 mm → sarankan ulangi.
- Tombol "Hitung registrasi": `geometri.kabsch(titik_kamera, titik_citra)` → tampilkan **FRE** dan residual per titik.
  Contoh lengkap + TRE: `7_uji_registrasi.py` (fungsi `evaluasi`).
- Registrasi harus diulang kalau kamera atau objek bergeser. Sebaiknya ada tombol "Registrasi ulang".

**c. Navigasi**
- Ujung stylus di citra DICOM: `geometri.apply(R, t, [x, y, z])`. Opsional garis arah stylus dari `dir`.
- **Status selalu terlihat**: TRACKING (hijau) / PARTIAL (oranye, "1 LED tertutup") / LOST (merah, "stylus tidak
  terlihat", `hilang_s`). Saat tidak TRACKING, penanda ujung berubah tampilan (abu-abu / berkedip) karena posisinya
  posisi lama.
- Opsional: tombol Kalman (lebih halus) dan tampilan fps/latensi untuk demo.

**d. Kalibrasi kamera, model stylus, pivot** tetap lewat script B (1–5), karena butuh interaksi khusus dan jarang
dilakukan (sekali per pemasangan rig). UI cukup menampilkan statusnya dari `info()`. Kalau nanti mau dimasukkan ke UI,
diskusikan dengan B.

---

## 7. Aturan saat C mengubah atau menggabungkan kode

- **File `output/stereo_calib.npz` dan `output/stylus_model.npz` milik setup kamera dan stylus yang sedang dipakai.**
  Kalau B mengkalibrasi ulang, B memberikan dua file ini, cukup ditimpa ke `output/`.
- Jangan ubah `WIDTH`, `HEIGHT`, index kamera, atau setting lensa tanpa kalibrasi ulang. API menolak jalan kalau
  resolusi config beda dengan resolusi kalibrasi.
- Perubahan di `tracker_core.py` atau `geometri.py` sebaiknya dikoordinasikan dengan B. Setelah mengubah apa pun,
  `python uji_sintetis.py` harus tetap "SEMUA OK".
- Script bernomor (0–13) adalah alat kerja B untuk kalibrasi dan uji. Software final tidak perlu memanggilnya.
- Kamera hanya boleh dibuka satu program. Jangan menjalankan `6_tracking_live.py` bersamaan dengan UI yang memakai `PelacakStylus`.

---

## 8. Satuan, koordinat, waktu

- **Satuan:** milimeter.
- **Sumbu (frame kamera kiri):** x ke kanan, y ke bawah, z menjauhi kamera (ke arah meja). Nilai z wajar ±500–700 mm.
- **Waktu `t`:** jam monoton laptop B. Jangan dibandingkan langsung dengan jam laptop lain.

---

## 9. Status per 6 Desember 2026

| Hal | Status |
|---|---|
| Kamera | 2× ELP AR0234, DirectShow, 1280×720, ±87–89 fps |
| Kalibrasi stereo terakhir (27 Nov) | RMS kiri 0,315 px, kanan 0,301 px, stereo 0,436 px, baseline ±158 mm (ikut di `output/`) |
| Rig kamera | **Akan diganti** (ball head + plat Arca + dudukan cetak 3D). Setelah dirakit, kalibrasi diulang dan B memberikan file `output/` yang baru |
| Model stylus | Masih **marker breadboard**, **belum kalibrasi pivot** → yang dilacak sekarang **pusat 3 LED, bukan ujung stylus** (`info()["ada_pivot"] == False`) |
| `pelacak_stylus.py` (API) | Baru (6 Des). Diuji dengan mode simulasi dan dengan kamera tiruan + file kalibrasi asli: posisi, oklusi, frame rusak, rekam titik, UDP, galat. **Belum diuji dengan kamera ELP sungguhan** |
| Format data / UDP | Format final terpasang dan diuji (parser JSON Python dan JavaScript) |
| `uji_sintetis.py` | SEMUA OK |

Artinya: C bisa langsung membangun UI, registrasi, dan visualisasi (pakai mode simulasi), tetapi angka akurasi baru
bermakna setelah stylus uji dirakit, pivot dikalibrasi, dan kamera dikalibrasi ulang di rig baru.

---

