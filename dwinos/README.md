# DwiNOS 3.65-ex, cabang VTK: kode program

Cara memasang, menjalankan, kalibrasi dan membuat exe ada di **`..\CARA_PAKAI.md`**.
File ini hanya peta kode.

Kode tracking_b **tidak diubah sama sekali**. DwiNOS memuatnya dari `..\tracking_b\tracking_b`
dan hanya memanggil API publiknya: `PelacakStylus(simulasi=...)`, `mulai()`, `posisi()`,
`info()`, `gambar()`, `berhenti()`.

| File | Isi |
|---|---|
| `appconfig.py` | Nama, versi, 60 Hz, 30 frame per titik, batas waktu, warna, tema gelap |
| `stylus.py` | Mencari dan memuat tracking_b; sumber stylus asli, mouse, simulasi tracking_b, lintasan sintetis; `read()` = satu sampel |
| `dicom_loader.py` | Folder DICOM → volume + matriks voxel→mm (LPS), diputar ke sumbu L/P/S |
| `registration.py` | Kabsch (SVD), FRE, galat per titik, deteksi titik salah, perekam 30 frame, file CSV/JSON |
| `slices.py` | Irisan aksial/koronal/sagital dengan garis silang |
| `view3d.py` | Tampilan 3D VTK: permukaan, volume samar, bola stylus, titik registrasi, klik kanan |
| `pages.py` | Halaman Beranda, Penampil, Pengaturan, Panduan |
| `registration_page.py` | Halaman Registrasi |
| `camera_view.py` | Gambar dua kamera di halaman Registrasi: LED yang terlihat, dekat tepi, dan fokusnya |
| `main.py` | Jendela utama, detak 60 Hz, membuka DICOM |
| `testing.py` | Versi uji saja: perhitungan uji (latensi, pemulihan, jitter, jumlah frame, TRE, log) |
| `testing_page.py` | Versi uji saja: tab Pengujian |
| `tests\` | 22 uji otomatis (`python -m pytest -q` dari folder ini) |
| `requirements.txt` | Paket Python |
| `build_exe.bat`, `DwiNOS.spec` | Membuat DwiNOS_Uji.exe dan DwiNOS.exe |
