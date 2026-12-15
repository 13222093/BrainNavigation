# File cetak 3D bagian B

| File | Fungsi | Ukuran | Dipakai di |
|---|---|---|---|
| `balok_uji.stl` | Balok 3 tingkat, 9 cekungan kerucut bernomor. Pengganti phantom untuk uji **TRE** dan **akurasi tracking** | 120 × 80 × 40 mm | `7_uji_registrasi.py`, `8_uji_akurasi_jarak.py --benda benda_uji.csv` |
| `blok_pivot.stl` | Blok dengan 3 cekungan untuk **kalibrasi pivot** | 80 × 40 × 15 mm | `5_kalibrasi_pivot.py` |
| `stylus_uji.stl` | Stylus bentuk Y dengan 3 dudukan LED 5 mm, untuk **pose estimation** dan pivot | 82 × 173 × 8 mm | langkah 4, 5, 6, 7, 8 |
| `buat_stl.py` | Pembuat ketiga STL (ubah ukuran di sini, lalu jalankan ulang) | | `python -m pip install trimesh manifold3d` lalu `python buat_stl.py` |

## Setting cetak (PLA)

| Part | Orientasi | Layer | Dinding / infill | Catatan |
|---|---|---|---|---|
| Balok uji | Alas di bed (seperti di file) | 0,15–0,2 mm | 4 dinding, infill 20% | Layer tipis supaya kerucut halus |
| Blok pivot | Alas di bed | 0,15–0,2 mm | 4 dinding, infill 30% | |
| Stylus | Rebah (seperti di file), alur kabel menghadap bed | 0,2 mm | **6 dinding atau infill 100%** | Harus **kaku**; jangan infill rendah |

Tanpa support. Bed minimal 180 × 180 mm (stylus panjang 173 mm).

## Balok uji

- Origin (0,0,0) di **pojok bertakik** (rusuk vertikal yang dipotong 45°). Sumbu x searah
  panjang 120 mm (tingkat makin tinggi ke arah x), sumbu y searah lebar 80 mm.
- Tinggi tingkat 10 / 25 / 40 mm. Cekungan kerucut 90°, dalam 2,5 mm.
  Koordinat titik terdalam tiap cekungan = `benda_uji.csv` (nomor digrafir di sebelahnya).
- **Setelah dicetak:** ukur panjang, lebar, dan tinggi tiap tingkat dengan jangka sorong.
  Kalau beda > 0,2 mm dari desain, koreksi `benda_uji.csv`.
- Fiducial default untuk registrasi: titik 1, 2, 7, 6. Sisanya target TRE.

## Blok pivot

| Cekungan | Bentuk | Untuk |
|---|---|---|
| 1 | Kerucut 90°, dalam 4 mm | Ujung runcing biasa |
| 2 | Kerucut 60°, dalam 5 mm | Ujung runcing, **paling mengunci** (disarankan) |
| 3 | Setengah bola R 2 mm | Ujung berbentuk bola Ø4 mm |

Kunci blok ke meja: 4 lubang sekrup M4, atau double tape / klem. Blok **tidak boleh bergeser**
selama pivot.

## Stylus uji

- Posisi LED (desain): C di batang (0, 110), A (−30, 160), B (38, 145) mm.
  Jarak antar-LED: **A–B 69,6 · A–C 58,3 · B–C 51,7 mm** (berbeda ≥ 6 mm, identitas
  dari geometri aman). Pusat LED ke ujung ±159 mm (rasio terhadap lebar segitiga 2,3×).
- **LED:** masukkan LED 5 mm dari **sisi atas** (sisi yang ada cekungan flens), kubah LED
  menghadap kamera, kaki LED keluar ke alur kabel di sisi bawah. Kunci dengan lem tembak
  atau setetes lem. Warna bebas (mis. C = merah, A = hijau, B = biru); identitas dicek
  dari geometri.
- **Ujung:** batang logam Ø3 mm (paku 5 cm, atau baut M3 × 50 yang kepalanya dipotong).
  Masukkan ±35 mm ke lubang ujung dengan **epoxy**, sisakan ±15 mm menonjol, lalu **asah
  runcing** (gerinda/kikir) supaya pas di cekungan kerucut. Lubang bisa dibor ulang
  Ø3,2 mm kalau terlalu sempit.
- **Kabel:** lewat alur di sisi bawah menuju pangkal pegangan, lanjut ke papan potensio
  dan baterai/catu daya di luar stylus.
- **Diffuser (disarankan):** tutup tiap LED dengan potongan bola pingpong atau LED yang
  diamplas, supaya tetap terlihat saat stylus dimiringkan.
- Jarak antar-LED tidak perlu persis desain: `4_ukur_model_stylus.py` mengukurnya otomatis,
  dan `5_kalibrasi_pivot.py` mencari letak ujung otomatis.
