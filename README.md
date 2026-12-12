# Regresi AGBD Menggunakan Random Forest

Template repository praktikum. Lengkapi semua bagian `[ISI ...]` berdasarkan wilayah, data, dan hasil eksekusi. Jangan mengarang hasil evaluasi.

## Identitas
- Nama: [ISI NAMA]
- NIM: [ISI NIM]
- Mata kuliah: [ISI]
- Wilayah kajian: [PILIH WILAYAH SELAIN SULAWESI TENGGARA]
- Periode data: [ISI]

## Tautan
- Google Colab: [TEMPEL LINK — Anyone with the link / Viewer]
- Notebook: `notebook/regresi_agbd.ipynb`

## 1. Latar Belakang dan Tujuan
AGBD (Aboveground Biomass Density) menggambarkan kerapatan biomassa vegetasi di atas permukaan tanah, umumnya dalam Mg/ha. Praktikum ini membangun model Random Forest Regression dengan data penginderaan jauh sebagai prediktor dan GEDI sebagai referensi target.

Tujuan:
1. Menyiapkan data target AGBD dan variabel prediktor.
2. Melatih dan melakukan tuning model Random Forest.
3. Mengevaluasi model menggunakan R² dan RMSE.
4. Mengidentifikasi prediktor penting.
5. Menghasilkan peta prediksi AGBD dan mengekspor GeoTIFF.

## 2. Wilayah Kajian
[Deskripsikan lokasi, luas, koordinat, kondisi hutan, dan alasan pemilihan.]

![Wilayah kajian](gambar/01_wilayah_kajian.png)

## 3. Data
| Data | Sumber/dataset | Periode | Resolusi | Peran |
|---|---|---|---|---|
| AGBD | GEDI [produk/band] | [ISI] | [ISI] | Target |
| Prediktor | [Satellite Embedding/dataset lain] | [ISI] | [ISI] | Prediktor |
| Tutupan lahan | [MODIS/sumber lain] | [ISI] | [ISI] | Mask hutan |
| Batas administrasi | [ISI] | [ISI] | - | AOI |

Pastikan produk GEDI, band, faktor skala, quality mask, periode, dan resolusi sesuai dokumentasi sumber.

## 4. Metode
1. Menentukan AOI dan memeriksa batas wilayah.
2. Menentukan kelas hutan dan menerapkan mask.
3. Mengambil GEDI sebagai target dan data prediktor dengan periode/cakupan yang sesuai.
4. Menyamakan proyeksi, grid, resolusi, dan cakupan.
5. Membersihkan NoData/NaN dan memeriksa distribusi target.
6. Membagi data training/testing; jelaskan rasio dan strategi.
7. Tuning dengan cross-validation hanya pada data training.
8. Melatih model final dan mengevaluasi data testing.
9. Melakukan prediksi spasial dan ekspor GeoTIFF.

- Skema pembagian: [ISI]
- Jumlah training/testing: [ISI]
- Parameter terbaik: [ISI]
- Cross-validation: [ISI]

## 5. Hasil
### Distribusi AGBD
![Sebaran AGBD](gambar/02_sebaran_agbd.png)

### Evaluasi model
| Dataset | R² | RMSE (Mg/ha) | Pearson r |
|---|---:|---:|---:|
| Training | [ISI] | [ISI] | [ISI] |
| Testing | [ISI] | [ISI] | [ISI] |

![Observasi vs prediksi](gambar/03_scatter_obs_vs_pred.png)

### Feature importance
![Feature importance](gambar/04_feature_importance.png)

Prediktor dominan: [ISI FITUR DAN NILAI]. Jelaskan kemungkinan alasan ilmiah dan keterbatasan interpretasinya.

### Peta prediksi
![Peta prediksi AGBD](gambar/05_peta_prediksi_agbd.png)

## 6. Pembahasan
- Kinerja model berdasarkan R² dan RMSE testing: [ISI].
- Overfitting dari perbandingan training/testing: [ISI].
- Prediktor paling berpengaruh: [ISI].
- Kecenderungan under/overestimate, termasuk pada AGBD tinggi: [ISI].
- Keterbatasan data, resolusi, sampling, autokorelasi spasial, dan metode: [ISI].

## 7. Kesimpulan
[Tulis kesimpulan berdasarkan hasil aktual, bukan angka perkiraan.]

## 8. Cara Menjalankan Ulang
1. Buka notebook melalui Google Colab.
2. Autentikasi Earth Engine dan gunakan Google Cloud Project sendiri.
3. Perbarui AOI, dataset, periode, dan jalur penyimpanan.
4. Jalankan notebook dari awal hingga akhir.
5. Simpan output notebook dan lima gambar.
6. Jangan mengunggah token, kredensial, atau data privat ke repository publik.

## 9. Referensi
[Cantumkan dokumentasi resmi GEDI, MODIS, Satellite Embedding, Earth Engine, dan referensi Random Forest yang digunakan.]

---
**Penting:** materi referensi di `docs/` memakai Sulawesi Tenggara sebagai contoh, sedangkan ketentuan tugas meminta wilayah selain Sulawesi Tenggara. Ganti AOI dan validasi ulang seluruh data serta hasil sebelum dikumpulkan.
