# Regresi Aboveground Biomass Density (AGBD) Menggunakan Random Forest — Kalimantan Timur

## 1. Judul dan Identitas
* **Judul:** Regresi Aboveground Biomass Density (AGBD) Menggunakan Random Forest pada Kawasan Hutan Kalimantan Timur
* **Nama:** Ariel Khan
* **NIM:** V126241001
* **Mata Kuliah:** Pemrograman Geospatial
* **Tanggal:** 12 Desember 2026

## 2. Tautan Penting
* **Google Colab Notebook:** `[Isi Link Google Colab — set akses Anyone with the link: Viewer]`
* **File Notebook di Repository:** `notebook/regresi_agbd.ipynb`
* **Repository GitHub:** `https://github.com/arielkhanstudy-hub/regresi_rf_v126241001`

## 3. Latar Belakang
Estimasi *Aboveground Biomass Density* (AGBD, satuan `Mg/ha`) merupakan indikator kunci untuk memantau stok karbon hutan, dinamika ekosistem, serta potensi emisi atau serapan karbon akibat perubahan tutupan lahan. **Provinsi Kalimantan Timur** dipilih sebagai wilayah kajian karena memiliki bentang kawasan hutan tropis yang luas dengan variasi kondisi tutupan lahan dan dinamika ruang yang relevan untuk pemodelan biomassa berbasis data geospasial.

## 4. Tujuan
1. Membangun dan melatih model **Random Forest Regression** di Google Colab untuk mengestimasi nilai kontinu AGBD (`Mg/ha`) pada kawasan hutan Kalimantan Timur.
2. Melakukan *hyperparameter tuning* dan mengevaluasi performa model menggunakan metrik **$R^2$** dan **RMSE (`Mg/ha`)** pada data latih (`train`) dan uji (`test`).
3. Menyajikan peta prediksi spasial AGBD, visualisasi evaluasi, serta dokumentasi lengkap di repository GitHub (sementara artefak berukuran besar di atas batas 100 MB GitHub dicadangkan di Google Drive agar repository tetap ringan dan dapat diakses dengan lancar).

## 5. Wilayah Kajian
Wilayah kajian mencakup batas administrasi **Provinsi Kalimantan Timur** (`FAO/GAUL/2015/level1`), dengan fokus pemodelan pada piksel yang berada di dalam area hutan berdasarkan *forest mask*.

![Wilayah Kajian Provinsi Kalimantan Timur](gambar/01wilayahkajian.png)
*Gambar 1. Peta wilayah kajian Provinsi Kalimantan Timur yang digunakan dalam pemodelan regresi AGBD.*

## 6. Data
* **Data Target AGBD:** Variabel `AGBD` (`Mg/ha`) yang diekstraksi ke area hutan Kalimantan Timur *(lengkapi nama dataset resmi, periode waktu, dan resolusi spasial sesuai konfigurasi notebook)*.
* **Daftar Variabel Prediktor:** Fitur numerik spasial pada grid analisis (`y`, `x`, `A00`, `A01`, `A02`, `A03`, `A04`, `A05`, `A06`, `A07`, `A08`, `A09`, `A10`, `A11`, `A12`, `A13`, `A14`, `A15`, `A16`, `A17`, `A18`, `A19`, `A20`, `A21`, `A22`, `A23`, `A24`, `A25`, `A26`, `A27`, `A28`, `A29`, `A30`, `A31`, `A32`, `A33`, `A34`, `A35`, `A36`, `A37`, `A38`, `A39`, `A40`, `A41`, `A42`, `A43`, `A44`, `A45`, `A46`, `A47`, `A48`, `A49`, `A50`, `A51`, `A52`, `A53`, `A54`, `A55`, `A56`, `A57`, `A58`, `A59`, `A60`, `A61`, `A62`, `A63`) *(lengkapi sumber dataset, resolusi, dan alasan ilmiah pemilihan tiap prediktor sesuai notebook)*.
* **Pra-pemrosesan:** Penerapan *forest mask*, penyelarasan grid/koordinat ke `xarray` (`EPSG:4326`), pembersihan nilai `NaN`/`inf` serta nilai target negatif/tidak valid, dan pembagian fitur numerik sebelum pelatihan model.

## 7. Metode
* **Skema Pembagian Data:** Dataset bersih dibagi menjadi **70% data latih (`train`)** dan **30% data uji (`test`)** menggunakan `train_test_split(..., test_size=0.3, random_state=42)`.
* **Parameter Random Forest & Tuning:** Menggunakan `RandomForestRegressor` dengan pencarian kombinasi `max_features` dan `n_estimators` melalui *cross-validation* berbasis skor $R^2$ (terpilih: `max_features=6`, `n_estimators=200`).
* **Metrik Evaluasi:**
  * **$R^2$ (Coefficient of Determination):** Mengukur proporsi variabilitas AGBD yang mampu dijelaskan oleh model.
  * **RMSE (`Mg/ha`):** Mengukur akar rata-rata kuadrat galat prediksi dalam satuan yang sama dengan AGBD (`Mg/ha`) sehingga mudah diinterpretasikan secara fisik.

## 8. Hasil

### Sebaran Data Target AGBD
![Sebaran Nilai AGBD Kalimantan Timur](gambar/02sebaranagbd.png)
*Gambar 2. Distribusi/sebaran nilai AGBD (`Mg/ha`) pada piksel hutan valid di Provinsi Kalimantan Timur.*

### Tabel Metrik Evaluasi Model
| Subset | $R^2$ | RMSE (`Mg/ha`) |
| :--- | :---: | :---: |
| Data Latih (`Train`) | 0.9651 | 23.51 |
| Data Uji (`Test`) | 0.7451 | 64.01 |

### Scatter Plot Observasi vs Prediksi dan Feature Importance
![Scatter Plot Observasi vs Prediksi AGBD](gambar/03scatterobsvspred.png)
*Gambar 3. Scatter plot observasi vs prediksi AGBD pada data uji Kalimantan Timur beserta garis 1:1, nilai $R^2$, dan RMSE (`Mg/ha`).*

![Top 10 Feature Importance](gambar/04featureimportance.png)
*Gambar 4. Peringkat 10 variabel prediktor teratas berdasarkan kontribusi penurunan impuritas pada model Random Forest.*

### Peta Prediksi Spasial AGBD
![Peta Prediksi AGBD Kalimantan Timur](gambar/05petaprediksi_agbd.png)
*Gambar 5. Peta prediksi spasial AGBD (`Mg/ha`) pada kawasan hutan Kalimantan Timur (rentang prediksi: 15.21 s.d. 717.84 Mg/ha), lengkap dengan legenda dan satuan.*

## 9. Pembahasan
* **Indikasi Overfitting:** Perbandingan metrik antara `Train` (`R² = 0.9651`, `RMSE = 23.51 Mg/ha`) dan `Test` (`R² = 0.7451`, `RMSE = 64.01 Mg/ha`) menunjukkan tingkat generalisasi model pada data baru. Selisih performa antara latih dan uji mengindikasikan kecenderungan *overfitting* apabila pohon keputusan tumbuh cukup dalam terhadap pola spesifik data latih.
* **Prediktor Paling Berpengaruh:** Prediktor dengan kontribusi tertinggi adalah **A03** (7.11%), yang berperan penting dalam membedakan variasi struktur kanopi, respons spektral/fitur spasial, dan tingkat kerapatan vegetasi di wilayah kajian.
* **Underestimate / Overestimate pada Biomassa Tinggi:** Karena Random Forest melakukan perataan (*averaging*) atas prediksi banyak pohon keputusan, nilai ekstrem cenderung ditarik ke arah rata-rata—berpotensi *underestimate* pada area berbiomassa sangat tinggi (terkait saturasi sinyal pada kanopi rapat) dan *overestimate* pada area berbiomassa sangat rendah.
* **Keterbatasan Data & Saran Perbaikan:** Ketelitian spasial dipengaruhi oleh resolusi grid, akurasi *mask* hutan, serta ketidakpastian data referensi AGBD. Ke depan, integrasi prediktor optik/SAR/topografi yang lebih kaya, penyesuaian kedalaman/regularisasi pohon (`min_samples_leaf`, `max_depth`), serta validasi lapangan yang lebih luas dapat membantu menekan bias.

## 10. Kesimpulan
Model regresi Random Forest berhasil dibangun, dievaluasi, dan digunakan untuk memetakan estimasi AGBD (`Mg/ha`) pada kawasan hutan Kalimantan Timur. Seluruh visualisasi utama (`01wilayahkajian.png` s.d. `05petaprediksi_agbd.png`), metrik evaluasi, serta dokumentasi telah disusun ke dalam repository GitHub.

## 11. Cara Menjalankan Ulang
1. Buka tautan Google Colab pada bagian **Tautan Penting** dan pastikan akses Google Earth Engine serta Google Drive aktif (autentikasi `ee.Authenticate()` / `ee.Initialize()` dengan *project* GEE yang valid).
2. Jalankan seluruh sel secara berurutan (*Runtime → Run all*) untuk memuat ulang data, melatih model, menghasilkan grafik di `gambar/`, dan menyimpan file keluaran.
3. Untuk memperbarui repository, simpan notebook ke `notebook/regresi_agbd.ipynb` (lengkap dengan *output* sel) dan jalankan sinkronisasi Git tanpa menyertakan token pribadi di dalam kode.

## 12. Referensi
* Google Earth Engine Documentation: https://developers.google.com/earth-engine
* Scikit-learn `RandomForestRegressor`: https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html
* Xarray & rioxarray Documentation: https://docs.xarray.dev/ | https://corteva.github.io/rioxarray/stable/
