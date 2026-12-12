> ## 1. Pendahuluan
> 
> 
> **Nama:** Ariel Khan | **NIM:** V126241001 | **Wilayah Kajian:** Kalimantan Timur
> **Tujuan:** Membangun, melatih, mengevaluasi, dan menerapkan model **Random Forest Regression** di Google Colab untuk memprediksi *Aboveground Biomass Density* (AGBD, satuan `Mg/ha`) pada kawasan hutan Kalimantan Timur, sekaligus menyimpan seluruh artefak visual dan spasial ke struktur repositori `regresirfv126241001`.

#### Code Cell 1 — Setup Pustaka, Direktori Repo & Koneksi GEE

```python
# ============================================================
# CELL 1 — Instalasi, Direktori Repo, Drive & Koneksi GEE
# ============================================================
!pip install -q --upgrade xee geemap rioxarray scikit-learn scipy matplotlib pandas numpy joblib shapely

import os
import time
import glob
import getpass
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xarray as xr
import rioxarray
import joblib
from shapely.geometry import shape
from dask.diagnostics import ProgressBar
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, root_mean_squared_error
from scipy.stats import pearsonr
from google.colab import drive
import ee
import geemap
from xee import helpers

# Variabel direktori utama repository (wajib di awal)
REPO_DIR = "/content/regresirfv126241001"
NOTEBOOK_DIR = os.path.join(REPO_DIR, "notebook")
GAMBAR_DIR = os.path.join(REPO_DIR, "gambar")
OUTPUT_DIR = os.path.join(REPO_DIR, "outputs")

for d in [REPO_DIR, NOTEBOOK_DIR, GAMBAR_DIR, OUTPUT_DIR]:
    os.makedirs(d, exist_ok=True)

# Mount Google Drive (opsional bila ingin backup file ke Drive)
if not os.path.exists("/content/drive/MyDrive"):
    drive.mount("/content/drive")

# Inisialisasi Google Earth Engine (ganti PROJECT_ID jika perlu)
PROJECT_ID = "belajar-479017"
try:
    ee.Initialize(project=PROJECT_ID, opt_url="https://earthengine-highvolume.googleapis.com")
    print("✅ GEE terhubung (High Volume)")
except Exception:
    ee.Authenticate()
    ee.Initialize(project=PROJECT_ID, opt_url="https://earthengine-highvolume.googleapis.com")
    print("✅ Autentikasi & inisialisasi GEE berhasil")

print("📁 REPO_DIR    :", REPO_DIR)
print("📁 NOTEBOOK_DIR:", NOTEBOOK_DIR)
print("📁 GAMBAR_DIR  :", GAMBAR_DIR)

```

---

### Bagian 2 — Wilayah Kajian (Kalimantan Timur)

**File yang dihasilkan & lokasi penyimpanan:**

* `gambar/01wilayahkajian.png` — Peta/visualisasi wilayah kajian Kalimantan Timur beserta area hutan/cakupan analisis, disimpan langsung ke `os.path.join(GAMBAR_DIR, "01wilayahkajian.png")`.

#### Markdown (Tempel ke Text Cell)

> ## 2. Wilayah Kajian
> 
> 
> Wilayah kajian ditetapkan pada **Provinsi Kalimantan Timur** menggunakan batas administrasi `FAO/GAUL/2015/level1` (`ADM0_NAME = 'Indonesia'`, `ADM1_NAME = 'Kalimantan Timur'`). Kalimantan Timur memiliki tutupan hutan tropis yang luas dan dinamika perubahan tutupan lahan yang relevan untuk estimasi biomassa atas permukaan tanah (AGBD).

#### Code Cell 2 — Penentuan AOI Kalimantan Timur & Visualisasi (`01wilayahkajian.png`)

```python
# ============================================================
# CELL 2 — AOI Kalimantan Timur & Visualisasi 01wilayahkajian.png
# ============================================================
aoi_gaul = ee.FeatureCollection("FAO/GAUL/2015/level1")
aoi_kaltim = (
    aoi_gaul
    .filter(ee.Filter.eq("ADM0_NAME", "Indonesia"))
    .filter(ee.Filter.eq("ADM1_NAME", "Kalimantan Timur"))
    .geometry()
)

# Mask hutan raster (MODIS MCD12Q1 kelas IGBP 1-5) — ringan untuk area luas
modis_lc = (
    ee.ImageCollection("MODIS/061/MCD12Q1")
    .filterDate("2020-01-01", "2021-01-01")
    .select("LC_Type1")
    .first()
    .clip(aoi_kaltim)
)
forest_mask = modis_lc.gte(1).And(modis_lc.lte(5)).rename("Forest")
forest_only = modis_lc.updateMask(forest_mask)

luas_km2 = aoi_kaltim.area(1).getInfo() / 1e6
print(f"📍 Luas AOI Kalimantan Timur: {luas_km2:,.2f} km²")

# Render peta statis wilayah kajian ke GAMBAR_DIR/01wilayahkajian.png
coords_list = aoi_kaltim.coordinates().getInfo()

def plot_polygons(ax, geom_coords, **kwargs):
    # Menangani Polygon maupun MultiPolygon secara aman
    def _draw_ring(ring):
        arr = np.array(ring)
        if arr.ndim == 2 and arr.shape[1] >= 2:
            ax.plot(arr[:, 0], arr[:, 1], **kwargs)
    def _walk(node):
        if isinstance(node, list) and len(node) > 0:
            if isinstance(node[0], (int, float)):
                return
            if isinstance(node[0][0], (int, float)):
                _draw_ring(node)
            else:
                for sub in node:
                    _walk(sub)
    _walk(geom_coords)

fig, ax = plt.subplots(figsize=(8, 7))
plot_polygons(ax, coords_list, color="#1b4332", linewidth=1.5)
ax.set_title("Wilayah Kajian: Provinsi Kalimantan Timur", fontsize=12, fontweight="bold")
ax.set_xlabel("Bujur (Longitude, °BT)")
ax.set_ylabel("Lintang (Latitude, °LU/°LS)")
ax.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()

out_01 = os.path.join(GAMBAR_DIR, "01wilayahkajian.png")
plt.savefig(out_01, dpi=300, bbox_inches="tight")
plt.show()

print("🖼️ Tersimpan:", out_01)
print("**Caption & Interpretasi:** Peta batas administrasi Provinsi Kalimantan Timur sebagai AOI analisis regresi AGBD kawasan hutan.")

```

---

### Bagian 3 & 4 — Pengambilan Data & Pra-Pemrosesan

**File yang dihasilkan & lokasi penyimpanan:**

* `outputs/dataset_agbd_kaltim.csv` (di dalam `os.path.join(OUTPUT_DIR, "dataset_agbd_kaltim.csv")`) — Tabel hasil ekstraksi prediktor dan target AGBD ter-mask hutan.
* `gambar/02sebaranagbd.png` (di dalam `os.path.join(GAMBAR_DIR, "02sebaranagbd.png")`) — Grafik sebaran nilai target AGBD (`Mg/ha`).

(Catatan fleksibilitas: di blok konfigurasi di bawah, kamu bisa mengganti `TARGET_IMAGE_ID`, `TARGET_BAND`, `PREDICTOR_COL_ID`, atau `GRID_SCALE` sesuai dataset tugas yang dipilih agar berbeda dari modul kelas.)

#### Markdown (Tempel ke Text Cell)

> ## 3 & 4. Pengambilan Data dan Pra-Pemrosesan
> 
> 
> Data target (AGBD dalam `Mg/ha`) dan variabel prediktor dibatasi pada area hutan (`forest_mask`), dikonversi ke `xarray` melalui `xee` dengan sistem koordinat `EPSG:4326`, lalu dirapikan menjadi `DataFrame` dengan pembersihan nilai `NaN`/tidak valid sebelum pemodelan.

#### Code Cell 3 — Pengambilan Data, Pra-Pemrosesan & Visualisasi `02sebaranagbd.png`

```python
# ============================================================
# CELL 3 — Pengambilan Data, Pra-Pemrosesan & 02sebaranagbd.png
# ============================================================
# Konfigurasi fleksibel (sesuaikan sumber target & prediktor untuk tugas)
TARGET_IMAGE_ID = "LARSE/GEDI/GEDI04_B_002"
TARGET_SRC_BAND = "MU"
TARGET_NAME = "AGBD"

PREDICTOR_COL_ID = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"
PRED_START = "2020-01-01"
PRED_END = "2021-01-01"

# Resolusi grid (derajat pada EPSG:4326); gunakan 0.02 jika area besar agar compute ringan
GRID_SCALE = 0.02
MAX_ROWS_MODEL = 80000  # Batas aman sampel agar training & tuning cepat di Colab

target_img = (
    ee.Image(TARGET_IMAGE_ID)
    .select([TARGET_SRC_BAND], [TARGET_NAME])
    .updateMask(forest_mask)
    .clip(aoi_kaltim)
)

pred_img = (
    ee.ImageCollection(PREDICTOR_COL_ID)
    .filterDate(PRED_START, PRED_END)
    .filterBounds(aoi_kaltim)
    .mosaic()
    .updateMask(forest_mask)
    .clip(aoi_kaltim)
)

stack_ds = pred_img.addBands(target_img).toFloat()

grid_params = helpers.fit_geometry(
    geometry=shape(aoi_kaltim.getInfo()),
    grid_crs="EPSG:4326",
    grid_scale=(GRID_SCALE, -GRID_SCALE),
)

ds = xr.open_dataset(stack_ds, engine="ee", **grid_params, chunks="auto")
with ProgressBar():
    ds = ds.compute()

if "time" in ds.dims:
    ds = ds.squeeze("time").drop_vars("time")

df_dataset = ds.to_dataframe().dropna(how="all")
csv_out = os.path.join(OUTPUT_DIR, "dataset_agbd_kaltim.csv")
df_dataset.to_csv(csv_out, index=True)
print("💾 Dataset tersimpan:", csv_out, "| Baris:", len(df_dataset))

# Visualisasi sebaran target AGBD -> gambar/02sebaranagbd.png
valid_agbd = df_dataset[TARGET_NAME].dropna()
valid_agbd = valid_agbd[np.isfinite(valid_agbd) & (valid_agbd >= 0)]

fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(valid_agbd, bins=40, color="#2d6a4f", edgecolor="white")
ax.set_title("Sebaran Nilai AGBD Hutan — Kalimantan Timur", fontsize=12, fontweight="bold")
ax.set_xlabel("AGBD (Mg/ha)")
ax.set_ylabel("Frekuensi Piksel")
ax.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()

out_02 = os.path.join(GAMBAR_DIR, "02sebaranagbd.png")
plt.savefig(out_02, dpi=300, bbox_inches="tight")
plt.show()

print("🖼️ Tersimpan:", out_02)
print(f"**Caption & Interpretasi:** Histogram distribusi AGBD (Mg/ha) pada piksel hutan valid di Kalimantan Timur (n={len(valid_agbd):,}, mean={valid_agbd.mean():.2f} Mg/ha).")

```

---

### Bagian 5, 6, 7 & 8 — Data Training/Testing, Random Forest, Tuning & Evaluasi

**File yang dihasilkan & lokasi penyimpanan:**

* `gambar/03scatterobsvspred.png` (di dalam `os.path.join(GAMBAR_DIR, "03scatterobsvspred.png")`) — Scatter plot observasi vs prediksi dengan garis 1:1, nilai $R^2$, dan RMSE.
* `outputs/evaluasi_rf_kaltim.csv` — Ringkasan metrik train & test ($R^2$, RMSE, Pearson $r$).

#### Markdown (Tempel ke Text Cell)

> ## 5–8. Persiapan Data Latih/Uji, Tuning, Pelatihan & Evaluasi Random Forest
> 
> 
> Data bersih (`dropna`) dibagi menjadi **70% data latih (`train`)** dan **30% data uji (`test`)** (`test_size=0.3, random_state=42`). Dilakukan *hyperparameter tuning* (`max_features` dan `n_estimators`) menggunakan 5-fold cross-validation berbasis skor $R^2$, lalu dievaluasi pada data latih dan uji menggunakan **$R^2$** dan **RMSE (`Mg/ha`)**.

#### Code Cell 4 — Split Data, Tuning, Evaluasi & Visualisasi `03scatterobsvspred.png`

```python
# ============================================================
# CELL 4 — Train/Test Split, Tuning, Evaluasi & 03scatterobsvspred.png
# ============================================================
df_clean = df_dataset.dropna().copy()
df_clean = df_clean[np.isfinite(df_clean[TARGET_NAME]) & (df_clean[TARGET_NAME] >= 0)]

if len(df_clean) > MAX_ROWS_MODEL:
    df_clean = df_clean.sample(n=MAX_ROWS_MODEL, random_state=42)

X = df_clean.drop(columns=[TARGET_NAME])
y = df_clean[TARGET_NAME]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Tuning kombinasi max_features & n_estimators (5-fold CV R²)
p_candidates = [2, 4, 6]
n_candidates = [100, 200]
best_score = -np.inf
best_params = {"max_features": 4, "n_estimators": 200}

for p in p_candidates:
    p_eff = min(p, X_train.shape[1])
    for n in n_candidates:
        rf_cv = RandomForestRegressor(
            max_features=p_eff,
            n_estimators=n,
            random_state=42,
            n_jobs=-1,
        )
        score = float(cross_val_score(rf_cv, X_train, y_train, scoring="r2", cv=5, n_jobs=-1).mean())
        print(f"Tuning max_features={p_eff}, n_estimators={n} -> CV R²={score:.4f}")
        if score > best_score:
            best_score = score
            best_params = {"max_features": p_eff, "n_estimators": n}

print("🏆 Parameter terbaik:", best_params, "| CV R²:", round(best_score, 4))

# Latih model final
regr_rf = RandomForestRegressor(
    max_features=best_params["max_features"],
    n_estimators=best_params["n_estimators"],
    oob_score=True,
    random_state=42,
    n_jobs=-1,
)
regr_rf.fit(X_train, y_train)

y_train_pred = regr_rf.predict(X_train)
y_test_pred = regr_rf.predict(X_test)

r2_train = r2_score(y_train, y_train_pred)
rmse_train = root_mean_squared_error(y_train, y_train_pred)
r2_test = r2_score(y_test, y_test_pred)
rmse_test = root_mean_squared_error(y_test, y_test_pred)
r_test, _ = pearsonr(y_test, y_test_pred)

df_eval = pd.DataFrame([
    {"Subset": "Train", "R2": round(r2_train, 4), "RMSE_Mg_ha": round(rmse_train, 2)},
    {"Subset": "Test",  "R2": round(r2_test, 4),  "RMSE_Mg_ha": round(rmse_test, 2)},
])
df_eval.to_csv(os.path.join(OUTPUT_DIR, "evaluasi_rf_kaltim.csv"), index=False)
print(df_eval.to_string(index=False))

# Visualisasi scatter observasi vs prediksi -> gambar/03scatterobsvspred.png
fig, ax = plt.subplots(figsize=(7.5, 7))
ax.scatter(y_test, y_test_pred, alpha=0.5, color="#2ecc71", edgecolor="none", s=25, label="Data Uji (Test)")
lo_v = min(float(y_test.min()), float(y_test_pred.min()))
hi_v = max(float(y_test.max()), float(y_test_pred.max()))
ax.plot([lo_v, hi_v], [lo_v, hi_v], "r--", lw=2, label=f"Garis 1:1 (R²={r2_test:.2f}, RMSE={rmse_test:.2f} Mg/ha)")
ax.set_title("Observasi vs Prediksi AGBD — Kalimantan Timur", fontsize=12, fontweight="bold")
ax.set_xlabel("Observasi AGBD (Mg/ha)")
ax.set_ylabel("Prediksi AGBD (Mg/ha)")
ax.legend(loc="upper left")
ax.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()

out_03 = os.path.join(GAMBAR_DIR, "03scatterobsvspred.png")
plt.savefig(out_03, dpi=300, bbox_inches="tight")
plt.show()

print("🖼️ Tersimpan:", out_03)
print(f"**Caption & Interpretasi:** Scatter plot AGBD observasi vs prediksi pada data uji Kalimantan Timur (R²={r2_test:.2f}, RMSE={rmse_test:.2f} Mg/ha, r={r_test:.2f}).")

```

---

### Bagian 9, 10, 11, 12 & 13 — Feature Importance, Prediksi Spasial, Simpan Model, Ekspor GeoTIFF & Kesimpulan

**File yang dihasilkan & lokasi penyimpanan:**

* `gambar/04featureimportance.png` (di dalam `os.path.join(GAMBAR_DIR, "04featureimportance.png")`) — Grafik 10 fitur prediktor paling berpengaruh (`%`).
* `gambar/05petaprediksi_agbd.png` (di dalam `os.path.join(GAMBAR_DIR, "05petaprediksi_agbd.png")`) — Peta prediksi spasial AGBD (`Mg/ha`) dengan *colorbar* dan satuan.
* `outputs/model_rf_agbd_kaltim.pkl` — Model Random Forest terlatih (`joblib`).
* `outputs/prediksi_agbd_kaltim.tif` — Raster GeoTIFF prediksi AGBD (`EPSG:4326`).

#### Markdown (Tempel ke Text Cell)

> ## 9–13. Feature Importance, Prediksi Spasial, Penyimpanan Model, Ekspor GeoTIFF & Kesimpulan
> 
> 
> Model Random Forest diterapkan secara spasial pada piksel prediktor yang valid untuk menghasilkan peta estimasi AGBD (`Mg/ha`), menyimpan model `.pkl`, mengekspor raster `.tif` berkoordinat `EPSG:4326`, serta merangkum temuan utama dan keterbatasan model.

#### Code Cell 5 — Feature Importance, Prediksi Spasial, Simpan `.pkl` & `.tif` (`04featureimportance.png` & `05petaprediksi_agbd.png`)

```python
# ============================================================
# CELL 5 — Importance, Prediksi Spasial, Simpan .pkl & .tif
# ============================================================
# 1. Feature importance -> gambar/04featureimportance.png
df_imp = pd.DataFrame({
    "Predictor": X_train.columns,
    "Importance_Pct": regr_rf.feature_importances_ * 100.0,
}).sort_values(by="Importance_Pct", ascending=False).reset_index(drop=True)

top10 = df_imp.head(10).sort_values(by="Importance_Pct", ascending=True)

fig, ax = plt.subplots(figsize=(8, 5.5))
bars = ax.barh(top10["Predictor"], top10["Importance_Pct"], color="#2b9348")
for bar in bars:
    w = bar.get_width()
    ax.text(w + 0.1, bar.get_y() + bar.get_height() / 2, f"{w:.2f}%", va="center", fontsize=9)
ax.set_title("Top 10 Feature Importance — Random Forest (Kalimantan Timur)", fontsize=12, fontweight="bold")
ax.set_xlabel("Kontribusi Relatif Fitur (%)")
ax.set_ylabel("Variabel Prediktor")
ax.grid(axis="x", linestyle="--", alpha=0.5)
plt.tight_layout()

out_04 = os.path.join(GAMBAR_DIR, "04featureimportance.png")
plt.savefig(out_04, dpi=300, bbox_inches="tight")
plt.show()
print("🖼️ Tersimpan:", out_04)
print(f"**Caption & Interpretasi:** Peringkat 10 prediktor teratas berdasarkan penurunan impuritas pada model Random Forest (tertinggi: {df_imp.iloc[0]['Predictor']} sebesar {df_imp.iloc[0]['Importance_Pct']:.2f}%).")

# 2. Spatial inference pada piksel prediktor valid
df_pred = df_dataset.drop(columns=[TARGET_NAME]).dropna().copy()
df_pred["agbd_predic"] = regr_rf.predict(df_pred)

ds_pred = df_pred[["agbd_predic"]].to_xarray().sortby("x").sortby("y")

fig, ax = plt.subplots(figsize=(8.5, 6.5))
ds_pred.agbd_predic.plot(
    ax=ax,
    x="x",
    y="y",
    cmap="YlGn",
    robust=True,
    cbar_kwargs={"label": "AGBD Prediksi (Mg/ha)"},
)
ax.set_title("Peta Prediksi AGBD Hutan — Kalimantan Timur", fontsize=12, fontweight="bold")
ax.set_xlabel("Bujur (Longitude, °BT)")
ax.set_ylabel("Lintang (Latitude, °LU/°LS)")
plt.tight_layout()

out_05 = os.path.join(GAMBAR_DIR, "05petaprediksi_agbd.png")
plt.savefig(out_05, dpi=300, bbox_inches="tight")
plt.show()
print("🖼️ Tersimpan:", out_05)
print(f"**Caption & Interpretasi:** Peta spasial estimasi AGBD (Mg/ha) di wilayah hutan Kalimantan Timur (rentang prediksi: {df_pred['agbd_predic'].min():.2f} s.d. {df_pred['agbd_predic'].max():.2f} Mg/ha).")

# 3. Simpan model (.pkl) & ekspor GeoTIFF (.tif)
model_file = os.path.join(OUTPUT_DIR, "model_rf_agbd_kaltim.pkl")
joblib.dump(regr_rf, model_file)

tif_file = os.path.join(OUTPUT_DIR, "prediksi_agbd_kaltim.tif")
ds_pred["agbd_predic"].rio.write_crs("EPSG:4326").rio.to_raster(tif_file)

print("💾 Model tersimpan:", model_file)
print("🗺️ GeoTIFF tersimpan:", tif_file)
print("\n📌 Kesimpulan Singkat: Model Random Forest berhasil memetakan estimasi AGBD hutan Kalimantan Timur; periksa perbandingan metrik latih vs uji untuk memastikan tidak terjadi overfitting berlebih sebelum finalisasi README.md.")

```

---

### Bagian 14 — GitHub Sync (`regresirfv126241001`)

**File yang dihasilkan & lokasi penyimpanan:**

* Seluruh file di dalam `REPO_DIR` (`gambar/01wilayahkajian.png` s.d. `gambar/05petaprediksi_agbd.png`, `outputs/...`, dan salinan notebook jika sudah disimpan ke `NOTEBOOK_DIR/regresi_agbd.ipynb`) di-*commit* dan di-*push* ke *branch* `main` repositori publik `regresirfv126241001` tanpa menyimpan token di dalam kode.

#### Markdown (Tempel ke Text Cell)

> ## 14. Sinkronisasi ke GitHub
> 
> 
> Jalankan cell berikut **hanya setelah seluruh analisis selesai** dan file notebook (`regresi_agbd.ipynb`) sudah disimpan ke folder `notebook/`. Token dimasukkan secara interaktif (`getpass`) dan tidak ditulis ke dalam skrip.
