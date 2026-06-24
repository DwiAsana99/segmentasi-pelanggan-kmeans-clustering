# Segmentasi Pelanggan E-Commerce dengan K-Means Clustering

**Seri Praktik Data Science — B3 | Menata Data Lab**

Proyek ini mengimplementasikan pipeline data science **end-to-end** untuk mengelompokkan pelanggan e-commerce ke dalam segmen bermakna menggunakan **K-Means Clustering** dan analisis **RFM (Recency, Frequency, Monetary)**.

> Notebook ini merupakan pendamping dari ebook **"Segmentasi Pelanggan E-Commerce dengan K-Means Clustering"**. Dapatkan ebook lengkap di **[lynk.id/menatadata](https://lynk.id/menatadata)**.

---

## Hasil Segmentasi

| Segmen | Jumlah | Recency (hari) | Frequency | Monetary (£) | Strategi |
|--------|--------|----------------|-----------|---------------|----------|
| **VIP** | 13 (0.3%) | 6.6 | 82.5 | £127,188 | Retensi & Advokasi |
| **Loyal** | 204 (4.7%) | 15.0 | 22.3 | £12,690 | Upgrade ke VIP |
| **At-Risk** | 3,060 (70.5%) | 43.4 | 3.7 | £1,352 | Win-Back Campaign |
| **Baru** | 1,061 (24.5%) | 248.2 | 1.6 | £476 | Re-engagement Selektif |

---

## Struktur Proyek

```
segmentasi-pelanggan-kmeans-clustering/
├── Segmentasi_Pelanggan_KMeans_Clustering.ipynb   # Notebook utama
├── requirements.txt                                # Dependencies
├── README.md
└── B3_Segmentasi_Pelanggan_KMeans.pdf             # Ebook (tidak termasuk di repo)
```

**File yang dihasilkan setelah menjalankan notebook:**

```
├── Online Retail.xlsx          # Dataset (diunduh dari UCI)
├── customer_segments.csv       # Hasil segmentasi per pelanggan
├── kmeans_model.pkl            # Model K-Means yang sudah dilatih
├── scaler_rfm.pkl              # StandardScaler untuk transformasi data baru
└── segment_mapping.pkl         # Mapping cluster -> nama segmen
```

---

## Cara Menjalankan

### 1. Clone Repository

```bash
git clone https://github.com/DwiAsana99/segmentasi-pelanggan-kmeans-clustering.git
cd segmentasi-pelanggan-kmeans-clustering
```

### 2. Buat Virtual Environment & Install Dependencies

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Download Dataset

Download **Online Retail Dataset** dari [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/352/online+retail), ekstrak file `Online Retail.xlsx` ke root folder proyek.

Atau jalankan di Python:

```python
import urllib.request, zipfile
urllib.request.urlretrieve(
    'https://archive.ics.uci.edu/static/public/352/online+retail.zip',
    'online_retail.zip'
)
with zipfile.ZipFile('online_retail.zip', 'r') as z:
    z.extractall('.')
```

### 4. Jalankan Notebook

```bash
jupyter notebook Segmentasi_Pelanggan_KMeans_Clustering.ipynb
```

Atau buka langsung di **Google Colab**.

---

## Pipeline Lengkap

Notebook mencakup **10 tahap** pipeline data science dari awal hingga deployment:

### 1. Data Collection
- Membaca dataset **Online Retail** dari UCI (541.909 transaksi, 38 negara, periode Des 2010–Des 2011)
- Format: Excel `.xlsx` dibaca dengan `pandas.read_excel()`

### 2. Exploratory Data Analysis (EDA)
- Analisis missing values (~25% baris tanpa `CustomerID`)
- Distribusi revenue per negara (UK dominan ~82%)
- Tren revenue bulanan (lonjakan Nov-Des → musim liburan)
- Identifikasi anomali: transaksi retur, harga nol, duplikasi

### 3. Data Cleaning
```python
df = df.dropna(subset=['CustomerID'])   # Hapus tanpa ID
df = df[df['Quantity'] > 0]             # Hapus retur
df = df[df['UnitPrice'] > 0]           # Hapus harga nol
df = df.drop_duplicates()               # Hapus duplikat
df['Revenue'] = df['Quantity'] * df['UnitPrice']
```
Dari 541.909 → **392.692 baris bersih** dengan **4.338 pelanggan unik**.

### 4. Feature Engineering RFM
Mengubah ratusan ribu baris transaksi menjadi **satu baris per pelanggan** dengan tiga fitur:

| Fitur | Kalkulasi | Arti |
|-------|-----------|------|
| **Recency** | Hari sejak pembelian terakhir | Semakin kecil = semakin aktif |
| **Frequency** | Jumlah invoice unik | Semakin besar = semakin loyal |
| **Monetary** | Total revenue | Semakin besar = semakin bernilai |

```python
snapshot = datetime(2011, 12, 10)
rfm = df.groupby('CustomerID').agg(
    Recency   = ('InvoiceDate', lambda x: (snapshot - x.max()).days),
    Frequency = ('InvoiceNo',   'nunique'),
    Monetary  = ('Revenue',     'sum')
).reset_index()
```

### 5. Feature Scaling
Normalisasi dengan `StandardScaler` agar ketiga fitur berkontribusi seimbang dalam perhitungan jarak K-Means (mean=0, std=1).

```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(rfm[['Recency', 'Frequency', 'Monetary']])
```

### 6. Menentukan K Optimal
Dua metode pelengkap:

- **Elbow Method** — menjalankan K-Means untuk K=2..10, plot inertia (WCSS). Titik siku terlihat jelas di **K=4**.
- **Silhouette Score** — mengukur kualitas pemisahan klaster. K=4 menghasilkan skor lokal optimal (**0.6164**).

### 7. Modeling K-Means
```python
km_final = KMeans(
    n_clusters=4,
    init='k-means++',   # Inisialisasi cerdas
    n_init=10,           # 10x run, ambil terbaik
    max_iter=300,
    random_state=42
)
rfm['Cluster'] = km_final.fit_predict(X_scaled)
```

### 8. Labelling & Profiling
Penamaan segmen **otomatis** berdasarkan skor gabungan RFM (bukan hardcoded), sehingga adaptif terhadap dataset berbeda:

```python
prof['Score'] = (
    -prof['Recency']   / prof['Recency'].max()
  + prof['Frequency'] / prof['Frequency'].max()
  + prof['Monetary']  / prof['Monetary'].max()
)
# Ranking: skor tertinggi → VIP, terendah → Baru
```

### 9. Visualisasi
Notebook menghasilkan **7 visualisasi**:

| Visualisasi | Insight |
|-------------|---------|
| Revenue per Negara | UK mendominasi ~82% transaksi |
| Tren Revenue Bulanan | Lonjakan Nov-Des (musim liburan) |
| PCA 2D | Pemisahan klaster yang jelas |
| 3D Scatter (RFM) | Posisi setiap segmen di ruang RFM |
| Radar Chart | Profil kekuatan/kelemahan per segmen |
| Box Plot RFM | Distribusi dan outlier per segmen |
| Bar Chart Komposisi | Jumlah vs nilai per segmen (Prinsip Pareto) |

### 10. Deployment — Prediksi Data Baru
Model dan scaler disimpan dengan `joblib` untuk digunakan tanpa training ulang:

```python
# Simpan
joblib.dump(km_final, 'kmeans_model.pkl')
joblib.dump(scaler, 'scaler_rfm.pkl')
joblib.dump(seg_map, 'segment_mapping.pkl')

# Load & prediksi pelanggan baru
loaded_model   = joblib.load('kmeans_model.pkl')
loaded_scaler  = joblib.load('scaler_rfm.pkl')
loaded_seg_map = joblib.load('segment_mapping.pkl')

# Prediksi individual
rfm_input  = np.array([[5, 35, 100000]])           # [Recency, Frequency, Monetary]
rfm_scaled = loaded_scaler.transform(rfm_input)     # transform saja, bukan fit_transform
cluster    = loaded_model.predict(rfm_scaled)[0]
segment    = loaded_seg_map[cluster]                 # → 'VIP'
```

Notebook juga menyediakan:
- Fungsi `predict_segment()` untuk prediksi individual
- Fungsi `predict_segment_batch()` untuk prediksi batch dari DataFrame
- Simulasi pipeline produksi: transaksi mentah → hitung RFM → prediksi segmen
- Blok input interaktif (uncomment untuk input manual)

---

## Tech Stack

| Library | Versi | Fungsi |
|---------|-------|--------|
| pandas | ≥1.5.0 | Manipulasi data & RFM |
| numpy | ≥1.23.0 | Operasi numerik |
| scikit-learn | ≥1.2.0 | KMeans, StandardScaler, PCA, Silhouette |
| matplotlib | ≥3.6.0 | Visualisasi (2D, 3D, radar) |
| seaborn | ≥0.12.0 | Styling visualisasi |
| openpyxl | ≥3.0.0 | Baca file Excel (.xlsx) |
| joblib | ≥1.2.0 | Serialisasi model |

---

## Dataset

**Online Retail Dataset** — UCI Machine Learning Repository

- **Sumber:** [archive.ics.uci.edu/dataset/352/online+retail](https://archive.ics.uci.edu/dataset/352/online+retail)
- **Kontributor:** Daqing Chen, Sai Liang Sain, Kun Guo (2012)
- **Ukuran:** 541.909 transaksi, 8 kolom
- **Periode:** Desember 2010 – Desember 2011
- **Negara:** 38 negara (dominan UK)

---

## Referensi

1. MacQueen, J. B. (1967). *Some methods for classification and analysis of multivariate observations.*
2. Chen, D., Sain, S. L., & Guo, K. (2012). *Data mining for the online retail industry.* Journal of Database Marketing & Customer Strategy Management.
3. Arthur, D., & Vassilvitskii, S. (2007). *k-means++: The advantages of careful seeding.* SODA.
4. Rousseeuw, P. J. (1987). *Silhouettes: A graphical aid to cluster validation.* Journal of Computational and Applied Mathematics.
5. Bauer, C. L. (1988). *A direct mail customer purchase model.* Journal of Direct Marketing.
6. Pedregosa, F., et al. (2011). *Scikit-learn: Machine learning in Python.* JMLR.

---

## Ebook & Koleksi Lengkap

Notebook ini adalah pendamping dari ebook **"Segmentasi Pelanggan E-Commerce dengan K-Means Clustering"** — Seri Praktik Data Science B3.

Ebook membahas secara mendalam:
- Teori K-Means (formula, ilustrasi visual, perbandingan algoritma)
- Konsep segmentasi pelanggan dan studi kasus industri
- Strategi pemasaran detail per segmen (taktik, channel, alokasi budget)
- Latihan mandiri (5 soal)

### Dapatkan Ebook & Koleksi Lengkap

**[https://lynk.id/menatadata](https://lynk.id/menatadata)**

### Ikuti Kami

| Platform | Akun |
|----------|------|
| Instagram | [@menatadata.lab](https://instagram.com/menatadata.lab) |
| TikTok | [@menata.data](https://tiktok.com/@menata.data) |
| Lynk.id | [lynk.id/menatadata](https://lynk.id/menatadata) |

---

*© 2026 Menata Data Lab — Boost Your Insight*
