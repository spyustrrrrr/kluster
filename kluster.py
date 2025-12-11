import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage

# 1. Load dan Bersihkan Data
# Membaca file CSV
df_covid = pd.read_csv('Statistik_Harian_per_Provinsi_COVID19_Indonesia_Rev.csv')

# Menghapus baris yang tidak memiliki nama Provinsi
df_clean = df_covid.dropna(subset=['Provinsi'])

# Konversi kolom Tanggal ke tipe datetime
df_clean['Tanggal'] = pd.to_datetime(df_clean['Tanggal'])

# Mengambil data tanggal terakhir agar analisis dilakukan pada status terkini
latest_date = df_clean['Tanggal'].max()
df_latest = df_clean[df_clean['Tanggal'] == latest_date].copy()

print(f"Data per Tanggal: {latest_date}")
print(f"Jumlah Provinsi: {len(df_latest)}")

# 2. Seleksi Fitur dan Scaling
features = [
    'Kasus_Terkonfirmasi_Akumulatif',
    'Kasus_Sembuh_Akumulatif',
    'Kasus_Meninggal_Akumulatif',
    'Kasus_Aktif_Akumulatif'
]
X = df_latest[features]

# Standarisasi data (Scaling) agar rentang nilai antar fitur seimbang
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. K-Means Clustering
# Mencari k optimal dengan Elbow Method
inertia = []
K_range = range(1, 11)
for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

# Plot Elbow Method
plt.figure(figsize=(10, 6))
plt.plot(K_range, inertia, marker='o')
plt.title('Elbow Method untuk Menentukan k Optimal')
plt.xlabel('Jumlah Klaster (k)')
plt.ylabel('Inersia')
plt.grid(True)
plt.show()

# Kita pilih k=3 (misal: Rendah, Sedang, Tinggi)
k_optimal = 3
kmeans = KMeans(n_clusters=k_optimal, random_state=42, n_init=10)
df_latest['KMeans_Cluster'] = kmeans.fit_predict(X_scaled)

# Visualisasi Scatter Plot K-Means
plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=df_latest,
    x='Kasus_Terkonfirmasi_Akumulatif',
    y='Kasus_Meninggal_Akumulatif',
    hue='KMeans_Cluster',
    palette='viridis',
    s=100
)
plt.title(f'K-Means Clustering (k={k_optimal})')
plt.xlabel('Kasus Terkonfirmasi Akumulatif')
plt.ylabel('Kasus Meninggal Akumulatif')
plt.legend(title='Cluster')
plt.show()

# 4. Hierarchical Agglomerative Clustering (AHC)
# Plot Dendrogram
plt.figure(figsize=(12, 7))
linked = linkage(X_scaled, method='ward')
dendrogram(
    linked,
    orientation='top',
    labels=df_latest['Provinsi'].values,
    distance_sort='descending',
    show_leaf_counts=True
)
plt.title('Dendrogram Hierarchical Clustering')
plt.xlabel('Provinsi')
plt.ylabel('Euclidean Distance')
plt.xticks(rotation=90)
plt.tight_layout()
plt.show()

# Fitting AHC dengan jumlah klaster yang sama (k=3)
ahc = AgglomerativeClustering(n_clusters=k_optimal, linkage='ward')
df_latest['AHC_Cluster'] = ahc.fit_predict(X_scaled)

# Visualisasi Scatter Plot AHC
plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=df_latest,
    x='Kasus_Terkonfirmasi_Akumulatif',
    y='Kasus_Meninggal_Akumulatif',
    hue='AHC_Cluster',
    palette='deep',
    s=100
)
plt.title(f'Hierarchical Clustering (k={k_optimal})')
plt.xlabel('Kasus Terkonfirmasi Akumulatif')
plt.ylabel('Kasus Meninggal Akumulatif')
plt.legend(title='Cluster')
plt.show()

# 5. Menyimpan Hasil
output_filename = 'Clustered_Covid_Data.csv'
df_latest[['Provinsi', 'Kasus_Terkonfirmasi_Akumulatif', 'KMeans_Cluster', 'AHC_Cluster']].to_csv(output_filename, index=False)
print(f"Hasil klastering disimpan ke {output_filename}")