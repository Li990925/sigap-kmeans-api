"""
=====================================================================
MODUL: kmeans_clustering.py
PROYEK: SIGAP BANGGAI - Sistem Informasi Geografis Pemetaan SMP Banggai
DESKRIPSI: Logika inti K-Means Clustering Manual (murni NumPy)
           dengan skema database `db_sigap` tabel `sekolah`.
=====================================================================
"""

import sys
import json
import warnings
import pandas as pd
import numpy as np

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# BAGIAN 1: PRA-PROSES DATA & NORMALISASI
# ---------------------------------------------------------------------------

def praproses(df):
    """Memvalidasi kolom data mentah untuk K-Means."""
    kolom_wajib = [
        "nama", "kecamatan", "lat", "lng",
        "ruang_kelas", "ruang_perpustakaan", "ruang_laboratorium",
        "rombel", "ptk", "peserta_didik"
    ]
    kolom_hilang = [c for c in kolom_wajib if c not in df.columns]
    if kolom_hilang:
        raise ValueError("Kolom tidak ditemukan: " + str(kolom_hilang))

    kolom_numerik = [
        "ruang_kelas", "ruang_perpustakaan", "ruang_laboratorium",
        "rombel", "ptk", "peserta_didik"
    ]
    for col in kolom_numerik:
        df[col] = df[col].fillna(0).astype(float)

    # Backup ke nama kolom lama untuk kompatibilitas frontend
    df["jml_ruang_kelas"] = df["ruang_kelas"]
    df["jml_perpustakaan"] = df["ruang_perpustakaan"]
    df["jml_lab"] = df["ruang_laboratorium"]
    df["jml_rombel"] = df["rombel"]
    df["total_guru"] = df["ptk"]
    df["jml_siswa"] = df["peserta_didik"]
    return df


def manual_min_max_scale(series):
    """Implementasi manual Min-Max Scaler ke rentang 0 - 1."""
    s_min = series.min()
    s_max = series.max()
    if s_max == s_min:
        return series * 0.0
    return (series - s_min) / (s_max - s_min)


def persiapkan_data(df):
    """
    Menyiapkan data sekolah dengan menghitung variabel X dan Y
    menggunakan formula Hybrid:
    - X (Infrastruktur) = (ruang_kelas / rombel) + bobot_lab + bobot_perpus
      * Skor gabungan: rasio kelas/rombel DITAMBAH kontribusi lab dan perpus
      * Bobot lab    = 0.5 (laboratorium dianggap penting, setengah dari rata2 rasio kelas)
      * Bobot perpus = 0.3 (perpustakaan sebagai pelengkap)
      * Sekolah dengan lab & perpus lengkap mendapat X lebih tinggi → masuk Klaster Lengkap
    - Y (SDM) = Peserta Didik / PTK (rasio siswa per guru)
    Kemudian normalisasi ke rentang 0-1.
    """
    df = praproses(df)
    
    # Bobot kontribusi fasilitas pendukung terhadap skor infrastruktur
    BOBOT_LAB    = 0.5   # Laboratorium IPA/Komputer
    BOBOT_PERPUS = 0.3   # Perpustakaan
    
    # Hitung rasio kelas/rombel (komponen utama infrastruktur)
    df["rasio_kelas"] = df.apply(
        lambda r: r["ruang_kelas"] / r["rombel"] if r["rombel"] > 0 else 0.0, axis=1
    )
    
    # Skor biner fasilitas (1 jika ada, 0 jika tidak ada)
    df["skor_lab"]    = (df["ruang_laboratorium"] > 0).astype(float) * BOBOT_LAB
    df["skor_perpus"] = (df["ruang_perpustakaan"] > 0).astype(float) * BOBOT_PERPUS
    
    # X = Skor Infrastruktur Gabungan (kelas/rombel + lab + perpus)
    df["X_raw"] = df["rasio_kelas"] + df["skor_lab"] + df["skor_perpus"]
    
    # Y = Rasio SDM (peserta_didik / ptk) — semakin kecil semakin baik
    df["Y_raw"] = df.apply(
        lambda r: r["peserta_didik"] / r["ptk"] if r["ptk"] > 0 else 99.0, axis=1
    )
    
    # Normalisasi manual ke rentang 0 - 1
    df["X"] = manual_min_max_scale(df["X_raw"])
    df["Y"] = manual_min_max_scale(df["Y_raw"])
    
    df["rasio_mentah"] = df.apply(lambda r: r["peserta_didik"] / r["ptk"] if r["ptk"] > 0 else 0.0, axis=1)
    return df

# ---------------------------------------------------------------------------
# BAGIAN 2: K-MEANS CORE (MANUAL NUMPY ONLY)
# ---------------------------------------------------------------------------

def manual_kmeans(X_matrix, k, max_iter=100, seed=42):
    """
    Algoritma K-Means secara manual menggunakan NumPy.
    Returns: (centroids, labels, history)
    """
    np.random.seed(seed)
    n_samples, n_features = X_matrix.shape
    
    # Inisialisasi centroid awal dengan k-means++ manual
    centroids = np.zeros((k, n_features))
    
    # Centroid pertama dipilih secara acak
    first_idx = np.random.choice(n_samples)
    centroids[0] = X_matrix[first_idx]
    
    for c_idx in range(1, k):
        # Hitung kuadrat jarak terkecil dari setiap titik ke centroid yang sudah ada
        distances = np.zeros(n_samples)
        for i in range(n_samples):
            point = X_matrix[i]
            distances[i] = np.min([np.sum((point - centroids[j]) ** 2) for j in range(c_idx)])
        
        # Pilih titik berikutnya dengan probabilitas sebanding dengan jarak kuadrat
        sum_dist = np.sum(distances)
        if sum_dist == 0:
            probs = np.ones(n_samples) / n_samples
        else:
            probs = distances / sum_dist
            
        next_idx = np.random.choice(n_samples, p=probs)
        centroids[c_idx] = X_matrix[next_idx]
        
    history = []
    labels = np.zeros(n_samples, dtype=int)
    
    for i in range(max_iter):
        # 1. Hitung jarak Euclidean ke setiap centroid
        # X_matrix: (n_samples, n_features)
        # centroids: (k, n_features)
        distances = np.sqrt(np.sum((X_matrix[:, np.newaxis, :] - centroids[np.newaxis, :, :]) ** 2, axis=2))
        
        # 2. Penugasan Klaster
        labels = np.argmin(distances, axis=1)
        
        # Hitung inertia (SSE) untuk iterasi ini
        sse = float(np.sum((X_matrix - centroids[labels]) ** 2))
        
        # Simpan state iterasi sebelum centroid diupdate
        step_centroid = [{"klaster": int(c_idx + 1), "X": float(centroids[c_idx, 0]), "Y": float(centroids[c_idx, 1])} for c_idx in range(k)]
        step_penugasan = [int(l) for l in labels]
        
        # Matriks jarak
        jarak_matrix = [[round(float(distances[j, c_idx]), 4) for c_idx in range(k)] for j in range(n_samples)]
        
        step_data = {
            "iterasi": i,
            "centroid": step_centroid,
            "penugasan": step_penugasan,
            "inertia": sse,
            "konvergen": False,
            "jarak": jarak_matrix,
            "perpindahan": 0 if i == 0 else int(np.sum(labels != history[-1]["penugasan"]))
        }
        history.append(step_data)
        
        # 3. Pembaruan Centroid
        new_centroids = np.copy(centroids)
        for c_idx in range(k):
            members = X_matrix[labels == c_idx]
            if len(members) > 0:
                new_centroids[c_idx] = np.mean(members, axis=0)
                
        # Periksa kondisi konvergen
        if np.allclose(centroids, new_centroids, atol=1e-6):
            history[-1]["konvergen"] = True
            centroids = new_centroids
            break
            
        centroids = new_centroids
        
    return centroids, labels, history

# ---------------------------------------------------------------------------
# BAGIAN 3: SILHOUETTE COEFFICIENT (MANUAL NUMPY ONLY)
# ---------------------------------------------------------------------------

def manual_silhouette_score(X_matrix, labels):
    """
    Menghitung skor Silhouette Coefficient secara manual menggunakan NumPy.
    """
    n_samples = X_matrix.shape[0]
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels)
    
    if n_clusters < 2:
        return 0.0
        
    s_scores = np.zeros(n_samples)
    dist_matrix = np.sqrt(np.sum((X_matrix[:, np.newaxis, :] - X_matrix[np.newaxis, :, :]) ** 2, axis=2))
    
    for i in range(n_samples):
        my_label = labels[i]
        
        # a(i)
        same_cluster_mask = (labels == my_label)
        same_cluster_mask[i] = False
        same_cluster_points = dist_matrix[i, same_cluster_mask]
        
        if len(same_cluster_points) > 0:
            a_i = np.mean(same_cluster_points)
        else:
            a_i = 0.0
            
        # b(i)
        b_i = float('inf')
        for other_label in unique_labels:
            if other_label == my_label:
                continue
            other_cluster_mask = (labels == other_label)
            other_cluster_points = dist_matrix[i, other_cluster_mask]
            
            if len(other_cluster_points) > 0:
                mean_dist = np.mean(other_cluster_points)
                if mean_dist < b_i:
                    b_i = mean_dist
                    
        max_ab = max(a_i, b_i)
        if max_ab > 0:
            s_scores[i] = (b_i - a_i) / max_ab
        else:
            s_scores[i] = 0.0
            
    return float(np.mean(s_scores))

# ---------------------------------------------------------------------------
# BAGIAN 4: METODE ELBOW (MANUAL)
# ---------------------------------------------------------------------------

def hitung_elbow(df, k_max=10):
    """
    Hitung SSE untuk k=1..k_max.
    Deteksi Elbow otomatis via second-order difference.
    Returns: dict { k_values, sse, k_optimal }
    """
    xy        = df[["X", "Y"]].values
    n_samples = xy.shape[0]
    k_max     = min(k_max, n_samples)
    daftar_k  = list(range(1, k_max + 1))
    daftar_sse = []

    for ki in daftar_k:
        centroids, labels, history = manual_kmeans(xy, k=ki, max_iter=50, seed=42)
        daftar_sse.append(history[-1]["inertia"])

    delta1    = [daftar_sse[i-1] - daftar_sse[i] for i in range(1, len(daftar_sse))]
    delta2    = [delta1[i-1] - delta1[i]           for i in range(1, len(delta1))]
    k_optimal = (delta2.index(max(delta2)) + 2) if delta2 else 3

    return {"k_values": daftar_k, "sse": daftar_sse, "k_optimal": k_optimal}

# ---------------------------------------------------------------------------
# BAGIAN 5: HELPER CONVERSION
# ---------------------------------------------------------------------------

def _to_native(val):
    """Konversi numpy scalar ke Python native int/float agar bisa di-JSON."""
    if hasattr(val, "item"):
        val = val.item()
    if type(val) is float:
        val = round(val, 4)
    return val

# ---------------------------------------------------------------------------
# BAGIAN 6: PIPELINE UTAMA
# ---------------------------------------------------------------------------

def proses_clustering(df_input, k=None, k_max=10):
    """
    Orkestrasi lengkap: praproses -> elbow -> kmeans -> silhouette -> output JSON.
    k=None  -> k ditentukan otomatis via Elbow.
    k=int   -> paksa jumlah klaster.
    """
    df         = persiapkan_data(df_input.copy())
    n_samples  = len(df)
    data_elbow = hitung_elbow(df, k_max=k_max)
    k_final    = k if (k is not None and k >= 2) else data_elbow["k_optimal"]
    k_final    = min(k_final, n_samples)
    
    # Jalankan K-Means Manual
    xy = df[["X", "Y"]].values
    centroids, labels, history = manual_kmeans(xy, k=k_final, max_iter=100, seed=42)
    
    # Hitung Silhouette Score
    silhouette_val = manual_silhouette_score(xy, labels)
    
    # 1. Ranking Centroid untuk Infrastruktur (X descending)
    infra_scores = centroids[:, 0]
    infra_sorted_indices = np.argsort(infra_scores)[::-1]  # descending
    infra_mapping = {old_idx: new_idx for new_idx, old_idx in enumerate(infra_sorted_indices)}
    
    # 2. Ranking Centroid untuk SDM (Y ascending)
    sdm_scores = centroids[:, 1]
    sdm_sorted_indices = np.argsort(sdm_scores)  # ascending
    sdm_mapping = {old_idx: new_idx for new_idx, old_idx in enumerate(sdm_sorted_indices)}
    
    # Simpan hasil pemetaan ke dataframe
    df["klaster_id"] = np.array([infra_mapping[l] for l in labels])
    df["cluster"] = df["klaster_id"] + 1  # 1 = Lengkap, 2 = Cukup, 3 = Kurang
    
    df["klaster_id_sdm"] = np.array([sdm_mapping[l] for l in labels])
    
    # Mapping label
    label_infra = {0: (1, "Lengkap"), 1: (2, "Cukup"), 2: (3, "Kurang")}
    label_sdm = {0: (1, "Ideal"), 1: (2, "Waspada"), 2: (3, "Krisis")}
    
    df["cluster_infra"] = df["klaster_id"].map(lambda c: label_infra.get(c, (c+1, f"Klaster {c+1}"))[0])
    df["cluster_infra_label"] = df["klaster_id"].map(lambda c: label_infra.get(c, (c+1, f"Klaster {c+1}"))[1])
    df["cluster_sdm"] = df["klaster_id_sdm"].map(lambda c: label_sdm.get(c, (c+1, f"Klaster {c+1}"))[0])
    df["cluster_sdm_label"] = df["klaster_id_sdm"].map(lambda c: label_sdm.get(c, (c+1, f"Klaster {c+1}"))[1])
    
    def _warna(row):
        c = row["cluster"]
        if c == 1: return "#22c55e" # hijau (baik)
        if c == 2: return "#f59e0b" # kuning (cukup)
        return "#ef4444"            # merah (kurang/kritis)
        
    df["warna"] = df.apply(_warna, axis=1)
    df["rasio_guru"] = df["rasio_mentah"].round(1)
    
    # Format centroid output terurut
    centroid_list = []
    for new_idx, old_idx in enumerate(infra_sorted_indices):
        cx = round(float(centroids[old_idx][0]), 4)
        cy = round(float(centroids[old_idx][1]), 4)
        centroid_list.append({"klaster": int(new_idx + 1), "X": cx, "Y": cy})
        
    # Format daftar sekolah output
    kandidat = [
        "id", "npsn", "nama", "kecamatan", "lat", "lng",
        "jml_rombel", "jml_siswa", "jml_ruang_kelas",
        "jml_lab_ipa", "jml_lab_komputer", "jml_perpustakaan",
        "jml_guru_pns", "jml_guru_honorer", "total_guru", "jml_lab",
        "ruang_kelas", "ruang_perpustakaan", "ruang_laboratorium",
        "rombel", "ptk", "peserta_didik",
        "X", "Y", "cluster", "klaster_id",
        "cluster_infra", "cluster_infra_label",
        "cluster_sdm",   "cluster_sdm_label",
        "warna", "rasio_guru"
    ]
    kolom_output = [c for c in kandidat if c in df.columns]
    
    sekolah_list = []
    for _, row in df[kolom_output].iterrows():
        sekolah_list.append({col: _to_native(row[col]) for col in kolom_output})
        
    # Ringkasan
    ringkasan = (
        df.groupby(["cluster", "cluster_infra_label"])
          .agg(
              jumlah_sekolah = ("nama", "count"),
              rata_rata_x    = ("X", "mean"),
              rata_rata_y    = ("Y", "mean"),
              avg_rasio_guru = ("rasio_guru", "mean"),
          )
          .reset_index()
    )
    ringkasan["cluster_infra"] = ringkasan["cluster"]
    ringkasan["rata_rata_x"]    = ringkasan["rata_rata_x"].round(4)
    ringkasan["rata_rata_y"]    = ringkasan["rata_rata_y"].round(4)
    ringkasan["avg_rasio_guru"] = ringkasan["avg_rasio_guru"].round(1)
    ringkasan_list = ringkasan.to_dict(orient="records")
    
    return {
        "status"     : "ok",
        "k_digunakan": k_final,
        "total"      : len(sekolah_list),
        "sekolah"    : sekolah_list,
        "centroid"   : centroid_list,
        "ringkasan"  : ringkasan_list,
        "elbow_data" : data_elbow,
        "silhouette_score": round(silhouette_val, 4)
    }


def proses_clustering_iterasi(df_input, k=3):
    """
    Pipeline iterasi manual K-Means untuk divisualisasikan di frontend.
    """
    df = persiapkan_data(df_input.copy())
    xy = df[["X", "Y"]].values
    
    centroids, labels, history = manual_kmeans(xy, k=k, max_iter=100, seed=42)
    
    # 1. Ranking Centroid untuk Infrastruktur (X descending)
    infra_scores = centroids[:, 0]
    infra_sorted_indices = np.argsort(infra_scores)[::-1]  # descending
    infra_mapping = {old_idx: new_idx for new_idx, old_idx in enumerate(infra_sorted_indices)}
    
    # 2. Ranking Centroid untuk SDM (Y ascending)
    sdm_scores = centroids[:, 1]
    sdm_sorted_indices = np.argsort(sdm_scores)  # ascending
    sdm_mapping = {old_idx: new_idx for new_idx, old_idx in enumerate(sdm_sorted_indices)}
    
    # Update history penugasan, centroid, dan jarak agar mematuhi pemetaan terurut (berdasarkan infrastruktur)
    for step in history:
        if step["penugasan"]:
            step["penugasan"] = [infra_mapping[p] for p in step["penugasan"]]
        
        new_step_centers = [None] * k
        for old_idx, c_dict in enumerate(step["centroid"]):
            new_idx = infra_mapping[old_idx]
            c_dict["klaster"] = new_idx + 1
            new_step_centers[new_idx] = c_dict
        step["centroid"] = new_step_centers
        
        if "jarak" in step and step["jarak"]:
            new_step_jarak = []
            for row_dist in step["jarak"]:
                new_row = [0.0] * k
                for old_idx, d_val in enumerate(row_dist):
                    new_idx = infra_mapping[old_idx]
                    new_row[new_idx] = d_val
                new_step_jarak.append(new_row)
            step["jarak"] = new_step_jarak
        
    df["klaster_id"] = np.array([infra_mapping[l] for l in labels])
    df["cluster"] = df["klaster_id"] + 1
    
    df["klaster_id_sdm"] = np.array([sdm_mapping[l] for l in labels])
    
    label_infra = {0: (1, "Lengkap"), 1: (2, "Cukup"), 2: (3, "Kurang")}
    label_sdm = {0: (1, "Ideal"), 1: (2, "Waspada"), 2: (3, "Krisis")}
    
    df["cluster_infra"] = df["klaster_id"].map(lambda c: label_infra.get(c, (c+1, f"Klaster {c+1}"))[0])
    df["cluster_infra_label"] = df["klaster_id"].map(lambda c: label_infra.get(c, (c+1, f"Klaster {c+1}"))[1])
    df["cluster_sdm"] = df["klaster_id_sdm"].map(lambda c: label_sdm.get(c, (c+1, f"Klaster {c+1}"))[0])
    df["cluster_sdm_label"] = df["klaster_id_sdm"].map(lambda c: label_sdm.get(c, (c+1, f"Klaster {c+1}"))[1])
    
    def _warna(row):
        c = row["cluster"]
        if c == 1: return "#22c55e"
        if c == 2: return "#f59e0b"
        return "#ef4444"
        
    df["warna"] = df.apply(_warna, axis=1)
    df["rasio_guru"] = df["rasio_mentah"].round(1)
    
    kandidat = [
        "id", "npsn", "nama", "kecamatan", "lat", "lng",
        "jml_rombel", "jml_siswa", "jml_ruang_kelas",
        "jml_lab_ipa", "jml_lab_komputer", "jml_perpustakaan",
        "jml_guru_pns", "jml_guru_honorer", "total_guru", "jml_lab",
        "ruang_kelas", "ruang_perpustakaan", "ruang_laboratorium",
        "rombel", "ptk", "peserta_didik",
        "X", "Y", "cluster", "klaster_id",
        "cluster_infra", "cluster_infra_label",
        "cluster_sdm",   "cluster_sdm_label",
        "warna", "rasio_guru"
    ]
    kolom_output = [c for c in kandidat if c in df.columns]
    
    sekolah_list = []
    for _, row in df[kolom_output].iterrows():
        sekolah_list.append({col: _to_native(row[col]) for col in kolom_output})
        
    norm_kolom = [
        "nama", "kecamatan",
        "jml_ruang_kelas", "jml_rombel", "jml_siswa", "total_guru",
        "X_raw", "Y_raw", "X", "Y"
    ]
    norm_kolom_ada = [c for c in norm_kolom if c in df.columns]
    normalisasi_list = []
    for _, row in df[norm_kolom_ada].iterrows():
        normalisasi_list.append({col: _to_native(row[col]) for col in norm_kolom_ada})
        
    return {
        "status"      : "ok",
        "k_digunakan" : k,
        "total"       : len(sekolah_list),
        "sekolah"     : sekolah_list,
        "iterasi"     : history,
        "normalisasi" : normalisasi_list
    }

# ---------------------------------------------------------------------------
# BAGIAN 7: MODE --stdin
# ---------------------------------------------------------------------------

def mode_stdin():
    """Membaca JSON dari stdin, jalankan clustering, cetak hasil ke stdout."""
    try:
        raw = sys.stdin.read().strip()
        if not raw:
            raise ValueError("Tidak ada data dari stdin.")
        payload = json.loads(raw)
        k_param = payload.get("k", None)
        k_max   = int(payload.get("k_max", 10))
        data    = payload.get("data", [])
        if not data:
            raise ValueError("Array 'data' kosong.")
        df    = pd.DataFrame(data)
        hasil = proses_clustering(df, k=k_param, k_max=k_max)
        print(json.dumps(hasil, ensure_ascii=False, default=str))
    except Exception as exc:
        print(json.dumps({"status": "error", "pesan": str(exc)}, ensure_ascii=False))
        sys.exit(1)

# ---------------------------------------------------------------------------
# BAGIAN 8: RUNNER UTAMA
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if "--stdin" in sys.argv:
        mode_stdin()
        sys.exit(0)
        
    # Data demo jika dijalankan langsung (menggunakan nama kolom sesuai skripsi)
    data_demo = {
        "id"              : list(range(1, 6)),
        "nama"            : ["SMPN 1 Luwuk", "SMPN 2 Luwuk", "SMPN 1 Batui", "SMPN 1 Bunta", "SMPN 1 Masama"],
        "kecamatan"       : ["Luwuk", "Luwuk", "Batui", "Bunta", "Masama"],
        "lat"             : [-1.04, -1.05, -0.98, -0.87, -0.75],
        "lng"             : [122.59, 122.60, 122.80, 122.90, 122.70],
        "ruang_kelas"     : [18, 12, 9, 6, 4],
        "ruang_perpustakaan": [1, 1, 1, 0, 0],
        "ruang_laboratorium": [3, 2, 1, 0, 0],
        "rombel"          : [18, 12, 9, 6, 4],
        "ptk"             : [45, 30, 20, 12, 8],
        "peserta_didik"   : [540, 360, 200, 96, 56]
    }
    
    hasil = proses_clustering(pd.DataFrame(data_demo))
    print(json.dumps(hasil, indent=2))
