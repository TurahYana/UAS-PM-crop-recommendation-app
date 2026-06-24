# Sistem Pakar Rekomendasi Tanaman (Farmera.id Intelligence) 🌱

Proyek ini adalah implementasi *Machine Learning* *end-to-end* untuk ekosistem *smart farming*. Sistem ini berfungsi sebagai *Knowledge Base* cerdas yang mampu memprediksi jenis tanaman paling optimal untuk ditanam pada suatu lahan berdasarkan pembacaan parameter lingkungan dan kondisi tanah. 

Model ini dirancang tangguh untuk menangani anomali data (*Out-of-Distribution*) dan dilengkapi dengan antarmuka web interaktif yang memberikan panduan perawatan agronomi secara langsung.

## 📌 Deskripsi Dataset
Model dilatih menggunakan **Crop Recommendation Dataset** yang menyimulasikan pembacaan sensor IoT lingkungan dengan 7 fitur utama:
1. **Nitrogen (N)**: Rasio kandungan Nitrogen di dalam tanah.
2. **Fosfor (P)**: Rasio kandungan Fosfor di dalam tanah.
3. **Kalium (K)**: Rasio kandungan Kalium di dalam tanah.
4. **Suhu (°C)**: Suhu lingkungan/ruangan sekitar lahan.
5. **Kelembaban (%)**: Persentase kelembaban udara relatif.
6. **pH Tanah**: Tingkat keasaman atau kebasaan tanah.
7. **Curah Hujan (mm)**: Volume curah hujan atau tingkat irigasi.

**Label Output**: Memiliki 22 kelas jenis tanaman (misal: *rice, coffee, apple, maize*, dll).

## 🏗️ Arsitektur Sistem
- **Algoritma ML**: Random Forest Classifier
- **Optimasi**: GridSearchCV untuk *Hyperparameter Tuning* (pencarian parameter `n_estimators` dan `max_depth` terbaik).
- **Pra-pemrosesan**: `StandardScaler` untuk normalisasi distribusi nilai fitur, serta penanganan *missing values*.
- **Evaluasi Model**: *Accuracy Score* dan *Macro F1-Score*.
- **Antarmuka Pengguna**: Streamlit dengan integrasi probabilitas inferensi (`predict_proba`) untuk penanganan input ekstrem.

## 🚀 Cara Menjalankan Proyek Secara Lokal

### Prasyarat
Pastikan Anda telah menginstal **Python 3.11 atau 3.12**.

### Instalasi
1. Clone repositori ini:
   ```bash
   git clone <URL-GITHUB-ANDA>
   cd crop-recommendation-app