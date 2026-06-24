import streamlit as st
import numpy as np
import joblib
from pathlib import Path


# KONFIGURASI HALAMAN & DATABASE TANAMAN

st.set_page_config(page_title="Agrotech Crop Recommender", page_icon="🌾", layout="wide")

# Kamus Data (Knowledge Base) untuk saran perawatan dan gambar
CROP_INFO = {
    "rice": {
        "nama": "Padi",
        "image": "https://images.unsplash.com/photo-1586201375761-83865001e31c?w=600&q=80",
        "pupuk": "Fokus pada pupuk kaya Nitrogen (Urea) pada fase vegetatif awal. Tambahkan Kalium saat mulai berbunga.",
        "air": "Membutuhkan genangan air atau kelembaban tanah yang sangat tinggi. Lakukan irigasi konstan.",
        "perawatan": "Perhatikan sirkulasi air agar tidak stagnan terlalu lama. Waspadai hama wereng coklat."
    },
    "coffee": {
        "nama": "Kopi",
        "image": "https://images.unsplash.com/photo-1550989460-0adf9ea622e2?w=600&q=80",
        "pupuk": "Gunakan pupuk NPK seimbang. Kopi sangat merespon baik pupuk organik atau kompos daun.",
        "air": "Butuh curah hujan sedang. Jangan sampai tanah tergenang (drainase harus sangat baik).",
        "perawatan": "Lakukan pemangkasan cabang secara rutin untuk memastikan sirkulasi udara dan cahaya matahari masuk."
    },
    "apple": {
        "nama": "Apel",
        "image": "https://images.unsplash.com/photo-1560806887-1e4cd0b6faa6?w=600&q=80",
        "pupuk": "Berikan pupuk Nitrogen di awal musim semi dan Fosfor untuk memperkuat akar.",
        "air": "Penyiraman sedang. Sensitif terhadap kekeringan saat buah mulai terbentuk.",
        "perawatan": "Membutuhkan suhu dingin (chilling hours) untuk berbunga. Pangkas dahan mati secara berkala."
    },
    "maize": {
        "nama": "Jagung",
        "image": "https://images.unsplash.com/photo-1551754655-cd27e38d2076?w=600&q=80",
        "pupuk": "Sangat rakus Nitrogen. Lakukan pemupukan susulan pada usia 15 dan 30 hari setelah tanam.",
        "air": "Penyiraman kritis pada fase pembentukan tongkol dan pengisian biji. Jangan sampai kekeringan di fase ini.",
        "perawatan": "Lakukan pembumbunan (menutup akar yang muncul) agar batang tegak dan tidak mudah rebah."
    },
    "watermelon": {
        "nama": "Semangka",
        "image": "https://images.unsplash.com/photo-1589984662646-e7b2e4962f18?w=600&q=80",
        "pupuk": "Butuh Kalium tinggi untuk rasa manis dan Fosfor untuk bunga. Hindari Nitrogen berlebih saat berbuah.",
        "air": "Butuh banyak air di awal, tetapi kurangi penyiraman secara drastis menjelang panen agar buah manis.",
        "perawatan": "Berikan alas (jerami/plastik) di bawah buah agar tidak bersentuhan langsung dengan tanah basah (mencegah busuk)."
    }
}

# Fallback/Default untuk tanaman lain di dataset yang belum di definisikan
DEFAULT_INFO = {
    "image": "https://images.unsplash.com/photo-1599940824399-b87987ceb72a?w=600&q=80",
    "pupuk": "Gunakan pupuk NPK seimbang (15-15-15) sebagai standar awal penanaman.",
    "air": "Lakukan penyiraman secukupnya, pastikan tanah tidak kering namun juga tidak tergenang (waterlogged).",
    "perawatan": "Lakukan penyiangan gulma secara rutin dan pantau daun dari serangan jamur atau hama kutu."
}


# FUNGSI PEMUATAN MODEL

@st.cache_resource
def load_components():
    base_dir = Path(__file__).parent
    model_path = base_dir / 'models' / 'crop_model.pkl'
    scaler_path = base_dir / 'models' / 'scaler.pkl'
    
    if not model_path.exists() or not scaler_path.exists():
        return None, None
        
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler

model, scaler = load_components()

if model is None or scaler is None:
    st.error("⚠️ Model belum dilatih! Pastikan Anda menjalankan skrip train.py terlebih dahulu.")
    st.stop()


# ANTARMUKA PENGGUNA (UI)

st.title("🌱 Sistem Pakar Rekomendasi Tanaman")
st.markdown("Masukkan data dari sensor tanah dan cuaca. Sistem akan menganalisis kecocokan lahan Anda dengan database pertanian kami.")

with st.sidebar:
    st.header("🎛️ Input Parameter")
    st.markdown("Geser slider sesuai pembacaan lahan:")
    N = st.slider("Nitrogen (N)", 0, 150, 50)
    P = st.slider("Fosfor (P)", 0, 150, 50)
    K = st.slider("Kalium (K)", 0, 250, 50)
    temperature = st.slider("Suhu (°C)", 0.0, 55.0, 25.0)
    humidity = st.slider("Kelembaban (%)", 0.0, 100.0, 60.0)
    ph = st.slider("pH Tanah", 0.0, 14.0, 6.5, step=0.1)
    rainfall = st.slider("Curah Hujan (mm)", 0.0, 400.0, 100.0)
    
    analyze_btn = st.button("Analisis Lahan", type="primary", use_container_width=True)

# LOGIKA PREDIKSI & PENANGANAN ANOMALI

if analyze_btn:
    # Pra-pemrosesan
    input_data = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
    input_scaled = scaler.transform(input_data)
    
    # MENDAPATKAN PROBABILITAS
    probabilities = model.predict_proba(input_scaled)[0]
    max_prob = np.max(probabilities)
    predicted_class_index = np.argmax(probabilities)
    predicted_crop = model.classes_[predicted_class_index]
    
    # PENANGANAN INPUT TIDAK DITEMUKAN / ANOMALI
    # Jika tingkat keyakinan model di bawah 45% 
    CONFIDENCE_THRESHOLD = 0.45 
    
    if max_prob < CONFIDENCE_THRESHOLD:
        st.error("🚨 **Tanaman Tidak Ditemukan / Kondisi Ekstrem**")
        st.warning(
            f"Kombinasi input yang Anda masukkan (seperti Suhu {temperature}°C dan pH {ph}) "
            "tidak memiliki pola yang cocok dengan database historis tanaman kami. "
            "Kondisi lahan mungkin terlalu ekstrem atau nilai input tidak valid."
        )
        st.info("💡 Saran: Pastikan sensor Anda bekerja dengan baik atau lakukan remediasi tanah terlebih dahulu.")
    
    else:
        # Menampilkan Hasil Sukses
        st.success(f"Analisis Berhasil! Tingkat Keyakinan Model: **{max_prob * 100:.1f}%**")
        st.markdown("---")
        
        # Ambil data dari Knowledge Base
        crop_data = CROP_INFO.get(predicted_crop, DEFAULT_INFO)
        nama_tampil = crop_data.get("nama", predicted_crop.capitalize())
        
        col_img, col_desc = st.columns([1, 2])
        
        with col_img:
            st.image(crop_data["image"], caption=f"Rekomendasi Utama: {nama_tampil}", use_container_width=True)
            
        with col_desc:
            st.header(f"🌾 {nama_tampil}")
            st.write(f"Berdasarkan analisis algoritma *Machine Learning*, {nama_tampil} adalah tanaman yang akan tumbuh paling optimal pada kondisi lahan Anda.")
            
            st.subheader("🛠️ Saran Pemupukan")
            st.info(crop_data["pupuk"])
            
            st.subheader("💧 Panduan Penyiraman / Air")
            st.info(crop_data["air"])
            
            st.subheader("✂️ Perawatan Ekstra")
            st.warning(crop_data["perawatan"])