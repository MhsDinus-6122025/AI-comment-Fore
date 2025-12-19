import streamlit as st
from transformers import pipeline
import time

# --- KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="Fore Insight AI",
    page_icon="☕",
    layout="centered"
)

# --- CUSTOM CSS (FORE THEME) ---
# Mengubah warna tombol dan highlight menjadi hijau ala Fore
st.markdown("""
<style>
    .stButton>button {
        background-color: #126E45;
        color: white;
        border-radius: 10px;
    }
    .stButton>button:hover {
        background-color: #0e5736;
        color: white;
    }
    .stProgress > div > div > div > div {
        background-color: #126E45;
    }
</style>
""", unsafe_allow_html=True)

# --- FUNGSI LOAD MODEL ---
# @st.cache_resource penting agar model tidak di-load ulang setiap kali kita klik tombol (supaya cepat)
@st.cache_resource
def load_sentiment_model():
    # Menggunakan model Bahasa Indonesia dari Hugging Face
    model_name = "w11wo/indonesian-roberta-base-sentiment-classifier"
    return pipeline("sentiment-analysis", model=model_name, tokenizer=model_name)

# --- UI: HEADER ---
st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/6/62/Fore_Coffee_Logo.svg/2560px-Fore_Coffee_Logo.svg.png", width=200) # Logo Fore (opsional, bisa diganti)
st.title("Fore Customer Voice Analyzer ☕")
st.markdown("Aplikasi cerdas untuk menganalisis sentimen ulasan pelanggan **Fore Coffee** secara otomatis menggunakan AI.")
st.write("---")

# --- UI: MAIN AREA ---
# Load model (akan muncul spinner saat pertama kali dijalankan)
with st.spinner('Sedang menyiapkan otak AI...'):
    sentiment_classifier = load_sentiment_model()

# Input User
review_text = st.text_area(
    "Masukkan Ulasan Pelanggan:",
    placeholder="Contoh: Kopinya enak banget, creamy, tapi sayang antriannya agak lama.",
    height=150
)

# Tombol Analisis
if st.button("🔍 Analisis Sentimen"):
    if review_text.strip() != "":
        # Proses AI
        start_time = time.time()
        result = sentiment_classifier(review_text)
        end_time = time.time()
        
        # Ambil data hasil
        label = result[0]['label']
        score = result[0]['score']
        
        # Logika Tampilan Hasil
        st.write("### Hasil Analisis:")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if label == 'positive':
                st.success(f"**SENTIMEN: POSITIF** 😊")
            elif label == 'negative':
                st.error(f"**SENTIMEN: NEGATIF** 😠")
            else:
                st.info(f"**SENTIMEN: NETRAL** 😐")
        
        with col2:
            st.metric(label="Tingkat Keyakinan AI", value=f"{score*100:.2f}%")
            
        # Progress bar visualisasi confidence
        st.progress(score)
        
        st.caption(f"Waktu pemrosesan: {end_time - start_time:.4f} detik")
        
        # Rekomendasi Tindakan (Logika Sederhana)
        st.write("---")
        st.subheader("💡 Rekomendasi Tindakan:")
        if label == 'negative':
            st.warning("⚠️ **Alert:** Pelanggan tidak puas. Segera lakukan follow-up atau tawarkan kompensasi voucher.")
        elif label == 'positive':
            st.info("✅ **Good Job:** Pertahankan kualitas pelayanan. Ulasan ini cocok untuk dijadikan testimoni.")
        else:
            st.write("Pelanggan memberikan respons standar. Perhatikan detail masukan mereka.")
            
    else:
        st.warning("⚠️ Mohon masukkan teks ulasan terlebih dahulu.")

# --- SIDEBAR (Info) ---
with st.sidebar:
    st.header("Tentang Aplikasi")
    st.info(
        """
        Aplikasi ini menggunakan **Deep Learning (RoBERTa)** yang telah dilatih dengan Bahasa Indonesia.
        
        **Tujuan:** Membantu manajemen Fore memilah ribuan review secara cepat.
        """
    )
    st.write("Dibuat untuk Tugas Sistem Informasi Cerdas")