import streamlit as st
from flair.models import SequenceTagger
from flair.data import Sentence
import pandas as pd
import PyPDF2
import time
# --- TAMBAHKAN DUA BARIS INI ---
import gdown 
import os

# --- 1. KONFIGURASI HALAMAN & CSS ---
st.set_page_config(
    page_title="LegalMind - AI Extraction",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS untuk tampilan "Cyber/Modern Clean"
st.markdown("""
<style>
    /* Import Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Styling Header */
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        background: -webkit-linear-gradient(45deg, #00C9FF, #92FE9D);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0px;
    }
    
    .sub-header {
        font-size: 1rem;
        color: #b0b3b8;
        margin-bottom: 2rem;
    }

    /* Styling Container Input & Output */
    .stTextArea textarea {
        background-color: #1E1E1E;
        color: #ffffff;
        border-radius: 10px;
        border: 1px solid #333;
    }
    
    /* Styling Tombol */
    .stButton>button {
        width: 100%;
        background: linear-gradient(90deg, #00C9FF 0%, #0072ff 100%);
        color: white;
        border: none;
        padding: 12px 24px;
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(0, 201, 255, 0.4);
    }

    /* Styling Hasil Entity (Chips) */
    .entity-chip {
        display: inline-block;
        padding: 5px 12px;
        margin: 4px;
        border-radius: 20px;
        font-size: 0.9em;
        font-weight: 500;
        background-color: #262730;
        border: 1px solid #444;
        color: #fff;
    }
    .label-tag {
        background-color: #0072ff;
        color: white;
        padding: 2px 8px;
        border-radius: 10px;
        font-size: 0.75em;
        margin-left: 8px;
        text-transform: uppercase;
    }

    /* Scrollbox Highlight Text */
    .highlight-box {
        background-color: #1E1E1E;
        padding: 20px;
        border-radius: 10px;
        border-left: 4px solid #00C9FF;
        height: 400px; 
        overflow-y: scroll;
        font-family: 'Courier New', Courier, monospace;
        line-height: 1.6;
        font-size: 0.95rem;
    }
    
    mark {
        background-color: rgba(0, 201, 255, 0.2);
        color: #fff;
        padding: 2px 4px;
        border-radius: 4px;
        border-bottom: 2px solid #00C9FF;
    }
</style>
""", unsafe_allow_html=True)

# --- 2. FUNGSI UTAMA ---

@st.cache_resource
def load_model():
    # --- KONFIGURASI GOOGLE DRIVE ---
    # Ganti ID di bawah ini dengan ID File Google Drive Anda
    file_id = '1GYVcckx69tnNxBB85W378dcdsajRB51V' 
    
    url = f'https://drive.google.com/uc?id={file_id}'
    output_path = 'best-model.pt' # Kita simpan di folder utama saja biar mudah

    # --- LOGIKA DOWNLOAD ---
    # Cek apakah file sudah ada. Jika belum, download dulu.
    if not os.path.exists(output_path):
        with st.spinner('Sedang mengunduh model dari Google Drive (Mungkin butuh waktu 1-3 menit)...'):
            gdown.download(url, output_path, quiet=False)
            st.success("Download model selesai!")

    # --- LOAD MODEL ---
    # Load dari file yang baru saja didownload
    model = SequenceTagger.load(output_path) 
    return model

def extract_text_from_pdf(file):
    pdf_reader = PyPDF2.PdfReader(file)
    text = ""
    for page in pdf_reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted + "\n"
    return text

# --- 3. SIDEBAR (Informasi Project) ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2236/2236592.png", width=80)
    st.title("LegalMind AI")
    st.caption("v1.0.0 | Built with Flair")
    
    st.markdown("---")
    st.markdown("### 🎯 Kemampuan Model")
    st.info("""
    Model ini dilatih untuk mendeteksi:
    - **Nama Terdakwa** (B-DEFN)
    - **Pasal KUHP** (B-ARTV)
    - **Nomor Putusan** (B-VERN)
    - **Hukuman** (B-PUNI)
    """)
    
    st.markdown("---")
    st.markdown("### ⚙️ System Status")
    with st.spinner('Memuat Neural Network...'):
        tagger = load_model()
    st.success("Model Siap Digunakan (GPU/CPU)")

# --- 4. AREA UTAMA (Layout Kiri-Kanan) ---

# Header Section
st.markdown('<p class="main-header">Ekstraksi Entitas Hukum</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Analisis dokumen putusan pengadilan otomatis menggunakan Deep Learning NER.</p>', unsafe_allow_html=True)

# Main Container
col_input, col_output = st.columns([1, 1.2], gap="large")

# --- KOLOM KIRI (INPUT) ---
with col_input:
    st.markdown("### 1️⃣ Input Dokumen")
    
    # Tab pilihan input yang lebih rapi
    tab1, tab2 = st.tabs(["📄 Upload PDF", "✍️ Teks Manual"])
    
    final_text = ""
    
    with tab1:
        uploaded_file = st.file_uploader("Drop file putusan di sini", type=['pdf'], label_visibility="collapsed")
        if uploaded_file is not None:
            try:
                final_text = extract_text_from_pdf(uploaded_file)
                st.success(f"File PDF berhasil dibaca ({len(final_text)} karakter)")
                with st.expander("🔍 Preview Isi Teks PDF"):
                    st.text(final_text[:500] + "...")
            except Exception as e:
                st.error(f"Error: {e}")

    with tab2:
        manual_text = st.text_area("Paste teks putusan", height=250, 
                                placeholder="Contoh: MENYATAKAN Terdakwa BUDI BIN AMIR terbukti secara sah dan meyakinkan...")
        if manual_text:
            final_text = manual_text

    st.markdown("<br>", unsafe_allow_html=True)
    analyze_btn = st.button("🚀 Jalankan Analisis AI")

# --- KOLOM KANAN (OUTPUT) ---
with col_output:
    st.markdown("### 2️⃣ Hasil Analisis")
    
    if analyze_btn:
        if not final_text.strip():
            st.warning("⚠️ Mohon masukkan teks atau upload file terlebih dahulu.")
        else:
            # Proses Progress Bar biar terlihat canggih
            progress_text = "AI sedang membaca dokumen..."
            my_bar = st.progress(0, text=progress_text)
            
            for percent_complete in range(100):
                time.sleep(0.01)
                my_bar.progress(percent_complete + 1, text="Mengekstrak entitas penting...")
            
            time.sleep(0.5)
            my_bar.empty()

            # Proses Prediksi Sebenarnya
            sentence = Sentence(final_text)
            tagger.predict(sentence)

            # Ambil Entities
            entities = []
            for entity in sentence.get_spans('ner'):
                entities.append({
                    "text": entity.text,
                    "label": entity.tag,
                    "score": entity.score
                })

            # TAMPILAN 1: Summary Chips
            if entities:
                st.markdown("##### 📌 Entitas Terdeteksi")
                # Kumpulkan entitas unik agar rapi
                unique_entities = []
                seen = set()
                for ent in entities:
                    if ent['text'] not in seen:
                        unique_entities.append(ent)
                        seen.add(ent['text'])

                # Render HTML Chips
                chips_html = ""
                for ent in unique_entities:
                    chips_html += f"""
                    <div class="entity-chip">
                        {ent['text']} 
                        <span class="label-tag">{ent['label']}</span>
                    </div>
                    """
                st.markdown(f"<div>{chips_html}</div>", unsafe_allow_html=True)
                
                # TAMPILAN 2: Highlighted Text Box
                st.markdown("<br>##### 📝 Visualisasi Konteks", unsafe_allow_html=True)
                
                # Format text untuk HTML Highlight
                display_text = final_text.replace("\n", "<br>")
                for ent in unique_entities:
                    # Ganti teks dengan tag <mark> custom
                    # Kita gunakan regex sederhana atau replace string (hati-hati case sensitive)
                    display_text = display_text.replace(
                        ent['text'], 
                        f"<mark title='{ent['label']}'>{ent['text']}</mark>"
                    )
                
                st.markdown(f"""
                <div class="highlight-box">
                    {display_text}
                </div>
                """, unsafe_allow_html=True)
                
                # TAMPILAN 3: Tabel Data (Expander)
                with st.expander("📊 Lihat Data Detail (Tabel)"):
                    df_result = pd.DataFrame(entities)
                    st.dataframe(df_result, use_container_width=True)

            else:
                st.info("AI tidak menemukan entitas spesifik (Coba teks putusan yang lain).")

    else:
        # Placeholder saat belum ada analisis
        st.markdown("""
        <div style="text-align: center; padding: 50px; background-color: #1E1E1E; border-radius: 10px; color: #555;">
            <h4>Menunggu Input...</h4>
            <p>Silakan upload PDF atau masukkan teks di panel sebelah kiri untuk memulai analisis.</p>
        </div>
        """, unsafe_allow_html=True)