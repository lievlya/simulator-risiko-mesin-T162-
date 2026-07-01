import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

# ==========================================
# 0. KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="Simulator Sistem Cerdas - UAS T162",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS untuk memperhalus UI
st.markdown("""
    <style>
        .main { background-color: #f8f9fa; }
        .stButton>button {
            width: 100%;
            background-color: #007bff;
            color: white;
            border-radius: 8px;
            padding: 10px;
            font-weight: bold;
            border: none;
            transition: 0.3s;
        }
        .stButton>button:hover { background-color: #0056b3; color: white; }
        .card {
            background-color: white;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
            margin-bottom: 20px;
        }
    </style>
""", unsafe_allow_html=True) # <-- Perbaikan di sini (allow)

# ==========================================
# 1. LOAD MODEL & SCALER
# ==========================================
model_ml = joblib.load('models/model_risiko_v1.joblib')
scaler = joblib.load('models/scaler_risiko_v1.joblib')

# ==========================================
# 2. HEADER UTAMA
# ==========================================
st.markdown("<h1 style='text-align: center; color: #1e3d59;'>⚙️ Simulator Sistem Cerdas Terintegrasi (T162)</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #17b890; font-size: 1.2rem; font-weight: 500;'>Sintesis Akhir: Machine Learning • Explainable AI • Decision Making Matrix</p>", unsafe_allow_html=True)
st.markdown("---")

# ==========================================
# 3. SIDEBAR CONTROLS
# ==========================================
st.sidebar.markdown("<h2 style='color: #1e3d59;'>🎛️ Panel Kontrol Sensor</h2>", unsafe_allow_html=True)
st.sidebar.write("Sesuaikan parameter di bawah untuk analisis skenario *What-If*.")

suhu_input = st.sidebar.slider("Suhu Operasional Mesin (°C)", 10, 150, 85)
getaran_input = st.sidebar.slider("Tingkat Getaran Mesin (mm/s)", 0, 30, 7)

st.sidebar.markdown("---")
st.sidebar.markdown("<h3 style='color: #1e3d59;'>💰 Faktor Manajemen</h3>", unsafe_allow_html=True)
biaya_perbaikan = st.sidebar.number_input("Estimasi Biaya Perbaikan ($)", min_value=100, max_value=5000, value=1200)

execute_btn = st.sidebar.button("Jalankan Sintesis Sistem")

# ==========================================
# 4. ROBUSTNESS & DRIFT MONITORING
# ==========================================
if suhu_input > 120 or suhu_input < 10:
    st.warning("⚠️ **WARNING (Data Drift):** Input berada di luar profil data latihan awal. Hasil prediksi interpretasi SHAP atau skor risiko berpotensi memiliki tingkat ketidakpastian yang tinggi!")

# ==========================================
# 5. AREA DASHBOARD UTAMA
# ==========================================
if execute_btn:
    # 1. Perhitungan Data Pipeline
    data_baru = np.array([[suhu_input, getaran_input]])
    data_baru_scaled = scaler.transform(data_baru)
    prediksi_risiko = model_ml.predict(data_baru_scaled)[0]

    # Mengubah data scaled menjadi DataFrame agar SHAP otomatis membaca nama fiturnya
    X_df = pd.DataFrame(data_baru_scaled, columns=["Suhu_Mesin", "Getaran_Mesin"])

    # Menggunakan Layout Kolom (Kiri: Hasil ML & XAI, Kanan: Hasil SPK/MCDM)
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("<h3 style='color: #1e3d59;'>1. Prediksi Objektif & Transparansi (ML & XAI)</h3>", unsafe_allow_html=True)
        
        if prediksi_risiko > 50:
            st.error(f"🚨 **Skor Risiko Tinggi:** {prediksi_risiko:.2f}")
        else:
            st.success(f"✅ **Skor Risiko Stabil:** {prediksi_risiko:.2f}")

        st.write("**Analisis Kontribusi Variabel (SHAP Waterfall):**")
        
        # PERBAIKAN SHAP: Menggunakan fungsi predict dan data baseline nol
        explainer = shap.Explainer(model_ml.predict, np.array([[0.0, 0.0]]))
        shap_values = explainer(X_df)
        
        fig, ax = plt.subplots(figsize=(6, 3.5))
        shap.plots.waterfall(shap_values[0], show=False)
        plt.tight_layout()
        st.pyplot(fig)
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("<h3 style='color: #1e3d59;'>2. Rekomendasi Keputusan Preskriptif (MCDM)</h3>", unsafe_allow_html=True)
        st.write("Mengintegrasikan prediksi risiko dinamis ke dalam matriks pembobotan SAW (Bobot: 70% Risiko, 30% Biaya).")
        
        # Logika SAW
        matriks_x = np.array([
            [prediksi_risiko * 0.8, biaya_perbaikan * 0.3],
            [prediksi_risiko * 0.2, biaya_perbaikan * 1.0]
        ])
        min_kriteria = np.min(matriks_x, axis=0)
        matriks_r = min_kriteria / matriks_x
        bobot_spk = np.array([0.70, 0.30])
        skor_akhir_saw = np.dot(matriks_r, bobot_spk)
        
        df_hasil = pd.DataFrame({
            'Alternatif Tindakan': ['Pemeliharaan Rutin (Routine)', 'Perbaikan Skala Besar (Overhaul)'],
            'Skor Preferensi': skor_akhir_saw
        }).sort_values(by='Skor Preferensi', ascending=False).reset_index(drop=True)
        
        st.dataframe(df_hasil.style.format({'Skor Preferensi': '{:.4f}'}), use_container_width=True)
        
        rekomendasi_terbaik = df_hasil.iloc[0]['Alternatif Tindakan']
        st.markdown(f"<div style='background-color: #e8f5e9; padding: 15px; border-left: 5px solid #2e7d32; border-radius: 4px; font-weight: bold; color: #1b5e20;'>🥇 Rekomendasi Optimal: {rekomendasi_terbaik}</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

else:
    st.info("💡 **Silakan sesuaikan parameter pada panel kontrol sensor di sebelah kiri, lalu klik tombol 'Jalankan Sintesis Sistem' untuk memulai simulasi.**")

# ==========================================
# 6. FOOTER (Ethical Audit)
# ==========================================
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("<div style='background-color: #eddcd2; padding: 15px; border-radius: 8px; font-size: 0.85rem; color: #6c757d; text-align: justify;'><b>Dokumentasi Audit Etika & Batas Validitas Sistem (UAS Standard):</b> Simulator ini mengimplementasikan konsep <i>hybrid simulation</i> yang menjembatani data-driven forecasting (ML) dan knowledge-driven decision making (SPK). Evaluasi etika privasi telah dipenuhi dengan meniadakan data sensitif PII (Personally Identifiable Information) pada layer produksi demi kepatuhan terhadap regulasi perlindungan data.</div>", unsafe_allow_html=True)
