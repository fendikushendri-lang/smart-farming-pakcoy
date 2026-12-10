import streamlit as st
import json
import os
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import pandas as pd

def render_model_performance():
    st.html("""
    <div class="hero-container" style="background: linear-gradient(135deg, #064e3b 0%, #059669 45%, #6366f1 100%);">
        <div class="hero-badge">⚡ Machine Learning Benchmarks</div>
        <h1 class="hero-title">Evaluasi & Performa Model AI</h1>
        <p class="hero-subtitle">
            Hasil evaluasi kuantitatif Feature-Based Image Classifier dalam mengenali fase tanaman pakcoy, 
            serta tingkat akurasi Time-Series Regression Forecaster terhadap data uji deret waktu.
        </p>
    </div>
    """)
    
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    metrics_path = os.path.join(BASE_DIR, "results", "metrics.json")
    
    metrics = None
    if os.path.exists(metrics_path):
        try:
            with open(metrics_path, "r", encoding="utf-8") as f:
                metrics = json.load(f)
        except Exception as e:
            st.error(f"Gagal membaca results/metrics.json: {e}")
            
    if not metrics:
        st.warning("⚠️ **File `results/metrics.json` belum tersedia.** Metrik evaluasi akan ditampilkan secara otomatis setelah `evaluate.py` selesai dijalankan pada Tahap B.")
    
    tab_m1, tab_m2 = st.tabs([
        "🍃 1. Model Klasifikasi Citra (Feature-Based Classifier)", 
        "📈 2. Model Peramalan Deret Waktu (Time-Series Forecaster)"
    ])
    
    with tab_m1:
        st.markdown("<h3 style='color: #065f46;'>🍃 Feature-Based Image Classifier - Fase Pertumbuhan Pakcoy</h3>", unsafe_allow_html=True)
        st.markdown("""
        * **Arsitektur Model:** Ensemble Supervised Learning (RandomForest + ExtraTrees Classifier berbasis scikit-learn)
        * **Ekstraksi Fitur:** 61 fitur spektral RGB/HSV, Excess Green Index (ExG), deteksi tekstur tepi Sobel, dan morfologi kanopi
        * **Target Kelas:** `Masa_Pertumbuhan`, `Mendekati_Panen`, `Siap_Panen`
        * **Dataset Citra:** 121 foto asli daun pakcoy di kebun (36 Masa Pertumbuhan, 37 Mendekati Panen, 48 Siap Panen)
        """)
        
        if metrics and "image_classification" in metrics:
            img_m = metrics["image_classification"]
            acc_val = img_m.get("accuracy", 0.0) * 100
            acc_std = img_m.get("accuracy_std", 0.0) * 100
            prec_val = img_m.get("macro_precision", 0.0) * 100
            rec_val = img_m.get("macro_recall", 0.0) * 100
            f1_val = img_m.get("macro_f1", 0.0) * 100
            
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.html(f"""
                <div class="kpi-card kpi-green">
                    <div class="kpi-label">🎯 CV Accuracy</div>
                    <div class="kpi-value kpi-value-green">{acc_val:.1f}%</div>
                    <div class="kpi-delta kpi-delta-up">± {acc_std:.1f}% (5-Fold CV)</div>
                </div>
                """)
            with c2:
                st.html(f"""
                <div class="kpi-card kpi-purple">
                    <div class="kpi-label">⚖️ Macro Precision</div>
                    <div class="kpi-value kpi-value-purple">{prec_val:.1f}%</div>
                    <div class="kpi-delta kpi-delta-purple">Presisi Rata-Rata Kelas</div>
                </div>
                """)
            with c3:
                st.html(f"""
                <div class="kpi-card kpi-blue">
                    <div class="kpi-label">🔍 Macro Recall</div>
                    <div class="kpi-value kpi-value-blue">{rec_val:.1f}%</div>
                    <div class="kpi-delta kpi-delta-info">Sensitivitas Rata-Rata</div>
                </div>
                """)
            with c4:
                st.html(f"""
                <div class="kpi-card kpi-emerald">
                    <div class="kpi-label">⭐ Macro F1-Score</div>
                    <div class="kpi-value kpi-value-green">{f1_val:.1f}%</div>
                    <div class="kpi-delta kpi-delta-up">Harmonic Mean</div>
                </div>
                """)
                
            st.markdown("<br/>", unsafe_allow_html=True)
            st.markdown("<h4 style='color: #065f46;'>📊 Confusion Matrix (Hasil Evaluasi Riil)</h4>", unsafe_allow_html=True)
            cm_data = np.array(img_m.get("confusion_matrix", [[0,0,0],[0,0,0],[0,0,0]]))
            classes = ["Masa Pertumbuhan", "Mendekati Panen", "Siap Panen"]
            
            fig_cm = px.imshow(
                cm_data,
                labels=dict(x="Label Terprediksi", y="Label Aktual", color="Jumlah Sampel"),
                x=classes,
                y=classes,
                text_auto=True,
                color_continuous_scale="Greens"
            )
            fig_cm.update_layout(
                template="plotly_white", 
                height=360,
                plot_bgcolor="rgba(248, 250, 252, 0.8)",
                paper_bgcolor="rgba(0,0,0,0)"
            )
            st.plotly_chart(fig_cm, use_container_width=True)
        else:
            st.info("Angka metrik klasifikasi citra akan dimuat dari `results/metrics.json`.")

    with tab_m2:
        st.markdown("<h3 style='color: #065f46;'>📈 Time-Series Regression Forecaster (Deret Waktu)</h3>", unsafe_allow_html=True)
        st.markdown("""
        * **Arsitektur Model:** Multi-Output Ridge Regression (scikit-learn `Ridge(alpha=1.0)`)
        * **Input Deret Waktu:** 12 Timestep observasi historis (Kelembapan Tanah, Suhu Lingkungan, Tingkat Kematangan)
        * **Horizon Prediksi:** 12 Timestep ke depan (setara 4 Hari ke depan, 3 observasi/hari)
        * **Prosedur Evaluasi:** Split berbasis waktu (Data Latih: Hari awal s.d. 32, Data Uji: Hari 33 s.d. 40)
        * **Post-Processing Monotonik:** Post-processing monotonik sigmoid diterapkan pada keluaran kematangan agar akumulasi umur biologis tidak pernah turun secara matematis.
        """)
        
        if metrics and "timeseries_forecasting" in metrics:
            ts_m = metrics["timeseries_forecasting"]
            eval_rows = []
            
            feat_names = {
                "soil_moisture": "💧 Kelembaban Tanah (%)",
                "temperature": "🌡️ Suhu Lingkungan (°C)",
                "maturity_level": "🌱 Kematangan (Setelah Post-Processing Monotonik)",
                "maturity_level_raw": "🌱 Kematangan (Keluaran Mentah Model Regresi)"
            }
            
            for k, label in feat_names.items():
                if k in ts_m:
                    v = ts_m[k]
                    eval_rows.append({
                        "Parameter Evaluasi": label,
                        "MAE Model": f"{v.get('mae', 0.0):.4f}",
                        "RMSE Model": f"{v.get('rmse', 0.0):.4f}",
                        "R² Skor": f"{v.get('r2', 0.0):.4f}",
                        "MAE Baseline Naif": f"{v.get('naive_mae', 0.0):.4f}",
                        "RMSE Baseline Naif": f"{v.get('naive_rmse', 0.0):.4f}",
                        "Evaluasi vs Baseline": "Lebih Baik" if v.get('mae', 0.0) < v.get('naive_mae', 999.0) else "Setara/Komparatif"
                    })
            
            ts_df = pd.DataFrame(eval_rows)
            st.dataframe(ts_df, use_container_width=True, hide_index=True)
        else:
            st.info("Angka metrik peramalan deret waktu akan dimuat dari `results/metrics.json`.")
