import os
import glob
import json
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from services.fusion_service import run_multimodal_fusion_inference
from services.data_service import get_latest_observation, add_activity_log

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
METRICS_PATH = os.path.join(BASE_DIR, "results", "metrics.json")


def _load_fusion_metrics():
    if os.path.exists(METRICS_PATH):
        try:
            with open(METRICS_PATH, "r", encoding="utf-8") as f:
                return json.load(f).get("multimodal_classification", {})
        except Exception:
            return {}
    return {}


def render_image_analysis(selected_plant_id: str = "PCK-FULL38"):
    st.html("""
    <div style="margin-bottom: 12px;">
        <h1 style="color: #0f172a; font-size: 1.8rem; font-weight: 800; margin: 0 0 6px 0; letter-spacing: -0.4px;">
            Analisis Visual Daun &amp; Fusi Multimodal CNN-LSTM
        </h1>
        <p style="color: #64748b; font-size: 0.94rem; margin: 0; line-height: 1.5;">
            <strong>Cabang Visual CNN 4 Lapisan</strong> mengekstrak citra daun pakcoy menjadi vektor fitur numerik (64-D),
            mengestimasi <strong>dimensi lebar daun (cm)</strong> serta <strong>warna daun</strong>, lalu menyatukannya pada
            <strong>Lapisan Fusi</strong> dengan deret telemetri sensor media tanah sebelum masuk ke <strong>LSTM</strong>
            untuk memprediksi kematangan spatiotemporal hingga 4 hari ke depan.
        </p>
    </div>
    """)

    st.markdown("<hr style='margin: 10px 0 18px 0; border: none; border-top: 1px solid #e2e8f0;'/>", unsafe_allow_html=True)

    sample_dir = os.path.join(BASE_DIR, "data", "images")
    sample_groups = {
        "🌱 Pakcoy: Masa Pertumbuhan (< 5,6 cm)": os.path.join(sample_dir, "Masa_Pertumbuhan"),
        "🍃 Pakcoy: Mendekati Panen (5,6 – 9,5 cm)": os.path.join(sample_dir, "Mendekati_Panen"),
        "🥗 Pakcoy: Siap Panen (≥ 9,6 cm)": os.path.join(sample_dir, "Siap_Panen"),
        "🚫 Seledri (Bukan Pakcoy)": os.path.join(sample_dir, "non_pakcoy", "Seledri"),
        "🚫 Bayam (Bukan Pakcoy)": os.path.join(sample_dir, "non_pakcoy", "Bayam"),
        "🚫 Selada (Bukan Pakcoy)": os.path.join(sample_dir, "non_pakcoy", "Bibit_Selada"),
    }

    obs = get_latest_observation(selected_plant_id)
    day_num = int(obs.get("day", 38)) if obs else 38
    default_cat = "Masa_Pertumbuhan" if day_num <= 22 else ("Mendekati_Panen" if day_num <= 31 else "Siap_Panen")
    default_files = sorted(glob.glob(os.path.join(sample_dir, default_cat, "*.jpg")))
    default_sample = default_files[0] if default_files else None

    c_up1, c_up2 = st.columns([1.8, 1.2])
    with c_up1:
        uploaded_file = st.file_uploader(
            "📸 Unggah Foto Daun Pakcoy (JPG / PNG):",
            type=["jpg", "jpeg", "png", "webp"],
            key="fusion_leaf_uploader",
            help="Foto daun akan diproses oleh Cabang CNN 4-Lapisan dan difusikan dengan telemetri sensor tanah."
        )
    with c_up2:
        st.markdown("<div style='height: 24px;'></div>", unsafe_allow_html=True)
        with st.expander("🌿 Atau Pilih Sampel Foto Asli Kanopi", expanded=False):
            sel_grp = st.selectbox("Pilih Kategori Sampel:", list(sample_groups.keys()), key="fus_sel_grp")
            folder = sample_groups[sel_grp]
            avail = sorted([os.path.basename(p) for p in glob.glob(os.path.join(folder, "*")) if p.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))])
            dataset_choice = None
            if avail:
                sel_img = st.selectbox("Pilih File Foto:", avail[:25], key="fus_sel_img")
                dataset_choice = os.path.join(folder, sel_img)

    image_to_analyze = uploaded_file if uploaded_file is not None else (dataset_choice or default_sample)
    if image_to_analyze is None:
        st.info("Silakan unggah foto daun pakcoy atau pilih sampel dari dataset.")
        return

    res = run_multimodal_fusion_inference(selected_plant_id, img_input=image_to_analyze)
    if not res:
        st.warning("Model fusi belum siap atau data sensor tidak mencukupi.")
        return

    lc = res["leaf_color"]

    # Penolakan spesies non-pakcoy (Seledri / Bayam / Selada)
    if not res["is_pakcoy"]:
        st.error(f"🚫 **BUKAN TANAMAN PAKCOY!** CNN Verifikasi Spesies mendeteksi citra ini sebagai **{res['species_name']}** (Keyakinan: **{res['species_confidence']:.1f}%**).")
        col_nv1, col_nv2 = st.columns(2, gap="large")
        with col_nv1:
            st.markdown("#### 📷 Citra Masukan")
            st.image(res["original_image"], use_container_width=True)
        with col_nv2:
            st.markdown("#### 🔥 Grad-CAM Verifikasi Spesies CNN")
            st.image(res["gradcam_image"], use_container_width=True)
        st.html(f"""
        <div style="background: #fef2f2; border: 1.5px solid #fca5a5; border-radius: 14px; padding: 16px 20px; margin-top: 10px;">
            <h4 style="margin: 0 0 6px 0; color: #991b1b;">⚠️ Penolakan Spesies Non-Pakcoy</h4>
            <p style="font-size: 0.9rem; color: #7f1d1d; margin: 0;">{res['species_reason']}</p>
        </div>
        """)
        if res["species_probabilities"]:
            probs_df = pd.DataFrame([{"Spesies": k, "Probabilitas (%)": round(v * 100.0, 2)} for k, v in res["species_probabilities"].items()])
            fig_sp = go.Figure(go.Bar(
                x=probs_df["Probabilitas (%)"], y=probs_df["Spesies"], orientation="h",
                marker_color=["#dc2626" if k != "Pakcoy / Sawi Sendok (Brassica rapa subsp. chinensis)" else "#10b981" for k in probs_df["Spesies"]],
                text=[f"{v:.1f}%" for v in probs_df["Probabilitas (%)"]], textposition="outside"
            ))
            fig_sp.update_layout(title="Probabilitas Verifikasi Spesies CNN", xaxis_range=[0, 112], height=230, template="plotly_white", margin=dict(l=10, r=20, t=35, b=10))
            st.plotly_chart(fig_sp, use_container_width=True)
        return

    st.session_state["latest_cnn_result"] = {
        "species": res["species_name"],
        "stage": res["predicted_label"],
        "leaf_width": res["leaf_width_cm"],
        "leaf_color": lc["label"],
        "status": lc["status"]
    }

    if f"logged_fus_img_{res['predicted_class']}_{res['leaf_width_cm']}" not in st.session_state:
        try:
            add_activity_log(
                "CNN",
                f"Fusi Multimodal CNN-LSTM ({selected_plant_id})",
                "Berhasil",
                {
                    "fase": res["predicted_class"],
                    "keyakinan": f"{res['confidence']:.1f}%",
                    "lebar_daun_terfusi_cm": f"{res['leaf_width_cm']:.2f} cm",
                    "warna_daun": lc["label"],
                    "fusi": "CNN 64-D + Sensor 32-D -> Fusion 64-D -> LSTM"
                }
            )
            st.session_state[f"logged_fus_img_{res['predicted_class']}_{res['leaf_width_cm']}"] = True
        except Exception:
            pass

    # --- ALUR VEKTOR LAPISAN FUSI AKTIF ---
    fv = res["fusion_vector_info"]
    st.html(f"""
    <div style="background: #f0fdf4; border: 1.5px solid #86efac; border-radius: 12px; padding: 12px 16px; margin-bottom: 14px; font-size: 0.86rem; color: #166534;">
        🔗 <strong>Alur Fusi Multimodal Aktif ({selected_plant_id}):</strong>
        Cabang Visual CNN 4-Lapis (<code>{fv['visual_cnn_dim']}-D</code>) <strong>⊕</strong>
        Cabang Sensor Tanah (<code>{fv['sensor_branch_dim']}-D/langkah</code>) ➔
        Lapisan Fusi Concatenation (<code>{fv['concatenated_dim']}-D → {fv['fused_representation_dim']}-D</code>) ➔
        LSTM Spatiotemporal (<code>Hidden {fv['lstm_hidden_dim']}</code>)
    </div>
    """)

    # --- CITRA ASLI vs GRAD-CAM CONV4 ---
    col_v1, col_v2 = st.columns(2, gap="large")
    with col_v1:
        st.markdown("#### 📷 Citra Masukan Daun Pakcoy")
        st.image(res["original_image"], use_container_width=True)
    with col_v2:
        gc_title = "Grad-CAM Lapisan conv4 (Cabang Visual CNN)" if res["is_true_gradcam"] else "Peta Fokus Daun"
        st.markdown(f"#### 🔥 {gc_title}")
        st.image(res["gradcam_image"], use_container_width=True)

    st.markdown("<br/>", unsafe_allow_html=True)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Kematangan Fusi CNN-LSTM", res["predicted_class"].replace("_", " "), f"Keyakinan {res['confidence']:.1f}%")
    k2.metric("Estimasi Dimensi Lebar Daun", f"{res['leaf_width_cm']:.2f} cm", f"Visual CNN: {res['visual_leaf_width_cm']:.2f} cm")
    k3.metric("Indeks Warna Daun (ExG)", f"{lc['exg']:.3f}", lc["status"])
    k4.metric("Proyeksi Hari +4 (LSTM)", f"{res['detailed_forecast_df']['maturity_level'].iloc[-1]:.1f}%", f"Lebar: {res['detailed_forecast_df']['leaf_width'].iloc[-1]:.2f} cm")

    # --- DETAIL DIMENSI DAUN (CM) & ANALISIS WARNA DAUN ---
    c_det1, c_det2 = st.columns(2, gap="medium")
    with c_det1:
        r_v, g_v, b_v = lc["rgb"]
        h_v, s_v, v_v = lc["hsv"]
        st.html(f"""
        <div style="background: #ffffff; border: 1.5px solid #bbf7d0; border-radius: 14px; padding: 18px 20px; height: 100%;">
            <h4 style="margin: 0 0 10px 0; color: #065f46;">📏 Estimasi Dimensi Lebar Daun (cm) &amp; Warna Daun</h4>
            <p style="font-size: 0.9rem; color: #334155; margin-bottom: 8px;">
                <strong>• Lebar Daun Terfusi (CNN-LSTM):</strong> <span style="color: #047857; font-weight: 800; font-size: 1.05rem;">{res['leaf_width_cm']:.2f} cm</span>
                (Cabang Visual CNN: {res['visual_leaf_width_cm']:.2f} cm)<br/>
                <span style="font-size: 0.82rem; color: #64748b;">Acuan Fase: Masa Pertumbuhan (&lt;5,6 cm) • Mendekati Panen (5,6–9,5 cm) • Siap Panen (≥9,6 cm).</span>
            </p>
            <p style="font-size: 0.9rem; color: #334155; margin-bottom: 8px;">
                <strong>• Analisis Warna Daun:</strong> <span style="color: #0284c7; font-weight: 800;">{lc['label']}</span> ({lc['status']})
            </p>
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 10px; font-size: 0.82rem;">
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 8px 10px;">
                    <strong>Profil RGB Rata-Rata:</strong><br/>R={r_v:.0f}, G={g_v:.0f}, B={b_v:.0f}
                </div>
                <div style="background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 8px 10px;">
                    <strong>Profil HSV Daun:</strong><br/>Hue={h_v:.1f}°, Sat={s_v:.1f}%, Val={v_v:.1f}%
                </div>
            </div>
        </div>
        """)
    with c_det2:
        vf = res["visual_features"]
        st.html(f"""
        <div style="background: #ffffff; border: 1.5px solid #bae6fd; border-radius: 14px; padding: 18px 20px; height: 100%;">
            <h4 style="margin: 0 0 10px 0; color: #0369a1;">🌿 Interpretasi Spatiotemporal &amp; Rekomendasi Media Tanah</h4>
            <p style="font-size: 0.88rem; color: #334155; margin-bottom: 8px;"><strong>Morfologi Daun:</strong> {vf['kondisi_daun']}</p>
            <p style="font-size: 0.88rem; color: #334155; margin-bottom: 8px;"><strong>Posisi Siklus (10 Semai + 28 Tanam):</strong> {vf['bentuk_kanopi']}</p>
            <div style="background: #f0fdf4; border: 1px solid #bbf7d0; border-radius: 10px; padding: 10px 12px; font-size: 0.86rem; color: #166534;">
                ✅ <strong>Rekomendasi:</strong> {vf['rekomendasi_visual']}
            </div>
        </div>
        """)

    # --- GRAFIK PROBABILITAS & PROYEKSI 4 HARI TERFUSI ---
    c_g1, c_g2 = st.columns(2)
    with c_g1:
        probs_df = pd.DataFrame([{"Fase Kematangan": k, "Probabilitas (%)": round(v * 100.0, 2)} for k, v in res["probabilities"].items()])
        fig_bar = go.Figure(go.Bar(
            x=probs_df["Probabilitas (%)"], y=probs_df["Fase Kematangan"], orientation="h",
            marker_color=["#10b981", "#f59e0b", "#0284c7"],
            text=[f"{v:.1f}%" for v in probs_df["Probabilitas (%)"]], textposition="outside"
        ))
        fig_bar.update_layout(title="Probabilitas Kematangan Fusi Multimodal CNN-LSTM", xaxis_range=[0, 112], height=250, template="plotly_white", margin=dict(l=10, r=20, t=35, b=10))
        st.plotly_chart(fig_bar, use_container_width=True)
    with c_g2:
        det_df = res["detailed_forecast_df"]
        fig_fc = go.Figure()
        fig_fc.add_trace(go.Scatter(x=[f"{r['day_label']} {r['time']}" for _, r in det_df.iterrows()], y=det_df["maturity_level"], mode="lines+markers", name="Kematangan (%)", line=dict(color="#059669", width=3)))
        fig_fc.update_layout(title="Proyeksi Kematangan 4 Hari ke Depan (Output LSTM)", yaxis_title="Kematangan (%)", height=250, template="plotly_white", margin=dict(l=10, r=20, t=35, b=10))
        st.plotly_chart(fig_fc, use_container_width=True)

    # --- RINGKASAN VALIDASI 5-FOLD (SINKRON TABEL 1) ---
    mc = _load_fusion_metrics()
    if mc and "fusion_cnn_lstm" in mc:
        ff = mc["fusion_cnn_lstm"]["fold_averaged"]
        uf = mc["unimodal_cnn_only"]["fold_averaged"]
        st.markdown("<h4 style='color: #065f46; margin-top: 8px;'>📑 Validasi Silang 5-Lipat Model Fusi Multimodal CNN-LSTM (Sinkron Tabel 1)</h4>", unsafe_allow_html=True)
        rows = [
            {
                "Model": "Fusi Multimodal CNN-LSTM (4-Layer CNN ⊕ Sensor → LSTM)",
                "Akurasi (%)": f"{ff['accuracy']*100:.2f} ± {ff['accuracy_std']*100:.2f}",
                "Presisi (%)": f"{ff['macro_precision']*100:.2f}",
                "Recall (%)": f"{ff['macro_recall']*100:.2f}",
                "Skor F1 (%)": f"{ff['macro_f1']*100:.2f}",
                "MAE Lebar Daun (cm)": f"{ff['leaf_width_mae_cm']:.4f}",
                "RMSE Lebar Daun (cm)": f"{ff['leaf_width_rmse_cm']:.4f}",
            },
            {
                "Model": "Unimodal Visual CNN 4-Lapisan Saja (Tanpa Fusi Sensor)",
                "Akurasi (%)": f"{uf['accuracy']*100:.2f} ± {uf['accuracy_std']*100:.2f}",
                "Presisi (%)": f"{uf['macro_precision']*100:.2f}",
                "Recall (%)": f"{uf['macro_recall']*100:.2f}",
                "Skor F1 (%)": f"{uf['macro_f1']*100:.2f}",
                "MAE Lebar Daun (cm)": f"{uf['leaf_width_mae_cm']:.4f}",
                "RMSE Lebar Daun (cm)": "-",
            }
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
