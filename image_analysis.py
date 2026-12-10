import os
import glob
import json
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from services.cnn_service import analyze_image_with_gradcam
from services.data_service import get_latest_observation, add_activity_log

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
METRICS_PATH = os.path.join(BASE_DIR, "results", "metrics.json")


def _load_cnn_metrics():
    if os.path.exists(METRICS_PATH):
        try:
            with open(METRICS_PATH, "r", encoding="utf-8") as f:
                return json.load(f).get("image_classification", {})
        except Exception:
            return {}
    return {}


def render_image_analysis(selected_plant_id: str = "PCK-FULL38"):
    st.html("""
    <div style="margin-bottom: 12px;">
        <h1 style="color: #0f172a; font-size: 1.85rem; font-weight: 800; margin: 0 0 6px 0; letter-spacing: -0.5px;">
            Analisis Daun Pakcoy Berbasis CNN (Lebar Daun cm &amp; Warna Daun)
        </h1>
        <p style="color: #64748b; font-size: 0.95rem; margin: 0; line-height: 1.5;">
            Model <strong>Convolutional Neural Network (PakcoyCNN 4-Blok)</strong> mendeteksi dan memprediksi kematangan pakcoy
            media tanah berdasarkan <strong>ukuran lebar daun (cm)</strong> dan <strong>analisis warna daun</strong> (RGB, HSV, Indeks Kehijauan ExG),
            dilengkapi visualisasi peta fokus <strong>Grad-CAM</strong> pada lapisan <code>conv4</code> (dilatih pada 1.600 citra simetris).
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

    # Pilih sampel default sesuai fase batch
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
            key="cnn_leaf_uploader",
            help="Unggah foto daun pakcoy untuk dianalisis lebar daun (cm), warna daun, dan fase kematangannya oleh CNN."
        )
    with c_up2:
        st.markdown("<div style='height: 24px;'></div>", unsafe_allow_html=True)
        with st.expander("🌿 Atau Pilih Sampel dari Dataset 1.600 Citra", expanded=False):
            sel_grp = st.selectbox("Pilih Fase Sampel:", list(sample_groups.keys()), key="cnn_sel_grp")
            folder = sample_groups[sel_grp]
            avail = sorted([os.path.basename(p) for p in glob.glob(os.path.join(folder, "*")) if p.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))])
            dataset_choice = None
            if avail:
                sel_img = st.selectbox("Pilih File Foto:", avail[:25], key="cnn_sel_img")
                dataset_choice = os.path.join(folder, sel_img)

    image_to_analyze = uploaded_file if uploaded_file is not None else (dataset_choice or default_sample)

    if image_to_analyze is None:
        st.info("Silakan unggah foto daun pakcoy atau pilih sampel dari dataset.")
        return

    res = analyze_image_with_gradcam(image_to_analyze)
    bio = res["biometrics"]
    lc = res["leaf_color"]

    st.session_state["latest_cnn_result"] = {
        "species": res["species_name"],
        "stage": res["predicted_label"],
        "leaf_width": res["leaf_width_cm"],
        "leaf_color": lc["label"],
        "status": lc["status"]
    }

    if f"logged_cnn_{res['predicted_class']}_{res['leaf_width_cm']}" not in st.session_state:
        try:
            add_activity_log(
                "CNN",
                "Analisis Daun CNN (Lebar cm & Warna Daun + Grad-CAM)",
                "Berhasil",
                {
                    "fase": res["predicted_class"],
                    "keyakinan": f"{res['confidence']:.1f}%",
                    "lebar_daun_cm": f"{res['leaf_width_cm']:.2f} cm",
                    "warna_daun": lc["label"],
                    "exg": lc["exg"]
                }
            )
            st.session_state[f"logged_cnn_{res['predicted_class']}_{res['leaf_width_cm']}"] = True
        except Exception:
            pass

    if not res["is_pakcoy"]:
        st.error(f"🚫 **BUKAN TANAMAN PAKCOY!** Model CNN mendeteksi citra ini sebagai **{res['species_name']}** (Keyakinan: **{res['confidence']:.1f}%**).")

        col_nv1, col_nv2 = st.columns(2, gap="large")
        with col_nv1:
            st.markdown("#### 📷 Citra Masukan")
            st.image(res["original_image"], use_container_width=True)
        with col_nv2:
            st.markdown("#### 🔥 Grad-CAM Verifikasi Spesies CNN")
            st.image(res["gradcam_image"], use_container_width=True)

        vf = res["visual_features"]
        st.html(f"""
        <div style="background: #fef2f2; border: 1.5px solid #fca5a5; border-radius: 14px; padding: 18px 20px; margin-top: 12px;">
            <h4 style="margin: 0 0 8px 0; color: #991b1b;">⚠️ Penolakan Spesies Non-Pakcoy oleh CNN</h4>
            <p style="font-size: 0.92rem; color: #7f1d1d; margin-bottom: 6px;"><strong>Hasil Deteksi:</strong> {res['species_name']} ({res['confidence']:.1f}%)</p>
            <p style="font-size: 0.9rem; color: #7f1d1d; margin-bottom: 6px;"><strong>Ciri Morfologi:</strong> {vf['kondisi_daun']}</p>
            <p style="font-size: 0.88rem; color: #991b1b; margin: 0;"><strong>Tindakan:</strong> {vf['rekomendasi_visual']}</p>
        </div>
        """)

        probs_df = pd.DataFrame([{"Spesies": k, "Probabilitas (%)": round(v * 100.0, 2)} for k, v in res["probabilities"].items()])
        fig_sp = go.Figure(go.Bar(
            x=probs_df["Probabilitas (%)"],
            y=probs_df["Spesies"],
            orientation="h",
            marker_color=["#dc2626" if k != "Pakcoy" else "#10b981" for k in probs_df["Spesies"]],
            text=[f"{v:.1f}%" for v in probs_df["Probabilitas (%)"]],
            textposition="outside"
        ))
        fig_sp.update_layout(title="Distribusi Probabilitas Verifikasi Spesies CNN", xaxis_range=[0, 112], height=240, template="plotly_white", margin=dict(l=10, r=20, t=35, b=10))
        st.plotly_chart(fig_sp, use_container_width=True)
        return

    # --- HASIL VISUAL: FOTO ASLI vs GRAD-CAM ---
    col_v1, col_v2 = st.columns(2, gap="large")
    with col_v1:
        st.markdown("#### 📷 Citra Masukan Daun Pakcoy")
        st.image(res["original_image"], use_container_width=True)
    with col_v2:
        gc_title = "Grad-CAM Lapisan conv4 (Fokus Spasial CNN)" if res["is_true_gradcam"] else "Peta Fokus Daun"
        st.markdown(f"#### 🔥 {gc_title}")
        st.image(res["gradcam_image"], use_container_width=True)

    # --- KARTU UTAMA: FASE, UKURAN LEBAR DAUN (CM), DAN ANALISIS WARNA DAUN ---
    st.markdown("<br/>", unsafe_allow_html=True)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Fase Prediksi CNN", res["predicted_class"].replace("_", " "), f"Keyakinan {res['confidence']:.1f}%")
    k2.metric("Ukuran Lebar Daun", f"{res['leaf_width_cm']:.2f} cm", bio["days_to_harvest"])
    k3.metric("Indeks Warna (ExG)", f"{lc['exg']:.3f}", lc["status"])
    k4.metric("Tutupan Daun Hijau", f"{bio['canopy_coverage_pct']:.1f}%", bio["estimated_cycle_range"])

    # --- PENJELASAN DETAIL LEBAR DAUN (CM) & ANALISIS WARNA DAUN ---
    c_det1, c_det2 = st.columns(2, gap="medium")
    with c_det1:
        r_v, g_v, b_v = lc["rgb"]
        h_v, s_v, v_v = lc["hsv"]
        st.html(f"""
        <div style="background: #ffffff; border: 1.5px solid #bbf7d0; border-radius: 14px; padding: 18px 20px; height: 100%;">
            <h4 style="margin: 0 0 10px 0; color: #065f46;">📏 Analisis Ukuran Lebar Daun (cm) &amp; Warna Daun</h4>
            <p style="font-size: 0.9rem; color: #334155; margin-bottom: 8px;">
                <strong>• Ukuran Lebar Daun Terdeteksi:</strong> <span style="color: #047857; font-weight: 800; font-size: 1.05rem;">{res['leaf_width_cm']:.2f} cm</span><br/>
                <span style="font-size: 0.82rem; color: #64748b;">Acuan Kematangan: Masa Pertumbuhan (&lt;5,6 cm) • Mendekati Panen (5,6–9,5 cm) • Siap Panen (≥9,6 cm).</span>
            </p>
            <p style="font-size: 0.9rem; color: #334155; margin-bottom: 8px;">
                <strong>• Klasifikasi Warna Daun:</strong> <span style="color: #0284c7; font-weight: 800;">{lc['label']}</span> ({lc['status']})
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
            <h4 style="margin: 0 0 10px 0; color: #0369a1;">🌿 Interpretasi Kematangan &amp; Rekomendasi Media Tanah</h4>
            <p style="font-size: 0.88rem; color: #334155; margin-bottom: 8px;">
                <strong>Kondisi Helai Daun:</strong> {vf['kondisi_daun']}
            </p>
            <p style="font-size: 0.88rem; color: #334155; margin-bottom: 8px;">
                <strong>Posisi Siklus (10+28 Hari):</strong> {vf['bentuk_kanopi']}
            </p>
            <div style="background: #f0fdf4; border: 1px solid #bbf7d0; border-radius: 10px; padding: 10px 12px; font-size: 0.86rem; color: #166534;">
                ✅ <strong>Rekomendasi Tindakan:</strong> {vf['rekomendasi_visual']}
            </div>
        </div>
        """)

    # --- PROBABILITAS 3 KELAS CNN ---
    st.markdown("<h4 style='color: #065f46; margin-top: 18px;'>📊 Distribusi Probabilitas Klasifikasi CNN</h4>", unsafe_allow_html=True)
    probs_df = pd.DataFrame([{"Fase Kematangan": k, "Probabilitas (%)": round(v * 100.0, 2)} for k, v in res["probabilities"].items()])
    fig_bar = go.Figure(go.Bar(
        x=probs_df["Probabilitas (%)"],
        y=probs_df["Fase Kematangan"],
        orientation="h",
        marker_color=["#10b981", "#f59e0b", "#0284c7"],
        text=[f"{v:.1f}%" for v in probs_df["Probabilitas (%)"]],
        textposition="outside"
    ))
    fig_bar.update_layout(xaxis_range=[0, 112], height=220, template="plotly_white", margin=dict(l=10, r=20, t=10, b=10))
    st.plotly_chart(fig_bar, use_container_width=True)

    # --- VALIDASI MODEL CNN (SINKRON DENGAN TABEL 1 JURNAL) ---
    ic = _load_cnn_metrics()
    if ic and "cnn_pakcoycnn" in ic:
        cnn_f = ic["cnn_pakcoycnn"]["fold_averaged"]
        lr_f = ic.get("baseline_color_logistic", {}).get("fold_averaged", {})
        st.markdown("<h4 style='color: #065f46; margin-top: 12px;'>📑 Ringkasan Validasi 5-Fold CNN (1.600 Citra — Sinkron Jurnal)</h4>", unsafe_allow_html=True)
        rows = [
            {
                "Model": "CNN PakcoyCNN 4-Blok (Lebar & Warna Daun)",
                "Akurasi (%)": f"{cnn_f['accuracy']*100:.2f} ± {cnn_f['accuracy_std']*100:.2f}",
                "Presisi (%)": f"{cnn_f['macro_precision']*100:.2f}",
                "Recall (%)": f"{cnn_f['macro_recall']*100:.2f}",
                "Skor F1 (%)": f"{cnn_f['macro_f1']*100:.2f}",
                "MAE Lebar Daun": f"{cnn_f.get('leaf_width_mae_cm', 0.0):.3f} cm",
                "Total Citra": ic.get("total_samples", 1600)
            }
        ]
        if lr_f:
            rows.append({
                "Model": "Acuan Regresi Logistik Warna (RGB/HSV)",
                "Akurasi (%)": f"{lr_f['accuracy']*100:.2f} ± {lr_f['accuracy_std']*100:.2f}",
                "Presisi (%)": f"{lr_f['macro_precision']*100:.2f}",
                "Recall (%)": f"{lr_f['macro_recall']*100:.2f}",
                "Skor F1 (%)": f"{lr_f['macro_f1']*100:.2f}",
                "MAE Lebar Daun": "-",
                "Total Citra": ic.get("total_samples", 1600)
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
