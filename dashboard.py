import os
import json
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from services.data_service import get_growth_history
from services.lstm_service import format_cycle_stage
from services.fusion_service import run_multimodal_fusion_inference
from web.sensor_panels import (
    render_simulation_controller,
    render_temperature_sensor_panel,
    handle_simulation_playback
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
METRICS_PATH = os.path.join(BASE_DIR, "results", "metrics.json")
ARCH_IMG_PATH = os.path.join(BASE_DIR, "results", "architecture_fusion.png")


def _load_metrics():
    if os.path.exists(METRICS_PATH):
        try:
            with open(METRICS_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


def _render_fusion_architecture_diagram():
    """Merender diagram arsitektur Fusi Multimodal CNN-LSTM secara visual dan jelas di dasbor."""
    st.markdown("<h3 style='color: #065f46; margin-top: 6px;'>🧩 Diagram Arsitektur Fusi Multimodal CNN-LSTM Spatiotemporal</h3>", unsafe_allow_html=True)
    st.html("""
    <div style="background: #ffffff; border: 1.5px solid #cbd5e1; border-radius: 16px; padding: 20px; margin-bottom: 16px; box-shadow: 0 4px 16px rgba(0,0,0,0.03);">
        <div style="display: grid; grid-template-columns: 1.35fr 0.25fr 1.1fr 0.25fr 1.0fr 0.25fr 1.15fr; align-items: center; gap: 8px; text-align: center;">
            <!-- Input & Branch Encoders -->
            <div style="display: flex; flex-direction: column; gap: 12px;">
                <div style="background: #ecfdf5; border: 1.5px solid #10b981; border-radius: 12px; padding: 12px;">
                    <div style="font-size: 0.72rem; font-weight: 800; color: #047857; text-transform: uppercase;">📷 Cabang Visual (CNN 4 Lapisan)</div>
                    <div style="font-size: 0.84rem; font-weight: 700; color: #064e3b; margin-top: 4px;">Citra Daun Pakcoy (96×96 RGB)</div>
                    <div style="font-size: 0.74rem; color: #334155; margin-top: 3px;">conv1(32) → conv2(64) → conv3(128) → conv4(256 + Grad-CAM)<br/><strong>Output: Vektor Fitur 64-D + Estimasi Lebar Daun (cm) &amp; Warna</strong></div>
                </div>
                <div style="background: #eff6ff; border: 1.5px solid #3b82f6; border-radius: 12px; padding: 12px;">
                    <div style="font-size: 0.72rem; font-weight: 800; color: #1d4ed8; text-transform: uppercase;">📡 Cabang Telemetri Sensor Tanah</div>
                    <div style="font-size: 0.84rem; font-weight: 700; color: #1e3a8a; margin-top: 4px;">Deret Angka 12 Langkah (10 Semai + 28 Tanam)</div>
                    <div style="font-size: 0.74rem; color: #334155; margin-top: 3px;">Kelembapan Tanah (&lt;50%), Suhu (°C), pH Larutan (5,8–6,5)<br/><strong>Output: Vektor Fitur Sensor 32-D / langkah</strong></div>
                </div>
            </div>

            <div style="font-size: 1.5rem; font-weight: 800; color: #0f172a;">➔</div>

            <!-- Fusion Layer -->
            <div style="background: #fef3c7; border: 2px solid #d97706; border-radius: 14px; padding: 16px 10px;">
                <div style="font-size: 0.74rem; font-weight: 800; color: #b45309; text-transform: uppercase;">🔗 Lapisan Fusi</div>
                <div style="font-size: 0.9rem; font-weight: 800; color: #78350f; margin-top: 4px;">Concatenation Layer</div>
                <div style="font-size: 0.75rem; color: #92400e; margin-top: 6px; line-height: 1.4;">
                    Menggabungkan:<br/>
                    <strong>64-D (Visual) ⊕ 32-D (Sensor)</strong><br/>
                    = 96-D → Representasi Terpadu <strong>64-D</strong>
                </div>
            </div>

            <div style="font-size: 1.5rem; font-weight: 800; color: #0f172a;">➔</div>

            <!-- LSTM -->
            <div style="background: #f5f3ff; border: 2px solid #7c3aed; border-radius: 14px; padding: 16px 10px;">
                <div style="font-size: 0.74rem; font-weight: 800; color: #6d28d9; text-transform: uppercase;">🧠 Pemodelan Temporal</div>
                <div style="font-size: 0.9rem; font-weight: 800; color: #4c1d95; margin-top: 4px;">LSTM 2-Lapis</div>
                <div style="font-size: 0.75rem; color: #5b21b6; margin-top: 6px; line-height: 1.4;">
                    Memori Spatiotemporal<br/>
                    Hidden 96 + Koneksi Residual
                </div>
            </div>

            <div style="font-size: 1.5rem; font-weight: 800; color: #0f172a;">➔</div>

            <!-- Output -->
            <div style="display: flex; flex-direction: column; gap: 10px;">
                <div style="background: #dcfce7; border: 1.5px solid #16a34a; border-radius: 12px; padding: 10px;">
                    <div style="font-size: 0.74rem; font-weight: 800; color: #166534;">🍃 Dimensi &amp; Kematangan</div>
                    <div style="font-size: 0.75rem; color: #14532d; margin-top: 3px;">Estimasi Lebar Daun (cm), Warna Daun &amp; 3 Fase</div>
                </div>
                <div style="background: #e0f2fe; border: 1.5px solid #0284c7; border-radius: 12px; padding: 10px;">
                    <div style="font-size: 0.74rem; font-weight: 800; color: #0369a1;">📈 Prediksi 4 Hari</div>
                    <div style="font-size: 0.75rem; color: #0c4a6e; margin-top: 3px;">Tren Kematangan, Lebar Daun, Kelembapan, Suhu &amp; pH</div>
                </div>
            </div>
        </div>
    </div>
    """)
    if os.path.exists(ARCH_IMG_PATH):
        with st.expander("🖼️ Lihat Diagram Arsitektur Resolusi Cetak (300-DPI untuk Jurnal)", expanded=False):
            st.image(ARCH_IMG_PATH, caption="Diagram Arsitektur Fusi Multimodal CNN-LSTM Spatiotemporal", use_container_width=True)


def render_dashboard(selected_plant_id: str):
    history_df = get_growth_history(selected_plant_id, limit=5000)
    if len(history_df) == 0:
        st.warning("Data observasi belum tersedia untuk tanaman ini.")
        return

    st.html("""
    <div class="hero-container">
        <div class="hero-badge">🌱 Media Tanah • Penyiraman Otomatis (&lt;50,0%) • pH Larutan (5,8–6,5)</div>
        <h1 class="hero-title" style="font-size: 1.75rem; line-height: 1.25;">
            Fusi Multimodal CNN-LSTM untuk Estimasi Dimensi Daun dan Pemodelan Kematangan Pakcoy secara Spatiotemporal
        </h1>
        <p class="hero-subtitle">
            Menyatukan ekstraksi fitur visual daun (CNN 4 Lapisan + Grad-CAM) dan deret telemetri sensor media tanah
            (minimal 10 hari semai/adaptasi menuju 28 hari utuh masa tanam) pada Lapisan Fusi sebelum dimodelkan oleh
            LSTM untuk estimasi lebar daun (cm) dan prediksi kematangan hingga 4 hari ke depan.
        </p>
    </div>
    """)

    # --- 1. DIAGRAM ARSITEKTUR FUSI MULTIMODAL CNN-LSTM ---
    _render_fusion_architecture_diagram()

    # --- 2. SIMULASI TELEMETRI MEDIA TANAH ---
    if "sim_playing" not in st.session_state:
        st.session_state["sim_playing"] = False

    sim_obs, sim_idx = render_simulation_controller(history_df, selected_plant_id, key_prefix="dash")
    latest_obs = sim_obs
    day_val = int(latest_obs.get("day", 1))
    dap_val = int(latest_obs.get("dap", max(0, day_val - 10)))
    cur_moist = float(latest_obs.get("soil_moisture", 55.0))
    cur_temp = float(latest_obs.get("temperature", 26.0))
    cur_ph = float(latest_obs.get("ph_level", 6.15))
    ph_pump_on = str(latest_obs.get("ph_pump_status", "OFF")) == "ON"
    leaf_w = float(latest_obs.get("leaf_width", 5.0))
    leaf_exg = float(latest_obs.get("leaf_color_index", 0.28))

    pump_db_status = latest_obs.get("pump_status", "OFF")
    if "manual_pump_override" in st.session_state:
        pump_active = st.session_state["manual_pump_override"]
    else:
        pump_active = (cur_moist < 50.0) or (pump_db_status == "ON")

    pump_status_text = "AKTIF (MENYIRAM 💧)" if pump_active else "STANDBY (MATI ⏸️)"
    pump_card_bg = "#ecfdf5" if pump_active else "#f8fafc"
    pump_border = "#10b981" if pump_active else "#cbd5e1"
    pump_title_color = "#047857" if pump_active else "#475569"

    # --- 3. SIKLUS BUDIDAYA (10 HARI SEMAI/ADAPTASI + 28 HARI TANAM) ---
    cycle_pct = min(round((day_val / 38.0) * 100.0, 1), 100.0)
    bar_color = "#ef4444" if day_val >= 38 else ("#f59e0b" if day_val >= 32 else "linear-gradient(90deg, #10b981 0%, #059669 100%)")
    hst_label, stage_label = format_cycle_stage(day_val)

    st.html(f"""
    <div style="background: #ffffff; border-radius: 14px; padding: 16px 20px; border: 1px solid #e2e8f0; margin-bottom: 18px;">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; flex-wrap: wrap; gap: 8px;">
            <div>
                <strong style="color: #064e3b; font-size: 1.02rem;">⏱️ Siklus Budidaya Media Tanah: Minimal 10 Hari Semai/Adaptasi + 28 Hari Utuh Masa Tanam</strong>
            </div>
            <span style="background: #ecfdf5; color: #047857; font-weight: 800; padding: 4px 10px; border-radius: 6px; font-size: 0.8rem; border: 1px solid #a7f3d0;">
                Hari ke-{day_val}/38 • {hst_label} ({stage_label})
            </span>
        </div>
        <div style="background: #e2e8f0; border-radius: 9999px; height: 10px; overflow: hidden; margin: 8px 0;">
            <div style="background: {bar_color}; width: {cycle_pct}%; height: 100%; border-radius: 9999px;"></div>
        </div>
        <div style="display: flex; justify-content: space-between; font-size: 0.78rem; color: #64748b; font-weight: 600;">
            <span>Hari 1 (Semai/Adaptasi)</span>
            <span style="color: #1d4ed8;">Hari 10 (Pindah Tanam)</span>
            <span>Hari 22 (12 HST)</span>
            <span>Hari 32 (22 HST Panen)</span>
            <span style="color: #b91c1c; font-weight: 800;">Hari 38 (28 HST Puncak)</span>
        </div>
    </div>
    """)

    # --- 3.5 STATUS REAL-TIME & DIAGNOSIS MEDIA TANAH (DIPERTAHANKAN DI DASHBOARD) ---
    st.markdown(f"<h3 style='color: #065f46;'>📌 Status Real-Time &amp; Diagnosis Media Tanah: {selected_plant_id}</h3>", unsafe_allow_html=True)
    col_stat1, col_stat2 = st.columns([1.8, 1.2])

    with col_stat1:
        harvest_advice = (
            "Bibit berada pada masa semai minimal 10 hari sebelum pindah tanam ke media tanah."
            if day_val <= 10 else
            ("Siklus 10 hari semai + 28 hari tanam telah selesai. Segera panen hari ini!"
             if day_val >= 38 else
             (f"Jendela panen prima ({dap_val} HST). Lebar daun {leaf_w:.2f} cm siap panen."
              if day_val >= 32 else
              f"Pertumbuhan di media tanah berjalan optimal ({dap_val}/28 HST, sisa {28 - dap_val} hari ke puncak panen)."))
        )
        st.html(f"""
        <div class="plant-card" style="border-left: 5px solid #059669; background: #ffffff; border-radius: 12px; padding: 18px 20px; border: 1px solid #e2e8f0; box-shadow: 0 4px 16px rgba(0,0,0,0.03);">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
                <h4 style="margin: 0; color: #064e3b; font-size: 1.15rem;">🌿 Diagnostik Tanaman Media Tanah</h4>
                <span class="status-badge" style="background: #dcfce7; color: #166534; font-size: 0.78rem; font-weight: 700; padding: 4px 12px; border-radius: 9999px;">
                    ● Tanah: {latest_obs.get('soil_condition', 'Optimal')}
                </span>
            </div>
            <p style="color: #334155; font-size: 0.92rem; margin-bottom: 8px; line-height: 1.5;">
                <strong>Batch Aktif:</strong> <span style="color: #047857; font-weight: 700;">{selected_plant_id}</span> |
                <strong>Lini Masa:</strong> Hari ke-{day_val}/38 ({hst_label}) • Pukul {latest_obs.get('time', '12:00')} WIB
            </p>
            <p style="color: #334155; font-size: 0.92rem; margin-bottom: 12px; line-height: 1.5;">
                <strong>Fase:</strong> <em>{stage_label}</em> |
                <strong>Lebar Daun:</strong> <strong>{leaf_w:.2f} cm</strong> |
                <strong>Indeks Warna (ExG):</strong> <strong>{leaf_exg:.3f}</strong> |
                <strong>Kematangan:</strong> <strong>{latest_obs.get('maturity_level', 50.0):.1f}%</strong>
            </p>
            <div style="background: {'#fef2f2' if day_val >= 38 else '#f0fdf4'}; border: 1px solid {'#fecaca' if day_val >= 38 else '#bbf7d0'}; border-radius: 10px; padding: 10px 14px; margin-top: 12px; font-size: 0.88rem; color: {'#991b1b' if day_val >= 38 else '#166534'};">
                {'🚨' if day_val >= 38 else '✅'} <strong>Status Siklus (10+28 Hari):</strong> {harvest_advice}
            </div>
        </div>
        """)

    with col_stat2:
        st.html(f"""
        <div class="plant-card" style="border-left: 5px solid #0284c7; background: #ffffff; border-radius: 12px; padding: 18px 20px; border: 1px solid #e2e8f0; box-shadow: 0 4px 16px rgba(0,0,0,0.03);">
            <h4 style="margin: 0 0 12px 0; color: #0369a1; font-size: 1.15rem;">💡 Parameter Ideal Media Tanah</h4>
            <div style="display: flex; flex-direction: column; gap: 8px; font-size: 0.88rem;">
                <div style="display: flex; justify-content: space-between; padding: 6px 10px; background: #ecfdf5; border-radius: 8px;">
                    <span style="color: #047857; font-weight: 600;">⏱️ Siklus Total</span>
                    <strong style="color: #059669;">10 Semai + 28 Tanam</strong>
                </div>
                <div style="display: flex; justify-content: space-between; padding: 6px 10px; background: #f0f9ff; border-radius: 8px;">
                    <span style="color: #0369a1; font-weight: 600;">💧 Kelembapan Tanah</span>
                    <strong style="color: #0284c7;">50,0% – 65,0%</strong>
                </div>
                <div style="display: flex; justify-content: space-between; padding: 6px 10px; background: #f5f3ff; border-radius: 8px;">
                    <span style="color: #6d28d9; font-weight: 600;">🧬 pH Larutan / Tanah</span>
                    <strong style="color: #7c3aed;">{cur_ph:.2f} (Target 5,8–6,5)</strong>
                </div>
                <div style="display: flex; justify-content: space-between; padding: 6px 10px; background: #fffbeb; border-radius: 8px;">
                    <span style="color: #b45309; font-weight: 600;">🌡️ Suhu Lingkungan</span>
                    <strong style="color: #d97706;">22,0°C – 28,5°C</strong>
                </div>
            </div>
        </div>
        """)

    st.markdown("<br/>", unsafe_allow_html=True)

    # --- 4. STATUS KENDALI PENYIRAMAN (<50%) & PH LARUTAN (5,8–6,5) ---
    col_p1, col_p2 = st.columns([1.65, 1.15])
    with col_p1:
        st.html(f"""
        <div style="background: {pump_card_bg}; border: 2px solid {pump_border}; border-radius: 14px; padding: 16px 20px;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
                <h4 style="margin: 0; color: {pump_title_color}; font-size: 1.18rem; font-weight: 800;">🚰 Kendali Penyiraman Media Tanah: {pump_status_text}</h4>
                <span style="background: {'#d1fae5' if pump_active else '#e2e8f0'}; color: {'#065f46' if pump_active else '#334155'}; font-size: 0.78rem; font-weight: 800; padding: 4px 10px; border-radius: 8px;">
                    {'RELAY ON' if pump_active else 'STANDBY'}
                </span>
            </div>
            <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px;">
                <div style="background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 9px; text-align: center;">
                    <div style="font-size: 0.68rem; color: #64748b; font-weight: 700;">KELEMBAPAN TANAH</div>
                    <div style="font-size: 1.1rem; font-weight: 800; color: {'#0284c7' if cur_moist >= 50 else '#dc2626'};">{cur_moist:.1f}%</div>
                    <div style="font-size: 0.68rem; color: #64748b;">Ambang &lt;50,0%</div>
                </div>
                <div style="background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 9px; text-align: center;">
                    <div style="font-size: 0.68rem; color: #64748b; font-weight: 700;">PH LARUTAN / MEDIA</div>
                    <div style="font-size: 1.1rem; font-weight: 800; color: #7c3aed;">{cur_ph:.2f}</div>
                    <div style="font-size: 0.68rem; color: #64748b;">Target 5,8–6,5 ({'ON' if ph_pump_on else 'OK'})</div>
                </div>
                <div style="background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 9px; text-align: center;">
                    <div style="font-size: 0.68rem; color: #64748b; font-weight: 700;">DIMENSI DAUN</div>
                    <div style="font-size: 1.1rem; font-weight: 800; color: #059669;">{leaf_w:.2f} cm</div>
                    <div style="font-size: 0.68rem; color: #64748b;">ExG {leaf_exg:.3f}</div>
                </div>
                <div style="background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 9px; text-align: center;">
                    <div style="font-size: 0.68rem; color: #64748b; font-weight: 700;">SUHU UDARA</div>
                    <div style="font-size: 1.1rem; font-weight: 800; color: #d97706;">{cur_temp:.1f}°C</div>
                    <div style="font-size: 0.68rem; color: #64748b;">Ideal 22–28,5°C</div>
                </div>
            </div>
        </div>
        """)
    with col_p2:
        c_b1, c_b2 = st.columns(2)
        with c_b1:
            if st.button("💧 Nyalakan Penyiraman", use_container_width=True, type="primary" if not pump_active else "secondary"):
                st.session_state["manual_pump_override"] = True
                st.rerun()
        with c_b2:
            if st.button("⏹️ Matikan Pompa", use_container_width=True):
                st.session_state["manual_pump_override"] = False
                st.rerun()
        if st.button("🔄 Mode Otomatis (<50,0% ON)", use_container_width=True):
            st.session_state.pop("manual_pump_override", None)
            st.rerun()

    # --- 5. HASIL INFERENSI FUSI MULTIMODAL & GRAFIK PREDIKSI 4 HARI KE DEPAN ---
    st.markdown("<h3 style='color: #065f46; margin-top: 22px;'>📈 Prediksi Spatiotemporal Fusi Multimodal CNN-LSTM (4 Hari ke Depan)</h3>", unsafe_allow_html=True)
    fus = run_multimodal_fusion_inference(selected_plant_id)
    if fus:
        det_df = fus["detailed_forecast_df"]
        f_k1, f_k2, f_k3, f_k4 = st.columns(4)
        f_k1.metric("Kematangan Fusi CNN-LSTM", fus["predicted_class"].replace("_", " "), f"Keyakinan {fus['confidence']:.1f}%")
        f_k2.metric("Estimasi Lebar Daun Terfusi", f"{fus['leaf_width_cm']:.2f} cm", f"Cabang CNN: {fus['visual_leaf_width_cm']:.2f} cm")
        f_k3.metric("Analisis Warna Daun", fus["leaf_color"]["status"], f"Indeks ExG {fus['leaf_color']['exg']:.3f}")
        f_k4.metric("Vektor Lapisan Fusi", "64-D ⊕ 32-D → 64-D", "LSTM 2-Lapis (4 Hari)")

        c_fc1, c_fc2 = st.columns(2)
        fx = [f"{r['day_label']} {r['time']}" for _, r in det_df.iterrows()]
        with c_fc1:
            fig_mat_fc = go.Figure()
            fig_mat_fc.add_trace(go.Scatter(x=fx, y=det_df["maturity_level"], mode="lines+markers", name="Kematangan (%)", line=dict(color="#059669", width=3)))
            fig_mat_fc.update_layout(title="Prediksi Kematangan Pakcoy 4 Hari ke Depan (Fusi CNN-LSTM)", xaxis_title="Horizon 4 Hari", yaxis_title="Kematangan (%)", template="plotly_white", height=300, margin=dict(l=15, r=15, t=40, b=15))
            st.plotly_chart(fig_mat_fc, use_container_width=True)
        with c_fc2:
            fig_lw_fc = go.Figure()
            fig_lw_fc.add_trace(go.Scatter(x=fx, y=det_df["leaf_width"], mode="lines+markers", name="Lebar Daun (cm)", line=dict(color="#0284c7", width=3), marker=dict(symbol="diamond", size=7)))
            fig_lw_fc.add_hline(y=9.6, line_dash="dot", line_color="#f59e0b", annotation_text="Ambang Siap Panen (9,6 cm)")
            fig_lw_fc.update_layout(title="Prediksi Dimensi Lebar Daun (cm) 4 Hari ke Depan", xaxis_title="Horizon 4 Hari", yaxis_title="Lebar Daun (cm)", template="plotly_white", height=300, margin=dict(l=15, r=15, t=40, b=15))
            st.plotly_chart(fig_lw_fc, use_container_width=True)

        st.dataframe(fus["daily_summary_df"], use_container_width=True, hide_index=True)

    # --- 6. TABEL 1 & TABEL 2 VALIDASI SILANG 5-FOLD (SIAP SALIN KE JURNAL) ---
    metrics = _load_metrics()
    if metrics and "multimodal_classification" in metrics:
        st.markdown("<h3 style='color: #065f46; margin-top: 22px;'>📊 Tabel 1. Evaluasi Validasi Silang 5-Lipat Model Fusi Multimodal CNN-LSTM (Siap Salin ke Jurnal)</h3>", unsafe_allow_html=True)
        mc = metrics["multimodal_classification"]
        ff = mc["fusion_cnn_lstm"]["fold_averaged"]
        fp = mc["fusion_cnn_lstm"]["pooled_from_confusion_matrix"]["per_class"]
        uf = mc["unimodal_cnn_only"]["fold_averaged"]

        t1_rows = [
            {
                "Model / Kelas Evaluasi": "Fusi Multimodal CNN-LSTM (5-Fold ± SD)",
                "Akurasi (%)": f"{ff['accuracy']*100:.2f} ± {ff['accuracy_std']*100:.2f}",
                "Presisi (%)": f"{ff['macro_precision']*100:.2f} ± {ff['macro_precision_std']*100:.2f}",
                "Recall (%)": f"{ff['macro_recall']*100:.2f} ± {ff['macro_recall_std']*100:.2f}",
                "Skor F1 (%)": f"{ff['macro_f1']*100:.2f} ± {ff['macro_f1_std']*100:.2f}",
                "MAE Lebar Daun (cm)": f"{ff['leaf_width_mae_cm']:.4f}",
                "RMSE Lebar Daun (cm)": f"{ff['leaf_width_rmse_cm']:.4f}",
                "Jendela Uji (N)": mc["total_fused_windows"],
            },
            {
                "Model / Kelas Evaluasi": "  - Kelas Masa Pertumbuhan (Fusi)",
                "Akurasi (%)": "-",
                "Presisi (%)": f"{fp['Masa_Pertumbuhan']['precision']*100:.2f}",
                "Recall (%)": f"{fp['Masa_Pertumbuhan']['recall']*100:.2f}",
                "Skor F1 (%)": f"{fp['Masa_Pertumbuhan']['f1_score']*100:.2f}",
                "MAE Lebar Daun (cm)": "-",
                "RMSE Lebar Daun (cm)": "-",
                "Jendela Uji (N)": fp["Masa_Pertumbuhan"]["support"],
            },
            {
                "Model / Kelas Evaluasi": "  - Kelas Mendekati Panen (Fusi)",
                "Akurasi (%)": "-",
                "Presisi (%)": f"{fp['Mendekati_Panen']['precision']*100:.2f}",
                "Recall (%)": f"{fp['Mendekati_Panen']['recall']*100:.2f}",
                "Skor F1 (%)": f"{fp['Mendekati_Panen']['f1_score']*100:.2f}",
                "MAE Lebar Daun (cm)": "-",
                "RMSE Lebar Daun (cm)": "-",
                "Jendela Uji (N)": fp["Mendekati_Panen"]["support"],
            },
            {
                "Model / Kelas Evaluasi": "  - Kelas Siap Panen (Fusi)",
                "Akurasi (%)": "-",
                "Presisi (%)": f"{fp['Siap_Panen']['precision']*100:.2f}",
                "Recall (%)": f"{fp['Siap_Panen']['recall']*100:.2f}",
                "Skor F1 (%)": f"{fp['Siap_Panen']['f1_score']*100:.2f}",
                "MAE Lebar Daun (cm)": "-",
                "RMSE Lebar Daun (cm)": "-",
                "Jendela Uji (N)": fp["Siap_Panen"]["support"],
            },
            {
                "Model / Kelas Evaluasi": "Unimodal Visual CNN 4-Lapisan Saja (5-Fold ± SD)",
                "Akurasi (%)": f"{uf['accuracy']*100:.2f} ± {uf['accuracy_std']*100:.2f}",
                "Presisi (%)": f"{uf['macro_precision']*100:.2f} ± {uf['macro_precision_std']*100:.2f}",
                "Recall (%)": f"{uf['macro_recall']*100:.2f} ± {uf['macro_recall_std']*100:.2f}",
                "Skor F1 (%)": f"{uf['macro_f1']*100:.2f} ± {uf['macro_f1_std']*100:.2f}",
                "MAE Lebar Daun (cm)": f"{uf['leaf_width_mae_cm']:.4f}",
                "RMSE Lebar Daun (cm)": "-",
                "Jendela Uji (N)": mc["total_fused_windows"],
            },
        ]
        st.dataframe(pd.DataFrame(t1_rows), use_container_width=True, hide_index=True)

        ts_m = metrics.get("timeseries_forecasting", {})
        if "maturity_level" in ts_m:
            st.markdown("<h4 style='color: #065f46; margin-top: 14px;'>📋 Tabel 2. Evaluasi Prediksi Spatiotemporal 4 Hari ke Depan (5-Fold Cross-Validation)</h4>", unsafe_allow_html=True)
            t2_rows = []
            for key, lbl in [
                ("maturity_level", "Tingkat Kematangan (%)"),
                ("leaf_width", "Dimensi Lebar Daun (cm)"),
                ("soil_moisture", "Kelembapan Tanah (%)"),
                ("temperature", "Suhu Udara (°C)"),
                ("ph_level", "pH Larutan / Media"),
            ]:
                if key in ts_m:
                    for mk, mlbl in [
                        ("model_fusion_cnn_lstm", "Fusi Multimodal CNN-LSTM"),
                        ("model_unimodal_lstm", "Unimodal Sensor LSTM"),
                        ("model_ridge", "Regresi Ridge"),
                        ("baseline_naive_persistence", "Persistensi Naif"),
                    ]:
                        mv = ts_m[key].get(mk)
                        if mv:
                            t2_rows.append({
                                "Parameter": lbl,
                                "Model": mlbl,
                                "MAE": f"{mv['mae']:.4f}",
                                "RMSE": f"{mv['rmse']:.4f}",
                                "R²": f"{mv['r2']:.4f}"
                            })
            st.dataframe(pd.DataFrame(t2_rows), use_container_width=True, hide_index=True)

    # --- 7. PANEL SUHU LINGKUNGAN ---
    st.markdown("<h3 style='color: #065f46; margin-top: 14px;'>🌡️ Panel Sensor Suhu Lingkungan</h3>", unsafe_allow_html=True)
    render_temperature_sensor_panel(history_df, sim_idx)
    handle_simulation_playback(history_df)
