import os
import json
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from services.data_service import get_all_plants, get_growth_history
from services.lstm_service import predict_growth_4days, format_cycle_stage
from web.sensor_panels import (
    render_simulation_controller,
    render_temperature_sensor_panel,
    handle_simulation_playback
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
METRICS_PATH = os.path.join(BASE_DIR, "results", "metrics.json")


def _load_metrics():
    if os.path.exists(METRICS_PATH):
        try:
            with open(METRICS_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


def render_dashboard(selected_plant_id: str):
    history_df = get_growth_history(selected_plant_id, limit=5000)
    if len(history_df) == 0:
        st.warning("Data observasi belum tersedia untuk tanaman ini.")
        return

    st.warning("⚠️ **Prototipe Berbasis Data Simulasi — Budidaya Pakcoy Media Tanah (10 Hari Semai + 28 Hari Tanam • 1.600 Observasi & 1.600 Citra)**")

    st.html("""
    <div class="hero-container">
        <div class="hero-badge">🌱 Smart Pakcoy AI • Media Tanah, CNN, LSTM (4 Hari) &amp; Penyiraman Otomatis</div>
        <h1 class="hero-title">Dashboard Utama Budidaya Pakcoy Media Tanah</h1>
        <p class="hero-subtitle">
            Pemantauan siklus budidaya pakcoy media tanah 38 hari (10 hari masa semai sebelum pindah tanam + 28 hari masa budidaya)
            terintegrasi penyiraman otomatis (&lt;50,0%), stabilisasi pH tanah (5,8–6,5), peramalan LSTM 4 hari ke depan,
            serta klasifikasi CNN berbasis lebar daun (cm) dan warna daun.
        </p>
    </div>
    """)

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
    pump_badge_bg = "#d1fae5" if pump_active else "#e2e8f0"
    pump_badge_color = "#065f46" if pump_active else "#334155"

    # --- 2. PROGRESS SIKLUS 38 HARI (10 HARI SEMAI + 28 HARI TANAM) ---
    cycle_pct = min(round((day_val / 38.0) * 100.0, 1), 100.0)
    bar_color = "#ef4444" if day_val >= 38 else ("#f59e0b" if day_val >= 32 else "linear-gradient(90deg, #10b981 0%, #059669 100%)")
    hst_label, stage_label = format_cycle_stage(day_val)

    if day_val <= 10:
        urgency_badge = f"<span style='background: #eff6ff; color: #1d4ed8; font-weight: 800; padding: 4px 10px; border-radius: 6px; font-size: 0.8rem; border: 1px solid #bfdbfe;'>🌱 MASA SEMAI (Hari {day_val}/10 — Sisa {10 - day_val} Hari ke Pindah Tanam)</span>"
    elif day_val < 32:
        urgency_badge = f"<span style='background: #ecfdf5; color: #047857; font-weight: 800; padding: 4px 10px; border-radius: 6px; font-size: 0.8rem; border: 1px solid #a7f3d0;'>🌿 BUDIDAYA TANAH ({dap_val}/28 HST — Sisa {38 - day_val} Hari ke Panen)</span>"
    elif day_val < 38:
        urgency_badge = f"<span style='background: #fef3c7; color: #b45309; font-weight: 800; padding: 4px 10px; border-radius: 6px; font-size: 0.8rem; border: 1px solid #fde68a;'>🥬 JENDELA PANEN PRIMA ({dap_val}/28 HST — Sisa {38 - day_val} Hari)</span>"
    else:
        urgency_badge = "<span style='background: #fee2e2; color: #b91c1c; font-weight: 800; padding: 4px 10px; border-radius: 6px; font-size: 0.8rem; border: 1px solid #fca5a5;'>🚨 PUNCAK PANEN 28 HST (Hari ke-38 — Wajib Panen)</span>"

    st.html(f"""
    <div style="background: #ffffff; border-radius: 14px; padding: 16px 20px; border: 1px solid #e2e8f0; margin-bottom: 20px; box-shadow: 0 4px 16px -2px rgba(0,0,0,0.04);">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; flex-wrap: wrap; gap: 8px;">
            <div>
                <strong style="color: #064e3b; font-size: 1.02rem;">⏱️ Siklus Budidaya Pakcoy Media Tanah (38 Hari Utuh)</strong>
                <span style="color: #64748b; font-size: 0.85rem; margin-left: 8px;">(Minimal 10 Hari Semai + 28 Hari Masa Budidaya)</span>
            </div>
            {urgency_badge}
        </div>
        <div style="background: #e2e8f0; border-radius: 9999px; height: 10px; overflow: hidden; margin: 8px 0;">
            <div style="background: {bar_color}; width: {cycle_pct}%; height: 100%; border-radius: 9999px;"></div>
        </div>
        <div style="display: flex; justify-content: space-between; font-size: 0.78rem; color: #64748b; font-weight: 600;">
            <span>Hari 1 (Mulai Semai)</span>
            <span style="color: #1d4ed8;">Hari 10 (Pindah Tanam)</span>
            <span>Hari 22 (12 HST)</span>
            <span>Hari 32 (22 HST Panen)</span>
            <span style="color: #b91c1c; font-weight: 800;">Hari 38 (28 HST Puncak)</span>
        </div>
    </div>
    """)

    # --- 3. STATUS REAL-TIME & DIAGNOSIS ---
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
                    <span style="color: #6d28d9; font-weight: 600;">🧬 pH Tanah Terkini</span>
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

    # --- 4. STATUS POMPA PENYIRAMAN OTOMATIS & KONTROL PH TANAH ---
    st.markdown("<h3 style='color: #065f46;'>🚰 Kontrol Penyiraman Otomatis &amp; pH Media Tanah</h3>", unsafe_allow_html=True)
    col_pump1, col_pump2 = st.columns([1.6, 1.2])

    with col_pump1:
        st.html(f"""
        <div style="background: {pump_card_bg}; border: 2px solid {pump_border}; border-radius: 14px; padding: 18px 22px; box-shadow: 0 4px 16px rgba(0,0,0,0.04);">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
                <div style="display: flex; align-items: center; gap: 10px;">
                    <div style="font-size: 1.8rem;">{'🚿' if pump_active else '🚰'}</div>
                    <div>
                        <div style="font-size: 0.75rem; font-weight: 800; color: #64748b; text-transform: uppercase;">POMPA PENYIRAMAN MEDIA TANAH</div>
                        <h4 style="margin: 0; color: {pump_title_color}; font-size: 1.35rem; font-weight: 800;">{pump_status_text}</h4>
                    </div>
                </div>
                <span style="background: {pump_badge_bg}; color: {pump_badge_color}; font-size: 0.8rem; font-weight: 800; padding: 4px 12px; border-radius: 8px;">
                    {'RELAY ON' if pump_active else 'RELAY STANDBY'}
                </span>
            </div>
            <div style="display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 10px; margin-top: 14px;">
                <div style="background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px; text-align: center;">
                    <div style="font-size: 0.72rem; color: #64748b; font-weight: 700;">KELEMBAPAN TANAH</div>
                    <div style="font-size: 1.15rem; font-weight: 800; color: {'#0284c7' if cur_moist >= 50 else '#dc2626'}; margin-top: 2px;">{cur_moist:.1f}%</div>
                </div>
                <div style="background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px; text-align: center;">
                    <div style="font-size: 0.72rem; color: #64748b; font-weight: 700;">AMBANG PENYIRAMAN</div>
                    <div style="font-size: 1.15rem; font-weight: 800; color: #d97706; margin-top: 2px;">&lt; 50,0%</div>
                </div>
                <div style="background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px; text-align: center;">
                    <div style="font-size: 0.72rem; color: #64748b; font-weight: 700;">KOREKSI PH TANAH</div>
                    <div style="font-size: 1.05rem; font-weight: 800; color: #7c3aed; margin-top: 2px;">{cur_ph:.2f} ({'ON' if ph_pump_on else 'OK'})</div>
                </div>
            </div>
        </div>
        """)

    with col_pump2:
        st.html("""
        <div style="background: #ffffff; border: 1px solid #e2e8f0; border-radius: 14px; padding: 18px 20px; box-shadow: 0 4px 16px rgba(0,0,0,0.03);">
            <h4 style="margin: 0 0 10px 0; color: #0f172a; font-size: 1.05rem;">⚙️ Kontrol Manual Penyiraman</h4>
            <p style="font-size: 0.82rem; color: #64748b; margin-bottom: 12px;">
                Uji aktivasi pompa penyiraman media tanah secara manual di luar kendali otomatis:
            </p>
        </div>
        """)
        c_pbtn1, c_pbtn2 = st.columns(2)
        with c_pbtn1:
            if st.button("💧 Nyalakan Penyiraman", use_container_width=True, type="primary" if not pump_active else "secondary"):
                st.session_state["manual_pump_override"] = True
                st.rerun()
        with c_pbtn2:
            if st.button("⏹️ Matikan Pompa", use_container_width=True, type="secondary"):
                st.session_state["manual_pump_override"] = False
                st.rerun()
        if st.button("🔄 Kembalikan ke Mode Otomatis", use_container_width=True):
            st.session_state.pop("manual_pump_override", None)
            st.rerun()

    # --- 5. GRAFIK PREDIKSI LSTM 4 HARI KE DEPAN LANGSUNG DI DASHBOARD ---
    st.markdown("<h3 style='color: #065f46; margin-top: 26px;'>📈 Grafik Prediksi LSTM 4 Hari ke Depan (Langsung di Dasbor)</h3>", unsafe_allow_html=True)
    fc = predict_growth_4days(selected_plant_id)
    if fc:
        det_df = fc["detailed_forecast_df"]
        c_fc1, c_fc2 = st.columns(2)
        with c_fc1:
            fig_fc_m = go.Figure()
            fig_fc_m.add_trace(go.Scatter(
                x=[f"{r['day_label']} {r['time']}" for _, r in det_df.iterrows()],
                y=det_df["soil_moisture"],
                mode="lines+markers",
                name="Prediksi Kelembapan Tanah (%)",
                line=dict(color="#0284c7", width=3),
                marker=dict(size=7)
            ))
            fig_fc_m.add_hrect(y0=50.0, y1=65.0, line_width=0, fillcolor="#10b981", opacity=0.14, annotation_text="Optimal 50–65%")
            fig_fc_m.update_layout(
                title="Prediksi Kelembapan Tanah 4 Hari ke Depan (LSTM)",
                xaxis_title="Horizon 4 Hari (12 Langkah)",
                yaxis_title="Kelembapan Tanah (%)",
                template="plotly_white",
                height=310,
                margin=dict(l=15, r=15, t=40, b=15)
            )
            st.plotly_chart(fig_fc_m, use_container_width=True)

        with c_fc2:
            fig_fc_lw = go.Figure()
            fig_fc_lw.add_trace(go.Scatter(
                x=[f"{r['day_label']} {r['time']}" for _, r in det_df.iterrows()],
                y=det_df["leaf_width"],
                mode="lines+markers",
                name="Prediksi Lebar Daun (cm)",
                line=dict(color="#059669", width=3),
                marker=dict(size=7, symbol="diamond")
            ))
            fig_fc_lw.add_hline(y=9.6, line_dash="dot", line_color="#f59e0b", annotation_text="Ambang Siap Panen (9,6 cm)")
            fig_fc_lw.update_layout(
                title="Prediksi Lebar Daun (cm) 4 Hari ke Depan (LSTM)",
                xaxis_title="Horizon 4 Hari (12 Langkah)",
                yaxis_title="Lebar Daun (cm)",
                template="plotly_white",
                height=310,
                margin=dict(l=15, r=15, t=40, b=15)
            )
            st.plotly_chart(fig_fc_lw, use_container_width=True)

        st.dataframe(fc["daily_summary_df"], use_container_width=True, hide_index=True)

    # --- 6. GRAFIK KELEMBAPAN & PH TANAH BERJALAN ---
    st.markdown("<h3 style='color: #065f46; margin-top: 22px;'>🌊 Dinamika Kelembapan &amp; pH Media Tanah (1.600 Observasi)</h3>", unsafe_allow_html=True)
    window_size = 50
    start_w = max(0, sim_idx - window_size + 1)
    stream_df = history_df.iloc[start_w:sim_idx + 1].copy()
    stream_x = [f"H{r['day']} {r['time']}" for _, r in stream_df.iterrows()]

    c_soil1, c_soil2 = st.columns(2)
    with c_soil1:
        fig_moist = go.Figure()
        fig_moist.add_trace(go.Scatter(x=stream_x, y=stream_df["soil_moisture"], mode="lines+markers", name="Kelembapan Tanah (%)", line=dict(color="#0284c7", width=2.5)))
        fig_moist.add_hrect(y0=50, y1=65, line_width=0, fillcolor="#10b981", opacity=0.14)
        fig_moist.add_hline(y=50.0, line_dash="dash", line_color="#ef4444", line_width=1.5)
        fig_moist.update_layout(title="Kelembapan Media Tanah (%)", height=290, template="plotly_white", margin=dict(l=15, r=15, t=35, b=15))
        st.plotly_chart(fig_moist, use_container_width=True)
    with c_soil2:
        fig_ph = go.Figure()
        fig_ph.add_trace(go.Scatter(x=stream_x, y=stream_df["ph_level"], mode="lines+markers", name="pH Tanah", line=dict(color="#7c3aed", width=2.5)))
        fig_ph.add_hrect(y0=5.8, y1=6.5, line_width=0, fillcolor="#10b981", opacity=0.14)
        fig_ph.update_layout(title="Dinamika pH Media Tanah (Target 5,8–6,5)", height=290, template="plotly_white", margin=dict(l=15, r=15, t=35, b=15))
        st.plotly_chart(fig_ph, use_container_width=True)

    # --- 7. TABEL 1 & RINGKASAN EVALUASI MODEL (SINKRON 100% DENGAN JURNAL) ---
    metrics = _load_metrics()
    if metrics and "image_classification" in metrics:
        st.markdown("<h3 style='color: #065f46; margin-top: 22px;'>📊 Tabel 1. Validasi Performa Model CNN &amp; LSTM (Sinkron dengan Jurnal)</h3>", unsafe_allow_html=True)
        ic = metrics["image_classification"]
        cnn_f = ic.get("cnn_pakcoycnn", {}).get("fold_averaged", {})
        cnn_p = ic.get("cnn_pakcoycnn", {}).get("pooled_from_confusion_matrix", {})
        lr_f = ic.get("baseline_color_logistic", {}).get("fold_averaged", {})

        if cnn_f:
            t1_rows = [
                {
                    "Model / Kelas Evaluasi": "CNN PakcoyCNN 4-Blok (Rerata 5-Fold ± SD)",
                    "Akurasi (%)": f"{cnn_f['accuracy']*100:.2f} ± {cnn_f['accuracy_std']*100:.2f}",
                    "Presisi (%)": f"{cnn_f['macro_precision']*100:.2f} ± {cnn_f['macro_precision_std']*100:.2f}",
                    "Recall (%)": f"{cnn_f['macro_recall']*100:.2f} ± {cnn_f['macro_recall_std']*100:.2f}",
                    "Skor F1 (%)": f"{cnn_f['macro_f1']*100:.2f} ± {cnn_f['macro_f1_std']*100:.2f}",
                    "Jumlah Citra (N)": f"{ic.get('total_samples', 1600)}"
                }
            ]
            per_cls = cnn_p.get("per_class", {})
            for cname, label_id in [("Masa_Pertumbuhan", "  - Masa Pertumbuhan (CNN)"), ("Mendekati_Panen", "  - Mendekati Panen (CNN)"), ("Siap_Panen", "  - Siap Panen (CNN)")]:
                if cname in per_cls:
                    c_m = per_cls[cname]
                    t1_rows.append({
                        "Model / Kelas Evaluasi": label_id,
                        "Akurasi (%)": "-",
                        "Presisi (%)": f"{c_m['precision']*100:.2f}",
                        "Recall (%)": f"{c_m['recall']*100:.2f}",
                        "Skor F1 (%)": f"{c_m['f1_score']*100:.2f}",
                        "Jumlah Citra (N)": f"{c_m['support']}"
                    })
            if lr_f:
                t1_rows.append({
                    "Model / Kelas Evaluasi": "Acuan Regresi Logistik Warna RGB/HSV (5-Fold)",
                    "Akurasi (%)": f"{lr_f['accuracy']*100:.2f} ± {lr_f['accuracy_std']*100:.2f}",
                    "Presisi (%)": f"{lr_f['macro_precision']*100:.2f} ± {lr_f['macro_precision_std']*100:.2f}",
                    "Recall (%)": f"{lr_f['macro_recall']*100:.2f} ± {lr_f['macro_recall_std']*100:.2f}",
                    "Skor F1 (%)": f"{lr_f['macro_f1']*100:.2f} ± {lr_f['macro_f1_std']*100:.2f}",
                    "Jumlah Citra (N)": f"{ic.get('total_samples', 1600)}"
                })
            st.dataframe(pd.DataFrame(t1_rows), use_container_width=True, hide_index=True)

        ts_m = metrics.get("timeseries_forecasting", {})
        if "soil_moisture" in ts_m:
            st.caption("Ringkasan Evaluasi Peramalan Multivariate LSTM 4 Hari ke Depan (vs Regresi Ridge & Persistensi Naif):")
            t2_rows = []
            for key, lbl in [
                ("soil_moisture", "Kelembapan Tanah (%)"),
                ("temperature", "Suhu Udara (°C)"),
                ("ph_level", "pH Tanah"),
                ("leaf_width", "Lebar Daun (cm)"),
                ("maturity_level", "Tingkat Kematangan (%)")
            ]:
                if key in ts_m:
                    for mk, mlbl in [("model_lstm", "Multivariate LSTM"), ("model_ridge", "Regresi Ridge"), ("baseline_naive_persistence", "Persistensi Naif")]:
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

    # --- 8. PANEL SUHU ---
    st.markdown("<h3 style='color: #065f46; margin-top: 10px;'>🌡️ Panel Sensor Suhu Lingkungan</h3>", unsafe_allow_html=True)
    render_temperature_sensor_panel(history_df, sim_idx)

    handle_simulation_playback(history_df)
