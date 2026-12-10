import streamlit as st
import os
import glob
import base64
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime
from services.lstm_service import predict_growth_4days, format_cycle_stage
from services.data_service import get_latest_observation, get_growth_history, add_activity_log


def _pick_sample_image_b64(day_val: int, idx_offset: int = 0, reload_seed: int = 0) -> str:
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if day_val <= 22:
        cat_name = "Masa_Pertumbuhan"
    elif day_val <= 31:
        cat_name = "Mendekati_Panen"
    else:
        cat_name = "Siap_Panen"
    found = sorted(glob.glob(os.path.join(base_dir, "data", "images", cat_name, "*.jpg")))
    if not found:
        found = sorted(glob.glob(os.path.join(base_dir, "data", "images_1600", cat_name, "*.jpg")))
    if found:
        pick = found[(idx_offset * 3 + reload_seed) % len(found)]
        with open(pick, "rb") as f_img:
            return f"data:image/jpeg;base64,{base64.b64encode(f_img.read()).decode('utf-8')}"
    return ""


def render_prediction(selected_plant_id: str):
    latest_obs = get_latest_observation(selected_plant_id)
    history_df = get_growth_history(selected_plant_id, limit=5000)
    forecast_result = predict_growth_4days(selected_plant_id)

    st.html(f"""
    <div class="hero-container" style="background: linear-gradient(135deg, #064e3b 0%, #0284c7 50%, #0ea5e9 100%);">
        <div class="hero-badge">📈 Multivariate LSTM Forecaster • Horizon 4 Hari ke Depan</div>
        <h1 class="hero-title">Peramalan Pertumbuhan &amp; Penyiraman Media Tanah: {selected_plant_id}</h1>
        <p class="hero-subtitle">
            Model Multivariate LSTM 2-Lapis memproyeksikan <strong>4 hari ke depan</strong> (12 langkah)
            untuk Kelembapan Tanah (%), Suhu Udara (°C), pH Tanah, Lebar Daun (cm), dan Tingkat Kematangan (%)
            pada siklus 10 hari semai + 28 hari masa budidaya.
        </p>
    </div>
    """)

    if not forecast_result:
        st.warning("Data observasi tanaman ini memerlukan minimal 12 rekaman data untuk menghasilkan peramalan 4 hari.")
        return

    daily_sum = forecast_result["daily_summary_df"]
    det_df = forecast_result["detailed_forecast_df"]

    if f"logged_lstm_{selected_plant_id}" not in st.session_state:
        try:
            add_activity_log(
                "LSTM",
                f"Peramalan Multivariat LSTM 4 Hari ({selected_plant_id})",
                "Berhasil",
                {
                    "batch": selected_plant_id,
                    "horizon": "4 Hari ke Depan (12 Langkah)",
                    "model": "Multivariate LSTM 2-Lapis",
                    "hari_awal": int(latest_obs.get("day", 1)) if latest_obs else 1
                }
            )
            st.session_state[f"logged_lstm_{selected_plant_id}"] = True
        except Exception:
            pass

    st.session_state["latest_lstm_result"] = (
        f"Proyeksi 4 Hari ({selected_plant_id}): Multivariate LSTM memproyeksikan kelembapan tanah, suhu, pH tanah, lebar daun (cm), dan kematangan selama 4 hari ke depan."
    )

    c_head1, c_head2 = st.columns([3.5, 1])
    with c_head1:
        st.html("""
        <div style="display: flex; align-items: center; gap: 14px; margin-bottom: 16px;">
            <div style="background: #f5f3ff; border: 1.5px solid #ddd6fe; border-radius: 12px; width: 44px; height: 44px; display: flex; align-items: center; justify-content: center; font-size: 1.4rem;">
                🧠
            </div>
            <div>
                <h3 style="color: #0f172a; font-size: 1.28rem; font-weight: 800; margin: 0 0 2px 0;">
                    Prediksi Multivariat LSTM 4 Hari ke Depan (12 Langkah)
                </h3>
                <p style="color: #64748b; font-size: 0.88rem; margin: 0;">
                    Inferensi langsung model LSTM 2-Lapis berbasis 1.600 observasi telemetri media tanah (10 hari semai + 28 hari tanam).
                </p>
            </div>
        </div>
        """)

    reload_key = f"last_reload_{selected_plant_id}"
    last_reload_time = st.session_state.get(reload_key, "")
    reload_seed = st.session_state.get(f"lstm_seed_{selected_plant_id}", 0)

    with c_head2:
        st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
        if st.button("🔄 Muat Ulang", key="btn_reload_pred", use_container_width=True):
            try:
                import services.lstm_service as ls
                ls._lstm_model = None
                ls._lstm_scaler = None
            except Exception:
                pass
            st.session_state[f"lstm_seed_{selected_plant_id}"] = reload_seed + 1
            st.session_state[reload_key] = datetime.now().strftime("%H:%M:%S WIB")
            st.session_state[f"reloaded_notice_{selected_plant_id}"] = True
            st.rerun()
        if last_reload_time:
            st.markdown(f"<div style='text-align: right; font-size: 0.74rem; color: #64748b; margin-top: 3px;'>🕒 Diperbarui: <strong>{last_reload_time}</strong></div>", unsafe_allow_html=True)

    if st.session_state.pop(f"reloaded_notice_{selected_plant_id}", False):
        st.success(f"🔄 **Data Berhasil Dimuat Ulang!** Model Multivariate LSTM telah memperbarui prediksi 4 hari ke depan ({last_reload_time}).")

    # --- 4-DAY FORECAST CARDS ---
    base_day = int(forecast_result["base_day"])
    f_cols = st.columns(4)
    for i in range(4):
        row = daily_sum.iloc[i]
        target_day = base_day + i + 1
        hst_lbl, phase_text = format_cycle_stage(target_day)
        mat_str = str(row["Prediksi Kematangan (%)"])
        lw_str = str(row["Prediksi Lebar Daun (cm)"])
        try:
            mat_num = float(mat_str.replace("%", "").strip())
        except Exception:
            mat_num = 50.0
        progress_val = min(max(mat_num, 5.0), 100.0)

        if target_day <= 10:
            badge_bg, badge_color, badge_border = "#eff6ff", "#1d4ed8", "#bfdbfe"
        elif target_day <= 22:
            badge_bg, badge_color, badge_border = "#ecfdf5", "#047857", "#a7f3d0"
        elif target_day <= 31:
            badge_bg, badge_color, badge_border = "#fef3c7", "#b45309", "#fde68a"
        else:
            badge_bg, badge_color, badge_border = "#dcfce7", "#15803d", "#86efac"

        img_src = _pick_sample_image_b64(target_day, i, reload_seed=reload_seed)
        img_html = (
            f"""<img src="{img_src}" alt="Visualisasi Fase" style="width: 100%; height: 130px; object-fit: cover; border-radius: 10px; border: 1px solid #e2e8f0; display: block;" />"""
            if img_src else
            """<div style="width: 100%; height: 130px; background: #f1f5f9; border-radius: 10px; display: flex; align-items: center; justify-content: center; color: #64748b; font-size: 0.8rem;">🌱 Sampel Fase</div>"""
        )

        with f_cols[i]:
            st.html(f"""
            <div style="background: #ffffff; border: 1.5px solid #d1fae5; border-radius: 16px; padding: 16px 18px; box-shadow: 0 2px 10px rgba(0,0,0,0.03); margin-bottom: 16px;">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; gap: 4px;">
                    <span style="font-size: 0.76rem; font-weight: 800; color: #64748b; text-transform: uppercase;">HARI +{i+1} ({hst_lbl})</span>
                    <span style="background: {badge_bg}; color: {badge_color}; font-size: 0.68rem; font-weight: 800; padding: 2px 8px; border-radius: 9999px; border: 1px solid {badge_border};">{phase_text}</span>
                </div>
                <div style="font-size: 1.9rem; font-weight: 800; color: #059669; margin: 4px 0 2px 0; line-height: 1.1;">{mat_str}</div>
                <div style="font-size: 0.82rem; font-weight: 700; color: #0284c7; margin-bottom: 8px;">🍃 Lebar Daun: {lw_str}</div>
                <div style="background: #dcfce7; border-radius: 9999px; height: 6px; overflow: hidden; margin-bottom: 10px;">
                    <div style="background: #10b981; width: {progress_val}%; height: 100%; border-radius: 9999px;"></div>
                </div>
                {img_html}
            </div>
            """)

    st.markdown("<h3 style='color: #065f46;'>📋 Rincian Prediksi Harian (4 Hari ke Depan • Siklus 10 Semai + 28 Tanam)</h3>", unsafe_allow_html=True)
    st.dataframe(daily_sum, use_container_width=True, hide_index=True)

    st.markdown("<h3 style='color: #065f46; margin-top: 20px;'>📊 Kurva Prediksi Multivariat LSTM 4 Hari ke Depan</h3>", unsafe_allow_html=True)
    tab_p1, tab_p2, tab_p3 = st.tabs([
        "🌱 Kematangan (%) & Lebar Daun (cm)",
        "💧 Kelembapan Tanah & pH Tanah",
        "📑 Tabel Rinci 12 Langkah"
    ])

    forecast_x = [f"{r['day_label']} {r['time']}" for _, r in det_df.iterrows()]

    with tab_p1:
        c1, c2 = st.columns(2)
        recent_hist = history_df.tail(15)
        hist_x = [f"H{r['day']} {r['time']}" for _, r in recent_hist.iterrows()]

        with c1:
            fig_m = go.Figure()
            fig_m.add_trace(go.Scatter(x=hist_x, y=recent_hist["maturity_level"], mode="lines+markers", name="Historis Aktual", line=dict(color="#047857", width=2.5)))
            fig_m.add_trace(go.Scatter(x=forecast_x, y=det_df["maturity_level"], mode="lines+markers", name="Prediksi LSTM (4 Hari)", line=dict(color="#0284c7", width=3, dash="dash")))
            fig_m.update_layout(title="Proyeksi Kematangan Pakcoy (%)", xaxis_title="Historis → 4 Hari ke Depan", yaxis_title="Kematangan (%)", template="plotly_white", height=350)
            st.plotly_chart(fig_m, use_container_width=True)

        with c2:
            fig_lw = go.Figure()
            fig_lw.add_trace(go.Scatter(x=hist_x, y=recent_hist["leaf_width"], mode="lines+markers", name="Lebar Daun Aktual", line=dict(color="#15803d", width=2.5)))
            fig_lw.add_trace(go.Scatter(x=forecast_x, y=det_df["leaf_width"], mode="lines+markers", name="Prediksi Lebar Daun (LSTM)", line=dict(color="#f59e0b", width=3, dash="dash")))
            fig_lw.add_hline(y=9.6, line_dash="dot", line_color="#dc2626", annotation_text="Siap Panen (≥ 9,6 cm)")
            fig_lw.update_layout(title="Proyeksi Lebar Daun (cm)", xaxis_title="Historis → 4 Hari ke Depan", yaxis_title="Lebar Daun (cm)", template="plotly_white", height=350)
            st.plotly_chart(fig_lw, use_container_width=True)

    with tab_p2:
        c3, c4 = st.columns(2)
        with c3:
            fig_sm = go.Figure()
            fig_sm.add_trace(go.Scatter(x=forecast_x, y=det_df["soil_moisture"], mode="lines+markers", name="Kelembapan Tanah (%)", line=dict(color="#0284c7", width=3)))
            fig_sm.add_hrect(y0=50.0, y1=65.0, line_width=0, fillcolor="#10b981", opacity=0.14)
            fig_sm.update_layout(title="Prediksi Kelembapan Tanah 4 Hari ke Depan", yaxis_title="Kelembapan (%)", template="plotly_white", height=330)
            st.plotly_chart(fig_sm, use_container_width=True)
        with c4:
            fig_ph = go.Figure()
            fig_ph.add_trace(go.Scatter(x=forecast_x, y=det_df["ph_level"], mode="lines+markers", name="pH Tanah", line=dict(color="#7c3aed", width=3)))
            fig_ph.add_hrect(y0=5.8, y1=6.5, line_width=0, fillcolor="#10b981", opacity=0.14)
            fig_ph.update_layout(title="Prediksi pH Media Tanah 4 Hari ke Depan", yaxis_title="pH Tanah", template="plotly_white", height=330)
            st.plotly_chart(fig_ph, use_container_width=True)

    with tab_p3:
        renamed = {
            "step": "Langkah",
            "day_label": "Hari Ke Depan",
            "day": "Hari Siklus",
            "hst_label": "Fase / HST",
            "time": "Waktu",
            "soil_moisture": "Kelembapan Tanah (%)",
            "temperature": "Suhu (°C)",
            "ph_level": "pH Tanah",
            "leaf_width": "Lebar Daun (cm)",
            "maturity_level": "Kematangan (%)",
            "maturity_delta": "Perubahan (%)",
            "status": "Status Penyiraman",
            "harvest_status": "Status Siklus"
        }
        st.dataframe(det_df.rename(columns=renamed), use_container_width=True, hide_index=True)
