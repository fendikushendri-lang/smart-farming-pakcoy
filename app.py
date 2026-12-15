import streamlit as st
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from web.styles import apply_custom_css
from database.db import init_db
from populate_db import populate
from services.data_service import get_all_plants, get_latest_observation

import importlib
import populate_db
import web.sensor_panels
import web.views.dashboard
import web.views.image_analysis
import web.views.prediction
import web.views.history_view
import web.views.ai_assistant
import web.views.settings
import ai.gemini_service
import services.lstm_service
import services.cnn_service
import services.fusion_service

importlib.reload(populate_db)
importlib.reload(ai.gemini_service)
importlib.reload(services.lstm_service)
importlib.reload(services.cnn_service)
importlib.reload(services.fusion_service)
importlib.reload(web.sensor_panels)
importlib.reload(web.views.dashboard)
importlib.reload(web.views.image_analysis)
importlib.reload(web.views.prediction)
importlib.reload(web.views.history_view)
importlib.reload(web.views.ai_assistant)
importlib.reload(web.views.settings)

from web.views.dashboard import render_dashboard
from web.views.prediction import render_prediction
from web.views.image_analysis import render_image_analysis
from web.views.history_view import render_history
from web.views.ai_assistant import render_ai_assistant
from web.views.settings import render_settings

st.set_page_config(
    page_title="Fusi Multimodal CNN-LSTM - Estimasi Dimensi Daun & Kematangan Pakcoy Spatiotemporal",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

apply_custom_css()
init_db()
populate()

if "selected_plant_id" not in st.session_state:
    st.session_state["selected_plant_id"] = "PCK-FULL38"

with st.sidebar:
    st.html("""
    <div class="sidebar-brand-card">
        <div style="font-size: 1.8rem; line-height: 1; margin-bottom: 4px;">🥬</div>
        <h2 style="color: #ffffff; margin: 0; font-size: 1.25rem; font-weight: 800; letter-spacing: -0.4px;">FUSI CNN-LSTM PAKCOY</h2>
        <div style="font-size: 0.72rem; color: #a7f3d0; margin-top: 6px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em;">
            <span class="pulse-dot"></span> Media Tanah • Spatiotemporal
        </div>
    </div>
    """)

    plants_df = get_all_plants()
    plant_options = plants_df["plant_id"].tolist() if not plants_df.empty else ["PCK-FULL38"]
    if st.session_state["selected_plant_id"] not in plant_options:
        st.session_state["selected_plant_id"] = "PCK-FULL38" if "PCK-FULL38" in plant_options else plant_options[0]
    current_idx = plant_options.index(st.session_state["selected_plant_id"])

    st.markdown("<p style='font-size: 0.8rem; font-weight: 700; color: #047857; margin: 0 0 4px 2px; text-transform: uppercase;'>🎯 Pilih Tanaman / Batch:</p>", unsafe_allow_html=True)
    selected_plant = st.selectbox(
        "Fokus Tanaman Aktif:",
        plant_options,
        index=current_idx,
        label_visibility="collapsed",
        help="Memilih batch budidaya pakcoy media tanah (minimal 10 hari semai/adaptasi + 28 hari tanam)."
    )
    st.session_state["selected_plant_id"] = selected_plant

    latest = get_latest_observation(selected_plant)
    if latest:
        cur_moist = float(latest.get("soil_moisture", 55.0))
        cur_temp = float(latest.get("temperature", 26.0))
        day_val = int(latest.get("day", 1))
        dap_val = int(latest.get("dap", 0))
        cycle_badge = f"Semai H-{day_val}/10" if day_val <= 10 else f"{dap_val} HST (H-{day_val})"

        if "manual_pump_override" in st.session_state:
            pump_on = st.session_state["manual_pump_override"]
        else:
            pump_on = (latest.get("pump_status") == "ON") or (cur_moist < 50.0)

        st.session_state["active_batch_id"] = selected_plant
        st.session_state["active_soil_moisture"] = cur_moist
        st.session_state["active_temperature"] = cur_temp
        st.session_state["active_dap"] = dap_val
        st.session_state["active_pump_status"] = "ON" if pump_on else "OFF"
        st.session_state["active_soil_condition"] = latest.get("soil_condition", "Optimal")

        pump_badge_text = "POMPA: AKTIF (MENYIRAM 💧)" if pump_on else "POMPA: STANDBY (OFF ⏸️)"
        pump_bg = "#ecfdf5" if pump_on else "#f8fafc"
        pump_border = "#10b981" if pump_on else "#cbd5e1"
        pump_text_color = "#047857" if pump_on else "#475569"

        st.html(f"""
        <div class="sidebar-status-box" style="background: {pump_bg}; border: 1.5px solid {pump_border};">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
                <span style="font-size: 0.72rem; color: {pump_text_color}; font-weight: 800; text-transform: uppercase;">
                    🚰 Status Penyiraman
                </span>
                <span style="background: {'#d1fae5' if pump_on else '#e2e8f0'}; color: {'#065f46' if pump_on else '#334155'}; font-size: 0.68rem; font-weight: 800; padding: 2px 6px; border-radius: 4px;">
                    {'AKTIF' if pump_on else 'OFF'}
                </span>
            </div>
            <div style="font-size: 0.88rem; font-weight: 800; color: {pump_text_color}; margin-bottom: 6px;">
                {pump_badge_text}
            </div>
            <div style="display: flex; gap: 4px; margin-top: 4px; flex-wrap: wrap;">
                <span style="background: #eff6ff; border: 1px solid #bfdbfe; padding: 2px 6px; border-radius: 6px; color: #1d4ed8; font-size: 0.74rem; font-weight: 700;">
                    💧 {cur_moist:.1f}%
                </span>
                <span style="background: #fffbeb; border: 1px solid #fde68a; padding: 2px 6px; border-radius: 6px; color: #b45309; font-size: 0.74rem; font-weight: 700;">
                    🌡️ {cur_temp:.1f}°C
                </span>
                <span style="background: #f0fdf4; border: 1px solid #bbf7d0; padding: 2px 6px; border-radius: 6px; color: #047857; font-size: 0.74rem; font-weight: 700;">
                    🌱 {cycle_badge}
                </span>
            </div>
        </div>
        """)

    from ai.gemini_service import get_gemini_api_key, save_gemini_api_key
    sb_gemini_key = get_gemini_api_key()
    if not sb_gemini_key:
        with st.expander("🔑 Setup Gemini API Key", expanded=False):
            st.caption("Tempel API Key Google AI Studio Anda:")
            sb_k_input = st.text_input("Gemini Key:", type="password", key="sidebar_gemini_key_input", placeholder="AIzaSy...", label_visibility="collapsed")
            if st.button("Simpan Key", key="sidebar_save_key_btn", use_container_width=True):
                if sb_k_input.strip():
                    save_gemini_api_key(sb_k_input.strip())
                    st.success("API Key disimpan!")
                    st.rerun()
                else:
                    st.warning("Masukkan API key.")

    st.markdown("<p style='font-size: 0.8rem; font-weight: 700; color: #047857; margin: 12px 0 6px 2px; text-transform: uppercase;'>🧭 Menu Navigasi:</p>", unsafe_allow_html=True)

    menu_options = [
        "📊 Dashboard Utama (Fusi CNN-LSTM)",
        "📈 Prediksi 4 Hari (Spatiotemporal)",
        "📷 Analisis Daun & Fusi (CNN 4-Lapis)",
        "📜 Histori",
        "🤖 AI Pakcoy Assistant",
        "⚙️ Pengaturan"
    ]

    default_nav_idx = 0
    if st.session_state.get("target_menu") in menu_options:
        default_nav_idx = menu_options.index(st.session_state.pop("target_menu"))

    menu = st.radio(
        "Pilih Halaman:",
        menu_options,
        index=default_nav_idx,
        label_visibility="collapsed"
    )

    st.markdown("<br/>", unsafe_allow_html=True)
    st.html("""
    <div style="background: rgba(255, 255, 255, 0.7); border: 1px solid #d1fae5; border-radius: 12px; padding: 12px; font-size: 0.72rem; color: #065f46; text-align: center; box-shadow: 0 2px 6px rgba(0,0,0,0.02);">
        <strong style="color: #047857;">🌱 Fusi Multimodal CNN-LSTM</strong><br/>
        Cabang Visual (CNN 4-Lapis) ⊕ Cabang Sensor → LSTM 4 Hari<br/>
        <span style="color: #10b981;">●</span> Media Tanah (10 Semai + 28 Tanam)
    </div>
    """)

if menu == "📊 Dashboard Utama (Fusi CNN-LSTM)":
    render_dashboard(st.session_state["selected_plant_id"])
elif menu == "📈 Prediksi 4 Hari (Spatiotemporal)":
    render_prediction(st.session_state["selected_plant_id"])
elif menu == "📷 Analisis Daun & Fusi (CNN 4-Lapis)":
    render_image_analysis(st.session_state.get("selected_plant_id", "PCK-FULL38"))
elif menu == "📜 Histori":
    render_history()
elif menu == "🤖 AI Pakcoy Assistant":
    render_ai_assistant(st.session_state["selected_plant_id"])
elif menu == "⚙️ Pengaturan":
    render_settings()
