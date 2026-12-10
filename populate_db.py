import os
import json
import shutil
import numpy as np
import pandas as pd
from database.db import get_connection, init_db, DB_PATH

TOTAL_CYCLE_DAYS = 38       # 10 Hari Semai + 28 Hari Budidaya setelah pindah tanam
NURSERY_DAYS = 10           # Minimal 10 hari masa semai sebelum pindah tanam
CULTIVATION_DAYS = 28       # 28 hari utuh masa budidaya di media tanah
TOTAL_OBSERVATIONS = 1600   # Simetris dengan 1.600 citra daun pakcoy


def generate_telemetry_dataset():
    """
    Menghasilkan tepat 1.600 observasi telemetri budidaya pakcoy pada media tanah
    selama siklus 38 hari (10 hari masa semai + 28 hari masa budidaya):
    - Kelembapan tanah (%) + kontrol pompa penyiraman otomatis (<50.0%, target 50.0%-65.0%)
    - Suhu udara ambien (°C)
    - pH tanah (5.8-6.5) + koreksi pH tanah otomatis (>6.50)
    - Lebar daun (cm) & indeks warna daun (ExG)
    - Tingkat kematangan (%)
    """
    np.random.seed(42)
    records = []

    # Distribusi seragam tepat 1.600 titik waktu selama 38 hari penuh (selang 34.2 menit)
    total_hours = TOTAL_CYCLE_DAYS * 24.0
    hours_grid = np.linspace(0.0, total_hours, TOTAL_OBSERVATIONS, endpoint=False)

    current_moisture = 58.5
    pump_cooldown = 0

    current_ph = 6.05
    ph_cooldown = 0

    for idx, h_elapsed in enumerate(hours_grid):
        day = int(h_elapsed // 24.0) + 1          # Hari 1 s.d. 38
        day = min(day, TOTAL_CYCLE_DAYS)
        hour_of_day = h_elapsed % 24.0
        hour = int(hour_of_day)
        minute = int(round((hour_of_day - hour) * 60))
        if minute >= 60:
            minute = 59
        t_str = f"{hour:02d}:{minute:02d}"

        # Siklus: Hari 1-10 = Masa Semai (dap=0), Hari 11-38 = 1-28 HST Masa Budidaya
        if day <= NURSERY_DAYS:
            dap = 0
            phase = f"Masa Semai (Hari {day}/10)"
        else:
            dap = day - NURSERY_DAYS
            if dap <= 12:
                phase = "Masa Pertumbuhan"
            elif dap <= 21:
                phase = "Mendekati Panen"
            else:
                phase = "Siap Panen"

        day_progress = h_elapsed / 24.0  # 0.0 s.d. 38.0

        # 1. Suhu Udara Ambien (°C) — pola diurnal tropis Binjai (22.0 - 29.5 °C)
        diurnal = np.sin((hour_of_day - 8.0) * np.pi / 12.0)
        temp = 25.6 + 3.1 * diurnal + np.random.normal(0, 0.22)
        temp = round(float(np.clip(temp, 22.0, 29.5)), 1)

        # 2. Kelembapan Tanah (%) & Pompa Penyiraman Otomatis Gelung Tertutup (<50.0%)
        evaporation_rate = 0.35 if (10 <= hour <= 15) else 0.16
        current_moisture -= evaporation_rate + np.random.normal(0.05, 0.015)

        if current_moisture < 50.0 or pump_cooldown > 0:
            if pump_cooldown == 0:
                pump_cooldown = 2
            pump_status = "ON"
            current_moisture += 5.4 + np.random.normal(0, 0.18)
            pump_cooldown -= 1
        else:
            pump_status = "OFF"

        current_moisture = round(float(np.clip(current_moisture, 46.0, 65.0)), 1)

        if current_moisture < 50.0:
            soil_cond = "Kering"
        elif current_moisture > 65.0:
            soil_cond = "Basah"
        else:
            soil_cond = "Optimal"

        # 3. pH Tanah (Target 5.8 - 6.5) & Koreksi pH Otomatis
        ph_drift = 0.016 if (10 <= hour <= 15) else 0.009
        current_ph += ph_drift + np.random.normal(0.004, 0.001)

        if current_ph > 6.50 or ph_cooldown > 0:
            if ph_cooldown == 0:
                ph_cooldown = 2
            ph_pump_status = "ON"
            current_ph -= 0.28 + np.random.normal(0, 0.015)
            ph_cooldown -= 1
        else:
            ph_pump_status = "OFF"

        current_ph = round(float(np.clip(current_ph, 5.80, 6.50)), 2)

        # 4. Lebar Daun (cm) — Sigmoid biologis (1.6 cm di semai -> 3.8 cm pindah tanam -> 11.2 cm panen)
        leaf_width_base = 1.4 + (10.4 / (1.0 + np.exp(-0.155 * (day_progress - 20.5))))
        leaf_w = round(float(np.clip(leaf_width_base + np.random.normal(0, 0.08), 1.4, 12.2)), 2)

        # 5. Indeks Warna Daun (Excess Green / ExG 0.16 - 0.46)
        color_base = 0.16 + (0.30 / (1.0 + np.exp(-0.14 * (day_progress - 19.0))))
        leaf_color_idx = round(float(np.clip(color_base + np.random.normal(0, 0.008), 0.14, 0.48)), 3)

        # 6. Tingkat Kematangan (%) — 5% (Hari 1 Semai) s.d. 98% (Hari 38 / 28 HST Siap Panen)
        mat_base = 5.0 + (93.0 / (1.0 + np.exp(-0.155 * (day_progress - 20.5))))
        mat_val = round(float(np.clip(mat_base + np.random.normal(0, 0.12), 5.0, 98.5)), 1)

        # Kriteria 3 Kelas Utama (Sinkron dengan CNN)
        if leaf_w < 5.6:
            crit = "Masa Pertumbuhan"
        elif leaf_w < 9.5:
            crit = "Mendekati Panen"
        else:
            crit = "Siap Panen"

        records.append({
            "day": day,
            "dap": dap,
            "phase": phase,
            "time": t_str,
            "soil_moisture": current_moisture,
            "temperature": temp,
            "ph_level": current_ph,
            "soil_condition": soil_cond,
            "pump_status": pump_status,
            "ph_pump_status": ph_pump_status,
            "leaf_width": leaf_w,
            "leaf_color_index": leaf_color_idx,
            "maturity_level": mat_val,
            "criteria": crit,
            "growth_stage": crit,
            "timestep": idx + 1,
        })

    df_out = pd.DataFrame(records)
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    for csv_target in [
        os.path.join(BASE_DIR, "data", "processed", "timeseries_clean.csv"),
        os.path.join(BASE_DIR, "data", "timeseries_clean.csv"),
    ]:
        os.makedirs(os.path.dirname(csv_target), exist_ok=True)
        df_out.to_csv(csv_target, index=False)
    return df_out


def populate(force=False):
    """
    Mengisi database SQLite pakcoy_smart_farming.db untuk siklus budidaya media tanah:
    10 Hari Masa Semai (Hari 1-10) + 28 Hari Budidaya (Hari 11-38 / 1-28 HST).
    """
    init_db()
    conn = get_connection()
    cursor = conn.cursor()

    needs_repopulate = force
    try:
        cursor.execute("SELECT COUNT(*) FROM plants WHERE plant_id = 'PCK-FULL38'")
        has_full38 = cursor.fetchone()[0] > 0
        cursor.execute("PRAGMA table_info(observations)")
        cols = [r[1] for r in cursor.fetchall()]
        if not has_full38 or "ec_ms" in cols or "leaf_color_index" not in cols:
            needs_repopulate = True
    except Exception:
        needs_repopulate = True

    if not needs_repopulate:
        conn.close()
        return

    print("Sinkronisasi & populasi database media tanah: 10 Hari Semai + 28 Hari Tanam (38 Hari / 1.600 Observasi)...")

    cursor.execute("DROP TABLE IF EXISTS observations")
    cursor.execute("""
    CREATE TABLE observations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        plant_id TEXT NOT NULL,
        day INTEGER NOT NULL,
        dap INTEGER NOT NULL,
        phase TEXT DEFAULT 'Masa Semai',
        time TEXT NOT NULL,
        soil_moisture REAL NOT NULL,
        temperature REAL NOT NULL,
        ph_level REAL DEFAULT 6.2,
        soil_condition TEXT NOT NULL,
        pump_status TEXT DEFAULT 'OFF',
        ph_pump_status TEXT DEFAULT 'OFF',
        leaf_width REAL DEFAULT 5.0,
        leaf_color_index REAL DEFAULT 0.25,
        maturity_level REAL NOT NULL,
        criteria TEXT NOT NULL,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY(plant_id) REFERENCES plants(plant_id)
    )
    """)

    cursor.execute("DROP TABLE IF EXISTS plants")
    cursor.execute("""
    CREATE TABLE plants (
        plant_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        batch TEXT NOT NULL,
        variety TEXT DEFAULT 'Pakcoy Green Fortune',
        planting_date TEXT,
        current_day INTEGER DEFAULT 1,
        current_dap INTEGER DEFAULT 0,
        status TEXT DEFAULT 'Optimal',
        notes TEXT
    )
    """)

    cursor.execute("DELETE FROM alerts")
    cursor.execute("DELETE FROM activity_logs")
    conn.commit()

    df = generate_telemetry_dataset()

    # 38 Batch (PCK-001 s.d. PCK-038) + PCK-FULL38
    plants = []
    for day in range(1, TOTAL_CYCLE_DAYS + 1):
        pid = f"PCK-{day:03d}"
        if day <= NURSERY_DAYS:
            dap = 0
            stage = f"Masa Semai (Hari {day}/10)"
            status = "Optimal"
            desc = f"Masa persemaian hari ke-{day} dari minimal 10 hari sebelum pindah tanam ke media tanah."
        else:
            dap = day - NURSERY_DAYS
            if dap <= 12:
                stage = f"Masa Pertumbuhan ({dap} HST)"
                status = "Optimal"
                desc = f"Fase vegetatif aktif di media tanah ({dap} HST / Hari ke-{day}). Penyiraman otomatis terjaga optimal."
            elif dap <= 21:
                stage = f"Mendekati Panen ({dap} HST)"
                status = "Optimal"
                desc = f"Fase mendekati panen ({dap} HST / Hari ke-{day}). Lebar daun 5,6–9,5 cm, warna hijau segar."
            elif dap < 28:
                stage = f"Siap Panen ({dap} HST)"
                status = "Harvest Ready"
                desc = f"Fase siap panen komersial ({dap} HST / Hari ke-{day}). Lebar daun >= 9,5 cm, hijau tua pekat."
            else:
                stage = "Batas Panen Optimal (28 HST)"
                status = "Harvest Ready"
                desc = "Hari ke-38 (10 hari semai + 28 hari tanam). Puncak panen optimal pakcoy media tanah."

        variety = "Pakcoy Green Fortune" if day % 2 == 1 else "Pakcoy Nauli F1"
        name = f"Pakcoy {pid} ({stage})"
        batch_code = f"Batch-Tanah-2026-{day:02d}"
        planting_date = f"2026-11-{max(1, 39 - day):02d}"
        plants.append((pid, name, batch_code, variety, planting_date, day, dap, status, desc))

    plants.append((
        "PCK-FULL38",
        "Pakcoy Siklus Lengkap 38 Hari (10 Semai + 28 Tanam)",
        "Batch-Tanah-FULL-38D",
        "Pakcoy Green Fortune",
        "2026-11-01",
        38,
        28,
        "Harvest Ready",
        "Siklus budidaya media tanah utuh 38 hari (10 hari semai + 28 hari tanam) dengan 1.600 observasi telemetri."
    ))

    cursor.executemany("""
    INSERT INTO plants (plant_id, name, batch, variety, planting_date, current_day, current_dap, status, notes)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, plants)

    insert_obs_sql = """
        INSERT INTO observations (
            plant_id, day, dap, phase, time, soil_moisture, temperature, ph_level,
            soil_condition, pump_status, ph_pump_status, leaf_width, leaf_color_index,
            maturity_level, criteria
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    for day in range(1, TOTAL_CYCLE_DAYS + 1):
        target_pid = f"PCK-{day:03d}"
        sub_df = df[df["day"] <= day]
        sub_records = [
            (
                target_pid, int(r["day"]), int(r["dap"]), r["phase"], r["time"],
                float(r["soil_moisture"]), float(r["temperature"]), float(r["ph_level"]),
                r["soil_condition"], r["pump_status"], r["ph_pump_status"],
                float(r["leaf_width"]), float(r["leaf_color_index"]),
                float(r["maturity_level"]), r["criteria"]
            )
            for _, r in sub_df.iterrows()
        ]
        cursor.executemany(insert_obs_sql, sub_records)

    full_records = [
        (
            "PCK-FULL38", int(r["day"]), int(r["dap"]), r["phase"], r["time"],
            float(r["soil_moisture"]), float(r["temperature"]), float(r["ph_level"]),
            r["soil_condition"], r["pump_status"], r["ph_pump_status"],
            float(r["leaf_width"]), float(r["leaf_color_index"]),
            float(r["maturity_level"]), r["criteria"]
        )
        for _, r in df.iterrows()
    ]
    cursor.executemany(insert_obs_sql, full_records)

    anomalies = [
        ("PCK-010", 10, "Fase Budidaya", "Low", "Siap Pindah Tanam (Hari 10 Semai)", "Masa semai 10 hari selesai. Bibit siap dipindah tanam ke media tanah untuk 28 hari masa budidaya."),
        ("PCK-022", 22, "Penyiraman", "Medium", "Kelembapan Tanah Menurun (<50%)", "Kelembapan media tanah turun mendekati 50,0%, pompa penyiraman otomatis langsung diaktifkan."),
        ("PCK-034", 34, "Masa Panen", "High", "Jendela Panen Prima (24 HST / Hari 34)", "Lebar daun pakcoy mencapai >= 9,6 cm dengan warna hijau tua pekat, siap dipanen."),
        ("PCK-038", 38, "Masa Panen", "High", "Puncak Panen 28 HST (Hari ke-38)", "Siklus 10 hari semai + 28 hari tanam selesai. Lakukan pemanenan agar tekstur daun tetap renyah."),
    ]
    for a in anomalies:
        cursor.execute("""
        INSERT INTO alerts (plant_id, day, alert_type, severity, title, description, status)
        VALUES (?, ?, ?, ?, ?, ?, 'Active')
        """, a)

    default_logs = [
        ("10/12/2026 13:44", "LSTM", "Peramalan Multivariat LSTM (4 Hari ke Depan)", "Berhasil", json.dumps({"model": "Multivariate LSTM 2-Lapis", "horizon": "4 Hari ke Depan (12 Langkah)", "batch": "PCK-FULL38", "variabel": "Kelembapan Tanah, Suhu, pH Tanah, Lebar Daun (cm), Kematangan (%)"})),
        ("10/12/2026 13:10", "CNN", "Klasifikasi CNN Lebar & Warna Daun + Grad-CAM", "Berhasil", json.dumps({"model": "PakcoyCNN 4-Blok + Grad-CAM", "fase": "Siap Panen", "lebar_daun_cm": "10.6 cm", "warna_daun": "Hijau Tua Pekat"})),
        ("10/12/2026 11:20", "Pengaturan", "Ambang Kontrol Penyiraman & pH Tanah", "Berhasil", json.dumps({"kelembapan_tanah_min": "50.0%", "rentang_optimal": "50.0% - 65.0%", "ph_tanah_target": "5.8 - 6.5"})),
        ("10/12/2026 08:00", "Sistem", "Sinkronisasi Database Media Tanah 38 Hari (10 Semai + 28 Tanam)", "Berhasil", json.dumps({"total_observasi": 1600, "total_citra": 1600, "siklus": "10 Hari Semai + 28 Hari Tanam"}))
    ]
    cursor.executemany("""
    INSERT INTO activity_logs (waktu, jenis, proses, status, detail_json)
    VALUES (?, ?, ?, ?, ?)
    """, default_logs)

    conn.commit()
    conn.close()

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    root_db = os.path.join(BASE_DIR, "pakcoy_smart_farming.db")
    if os.path.abspath(root_db) != os.path.abspath(DB_PATH):
        try:
            shutil.copy2(DB_PATH, root_db)
        except Exception:
            pass

    print("Database media tanah berhasil dipopulasi: 38 Hari (10 Semai + 28 Tanam), 1.600 observasi.")


if __name__ == "__main__":
    populate(force=True)
