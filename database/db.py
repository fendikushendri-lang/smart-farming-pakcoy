import sqlite3
import os
import json
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_dir = os.path.join(BASE_DIR, "data")
os.makedirs(data_dir, exist_ok=True)
DB_PATH = os.path.join(data_dir, "pakcoy_smart_farming.db")

root_db = os.path.join(BASE_DIR, "pakcoy_smart_farming.db")
if not os.path.exists(DB_PATH) and os.path.exists(root_db):
    import shutil
    try:
        shutil.copy2(root_db, DB_PATH)
    except Exception:
        pass


def get_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = get_connection()
    cursor = conn.cursor()

    # 1. Plants table (Siklus 10 Hari Semai + 28 Hari Tanam = 38 Hari Total)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS plants (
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

    # 2. Observations table (Budidaya Media Tanah: Kelembapan Tanah, Suhu, pH Tanah, Lebar Daun, Warna Daun, Kematangan)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS observations (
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

    # 3. CNN Results table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS cnn_results (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        plant_id TEXT,
        image_path TEXT NOT NULL,
        predicted_class TEXT NOT NULL,
        confidence REAL NOT NULL,
        leaf_width_cm REAL DEFAULT 0.0,
        leaf_color_label TEXT DEFAULT '',
        probabilities_json TEXT,
        gradcam_path TEXT,
        analyzed_at TEXT DEFAULT CURRENT_TIMESTAMP
    )
    """)

    # 4. LSTM Predictions table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS lstm_predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        plant_id TEXT NOT NULL,
        base_day INTEGER NOT NULL,
        forecast_json TEXT NOT NULL,
        metrics_json TEXT,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    )
    """)

    # 5. Anomalies & Alerts table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS alerts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        plant_id TEXT NOT NULL,
        day INTEGER,
        alert_type TEXT NOT NULL,
        severity TEXT NOT NULL,
        title TEXT NOT NULL,
        description TEXT NOT NULL,
        status TEXT DEFAULT 'Active',
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    )
    """)

    # 6. Chat History
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS chat_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        conversation_id TEXT NOT NULL,
        plant_id TEXT,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        tool_calls_json TEXT,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    )
    """)

    # 7. Activity Logs table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS activity_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        waktu TEXT NOT NULL,
        jenis TEXT NOT NULL,
        proses TEXT NOT NULL,
        status TEXT DEFAULT 'Berhasil',
        detail_json TEXT,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    )
    """)

    cursor.execute("SELECT COUNT(*) FROM activity_logs")
    if cursor.fetchone()[0] == 0:
        default_logs = [
            ("10/12/2026 13:44", "LSTM", "Peramalan Multivariat LSTM (4 Hari ke Depan)", "Berhasil", json.dumps({"model": "Multivariate LSTM 2-Lapis", "horizon": "4 Hari ke Depan (12 Langkah)", "batch": "PCK-FULL38", "variabel": "Kelembapan Tanah, Suhu, pH Tanah, Lebar Daun (cm), Kematangan (%)", "evaluasi": "results/metrics.json"})),
            ("10/12/2026 13:10", "CNN", "Klasifikasi CNN Lebar & Warna Daun + Grad-CAM", "Berhasil", json.dumps({"model": "PakcoyCNN 4-Blok + Grad-CAM", "fase": "Siap Panen", "lebar_daun_cm": "10.6 cm", "warna_daun": "Hijau Tua Pekat", "visualisasi": "Grad-CAM (conv4)"})),
            ("10/12/2026 12:40", "CNN", "Klasifikasi CNN Lebar & Warna Daun + Grad-CAM", "Berhasil", json.dumps({"model": "PakcoyCNN 4-Blok + Grad-CAM", "fase": "Masa Pertumbuhan", "lebar_daun_cm": "4.8 cm", "warna_daun": "Hijau Muda Segar", "visualisasi": "Grad-CAM (conv4)"})),
            ("10/12/2026 11:20", "Pengaturan", "Pengaturan Ambang Kontrol Penyiraman & pH Tanah", "Berhasil", json.dumps({"kelembapan_tanah_min": "50.0%", "rentang_optimal": "50.0% - 65.0%", "ph_tanah_target": "5.8 - 6.5", "mode_pompa": "Penyiraman Otomatis Gelung Tertutup"})),
            ("10/12/2026 09:15", "Sistem", "Evaluasi Model CNN & LSTM Simetris", "Berhasil", json.dumps({"dataset_citra": 1600, "dataset_telemetri": 1600, "siklus": "10 Hari Semai + 28 Hari Tanam (38 Hari)", "evaluasi": "results/metrics.json"})),
            ("10/12/2026 08:00", "Sistem", "Sinkronisasi Database Telemetri Media Tanah 38 Hari", "Berhasil", json.dumps({"total_observasi": 1600, "total_citra": 1600, "siklus": "10 Hari Semai + 28 Hari Tanam"}))
        ]
        cursor.executemany("""
        INSERT INTO activity_logs (waktu, jenis, proses, status, detail_json)
        VALUES (?, ?, ?, ?, ?)
        """, default_logs)

    conn.commit()
    conn.close()

    if os.path.exists(root_db) and os.path.abspath(root_db) != os.path.abspath(DB_PATH):
        try:
            import shutil
            shutil.copy2(DB_PATH, root_db)
        except Exception:
            pass

    print("Database initialized successfully at:", DB_PATH)


if __name__ == "__main__":
    init_db()
