"""
Knowledge Base khusus Budidaya Pakcoy Media Tanah (Brassica rapa subsp. chinensis)
Siklus Budidaya: Minimal 10 Hari Masa Semai + 28 Hari Masa Budidaya (Total 38 Hari).
"""

PACOY_KNOWLEDGE = {
    "nama_ilmiah": "Brassica rapa subsp. chinensis",
    "nama_lokal": ["Pakcoy", "Bok Choy", "Sawi Sendok", "Pokcoy"],
    "media_tanam": "Media tanah gembur kaya bahan organik (polybag / bedengan)",
    "aturan_masa_panen": {
        "masa_semai_hari": 10,
        "masa_budidaya_hst": 28,
        "total_siklus_hari": 38,
        "jendela_panen_optimal": "22 - 28 HST (Hari ke-32 s.d. ke-38 sejak semai)",
        "batas_kritis_panen": "28 HST / Hari ke-38 (Puncak panen optimal; menunda panen memicu serat alot)",
        "deskripsi": "Pakcoy dibudidayakan pada media tanah dengan siklus minimal 10 hari masa semai sebelum pindah tanam, diikuti 28 hari utuh masa budidaya (total 38 hari)."
    },
    "fase_pertumbuhan": {
        "Masa Semai (Pra-Tanam)": {
            "rentang_hari": "Hari ke-1 s.d. ke-10 (Minimal 10 Hari Semai)",
            "lebar_daun_cm": "1,5 - 3,8 cm",
            "warna_daun": "Hijau muda cerah (kotiledon hingga 2-3 daun sejati)",
            "kebutuhan_air": "Kelembapan tanah stabil 55% - 65%, drainase baik, hindari genangan.",
            "kebutuhan_suhu": "24 - 29°C optimal untuk perkecambahan dan penguatan akar bibit.",
            "tindakan_petani": "Pastikan sinar matahari cukup agar bibit tidak etiolasi sebelum pindah tanam pada Hari ke-10."
        },
        "Masa Pertumbuhan (Vegetatif)": {
            "rentang_hari": "1 - 12 HST (Hari ke-11 s.d. ke-22)",
            "lebar_daun_cm": "3,9 - 5,5 cm",
            "warna_daun": "Hijau muda segar",
            "kebutuhan_air": "Kelembapan tanah 50% - 65% melalui penyiraman otomatis (<50% pompa ON).",
            "kebutuhan_suhu": "22 - 28°C untuk fotosintesis optimal.",
            "tindakan_petani": "Jaga kestabilan penyiraman tanah, pH tanah 5,8 - 6,5, dan pemupukan organik/NPK media tanah."
        },
        "Mendekati Panen (Pra-Panen)": {
            "rentang_hari": "13 - 21 HST (Hari ke-23 s.d. ke-31)",
            "lebar_daun_cm": "5,6 - 9,5 cm",
            "warna_daun": "Hijau segar merata",
            "kebutuhan_air": "Kelembapan tanah terjaga 50% - 62%, hindari tanah jenuh basah.",
            "kebutuhan_suhu": "22 - 28°C.",
            "tindakan_petani": "Pantau pelebaran helai daun (cm) dan kedalaman warna hijau melalui modul CNN."
        },
        "Siap Panen (22 - 28 HST)": {
            "rentang_hari": "22 - 28 HST (Hari ke-32 s.d. ke-38)",
            "lebar_daun_cm": ">= 9,6 cm (9,6 - 12,2 cm)",
            "warna_daun": "Hijau tua pekat berklorofil tinggi",
            "kebutuhan_air": "Kelembapan tanah stabil ~52% - 58%.",
            "kebutuhan_suhu": "22 - 26°C.",
            "tindakan_petani": "Panen pada pagi hari (sebelum pukul 09.00) atau sore hari pada rentang 22 - 28 HST."
        }
    },
    "parameter_lingkungan_ideal": {
        "suhu_optimal": "22°C - 28,5°C",
        "kelembapan_tanah_optimal": "50% - 65% (Optimal)",
        "anomali_kelembapan_tinggi": "> 65% berisiko memicu akar kurang oksigen (Basah)",
        "anomali_kelembapan_rendah": "< 50% memicu penyiraman otomatis agar tanaman tidak layu (Kering)",
        "ph_tanah_optimal": "5,8 - 6,5",
        "kebutuhan_cahaya": "6 - 8 jam sinar matahari penuh per hari"
    },
    "rekomendasi_tindakan": {
        "wet_soil": "Hentikan penyiraman sementara dan pastikan drainase media tanah (polybag/bedengan) lancar.",
        "dry_soil": "Aktifkan pompa penyiraman otomatis hingga kelembapan media tanah kembali ke kisaran 50% - 65%.",
        "stagnant_growth": "Periksa kesuburan media tanah, pH tanah (5,8 - 6,5), dan kecukupan sinar matahari.",
        "harvest_urgent": "🚨 PUNCAK PANEN (28 HST / Hari ke-38): Siklus 10 hari semai + 28 hari tanam telah selesai. Segera panen hari ini!",
        "harvest_ready": "🥬 JENDELA PANEN OPTIMAL (22 - 28 HST): Lebar daun >= 9,6 cm dan warna hijau tua pekat siap panen.",
        "optimal": "Pertahankan parameter media tanah saat ini (kelembapan 50% - 65%, pH tanah 5,8 - 6,5)."
    }
}


def get_growth_stage_info(stage_name: str) -> dict:
    for k, v in PACOY_KNOWLEDGE["fase_pertumbuhan"].items():
        if stage_name.lower() in k.lower():
            return v
    return PACOY_KNOWLEDGE["fase_pertumbuhan"]["Masa Pertumbuhan (Vegetatif)"]


def get_agronomic_recommendation(soil_moisture: float, temperature: float, dap: int = None) -> list:
    recs = []
    if dap is not None:
        if dap >= 28:
            recs.append("🚨 <strong>PUNCAK PANEN (28 HST / Hari ke-38):</strong> Siklus 10 hari semai + 28 hari tanam telah selesai. Segera panen untuk mutu terbaik.")
        elif dap >= 22:
            recs.append(f"🥬 <strong>JENDELA PANEN OPTIMAL ({dap}/28 HST):</strong> Tanaman siap panen (sisa {28 - dap} hari menuju puncak 28 HST).")
        elif dap == 0:
            recs.append("🌱 <strong>MASA SEMAI (1–10 Hari):</strong> Jaga kelembapan media semai sebelum pindah tanam ke media tanah.")

    if soil_moisture > 65.0:
        recs.append(PACOY_KNOWLEDGE["rekomendasi_tindakan"]["wet_soil"])
    elif soil_moisture < 50.0:
        recs.append(PACOY_KNOWLEDGE["rekomendasi_tindakan"]["dry_soil"])
    else:
        recs.append(PACOY_KNOWLEDGE["rekomendasi_tindakan"]["optimal"])

    if temperature > 29.0:
        recs.append("Tingkatkan sirkulasi udara atau pasang naungan ringan untuk menekan penguapan daun.")
    elif temperature < 20.0:
        recs.append("Pertahankan suhu lingkungan di atas 20°C untuk menjaga laju fotosintesis optimal.")

    return recs
