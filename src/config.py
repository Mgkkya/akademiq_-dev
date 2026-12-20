"""Proje genelindeki sabitler, dosya yolları, veri sözleşmesi ve deney ayarları.

Bu dosya tek doğruluk kaynağıdır: eşikler, bölme oranları, hiperparametre ızgaraları
ve veri sözleşmesi burada tanımlanır; diğer modüller bu değerleri okur.
"""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Dosya yolları
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "energydata_complete.csv"
PROCESSED_DIR = DATA_DIR / "processed"
DAILY_TABLE_PATH = PROCESSED_DIR / "daily_table.csv"
FEATURE_TABLE_PATH = PROCESSED_DIR / "feature_table.csv"

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"
REPORT_PATH = REPORTS_DIR / "final_report.md"
VALIDATION_MD_PATH = REPORTS_DIR / "validation_results.md"
VALIDATION_JSON_PATH = REPORTS_DIR / "validation_results.json"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
QUALITY_JSON_PATH = ARTIFACTS_DIR / "quality_summary.json"
SPLIT_JSON_PATH = ARTIFACTS_DIR / "split.json"
SELECTION_JSON_PATH = ARTIFACTS_DIR / "selection.json"
TEST_LOG_PATH = ARTIFACTS_DIR / "test_evaluation_log.json"
EVAL_JSON_PATH = ARTIFACTS_DIR / "evaluation_summary.json"
FIGURE_STATS_PATH = ARTIFACTS_DIR / "figure_stats.json"
ENV_JSON_PATH = ARTIFACTS_DIR / "environment.json"

NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "01_eda_and_modeling.ipynb"


def ensure_dirs() -> None:
    """Çıktı klasörlerini oluşturur (yoksa)."""
    for p in (PROCESSED_DIR, FIGURES_DIR, TABLES_DIR, MODELS_DIR, ARTIFACTS_DIR):
        p.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Veri kaynağı (UCI sayfasından doğrulandı)
# ---------------------------------------------------------------------------
DATASET = {
    "name": "Appliances Energy Prediction",
    "repository": "UCI Machine Learning Repository",
    "uci_id": 374,
    "doi": "10.24432/C5VC8G",
    "doi_url": "https://doi.org/10.24432/C5VC8G",
    "page_url": "https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction",
    "license": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
    "license_short": "CC BY 4.0",
    "license_url": "https://creativecommons.org/licenses/by/4.0/legalcode",
    "citation_apa": (
        "Candanedo, L. (2017). Appliances Energy Prediction [Dataset]. "
        "UCI Machine Learning Repository. https://doi.org/10.24432/C5VC8G"
    ),
    "paper": (
        "Candanedo, L. M., Feldheim, V., & Deramaix, D. (2017). Data driven prediction "
        "models of energy use of appliances in a low-energy house. Energy and Buildings, "
        "140, 81-97. https://doi.org/10.1016/j.enbuild.2017.01.083"
    ),
    "github": "https://github.com/LuisM78/Appliances-energy-prediction-data",
    "zip_name": "appliances+energy+prediction.zip",
    "file_name": "energydata_complete.csv",
    "download_date_iso": "2026-12-18",
    "download_date_tr": "18 Aralık 2026",
    "expected_sha256": "2820bf712ad0275cb18b85a05250926100d8e65ebb9f4d2d016ca91ea152a25d",
    "expected_rows": 19735,
    "weather_station": "Chièvres Havalimanı meteoroloji istasyonu (Belçika), rp5.ru",
}

# ---------------------------------------------------------------------------
# Veri sözleşmesi: dosyadaki GERÇEK kolonlar (sıra dahil). Sahte kolon üretilmez.
# ---------------------------------------------------------------------------
EXPECTED_COLUMNS = [
    "date", "Appliances", "lights",
    "T1", "RH_1", "T2", "RH_2", "T3", "RH_3", "T4", "RH_4", "T5", "RH_5",
    "T6", "RH_6", "T7", "RH_7", "T8", "RH_8", "T9", "RH_9",
    "T_out", "Press_mm_hg", "RH_out", "Windspeed", "Visibility", "Tdewpoint",
    "rv1", "rv2",
]

# kolon -> (Türkçe açıklama, birim, ölçüm kaynağı)
DATA_DICTIONARY = {
    "date": ("Zaman damgası (yıl-ay-gün saat:dakika:saniye), 10 dakikalık kayıt", "-", "Kayıt sistemi"),
    "Appliances": ("Cihazların 10 dakikalık kayıt aralığındaki enerji tüketimi (hedefin kaynağı)", "Wh / 10 dk", "m-bus enerji sayacı"),
    "lights": ("Aydınlatma armatürlerinin 10 dakikalık enerji tüketimi", "Wh / 10 dk", "m-bus enerji sayacı"),
    "T1": ("Mutfak sıcaklığı", "°C", "ZigBee sensör ağı"),
    "RH_1": ("Mutfak bağıl nemi", "%", "ZigBee sensör ağı"),
    "T2": ("Oturma odası sıcaklığı", "°C", "ZigBee sensör ağı"),
    "RH_2": ("Oturma odası bağıl nemi", "%", "ZigBee sensör ağı"),
    "T3": ("Çamaşır odası sıcaklığı", "°C", "ZigBee sensör ağı"),
    "RH_3": ("Çamaşır odası bağıl nemi", "%", "ZigBee sensör ağı"),
    "T4": ("Ofis odası sıcaklığı", "°C", "ZigBee sensör ağı"),
    "RH_4": ("Ofis odası bağıl nemi", "%", "ZigBee sensör ağı"),
    "T5": ("Banyo sıcaklığı", "°C", "ZigBee sensör ağı"),
    "RH_5": ("Banyo bağıl nemi", "%", "ZigBee sensör ağı"),
    "T6": ("Bina dışı sıcaklık (kuzey cephe)", "°C", "ZigBee sensör ağı"),
    "RH_6": ("Bina dışı bağıl nem (kuzey cephe)", "%", "ZigBee sensör ağı"),
    "T7": ("Ütü odası sıcaklığı", "°C", "ZigBee sensör ağı"),
    "RH_7": ("Ütü odası bağıl nemi", "%", "ZigBee sensör ağı"),
    "T8": ("Genç odası 2 sıcaklığı", "°C", "ZigBee sensör ağı"),
    "RH_8": ("Genç odası 2 bağıl nemi", "%", "ZigBee sensör ağı"),
    "T9": ("Ebeveyn odası sıcaklığı", "°C", "ZigBee sensör ağı"),
    "RH_9": ("Ebeveyn odası bağıl nemi", "%", "ZigBee sensör ağı"),
    "T_out": ("Dış hava sıcaklığı", "°C", "Chièvres istasyonu (saatlik veri, enterpolasyonlu)"),
    "Press_mm_hg": ("Atmosfer basıncı", "mm Hg", "Chièvres istasyonu (saatlik veri, enterpolasyonlu)"),
    "RH_out": ("Dış bağıl nem", "%", "Chièvres istasyonu (saatlik veri, enterpolasyonlu)"),
    "Windspeed": ("Rüzgâr hızı", "m/s", "Chièvres istasyonu (saatlik veri, enterpolasyonlu)"),
    "Visibility": ("Görüş mesafesi", "km", "Chièvres istasyonu (saatlik veri, enterpolasyonlu)"),
    "Tdewpoint": ("Çiy noktası sıcaklığı", "°C", "Chièvres istasyonu (saatlik veri, enterpolasyonlu)"),
    "rv1": ("Rastgele değişken 1 (veri setine model testi için eklenmiş)", "boyutsuz", "Yapay"),
    "rv2": ("Rastgele değişken 2 (veri setine model testi için eklenmiş)", "boyutsuz", "Yapay"),
}

INDOOR_T = ["T1", "T2", "T3", "T4", "T5", "T7", "T8", "T9"]
INDOOR_RH = ["RH_1", "RH_2", "RH_3", "RH_4", "RH_5", "RH_7", "RH_8", "RH_9"]
STATION_COLUMNS = ["T_out", "Press_mm_hg", "RH_out", "Windspeed", "Visibility", "Tdewpoint"]

# Modelde kullanılmayan kolonlar ve gerekçeleri
EXCLUDED_COLUMNS = {
    "rv1": "Veri sahibinin eklediği rastgele değişken; tahmin gücü tasarım gereği yoktur.",
    "rv2": "rv1 ile birebir aynı (tüm satırlarda eşit); rastgele değişken.",
    "T6": "Bina dışı kuzey cephe sensörü; istasyon sıcaklığı (T_out) ile r≈0,98 ve güneşlenmeden etkilenebilir; dış sıcaklık için T_out kullanıldı.",
    "RH_6": "Fiziksel olarak şüpheli düşük değerler (%1 tabanı) içeriyor; dış nem için istasyonun RH_out değeri kullanıldı.",
}

# ---------------------------------------------------------------------------
# Örnekleme ve günlük toplulaştırma
# ---------------------------------------------------------------------------
INTERVAL_MINUTES = 10
EXPECTED_PER_DAY = 24 * 60 // INTERVAL_MINUTES  # 144
COVERAGE_MIN = 0.95  # günlük ölçüm kapsaması eşiği (>= 137/144 ölçüm)
WH_PER_KWH = 1000.0
TARGET = "daily_energy_kwh"

# Fiziksel olabilirlik sınırları (kalite raporu ve yayın kapısı için)
PLAUSIBILITY = {
    "Appliances_hard_max_wh": 1500.0,  # 10 dk'da 1,5 kWh = 9 kW ortalama güç; konut bağlantısı için olağandışı
    "Appliances_high_wh": 500.0,       # 10 dk'da >= 0,5 kWh = >= 3 kW ortalama güç: yüksek ama mümkün
    "indoor_t": (5.0, 40.0),
    "outdoor_t": (-30.0, 45.0),
    "rh": (0.0, 100.0),
    "rh6_suspicious_below": 5.0,      # dış ortam için %5 altı bağıl nem Belçika iklimiyle tutarsız
    "press_mm_hg": (675.0, 825.0),     # ~900-1100 hPa
    "windspeed": (0.0, 60.0),
    "visibility": (0.0, 100.0),
    "dewpoint_tolerance_c": 0.5,       # çiy noktası hava sıcaklığını aşamaz (enterpolasyon toleransı)
}

# Türetilmiş fiziksel değişkenler
HDD_BASE_C = 18.0       # Eurostat ısıtma derece-gün tanımı: Tm <= 15 °C ise HDD = 18 - Tm
HDD_THRESHOLD_C = 15.0
HOLIDAY_COUNTRY = "BE"  # hava istasyonu ve konut Belçika'da

# ---------------------------------------------------------------------------
# Kronolojik bölme ve iç doğrulama
# ---------------------------------------------------------------------------
TRAIN_FRAC = 0.68
VAL_FRAC = 0.16  # test = kalan (~%16)
SPLIT_BOUNDS = {"train": (0.65, 0.70), "val": (0.15, 0.20), "test": (0.15, 0.20)}
INNER_N_SPLITS = 4       # eğitim dönemi içinde expanding-window katları
INNER_TEST_SIZE = 10     # her iç katın değerlendirme penceresi (gün)
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Hiperparametre ızgaraları (bilinçli olarak küçük tutuldu)
# ---------------------------------------------------------------------------
PARAM_GRIDS = {
    # ~50-88 eğitim günü ve birbiriyle ilişkili gecikme özellikleri: büzülme gücü ana ayar.
    "ridge": {"alpha": [0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]},
    # L1/L2 dengesi: hangi özellik gruplarının sıfırlandığını görmek için.
    "elasticnet": {"alpha": [0.03, 0.1, 0.3, 1.0], "l1_ratio": [0.2, 0.5, 0.8]},
    # Küçük veri: ağaç derinliği ve yaprak büyüklüğü varyansı kontrol eden iki ayar.
    "random_forest": {"max_depth": [3, 5, None], "min_samples_leaf": [3, 8]},
    # Sığ ağaçlar + iki öğrenme hızı; küçük veride aşırı öğrenmeyi sınırlamak için.
    "hist_gradient_boosting": {"learning_rate": [0.03, 0.1], "max_depth": [2, 3]},
}
FIXED_PARAMS = {
    "ridge": {},
    "elasticnet": {"max_iter": 50000},
    "random_forest": {"n_estimators": 300, "max_features": 0.5, "n_jobs": -1},
    "hist_gradient_boosting": {"max_iter": 150, "min_samples_leaf": 8, "l2_regularization": 1.0,
                               "early_stopping": False},
}
FAMILY_LABELS = {
    "ridge": "Ridge",
    "elasticnet": "ElasticNet",
    "random_forest": "RandomForest",
    "hist_gradient_boosting": "HistGradientBoosting",
}
# Açıklanabilirlik/karmaşıklık sırası (seçim kuralında eşitlik bozucu)
COMPLEXITY_RANK = {"ridge": 1, "elasticnet": 1, "random_forest": 2, "hist_gradient_boosting": 3}
SELECTION_TOLERANCE = 0.02  # en iyi MAE'nin %2 yakınındaki daha basit model tercih edilir

# ---------------------------------------------------------------------------
# Değerlendirme
# ---------------------------------------------------------------------------
PI_QUANTILES = (0.10, 0.90)   # %80 tahmin aralığı (geliştirme dönemi örneklem-dışı hatalarından)
HIGH_Q = 0.75                 # yüksek tüketim eşiği: eğitim hedefinin 75. yüzdeliği
LOW_Q = 0.25                  # düşük tüketim eşiği: eğitim hedefinin 25. yüzdeliği
N_BOOTSTRAP = 5000
BOOTSTRAP_BLOCK = 7
PERM_REPEATS = 30

# Yayın kapısı (tahmin yayınlanmadan önce veri kalitesi kontrolü)
GATE = {
    "min_coverage_prev_day": COVERAGE_MIN,
    "lookback_days": 7,
    "review_if_outside_train_range": True,
}

TR_DAYS = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]
TR_DAYS_SHORT = ["Pzt", "Sal", "Çar", "Per", "Cum", "Cmt", "Paz"]
TR_MONTHS = ["", "Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz",
             "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık"]
TR_MONTHS_SHORT = ["", "Oca", "Şub", "Mar", "Nis", "May", "Haz", "Tem", "Ağu", "Eyl",
                   "Eki", "Kas", "Ara"]
