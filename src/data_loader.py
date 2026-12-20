"""Ham veriyi yükleme, kolon/sözleşme doğrulama, veri kalitesi raporu ve günlük toplulaştırma.

Hedef: 10 dakikalık `Appliances` (Wh / 10 dk) ölçümlerinin gün bazında toplamı ->
`daily_energy_wh` (Wh/gün) -> `daily_energy_kwh` = daily_energy_wh / 1000 (kWh/gün).
Ölçüm kapsaması %95'in altındaki günler 0 ile DOLDURULMAZ; hedefleri NaN bırakılır ve
modelleme dışında tutulur.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .utils import fmt_int, rel, save_json, sha256_file


# ---------------------------------------------------------------------------
# Yükleme ve sözleşme doğrulaması
# ---------------------------------------------------------------------------
class DataContractError(ValueError):
    """Veri dosyası beklenen sözleşmeye uymuyor."""


def file_fingerprint(path=C.RAW_DATA_PATH) -> dict:
    return {"path": rel(path), "size_bytes": path.stat().st_size, "sha256": sha256_file(path)}


def load_raw(path=C.RAW_DATA_PATH, verify_hash: bool = True) -> pd.DataFrame:
    """CSV'yi okur, gerçek kolonları sözleşmeyle karşılaştırır ve zaman damgasını ayrıştırır."""
    if not path.exists():
        raise FileNotFoundError(
            f"Veri dosyası bulunamadı: {path}\n"
            f"UCI sayfasından ({C.DATASET['page_url']}) '{C.DATASET['zip_name']}' indirip içindeki "
            f"'{C.DATASET['file_name']}' dosyasını data/raw/ klasörüne koyun."
        )
    if verify_hash:
        digest = sha256_file(path)
        if digest != C.DATASET["expected_sha256"]:
            raise DataContractError(
                f"SHA-256 uyuşmuyor: {digest} (beklenen {C.DATASET['expected_sha256']}). "
                "Dosya değişmiş veya farklı bir sürüm olabilir; analiz bu dosya için doğrulanmadı."
            )
    df = pd.read_csv(path)
    cols = [str(c) for c in df.columns]
    if cols != C.EXPECTED_COLUMNS:
        missing = [c for c in C.EXPECTED_COLUMNS if c not in cols]
        extra = [c for c in cols if c not in C.EXPECTED_COLUMNS]
        raise DataContractError(f"Kolonlar sözleşmeye uymuyor. Eksik: {missing}; fazla: {extra}; sıra: {cols}")
    numeric = [c for c in C.EXPECTED_COLUMNS if c != "date"]
    for c in numeric:
        if not pd.api.types.is_numeric_dtype(df[c]):
            raise DataContractError(f"'{c}' kolonu sayısal değil (tip: {df[c].dtype}).")
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d %H:%M:%S")
    if not df["date"].is_monotonic_increasing:
        df = df.sort_values("date", kind="stable").reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Fiziksel yardımcılar
# ---------------------------------------------------------------------------
def absolute_humidity(temp_c, rh_pct):
    """Mutlak nem (g/m³). Magnus formülü (WMO katsayıları 6,112 / 17,62 / 243,12)."""
    t = np.asarray(temp_c, dtype=float)
    rh = np.asarray(rh_pct, dtype=float)
    es = 6.112 * np.exp(17.62 * t / (243.12 + t))  # doymuş buhar basıncı, hPa
    e = rh / 100.0 * es
    return 216.7 * e / (273.15 + t)


def heating_degree_days(t_mean):
    """Eurostat tanımı: Tm <= 15 °C ise HDD = 18 - Tm, aksi halde 0 (NaN korunur)."""
    t = pd.Series(t_mean, dtype=float)
    hdd = np.where(t <= C.HDD_THRESHOLD_C, C.HDD_BASE_C - t, 0.0)
    return pd.Series(np.where(t.isna(), np.nan, hdd), index=t.index)


# ---------------------------------------------------------------------------
# Veri kalitesi
# ---------------------------------------------------------------------------
def quality_report(raw: pd.DataFrame) -> dict:
    """Zorunlu veri kalite kontrollerini hesaplar; tablolar DataFrame olarak döner."""
    q: dict = {}
    q["n_rows"], q["n_cols"] = int(raw.shape[0]), int(raw.shape[1])
    q["date_min"], q["date_max"] = raw["date"].min(), raw["date"].max()

    col_rows = []
    for c in raw.columns:
        s = raw[c]
        is_num = pd.api.types.is_numeric_dtype(s)
        desc, unit, source = C.DATA_DICTIONARY[c]
        col_rows.append({
            "Kolon": c, "Veri tipi": str(s.dtype), "Birim": unit,
            "Eksik": int(s.isna().sum()),
            "Min": float(s.min()) if is_num else np.nan,
            "Medyan": float(s.median()) if is_num else np.nan,
            "Max": float(s.max()) if is_num else np.nan,
        })
    q["columns"] = pd.DataFrame(col_rows)

    # Zaman damgası düzeni
    q["n_duplicate_timestamps"] = int(raw["date"].duplicated().sum())
    q["n_duplicate_rows"] = int(raw.duplicated().sum())
    diffs = raw["date"].diff().dropna()
    step = pd.Timedelta(minutes=C.INTERVAL_MINUTES)
    q["n_regular_intervals"] = int((diffs == step).sum())
    q["n_irregular_intervals"] = int((diffs != step).sum())
    expected_ts = int((q["date_max"] - q["date_min"]) / step) + 1
    q["expected_timestamps"] = expected_ts
    q["missing_timestamps"] = int(expected_ts - raw["date"].nunique())

    # Eksik değerler: alan ve zaman bazında
    q["missing_by_column_total"] = int(raw.isna().sum().sum())
    day = raw["date"].dt.normalize()
    miss_day = raw.drop(columns=["date"]).isna().sum(axis=1).groupby(day).sum()
    q["missing_cells_by_month"] = (
        raw.drop(columns=["date"]).isna().sum(axis=1).groupby(raw["date"].dt.to_period("M")).sum()
    )
    q["days_with_missing_cells"] = int((miss_day > 0).sum())

    # Günlük ölçüm sayısı ve kapsama
    counts = raw.groupby(day)["Appliances"].count()
    full_idx = pd.date_range(counts.index.min(), counts.index.max(), freq="D")
    counts = counts.reindex(full_idx, fill_value=0)
    cov = pd.DataFrame({"tarih": full_idx, "olcum_sayisi": counts.values})
    cov["beklenen"] = C.EXPECTED_PER_DAY
    cov["kapsama_orani"] = cov["olcum_sayisi"] / C.EXPECTED_PER_DAY
    cov["gecerli_gun"] = cov["kapsama_orani"] >= C.COVERAGE_MIN
    q["daily_coverage"] = cov

    # Yaz saati kontrolü: 27 Mart 2016 (Belçika'da saat 02:00 -> 03:00)
    dst_day = pd.Timestamp("2016-03-27")
    q["dst_day_count"] = int(counts.get(dst_day, 0))

    # Enerji: fiziksel olarak şüpheli değerler
    a, li = raw["Appliances"], raw["lights"]
    P = C.PLAUSIBILITY
    qa1, qa3 = a.quantile([0.25, 0.75])
    iqr = qa3 - qa1
    energy = [
        ("Appliances < 0 Wh (fiziksel olarak imkânsız)", int((a < 0).sum()), "Yok; kontrol geçti"),
        ("Appliances = 0 Wh (baz yük varken beklenmez)", int((a == 0).sum()), "Yok; en düşük değer 10 Wh"),
        (f"Appliances > {P['Appliances_hard_max_wh']:.0f} Wh/10 dk (> 9 kW ortalama güç)",
         int((a > P["Appliances_hard_max_wh"]).sum()), "Yok; konut bağlantısı için olağandışı değer bulunmadı"),
        (f"Appliances >= {P['Appliances_high_wh']:.0f} Wh/10 dk (>= 3 kW; yüksek ama mümkün)",
         int((a >= P["Appliances_high_wh"]).sum()), "Korundu: fırın/çamaşır gibi yüklerle uyumlu kısa pikler"),
        (f"Appliances > Q3 + 3·IQR ({qa3 + 3 * iqr:.0f} Wh) istatistiksel aykırı",
         int((a > qa3 + 3 * iqr).sum()), "Korundu: sağa çarpık tüketim dağılımının doğal kuyruğu"),
        ("Appliances 10 Wh'nin katı değil (sayaç çözünürlüğü)", int((a % 10 != 0).sum()),
         "Tüm değerler 10 Wh adımlı: ölçüm çözünürlüğü 10 Wh"),
        ("lights < 0 Wh", int((li < 0).sum()), "Yok"),
        ("lights 10 Wh'nin katı değil", int((li % 10 != 0).sum()), "Tüm değerler 10 Wh adımlı"),
        ("lights = 0 Wh olan kayıt payı (%)", round(100 * float((li == 0).mean()), 1),
         "Aydınlatmanın çoğu zaman kapalı olduğu dönemler; hata değil"),
    ]
    q["energy_checks"] = pd.DataFrame(energy, columns=["Kontrol", "Kayıt sayısı", "Karar / yorum"])
    q["appliances_max_wh"] = float(a.max())
    q["appliances_min_wh"] = float(a.min())

    # Sıcaklık / nem / hava aralıkları
    rng_rows = []

    def add_range(label, cols, lo, hi, note=""):
        vals = raw[cols].to_numpy().ravel()
        n_out = int(((vals < lo) | (vals > hi)).sum())
        rng_rows.append({"Değişken grubu": label, "Kolonlar": ", ".join(cols),
                         "Min": float(np.nanmin(vals)), "Max": float(np.nanmax(vals)),
                         "Makul aralık": f"[{lo:g}, {hi:g}]", "Aralık dışı": n_out, "Not": note})

    add_range("İç ortam sıcaklıkları (°C)", C.INDOOR_T, *P["indoor_t"])
    add_range("İç ortam bağıl nem (%)", C.INDOOR_RH, *P["rh"], "Banyo (RH_5) duş kaynaklı yüksek nem pikleri içerir")
    add_range("Dış sıcaklık - istasyon (°C)", ["T_out"], *P["outdoor_t"])
    add_range("Dış sıcaklık - bina kuzey cephe (°C)", ["T6"], *P["outdoor_t"])
    add_range("Dış bağıl nem - istasyon (%)", ["RH_out"], *P["rh"])
    n_rh6 = int((raw["RH_6"] < P["rh6_suspicious_below"]).sum())
    add_range("Dış bağıl nem - bina kuzey cephe (%)", ["RH_6"], P["rh6_suspicious_below"], 100.0,
              f"{fmt_int(n_rh6)} kayıt < %{P['rh6_suspicious_below']:g} (şüpheli; istasyon RH_out min %{raw['RH_out'].min():g})")
    add_range("Basınç (mm Hg)", ["Press_mm_hg"], *P["press_mm_hg"])
    add_range("Rüzgâr hızı (m/s)", ["Windspeed"], *P["windspeed"])
    add_range("Görüş (km)", ["Visibility"], *P["visibility"])
    q["range_checks"] = pd.DataFrame(rng_rows)
    q["rh6_low_count"] = n_rh6
    q["rh6_eq1_count"] = int((raw["RH_6"] <= 1.0).sum())
    low = raw.loc[raw["RH_6"] < P["rh6_suspicious_below"], "date"]
    q["rh6_low_days"] = int(low.dt.normalize().nunique())
    q["rh6_low_first"] = low.min() if len(low) else None
    q["rh6_low_last"] = low.max() if len(low) else None
    q["rh_out_min"] = float(raw["RH_out"].min())
    q["t6_t_out_corr"] = float(raw["T6"].corr(raw["T_out"]))

    # Çiy noktası hava sıcaklığını aşamaz
    q["dewpoint_violations"] = int((raw["Tdewpoint"] > raw["T_out"] + P["dewpoint_tolerance_c"]).sum())

    # Rastgele değişkenler
    q["rv_identical"] = bool((raw["rv1"] == raw["rv2"]).all())

    # Hava verisi enterpolasyon kanıtı: saat içi ikinci farklar ~0 ise doğrusal enterpolasyon
    minute = raw["date"].dt.minute
    interp = {}
    for c in C.STATION_COLUMNS:
        d2 = raw[c].diff().diff().abs()
        inside = d2[(minute != 10)].dropna()
        knot = d2[(minute == 10)].dropna()
        interp[c] = {"saat_ici_ikinci_fark_sifir_payi": float((inside < 1e-9).mean()),
                     "saat_basi_kirilma_payi": float((knot > 1e-9).mean())}
    q["weather_interpolation"] = interp
    return q


# ---------------------------------------------------------------------------
# Günlük toplulaştırma
# ---------------------------------------------------------------------------
AGG_VALUE_COLUMNS = [
    "energy_wh_observed", "lights_wh",
    "t_out_mean", "t_out_min", "t_out_max",
    "t_in_mean", "t_in_min", "t_in_max",
    "rh_out_mean", "rh_out_std", "rh_in_mean", "rh_in_std",
    "windspeed_mean", "press_mean", "visibility_mean", "tdewpoint_mean",
    "moisture_excess_mean",
]


def aggregate_daily(raw: pd.DataFrame) -> pd.DataFrame:
    """10 dakikalık veriyi takvim gününe toplar; eksik günleri 0 ile doldurmaz."""
    df = raw.copy()
    df["day"] = df["date"].dt.normalize()
    df["t_in"] = df[C.INDOOR_T].mean(axis=1)
    df["rh_in"] = df[C.INDOOR_RH].mean(axis=1)
    ah_in = absolute_humidity(df[C.INDOOR_T].to_numpy(), df[C.INDOOR_RH].to_numpy()).mean(axis=1)
    ah_out = absolute_humidity(df["T_out"].to_numpy(), df["RH_out"].to_numpy())
    df["moisture_excess"] = ah_in - ah_out  # g/m³: iç ortamda üretilen nem (doluluk/aktivite göstergesi)

    g = df.groupby("day", sort=True)
    daily = pd.DataFrame({
        "n_measurements": g["Appliances"].count(),
        "energy_wh_observed": g["Appliances"].sum(min_count=1),
        "lights_wh": g["lights"].sum(min_count=1),
        "t_out_mean": g["T_out"].mean(), "t_out_min": g["T_out"].min(), "t_out_max": g["T_out"].max(),
        "t_in_mean": g["t_in"].mean(), "t_in_min": g["t_in"].min(), "t_in_max": g["t_in"].max(),
        "rh_out_mean": g["RH_out"].mean(), "rh_out_std": g["RH_out"].std(),
        "rh_in_mean": g["rh_in"].mean(), "rh_in_std": g["rh_in"].std(),
        "windspeed_mean": g["Windspeed"].mean(), "press_mean": g["Press_mm_hg"].mean(),
        "visibility_mean": g["Visibility"].mean(), "tdewpoint_mean": g["Tdewpoint"].mean(),
        "moisture_excess_mean": g["moisture_excess"].mean(),
        "first_timestamp": g["date"].min(), "last_timestamp": g["date"].max(),
    })
    full_idx = pd.date_range(daily.index.min(), daily.index.max(), freq="D", name="date")
    daily = daily.reindex(full_idx)
    daily.index.name = "date"
    # Ölçüm SAYISI için 0 doğrudur (hiç kayıt yoksa); enerji değerleri NaN kalır.
    daily["n_measurements"] = daily["n_measurements"].fillna(0).astype(int)
    daily["expected_measurements"] = C.EXPECTED_PER_DAY
    daily["coverage_ratio"] = daily["n_measurements"] / C.EXPECTED_PER_DAY
    daily["is_valid_day"] = daily["coverage_ratio"] >= C.COVERAGE_MIN
    daily["energy_kwh_observed"] = daily["energy_wh_observed"] / C.WH_PER_KWH

    # Kapsaması yetersiz günlerin toplulaştırılmış değerleri güvenilir değildir -> NaN
    invalid = ~daily["is_valid_day"]
    for col in AGG_VALUE_COLUMNS:
        daily[col + "_valid"] = daily[col].where(~invalid)

    out = pd.DataFrame(index=daily.index)
    out["n_measurements"] = daily["n_measurements"]
    out["expected_measurements"] = daily["expected_measurements"]
    out["coverage_ratio"] = daily["coverage_ratio"]
    out["is_valid_day"] = daily["is_valid_day"]
    out["first_timestamp"] = daily["first_timestamp"]
    out["last_timestamp"] = daily["last_timestamp"]
    out["energy_wh_observed"] = daily["energy_wh_observed"]          # rapor amaçlı (kısmi toplam olabilir)
    out["energy_kwh_observed"] = daily["energy_kwh_observed"]
    out["daily_energy_wh"] = daily["energy_wh_observed_valid"]        # hedef (Wh/gün), geçersiz gün = NaN
    out[C.TARGET] = out["daily_energy_wh"] / C.WH_PER_KWH            # hedef (kWh/gün) = Wh / 1000
    out["avg_power_kw"] = out[C.TARGET] / 24.0                         # bilgi: günlük ortalama güç
    out["lights_kwh"] = daily["lights_wh_valid"] / C.WH_PER_KWH
    for col in ["t_out_mean", "t_out_min", "t_out_max", "t_in_mean", "t_in_min", "t_in_max",
                "rh_out_mean", "rh_out_std", "rh_in_mean", "rh_in_std", "windspeed_mean",
                "press_mean", "visibility_mean", "tdewpoint_mean", "moisture_excess_mean"]:
        out[col] = daily[col + "_valid"]
    out["t_out_range"] = out["t_out_max"] - out["t_out_min"]
    out["t_in_range"] = out["t_in_max"] - out["t_in_min"]
    out["t_in_out_diff"] = out["t_in_mean"] - out["t_out_mean"]
    out["hdd"] = heating_degree_days(out["t_out_mean"]).to_numpy()
    return out


def exclusion_effect(raw: pd.DataFrame, daily: pd.DataFrame) -> dict:
    """Kapsaması yetersiz günler için alternatif kararların etkisini hesaplar."""
    valid = daily[daily["is_valid_day"]]
    invalid = daily[~daily["is_valid_day"]]
    # Tam günlerde saatlik enerji payı (kısmi günün kapsadığı saatlerin tipik payı)
    full_days = valid.index
    r = raw[raw["date"].dt.normalize().isin(full_days)]
    slot = r["date"].dt.hour * 6 + r["date"].dt.minute // 10
    slot_share = r.groupby(slot)["Appliances"].sum() / r["Appliances"].sum()

    rows = []
    for d, row in invalid.iterrows():
        rd = raw[raw["date"].dt.normalize() == d]
        slots = (rd["date"].dt.hour * 6 + rd["date"].dt.minute // 10).unique()
        share_energy = float(slot_share.reindex(slots).fillna(0).sum())
        share_time = len(slots) / C.EXPECTED_PER_DAY
        obs = float(row["energy_kwh_observed"])
        same_dow = valid.loc[valid.index.dayofweek == d.dayofweek, C.TARGET]
        rows.append({
            "Tarih": d.strftime("%Y-%m-%d"),
            "Kapsanan saatler": f"{rd['date'].min():%H:%M}-{rd['date'].max():%H:%M}",
            "Ölçüm": int(row["n_measurements"]),
            "Kapsama": float(row["coverage_ratio"]),
            "Gözlenen kısmi toplam (kWh)": obs,
            "0 ile doldurma (kWh)": 0.0,
            "Kapsamayla ölçekleme (kWh)": obs / share_time,
            "Profil payıyla ölçekleme (kWh)": obs / share_energy if share_energy > 0 else np.nan,
            "Kapsanan saatlerin tipik enerji payı": share_energy,
            "Aynı gün-türü ortalaması (kWh)": float(same_dow.mean()),
        })
    tab = pd.DataFrame(rows)

    def summ(series, label):
        s = pd.Series(series, dtype=float)
        return {"Senaryo": label, "Gün sayısı": int(s.notna().sum()), "Ortalama (kWh)": s.mean(),
                "Medyan (kWh)": s.median(), "Min (kWh)": s.min(), "Std (kWh)": s.std()}

    obs_all = daily["energy_kwh_observed"]
    scen = [
        summ(valid[C.TARGET], "Seçilen: kısmi günleri dışla"),
        summ(obs_all, "Kısmi toplamları olduğu gibi kullan"),
        summ(obs_all.where(daily["is_valid_day"], 0.0), "Kısmi günleri 0 ile doldur (yanlış)"),
    ]
    scaled = obs_all.copy()
    for _, rr in tab.iterrows():
        scaled.loc[pd.Timestamp(rr["Tarih"])] = rr["Kapsamayla ölçekleme (kWh)"]
    scen.append(summ(scaled, "Kapsama oranıyla ölçekle"))
    return {"invalid_days": tab, "scenarios": pd.DataFrame(scen)}


def run(save: bool = True, verbose: bool = True) -> dict:
    """Yükle -> kalite raporu -> günlük tablo. Çıktıları diske yazar."""
    C.ensure_dirs()
    fp = file_fingerprint()
    raw = load_raw()
    q = quality_report(raw)
    daily = aggregate_daily(raw)
    eff = exclusion_effect(raw, daily)

    # Wh -> kWh doğrulaması: geçerli günlerde kWh*1000 == ham Wh toplamı
    valid = daily[daily["is_valid_day"]]
    raw_valid_sum = raw.loc[raw["date"].dt.normalize().isin(valid.index), "Appliances"].sum()
    conv_ok = bool(np.isclose(valid[C.TARGET].sum() * C.WH_PER_KWH, raw_valid_sum)) and \
        bool(np.allclose(valid[C.TARGET] * C.WH_PER_KWH, valid["daily_energy_wh"]))

    if save:
        daily.to_csv(C.DAILY_TABLE_PATH)
        q["columns"].to_csv(C.TABLES_DIR / "kalite_kolonlar.csv", index=False)
        q["energy_checks"].to_csv(C.TABLES_DIR / "kalite_enerji_kontrolleri.csv", index=False)
        q["range_checks"].to_csv(C.TABLES_DIR / "kalite_aralik_kontrolleri.csv", index=False)
        q["daily_coverage"].to_csv(C.TABLES_DIR / "gunluk_kapsama.csv", index=False)
        eff["invalid_days"].to_csv(C.TABLES_DIR / "dislanan_gunler.csv", index=False)
        eff["scenarios"].to_csv(C.TABLES_DIR / "dislama_senaryolari.csv", index=False)
        summary = {
            "file": fp,
            "n_rows": q["n_rows"], "n_cols": q["n_cols"],
            "columns_match_contract": True,
            "date_min": q["date_min"], "date_max": q["date_max"],
            "n_duplicate_timestamps": q["n_duplicate_timestamps"],
            "n_duplicate_rows": q["n_duplicate_rows"],
            "n_irregular_intervals": q["n_irregular_intervals"],
            "expected_timestamps": q["expected_timestamps"],
            "missing_timestamps": q["missing_timestamps"],
            "missing_cells_total": q["missing_by_column_total"],
            "days_with_missing_cells": q["days_with_missing_cells"],
            "dst_day_count": q["dst_day_count"],
            "appliances_min_wh": q["appliances_min_wh"], "appliances_max_wh": q["appliances_max_wh"],
            "rh6_low_count": q["rh6_low_count"], "rh6_eq1_count": q["rh6_eq1_count"],
            "rh6_low_days": q["rh6_low_days"], "rh6_low_first": q["rh6_low_first"],
            "rh6_low_last": q["rh6_low_last"], "rh_out_min": q["rh_out_min"],
            "t6_t_out_corr": q["t6_t_out_corr"],
            "dewpoint_violations": q["dewpoint_violations"],
            "rv_identical": q["rv_identical"],
            "weather_interpolation": q["weather_interpolation"],
            "n_calendar_days": int(len(daily)),
            "n_valid_days": int(daily["is_valid_day"].sum()),
            "n_invalid_days": int((~daily["is_valid_day"]).sum()),
            "valid_first_day": valid.index.min(), "valid_last_day": valid.index.max(),
            "wh_to_kwh_check": conv_ok,
            "raw_valid_energy_wh": float(raw_valid_sum),
        }
        save_json(summary, C.QUALITY_JSON_PATH)
    if verbose:
        print(f"[veri] {q['n_rows']} satır x {q['n_cols']} kolon | {q['date_min']} -> {q['date_max']}")
        print(f"[veri] takvim günü={len(daily)}, geçerli gün={int(daily['is_valid_day'].sum())}, "
              f"Wh->kWh kontrolü={'GEÇTİ' if conv_ok else 'KALDI'}")
    return {"raw": raw, "quality": q, "daily": daily, "exclusion": eff, "wh_to_kwh_ok": conv_ok}


if __name__ == "__main__":
    run()
