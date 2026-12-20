"""Günlük özellik tablosu, özellik setleri, veri sözlüğü ve sızıntı (leakage) denetimi.

Tahmin anı tanımı: D+1 günü için tahmin, D gününün son ölçümü (23:50) alındıktan sonra
üretilir. Bu nedenle hedef gün t için kullanılan TÜM üretim özellikleri yalnızca t-1 ve
öncesindeki günlerden gelir. Geleceği geçmişe taşıyan negatif kaydırma hiçbir yerde
kullanılmaz; bu durum hem statik (AST taraması) hem dinamik (pertürbasyon testi) olarak
denetlenir.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .data_loader import aggregate_daily

# ---------------------------------------------------------------------------
# Özellik adları
# ---------------------------------------------------------------------------
HISTORY_FEATURES = ["lag_1", "lag_7", "roll3_mean", "roll3_std", "roll3_max",
                    "roll7_mean", "roll7_std", "roll7_max"]
CALENDAR_NUMERIC = ["is_weekend", "is_holiday"]
CALENDAR_CATEGORICAL = ["day_of_week"]

PREV_WEATHER_SRC = {
    "prev_t_out_mean": "t_out_mean", "prev_t_out_min": "t_out_min", "prev_t_out_max": "t_out_max",
    "prev_t_out_range": "t_out_range", "prev_rh_out_mean": "rh_out_mean", "prev_rh_out_std": "rh_out_std",
    "prev_windspeed_mean": "windspeed_mean", "prev_press_mean": "press_mean",
    "prev_visibility_mean": "visibility_mean", "prev_tdewpoint_mean": "tdewpoint_mean", "prev_hdd": "hdd",
}
PREV_INDOOR_SRC = {
    "prev_t_in_mean": "t_in_mean", "prev_t_in_min": "t_in_min", "prev_t_in_max": "t_in_max",
    "prev_t_in_range": "t_in_range", "prev_rh_in_mean": "rh_in_mean", "prev_rh_in_std": "rh_in_std",
    "prev_t_in_out_diff": "t_in_out_diff", "prev_moisture_excess": "moisture_excess_mean",
}
PREV_OPS_SRC = {"prev_lights_kwh": "lights_kwh"}
ORACLE_SRC = {  # yalnızca senaryo analizi: hedef günün dış hava ölçümleri (tahmin anında YOK)
    "tgt_t_out_mean": "t_out_mean", "tgt_t_out_min": "t_out_min", "tgt_t_out_max": "t_out_max",
    "tgt_rh_out_mean": "rh_out_mean", "tgt_windspeed_mean": "windspeed_mean",
    "tgt_press_mean": "press_mean", "tgt_visibility_mean": "visibility_mean",
    "tgt_tdewpoint_mean": "tdewpoint_mean", "tgt_hdd": "hdd",
}
PREV_WEATHER = list(PREV_WEATHER_SRC)
PREV_INDOOR = list(PREV_INDOOR_SRC)
PREV_OPS = list(PREV_OPS_SRC)
ORACLE = list(ORACLE_SRC)
PRODUCTION_FEATURES = HISTORY_FEATURES + CALENDAR_NUMERIC + CALENDAR_CATEGORICAL + PREV_WEATHER + PREV_INDOOR + PREV_OPS

FEATURE_SETS = {
    "F1_gecmis": {
        "label": "F1: geçmiş tüketim",
        "numeric": HISTORY_FEATURES, "categorical": [], "eligible": True},
    "F2_gecmis_takvim": {
        "label": "F2: F1 + takvim",
        "numeric": HISTORY_FEATURES + CALENDAR_NUMERIC, "categorical": CALENDAR_CATEGORICAL, "eligible": True},
    "F3_gecmis_takvim_hava": {
        "label": "F3: F2 + hava ve iç ortam (önceki gün)",
        "numeric": HISTORY_FEATURES + CALENDAR_NUMERIC + PREV_WEATHER + PREV_INDOOR,
        "categorical": CALENDAR_CATEGORICAL, "eligible": True},
    "F4_tam": {
        "label": "F4: F3 + aydınlatma (önceki gün)",
        "numeric": HISTORY_FEATURES + CALENDAR_NUMERIC + PREV_WEATHER + PREV_INDOOR + PREV_OPS,
        "categorical": CALENDAR_CATEGORICAL, "eligible": True},
    "S_mukemmel_hava_tahmini": {
        "label": "Senaryo: F4 + hedef günün gerçekleşen dış havası (mükemmel hava tahmini varsayımı)",
        "numeric": HISTORY_FEATURES + CALENDAR_NUMERIC + PREV_WEATHER + PREV_INDOOR + PREV_OPS + ORACLE,
        "categorical": CALENDAR_CATEGORICAL, "eligible": False},
}


def feature_columns(fs_name: str) -> list[str]:
    fs = FEATURE_SETS[fs_name]
    return list(fs["numeric"]) + list(fs["categorical"])


# ---------------------------------------------------------------------------
# Veri sözlüğü: her özellik için kaynak, formül, birim, tahmin anında mevcudiyet
# ---------------------------------------------------------------------------
_AVAIL_PAST = "Evet: D günü 23:50 ölçümünden sonra bilinir"
_AVAIL_CAL = "Evet: takvimden önceden bilinir"
_AVAIL_NO = "Hayır: hedef günün kendi ölçümü (yalnızca senaryo)"

FEATURE_SPECS = [
    # Takvim
    {"Özellik": "day_of_week", "Grup": "Takvim", "Kaynak kolonlar": "date",
     "Formül": "hedef günün haftanın günü (0=Pzt ... 6=Paz); modelde one-hot", "Birim": "kategori", "Tahmin anında": _AVAIL_CAL},
    {"Özellik": "is_weekend", "Grup": "Takvim", "Kaynak kolonlar": "date",
     "Formül": "1[day_of_week >= 5]", "Birim": "0/1", "Tahmin anında": _AVAIL_CAL},
    {"Özellik": "is_holiday", "Grup": "Takvim", "Kaynak kolonlar": "date",
     "Formül": "1[hedef gün Belçika resmî tatili] (holidays paketi, ülke=BE)", "Birim": "0/1", "Tahmin anında": _AVAIL_CAL},
    {"Özellik": "month / season", "Grup": "Takvim (yalnızca EDA)", "Kaynak kolonlar": "date",
     "Formül": "ay numarası; mevsim = Kış (Ara-Şub), İlkbahar (Mar-May)", "Birim": "kategori",
     "Tahmin anında": _AVAIL_CAL + "; modele alınmadı (test ayı Mayıs eğitimde yok)"},
    # Geçmiş tüketim
    {"Özellik": "lag_1", "Grup": "Geçmiş tüketim", "Kaynak kolonlar": "Appliances",
     "Formül": "y(t-1); y(d) = Σ Appliances(d) / 1000", "Birim": "kWh", "Tahmin anında": _AVAIL_PAST},
    {"Özellik": "lag_7", "Grup": "Geçmiş tüketim", "Kaynak kolonlar": "Appliances",
     "Formül": "y(t-7) (geçen haftanın aynı günü)", "Birim": "kWh", "Tahmin anında": _AVAIL_PAST},
    {"Özellik": "roll3_mean / roll3_std / roll3_max", "Grup": "Geçmiş tüketim", "Kaynak kolonlar": "Appliances",
     "Formül": "y(t-3..t-1) ortalama / std (ddof=1) / max", "Birim": "kWh", "Tahmin anında": _AVAIL_PAST},
    {"Özellik": "roll7_mean / roll7_std / roll7_max", "Grup": "Geçmiş tüketim", "Kaynak kolonlar": "Appliances",
     "Formül": "y(t-7..t-1) ortalama / std (ddof=1) / max", "Birim": "kWh", "Tahmin anında": _AVAIL_PAST},
    # Hava (önceki gün)
    {"Özellik": "prev_t_out_mean / _min / _max / _range", "Grup": "Hava (önceki gün)", "Kaynak kolonlar": "T_out",
     "Formül": "t-1 gününün T_out ortalama / min / max / (max-min)", "Birim": "°C", "Tahmin anında": _AVAIL_PAST},
    {"Özellik": "prev_rh_out_mean / prev_rh_out_std", "Grup": "Hava (önceki gün)", "Kaynak kolonlar": "RH_out",
     "Formül": "t-1 gününün dış nem ortalaması / standart sapması", "Birim": "%", "Tahmin anında": _AVAIL_PAST},
    {"Özellik": "prev_windspeed_mean, prev_press_mean, prev_visibility_mean, prev_tdewpoint_mean",
     "Grup": "Hava (önceki gün)", "Kaynak kolonlar": "Windspeed, Press_mm_hg, Visibility, Tdewpoint",
     "Formül": "t-1 günü ortalamaları", "Birim": "m/s, mm Hg, km, °C", "Tahmin anında": _AVAIL_PAST},
    {"Özellik": "prev_hdd (türetilmiş)", "Grup": "Hava (önceki gün)", "Kaynak kolonlar": "T_out",
     "Formül": "Tm <= 15 °C ise 18 - Tm, değilse 0 (Eurostat ısıtma derece-gün); Tm = t-1 günü T_out ortalaması",
     "Birim": "°C·gün", "Tahmin anında": _AVAIL_PAST},
    # İç ortam (önceki gün)
    {"Özellik": "prev_t_in_mean / _min / _max / _range", "Grup": "İç ortam (önceki gün)",
     "Kaynak kolonlar": "T1, T2, T3, T4, T5, T7, T8, T9",
     "Formül": "10 dk'lık iç ortam ortalaması (8 oda) -> t-1 günü ortalama / min / max / aralık", "Birim": "°C",
     "Tahmin anında": _AVAIL_PAST},
    {"Özellik": "prev_rh_in_mean / prev_rh_in_std", "Grup": "İç ortam (önceki gün)",
     "Kaynak kolonlar": "RH_1, RH_2, RH_3, RH_4, RH_5, RH_7, RH_8, RH_9",
     "Formül": "10 dk'lık iç nem ortalaması -> t-1 günü ortalama / std", "Birim": "%", "Tahmin anında": _AVAIL_PAST},
    {"Özellik": "prev_t_in_out_diff (türetilmiş)", "Grup": "İç ortam (önceki gün)",
     "Kaynak kolonlar": "T1-T5, T7-T9, T_out", "Formül": "t_in_mean(t-1) - t_out_mean(t-1)", "Birim": "°C",
     "Tahmin anında": _AVAIL_PAST},
    {"Özellik": "prev_moisture_excess (türetilmiş)", "Grup": "İç ortam (önceki gün)",
     "Kaynak kolonlar": "T1-T5, T7-T9, RH_1-RH_5, RH_7-RH_9, T_out, RH_out",
     "Formül": "ortalama[AH_iç - AH_dış], AH = 216,7·(RH/100·6,112·e^(17,62T/(243,12+T)))/(273,15+T)",
     "Birim": "g/m³", "Tahmin anında": _AVAIL_PAST},
    # Operasyon
    {"Özellik": "prev_lights_kwh", "Grup": "Operasyon (önceki gün)", "Kaynak kolonlar": "lights",
     "Formül": "Σ lights(t-1) / 1000", "Birim": "kWh", "Tahmin anında": _AVAIL_PAST},
    # Senaryo
    {"Özellik": "tgt_* (9 değişken)", "Grup": "Senaryo (üretimde yok)",
     "Kaynak kolonlar": "T_out, RH_out, Windspeed, Press_mm_hg, Visibility, Tdewpoint",
     "Formül": "hedef gün t'nin gerçekleşen dış hava özetleri (mükemmel hava tahmini varsayımı)",
     "Birim": "çeşitli", "Tahmin anında": _AVAIL_NO},
]

HOLIDAY_TR = {
    "Easter Sunday": "Paskalya", "Easter Monday": "Paskalya Pazartesisi", "Labor Day": "1 Mayıs Emek Günü",
    "Labour Day": "1 Mayıs Emek Günü", "Ascension Day": "Göğe Yükseliş Günü", "Pentecost": "Pentekost",
    "Whit Sunday": "Pentekost", "Pentecost Monday": "Pentekost Pazartesisi", "Whit Monday": "Pentekost Pazartesisi",
    "New Year's Day": "Yılbaşı",
}


def belgian_holidays(years) -> dict:
    """Belçika resmî tatilleri (holidays paketi). Dönüş: {Timestamp: Türkçe ad}."""
    import holidays  # yerel import: paket yalnızca burada gerekli

    try:
        hol = holidays.country_holidays(C.HOLIDAY_COUNTRY, years=list(years), language="en_US")
    except Exception:  # eski sürümlerde dil parametresi olmayabilir
        hol = holidays.country_holidays(C.HOLIDAY_COUNTRY, years=list(years))
    return {pd.Timestamp(d): HOLIDAY_TR.get(str(n), str(n)) for d, n in hol.items()}


def _season(month: int) -> str:
    return {12: "Kış", 1: "Kış", 2: "Kış", 3: "İlkbahar", 4: "İlkbahar", 5: "İlkbahar",
            6: "Yaz", 7: "Yaz", 8: "Yaz"}.get(month, "Sonbahar")


# ---------------------------------------------------------------------------
# Özellik tablosu
# ---------------------------------------------------------------------------
def build_feature_table(daily: pd.DataFrame) -> pd.DataFrame:
    """Hedef gün t için özellikleri üretir. Tüm geçmiş/hava özellikleri yalnızca t-1 ve öncesinden gelir."""
    idx = daily.index
    steps = idx.to_series().diff().dropna()
    if not (steps == pd.Timedelta(days=1)).all():
        raise ValueError("Günlük tablo eksiksiz takvim indeksine sahip olmalı (asfreq('D')).")

    ft = pd.DataFrame(index=idx)
    ft[C.TARGET] = daily[C.TARGET]
    ft["is_valid_day"] = daily["is_valid_day"].astype(bool)
    ft["coverage_ratio"] = daily["coverage_ratio"]

    # Takvim (hedef gün; önceden bilinir)
    hol = belgian_holidays(sorted(set(idx.year)))
    ft["day_of_week"] = idx.dayofweek.astype(int)
    ft["is_weekend"] = (idx.dayofweek >= 5).astype(int)
    ft["is_holiday"] = idx.isin(list(hol.keys())).astype(int)
    ft["holiday_name"] = [hol.get(d, "") for d in idx]
    ft["month"] = idx.month.astype(int)
    ft["season"] = [_season(m) for m in idx.month]

    # Geçmiş tüketim: indeks tam günlük olduğundan konumsal kaydırma = takvim kaydırması.
    y = daily[C.TARGET]
    y_past = y.shift(1)  # t için yalnızca t-1 ve öncesi
    ft["lag_1"] = y_past
    ft["lag_7"] = y.shift(7)
    r3 = y_past.rolling(window=3, min_periods=3)
    r7 = y_past.rolling(window=7, min_periods=7)
    ft["roll3_mean"], ft["roll3_std"], ft["roll3_max"] = r3.mean(), r3.std(ddof=1), r3.max()
    ft["roll7_mean"], ft["roll7_std"], ft["roll7_max"] = r7.mean(), r7.std(ddof=1), r7.max()

    # Önceki günün hava / iç ortam / operasyon özetleri
    prev_map = {**PREV_WEATHER_SRC, **PREV_INDOOR_SRC, **PREV_OPS_SRC}
    shifted = daily[list(dict.fromkeys(prev_map.values()))].shift(1)
    for new, src in prev_map.items():
        ft[new] = shifted[src]

    # Yayın kapısı için geçmiş pencere geçerliliği
    valid_f = daily["is_valid_day"].astype(float)
    ft["prev_day_valid"] = valid_f.shift(1).eq(1.0)
    ft["prev_day_coverage"] = daily["coverage_ratio"].shift(1)
    ft["lookback7_valid_days"] = valid_f.shift(1).rolling(window=7, min_periods=7).sum()

    # Senaryo (hedef günün gerçekleşen dış havası; tahmin anında YOK)
    for new, src in ORACLE_SRC.items():
        ft[new] = daily[src]

    prod_numeric = [c for c in PRODUCTION_FEATURES if c not in CALENDAR_CATEGORICAL]
    ft["is_model_row"] = ft[C.TARGET].notna() & ft[prod_numeric].notna().all(axis=1)
    return ft


# ---------------------------------------------------------------------------
# Sızıntı denetimi
# ---------------------------------------------------------------------------
def scan_shift_calls(paths: list[Path]) -> pd.DataFrame:
    """Kodda ve notebook kod hücrelerinde tüm `.shift(...)` çağrılarını AST ile bulur."""
    rows = []
    for p in paths:
        p = Path(p)
        if p.suffix == ".ipynb":
            nb = json.loads(p.read_text(encoding="utf-8"))
            sources = []
            for i, cell in enumerate(nb.get("cells", [])):
                if cell.get("cell_type") == "code":
                    src = "".join(cell.get("source", []))
                    src = "\n".join("" if ln.lstrip().startswith(("%", "!")) else ln for ln in src.splitlines())
                    sources.append((f"{p.name}#hücre{i}", src))
        else:
            sources = [(p.name, p.read_text(encoding="utf-8"))]
        for name, src in sources:
            try:
                tree = ast.parse(src)
            except SyntaxError:
                rows.append({"Dosya": name, "Satır": None, "Çağrı": "AST ayrıştırılamadı", "Argüman": None,
                             "Durum": "İNCELE"})
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "shift":
                    arg = node.args[0] if node.args else next(
                        (k.value for k in node.keywords if k.arg == "periods"), None)
                    value = None
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, (int, float)):
                        value = arg.value
                    elif isinstance(arg, ast.UnaryOp) and isinstance(arg.op, ast.USub) and isinstance(arg.operand, ast.Constant):
                        value = -arg.operand.value
                    if value is None:
                        status = "İNCELE (sabit olmayan argüman)" if arg is not None else "GEÇTİ (varsayılan +1)"
                        shown = ast.unparse(arg) if arg is not None else "(yok)"
                    else:
                        status = "GEÇTİ" if value > 0 else "KALDI (negatif/sıfır kaydırma)"
                        shown = str(value)
                    rows.append({"Dosya": name, "Satır": node.lineno, "Çağrı": ast.unparse(node)[:70],
                                 "Argüman": shown, "Durum": status})
    out = pd.DataFrame(rows, columns=["Dosya", "Satır", "Çağrı", "Argüman", "Durum"])
    return out.sort_values(["Dosya", "Satır"], kind="stable").reset_index(drop=True)


def _expected_from_dates(daily: pd.DataFrame, t: pd.Timestamp) -> dict:
    """Bağımsız, tarih tabanlı yeniden hesaplama (konumsal kaydırma kullanmaz)."""
    y = daily[C.TARGET]
    one = pd.Timedelta(days=1)
    past = lambda k: y.get(t - k * one, np.nan)  # noqa: E731
    w3 = np.array([past(k) for k in (1, 2, 3)], dtype=float)
    w7 = np.array([past(k) for k in range(1, 8)], dtype=float)
    exp = {
        "lag_1": past(1), "lag_7": past(7),
        "roll3_mean": w3.mean(), "roll3_std": w3.std(ddof=1), "roll3_max": w3.max(),
        "roll7_mean": w7.mean(), "roll7_std": w7.std(ddof=1), "roll7_max": w7.max(),
    }
    prev_map = {**PREV_WEATHER_SRC, **PREV_INDOOR_SRC, **PREV_OPS_SRC}
    for new, src in prev_map.items():
        exp[new] = daily[src].get(t - one, np.nan)
    exp["day_of_week"] = t.dayofweek
    exp["is_weekend"] = int(t.dayofweek >= 5)
    return exp


def leakage_audit(raw: pd.DataFrame, daily: pd.DataFrame | None = None, ft: pd.DataFrame | None = None,
                  n_cuts: int = 12, seed: int = C.RANDOM_STATE, code_paths: list[Path] | None = None) -> dict:
    """Üç katmanlı sızıntı denetimi.

    1) Bağımsız yeniden hesaplama: her özellik, yalnızca t-1 ve öncesindeki tarihlerden
       tarih aramasıyla yeniden hesaplanıp tablo değeriyle karşılaştırılır.
    2) Pertürbasyon (geleceğe duyarsızlık) testi: bir kesim günü c'den itibaren TÜM ham
       ölçümler bozulur / bir kısmı silinir; t <= c günlerinin üretim özellikleri değişmemelidir.
    3) Statik tarama: tüm `.shift()` çağrıları pozitif sabit argümanlı olmalıdır.
    """
    daily = aggregate_daily(raw) if daily is None else daily
    ft = build_feature_table(daily) if ft is None else ft
    model_days = ft.index[ft["is_model_row"]]
    prod = [c for c in PRODUCTION_FEATURES if c != "is_holiday"] + ["is_holiday"]

    # 1) Yeniden hesaplama
    mism = {c: 0 for c in prod}
    checked = {c: 0 for c in prod}
    for t in model_days:
        exp = _expected_from_dates(daily, t)
        for c, v in exp.items():
            checked[c] += 1
            a = ft.at[t, c]
            if not (np.isclose(float(a), float(v), rtol=1e-9, atol=1e-9) or (pd.isna(a) and pd.isna(v))):
                mism[c] += 1
    hol = belgian_holidays(sorted(set(model_days.year)))
    for t in model_days:  # tatil: holidays sözlüğünden bağımsız kontrol
        checked["is_holiday"] += 1
        if int(ft.at[t, "is_holiday"]) != int(t in hol):
            mism["is_holiday"] += 1

    # 2) Pertürbasyon testi
    rng = np.random.default_rng(seed)
    cut_pos = np.unique(np.linspace(0, len(model_days) - 1, n_cuts).round().astype(int))
    cuts = [model_days[i] for i in cut_pos]
    num_cols = [c for c in raw.columns if c != "date"]
    changed = {c: 0 for c in prod}
    perturb_checked = {c: 0 for c in prod}
    oracle_changed_at_cut = 0
    target_changed_at_cut = 0
    for cday in cuts:
        rp = raw.copy()
        rp[num_cols] = rp[num_cols].astype(float)  # tamsayı kolonlara ondalıklı gürültü yazılabilsin
        mask = (rp["date"] >= cday).to_numpy()
        n = int(mask.sum())
        for col in num_cols:
            vals = rp.loc[mask, col].to_numpy(dtype=float)
            rp.loc[mask, col] = vals * rng.uniform(0.3, 1.7, n) + rng.normal(0.0, 5.0, n)
        # kesim gününden itibaren rastgele %25 satırı sil (kapsama da değişsin)
        drop_idx = rp.index[mask][rng.random(n) < 0.25]
        rp = rp.drop(index=drop_idx).reset_index(drop=True)
        ftp = build_feature_table(aggregate_daily(rp))
        common = [t for t in model_days if t <= cday and t in ftp.index]
        for c in prod:
            a = ft.loc[common, c].to_numpy(dtype=float)
            b = ftp.loc[common, c].to_numpy(dtype=float)
            same = np.isclose(a, b, rtol=1e-12, atol=1e-12) | (np.isnan(a) & np.isnan(b))
            changed[c] += int((~same).sum())
            perturb_checked[c] += len(common)
        if cday in ftp.index:
            o_a = ft.loc[cday, ORACLE].to_numpy(dtype=float)
            o_b = ftp.loc[cday, ORACLE].to_numpy(dtype=float)
            oracle_changed_at_cut += int((~np.isclose(o_a, o_b, equal_nan=True)).any())
            ya, yb = ft.at[cday, C.TARGET], ftp.at[cday, C.TARGET]
            target_changed_at_cut += int(not (np.isclose(ya, yb) if pd.notna(yb) else False))

    rows = []
    group_of = {**{c: "Geçmiş tüketim" for c in HISTORY_FEATURES},
                **{c: "Takvim" for c in CALENDAR_NUMERIC + CALENDAR_CATEGORICAL},
                **{c: "Hava (önceki gün)" for c in PREV_WEATHER},
                **{c: "İç ortam (önceki gün)" for c in PREV_INDOOR},
                **{c: "Operasyon (önceki gün)" for c in PREV_OPS}}
    for c in prod:
        ok = mism[c] == 0 and changed[c] == 0
        rows.append({"Özellik": c, "Grup": group_of[c], "Yeniden hesap. kontrol": checked[c],
                     "Uyuşmazlık": mism[c], "Pertürbasyon kontrol": perturb_checked[c],
                     "Değişen değer": changed[c], "Sonuç": "GEÇTİ" if ok else "KALDI"})
    table = pd.DataFrame(rows)

    if code_paths is None:
        code_paths = sorted((C.PROJECT_ROOT / "src").glob("*.py"))
        if C.NOTEBOOK_PATH.exists():
            code_paths.append(C.NOTEBOOK_PATH)
    shift_tab = scan_shift_calls(code_paths)
    static_ok = bool(len(shift_tab) > 0 and shift_tab["Durum"].str.startswith("GEÇTİ").all())

    return {
        "table": table,
        "shift_calls": shift_tab,
        "all_features_pass": bool((table["Sonuç"] == "GEÇTİ").all()),
        "static_scan_pass": static_ok,
        "n_cuts": len(cuts),
        "cut_days": [d.strftime("%Y-%m-%d") for d in cuts],
        "oracle_changed_cuts": oracle_changed_at_cut,
        "target_changed_cuts": target_changed_at_cut,
    }


def run(daily: pd.DataFrame | None = None, raw: pd.DataFrame | None = None, save: bool = True,
        verbose: bool = True) -> dict:
    from .data_loader import load_raw

    C.ensure_dirs()
    raw = load_raw() if raw is None else raw
    daily = aggregate_daily(raw) if daily is None else daily
    ft = build_feature_table(daily)
    audit = leakage_audit(raw, daily, ft)
    if save:
        ft.to_csv(C.FEATURE_TABLE_PATH)
        pd.DataFrame(FEATURE_SPECS).to_csv(C.TABLES_DIR / "ozellik_sozlugu.csv", index=False)
        audit["table"].to_csv(C.TABLES_DIR / "sizinti_denetimi.csv", index=False)
        audit["shift_calls"].to_csv(C.TABLES_DIR / "shift_cagrilari.csv", index=False)
        from .utils import save_json
        save_json({k: v for k, v in audit.items() if k not in ("table", "shift_calls")},
                  C.ARTIFACTS_DIR / "leakage_audit.json")
    if verbose:
        print(f"[özellik] model satırı={int(ft['is_model_row'].sum())} | sızıntı denetimi: "
              f"özellikler={'GEÇTİ' if audit['all_features_pass'] else 'KALDI'}, "
              f"statik tarama={'GEÇTİ' if audit['static_scan_pass'] else 'KALDI'}")
    return {"feature_table": ft, "audit": audit}


if __name__ == "__main__":
    run()
