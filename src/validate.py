"""Zorunlu doğrulamalar: veri, sızıntı, bölme, ön işleme, test kullanımı ve rapor yapısı.

Çalıştırma: `python -m src.validate`  ->  reports/validation_results.md (+ .json)
Herhangi bir kontrol KALDI ise çıkış kodu 1 olur.
"""
from __future__ import annotations

import json
import math
import re
import sys

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .utils import fmt_num, load_json, save_json, sha256_file

PASS, FAIL, WARN = "GEÇTİ", "KALDI", "UYARI"

REPORT_HEADINGS = [
    "Yönetici özeti",
    "İş problemi, kullanıcı ve karar bağlamı",
    "Veri kaynağı, lisans, zaman aralığı ve veri sözleşmesi",
    "Veri kalite raporu",
    "Günlük toplulaştırma ve birim dönüşümü",
    "Keşifsel analiz ve iş bulguları",
    "Özellik mühendisliği",
    "Zaman bazlı doğrulama tasarımı",
    "Baseline ve model karşılaştırması",
    "Final test sonuçları",
    "Hata analizi ve vaka incelemeleri",
    "Özellik etkisi ve model yorumu",
    "Operasyonel öneri ve sınırlılıklar",
    "Sonuç ve sonraki adımlar",
]
AGENT_HEADING_KEY = "agent sistemine geçiş planı"
AGENT_TOPICS = {
    "Agent'ın üstleneceği görevler": ["görev"],
    "İnsan onayında kalan görevler": ["insan onay"],
    "Veri kaynakları ve araçlar": ["veri kaynak", "araç"],
    "Modelin agent içindeki rolü": ["modelin rol"],
    "Veri kalitesi ve performans izleme": ["izleme"],
    "Yanlış önerilere karşı güvenlik": ["güvenlik"],
    "Öneri üretmeme koşulları": ["öneri üretme"],
    "Prototipten üretime aşamalar": ["aşama"],
}
REQUIRED_FILES = [
    "README.md", "requirements.txt", "src/config.py", "src/data_loader.py", "src/features.py", "src/train.py",
    "src/evaluate.py", "src/plots.py", "notebooks/01_eda_and_modeling.ipynb", "reports/final_report.md",
    "data/raw/energydata_complete.csv", "run_all.py",
]
MIN_EDA_FIGURES = 6
EDA_FIGURES = ["01_olcum_kapsamasi.png", "02_gunluk_zaman_serisi.png", "03_hedef_dagilimi.png",
               "04_haftanin_gunleri.png", "05_hava_tuketim_iliskisi.png", "06_saatlik_profil_isi_haritasi.png",
               "07_otokorelasyon.png", "08_sicaklik_nem_araliklari.png", "09_ozellik_korelasyonlari_egitim.png"]
MODEL_FIGURES = ["11_gercek_vs_tahmin_test.png", "12_zaman_icinde_hata_test.png", "13_hata_dagilimi_test.png"]
PAGE_WORD_LIMIT = 450        # A4, 11 pt, 2,5 cm kenar boşluğu için ~500 kelime = 1 sayfa
PAGE_LINE_LIMIT = 46         # ~95 karakter/satır ile tahmini satır sayısı üst sınırı


def tr_lower(text: str) -> str:
    """Türkçe büyük İ harfini doğru küçültür (Python 'İ'.lower() birleşik nokta üretir)."""
    return text.replace("İ", "i").lower()


def _r(cid, name, ok, detail, warn=False):
    return {"id": cid, "kontrol": name, "durum": PASS if ok else (WARN if warn else FAIL), "ayrinti": detail}


# ---------------------------------------------------------------------------
# Veri ve özellik kontrolleri
# ---------------------------------------------------------------------------
def _load_core():
    from .data_loader import aggregate_daily, load_raw
    from .features import build_feature_table

    raw = load_raw()
    daily = aggregate_daily(raw)
    ft = build_feature_table(daily)
    return raw, daily, ft


def check_required_files() -> dict:
    missing = [f for f in REQUIRED_FILES if not (C.PROJECT_ROOT / f).exists()]
    return _r("V01", "Zorunlu dosya yapısı mevcut", not missing,
              "Tüm zorunlu dosyalar mevcut" if not missing else f"Eksik: {missing}")


def check_data_contract(raw: pd.DataFrame) -> dict:
    ok_cols = list(raw.columns) == C.EXPECTED_COLUMNS
    used = set(C.INDOOR_T + C.INDOOR_RH + C.STATION_COLUMNS + ["Appliances", "lights", "date"])
    ok_used = used <= set(C.EXPECTED_COLUMNS)
    digest = sha256_file(C.RAW_DATA_PATH)
    ok_hash = digest == C.DATASET["expected_sha256"]
    return _r("V02", "Gerçek kolonlar doğrulandı; sahte kolon yok", ok_cols and ok_used and ok_hash,
              f"{len(raw.columns)} kolon sözleşmeyle birebir; kullanılan {len(used)} kaynak kolonun tamamı dosyada; "
              f"SHA-256 {'eşleşti' if ok_hash else 'EŞLEŞMEDİ'}")


def check_daily_records(daily: pd.DataFrame) -> dict:
    v = daily[daily["is_valid_day"]]
    n = int(len(v))
    return _r("V03", "Günlük tabloda >= 90 geçerli kayıt", n >= 90,
              f"{n} geçerli gün ({v.index.min():%Y-%m-%d} – {v.index.max():%Y-%m-%d}); "
              f"takvim günü {len(daily)}, dışlanan {len(daily) - n}")


def check_model_rows(ft: pd.DataFrame) -> dict:
    m = ft[ft["is_model_row"]]
    return _r("V04", "Modelleme tablosunda >= 90 satır", len(m) >= 90,
              f"{len(m)} satır ({m.index.min():%Y-%m-%d} – {m.index.max():%Y-%m-%d})")


def check_wh_kwh(raw: pd.DataFrame, daily: pd.DataFrame) -> dict:
    v = daily[daily["is_valid_day"]]
    per_day = raw.groupby(raw["date"].dt.normalize())["Appliances"].sum().reindex(v.index)
    ok = bool(np.allclose(v[C.TARGET] * C.WH_PER_KWH, per_day.to_numpy(dtype=float)))
    return _r("V05", "Wh -> kWh dönüşümü (daily_energy_kwh = ΣAppliances / 1000)", ok,
              f"{len(v)} günün tamamında kWh x 1000 = ham Wh toplamı; toplam {fmt_num(v[C.TARGET].sum(), 2)} kWh")


def check_no_zero_fill(daily: pd.DataFrame) -> dict:
    inv = daily[~daily["is_valid_day"]]
    ok = bool(inv[C.TARGET].isna().all()) and int((daily[C.TARGET] == 0).sum()) == 0
    return _r("V06", "Eksik kapsamalı günler 0 ile doldurulmadı", ok,
              f"{len(inv)} kısmi günün hedefi NaN (dışlandı); hedefte 0 değeri sayısı {(daily[C.TARGET] == 0).sum()}")


def check_split() -> dict:
    s = load_json(C.SPLIT_JSON_PATH)
    tr_s, tr_e = pd.Timestamp(s["train"]["start"]), pd.Timestamp(s["train"]["end"])
    va_s, va_e = pd.Timestamp(s["val"]["start"]), pd.Timestamp(s["val"]["end"])
    te_s, te_e = pd.Timestamp(s["test"]["start"]), pd.Timestamp(s["test"]["end"])
    chrono = tr_s <= tr_e < va_s <= va_e < te_s <= te_e
    fr_ok = all(C.SPLIT_BOUNDS[k][0] <= s[k]["frac"] <= C.SPLIT_BOUNDS[k][1] for k in ("train", "val", "test"))
    pct = lambda k: fmt_num(100 * s[k]["frac"], 1)  # noqa: E731
    detail = (f"eğitim {tr_s:%Y-%m-%d} – {tr_e:%Y-%m-%d} ({s['train']['n']} gün, %{pct('train')}) < "
              f"doğrulama {va_s:%Y-%m-%d} – {va_e:%Y-%m-%d} ({s['val']['n']} gün, %{pct('val')}) < "
              f"test {te_s:%Y-%m-%d} – {te_e:%Y-%m-%d} ({s['test']['n']} gün, %{pct('test')}); kesişim yok")
    return _r("V07", "Tarih aralıkları kronolojik ve çakışmıyor", chrono and fr_ok, detail)


def check_leakage(raw, daily, ft) -> dict:
    from .features import leakage_audit

    a = leakage_audit(raw, daily, ft)
    ok = a["all_features_pass"] and a["static_scan_pass"] and a["oracle_changed_cuts"] == a["n_cuts"]
    n_feat = len(a["table"])
    return _r("V08", "Gecikmeli özelliklerde hedef sızıntısı yok", ok,
              f"{n_feat}/{n_feat} üretim özelliği yeniden hesaplama ve {a['n_cuts']} kesimli pertürbasyon testinden geçti; "
              f"{len(a['shift_calls'])} shift çağrısının tamamı pozitif; senaryo (hedef gün) özellikleri "
              f"{a['oracle_changed_cuts']}/{a['n_cuts']} kesimde değişti (tahmin anında mevcut olmadıkları doğrulandı)")


def check_preprocessing_on_train(ft: pd.DataFrame) -> dict:
    """Kaydedilmiş tüm pipeline'larda imputer/scaler istatistikleri yalnızca eğitim satırlarından mı?"""
    from .train import get_development_data

    s = load_json(C.SPLIT_JSON_PATH)
    for k in ("train", "val", "test"):
        s[k]["start"], s[k]["end"] = pd.Timestamp(s[k]["start"]), pd.Timestamp(s[k]["end"])
    train, val = get_development_data(ft, s)
    dev = pd.concat([train, val])
    sel = load_json(C.SELECTION_JSON_PATH)
    n_checked, max_diff_train, min_diff_dev, problems = 0, 0.0, math.inf, []
    for exp_id, rel_path in sel["model_files"].items():
        try:
            b = joblib.load(C.PROJECT_ROOT / rel_path)
        except Exception as exc:  # farklı scikit-learn sürümüyle kaydedilmiş modeller açılamayabilir
            import sklearn
            return _r("V09", "Ön işleme yalnızca eğitim döneminde (Pipeline içinde) fit edildi", False,
                      f"Kayıtlı model {exp_id} bu ortamda açılamadı ({type(exc).__name__}); modeller scikit-learn "
                      f"{sel.get('sklearn_version', '?')} ile kaydedilmiş, bu ortamda {sklearn.__version__} var. "
                      "Önce `python run_all.py` veya `python -m src.pipeline` ile modelleri yeniden üretin.")
        model = b["model"]
        if not hasattr(model, "named_steps"):
            continue
        pre = model.named_steps["preprocess"]
        num_pipe = pre.named_transformers_["num"]
        cols = list(pre.transformers_[0][2])
        med_tr = train[cols].median().to_numpy()
        imp = num_pipe.named_steps["imputer"].statistics_
        d1 = float(np.max(np.abs(imp - med_tr)))
        max_diff_train = max(max_diff_train, d1)
        if "scaler" in num_pipe.named_steps:
            sc = num_pipe.named_steps["scaler"]
            mean_tr = train[cols].fillna(train[cols].median()).mean().to_numpy()
            mean_dev = dev[cols].fillna(dev[cols].median()).mean().to_numpy()
            d2 = float(np.max(np.abs(sc.mean_ - mean_tr)))
            max_diff_train = max(max_diff_train, d2)
            min_diff_dev = min(min_diff_dev, float(np.max(np.abs(sc.mean_ - mean_dev))))
            if d2 > 1e-9:
                problems.append(exp_id)
        if d1 > 1e-9:
            problems.append(exp_id)
        n_checked += 1
    ok = not problems and n_checked > 0
    return _r("V09", "Ön işleme yalnızca eğitim döneminde (Pipeline içinde) fit edildi", ok,
              f"{n_checked} kayıtlı pipeline: imputer medyanları ve scaler ortalamaları eğitim istatistikleriyle "
              f"eşleşiyor (maks. fark {max_diff_train:.1e}); eğitim+doğrulama ortalamalarından farkı ≥ {fmt_num(min_diff_dev, 3)} "
              f"(yani doğrulama/test verisi fit'e girmedi)" + (f"; sorunlu: {problems}" if problems else ""))


def check_test_once() -> dict:
    sel = load_json(C.SELECTION_JSON_PATH)
    log = load_json(C.TEST_LOG_PATH)
    t_sel = pd.Timestamp(sel["created_utc"])
    t_test = pd.Timestamp(log["evaluated_utc"])
    same_sel = log["selection_sha256"] == sha256_file(C.SELECTION_JSON_PATH)
    before = pd.Timestamp(sel["data_used_max_date"]) < pd.Timestamp(sel["test_start"])
    ok = (t_sel < t_test) and same_sel and before and not sel["test_rows_loaded_in_train_py"]
    return _r("V10", "Final test yalnızca model seçimi bittikten sonra tek adımda kullanıldı", ok,
              f"seçim {t_sel:%Y-%m-%d %H:%M:%S} UTC < test {t_test:%Y-%m-%d %H:%M:%S} UTC; test kaydındaki seçim özeti "
              f"{'güncel seçimle aynı' if same_sel else 'FARKLI'}; seçimde kullanılan son tarih "
              f"{pd.Timestamp(sel['data_used_max_date']):%Y-%m-%d} < test başlangıcı {pd.Timestamp(sel['test_start']):%Y-%m-%d}")


def check_search_scope() -> dict:
    search = pd.read_csv(C.TABLES_DIR / "hiperparametre_aramasi.csv")
    folds = pd.read_csv(C.TABLES_DIR / "gelistirme_katlari.csv")
    s = load_json(C.SPLIT_JSON_PATH)
    last_eval = pd.to_datetime(folds["Değerlendirme bitiş"]).max()
    ok = bool((search["n_dev_days"] == search["n_dev_days"].iloc[0]).all()) and \
        last_eval <= pd.Timestamp(s["val"]["end"])
    return _r("V11", "Hiperparametre araması yalnızca eğitim/doğrulama dönemiyle sınırlı", ok,
              f"{(search['kind'] != 'baseline').sum()} ayar, her biri aynı {int(search['n_dev_days'].iloc[0])} "
              f"örneklem-dışı geliştirme gününde değerlendirildi; son değerlendirme günü {last_eval:%Y-%m-%d} ≤ "
              f"doğrulama sonu {pd.Timestamp(s['val']['end']):%Y-%m-%d}")


def check_models_compared() -> dict:
    exp = pd.read_csv(C.TABLES_DIR / "deney_tablosu.csv")
    fams = set(exp["family"])
    ok = {"naive_lag1", "naive_lag7"} & fams and ({"ridge", "elasticnet"} & fams) and \
        ({"random_forest", "hist_gradient_boosting"} & fams)
    return _r("V12", "Naive baseline, düzenlenmiş doğrusal model ve ağaç tabanlı model karşılaştırıldı", bool(ok),
              f"Aileler: {', '.join(sorted(fams))}")


def check_metrics() -> dict:
    m = pd.read_csv(C.TABLES_DIR / "test_metrikleri.csv")
    need = {"mae", "rmse", "wape_pct", "bias", "impr_mae_vs_naive_pct"}
    ok = need <= set(m.columns) and m["selected"].sum() == 1
    top5 = pd.read_csv(C.TABLES_DIR / "test_en_buyuk_5_hata.csv")
    grp = pd.read_csv(C.TABLES_DIR / "test_grup_hatalari.csv")
    ok = ok and len(top5) == 5 and {"Yüksek", "Düşük"} <= set(grp["Grup"])
    return _r("V13", "MAE, RMSE, WAPE, bias, baseline iyileşmesi, en kötü 5 hata, yüksek/düşük gün özeti", bool(ok),
              "test_metrikleri.csv, test_en_buyuk_5_hata.csv, test_grup_hatalari.csv mevcut ve eksiksiz")


def check_figures() -> dict:
    eda = [f for f in EDA_FIGURES if (C.FIGURES_DIR / f).exists()]
    model = [f for f in MODEL_FIGURES if (C.FIGURES_DIR / f).exists()]
    ok = len(eda) >= MIN_EDA_FIGURES and len(model) == len(MODEL_FIGURES)
    n_all = len(list(C.FIGURES_DIR.glob("*.png")))
    return _r("V14", "En az 6 EDA görseli + actual-vs-predicted, zaman içinde hata, hata dağılımı", ok,
              f"{len(eda)} EDA görseli, {len(model)}/3 zorunlu model görseli; toplam {n_all} görsel")


def check_gate() -> dict:
    """Yayın kapısının sentetik bozulmalarda tahmini durdurduğunu doğrular."""
    from .data_loader import aggregate_daily, load_raw
    from .evaluate import publication_gate
    from .features import build_feature_table

    raw = load_raw()
    sel = load_json(C.SELECTION_JSON_PATH)
    cols = ["lag_1", "lag_7", "roll3_mean", "roll3_std", "roll3_max", "roll7_mean", "roll7_std", "roll7_max"]
    day = pd.Timestamp("2016-05-10")
    prev = day - pd.Timedelta(days=1)

    def gate_for(r):
        ft = build_feature_table(aggregate_daily(r))
        prev_raw = r[r["date"].dt.normalize() == prev]
        return publication_gate(ft.loc[day], cols, prev_raw, 14.0, sel)[0]

    clean = gate_for(raw)
    r1 = raw.drop(index=raw.index[(raw["date"].dt.normalize() == prev)][:40])  # önceki günden 40 ölçüm sil
    cov = gate_for(r1)
    r2 = raw.copy()
    r2["Appliances"] = r2["Appliances"].astype(float)
    r2.loc[r2.index[(r2["date"].dt.normalize() == prev)][5], "Appliances"] = -50.0  # imkânsız değer
    neg = gate_for(r2)
    ok = clean == "YAYINLA" and cov == "YAYINLAMA" and neg == "YAYINLAMA"
    return _r("V15", "Yayın kapısı: eksik kapsama ve imkânsız değerde tahmin yayınlanmıyor", ok,
              f"temiz veri -> {clean}; önceki günden 40 ölçüm silinince -> {cov}; negatif sayaç değeri -> {neg}")


def check_holidays() -> dict:
    from .features import belgian_holidays

    hol = belgian_holidays([2016])
    in_range = sorted(d.strftime("%Y-%m-%d") for d in hol if pd.Timestamp("2016-01-11") <= d <= pd.Timestamp("2016-05-27"))
    expected = ["2016-03-27", "2016-03-28", "2016-05-01", "2016-05-05", "2016-05-15", "2016-05-16"]
    return _r("V16", "Tatil göstergesi veri kaynağıyla uyumlu (Belçika 2016)", in_range == expected,
              f"Aralıktaki tatiller: {', '.join(in_range)}")


# ---------------------------------------------------------------------------
# Rapor kontrolleri
# ---------------------------------------------------------------------------
def _section(text: str, n: int) -> str:
    """'## n.' ana başlığından bir sonraki ana başlığa kadar olan metin (alt başlıklar dahil)."""
    m = re.search(rf"^## {n}\. .*?(?=^## {n + 1}\. |\Z)", text, flags=re.M | re.S)
    return m.group(0) if m else ""


def _report_text() -> str:
    return C.REPORT_PATH.read_text(encoding="utf-8") if C.REPORT_PATH.exists() else ""


def check_report_headings(text: str) -> dict:
    found = re.findall(r"^## (\d+)\. (.+?)\s*$", text, flags=re.M)
    nums = [int(n) for n, _ in found]
    titles = [t for _, t in found]
    ok = nums == list(range(1, 15)) and titles == REPORT_HEADINGS
    return _r("V17", "Rapor 1-14 başlık sırasını izliyor", ok,
              f"{len(found)} ana başlık bulundu: {nums}" + ("" if ok else f" | beklenen başlıklar: {REPORT_HEADINGS}"))


def check_report_source(text: str) -> dict:
    need = {"lisans (CC BY 4.0)": "CC BY 4.0", "DOI": "10.24432/C5VC8G", "atıf": "Candanedo, L. (2017)",
            "indirme tarihi": "18 Aralık 2026", "dosya adı": "energydata_complete.csv",
            "kaynak adresi": C.DATASET["page_url"]}
    missing = [k for k, v in need.items() if v not in text]
    sec3 = _section(text, 3)
    in_sec3 = all(v in sec3 for v in need.values())
    return _r("V18", "Lisans, atıf, DOI, kaynak adresi, indirme tarihi (18 Aralık 2026) ve dosya adı raporda",
              not missing and in_sec3,
              "Tümü bölüm 3'te mevcut" if not missing and in_sec3 else f"Eksik: {missing}; bölüm 3'te tam: {in_sec3}")


def check_report_limit(text: str) -> dict:
    phrase = "otomatik ekipman kontrolü yoktur"
    n = tr_lower(text).count(phrase)
    sec13 = tr_lower(_section(text, 13))
    ok = n >= 1 and phrase in sec13
    return _r("V19", "\"Otomatik ekipman kontrolü yoktur\" sınırı raporda", ok,
              f"İfade {n} kez geçiyor (bölüm 13'te {'var' if phrase in sec13 else 'YOK'})")


def _agent_section(text: str) -> str:
    m = re.search(r"^### 14\.\d+ [^\n]*" + AGENT_HEADING_KEY + r"[^\n]*$", text, flags=re.M | re.I)
    if not m:
        return ""
    rest = text[m.start():]
    nxt = re.search(r"^#{1,3} ", rest[3:], flags=re.M)
    return rest if nxt is None else rest[:nxt.start() + 3]


def estimate_lines(section: str, chars_per_line: int = 95) -> int:
    lines = 0
    for ln in section.splitlines():
        s = ln.strip()
        if not s:
            continue
        lines += max(1, math.ceil(len(re.sub(r"[*`_]", "", s)) / chars_per_line))
    return lines


def check_agent_plan(text: str) -> dict:
    sec = _agent_section(text)
    if not sec:
        return _r("V20", "Agent geçiş planı (1 sayfayı geçmeyen) raporun sonunda", False, "Bölüm bulunamadı")
    words = len(re.findall(r"\w+", re.sub(r"[*`_#|]", " ", sec)))
    est = estimate_lines(sec)
    low = tr_lower(sec)
    missing = [t for t, keys in AGENT_TOPICS.items() if not any(k in low for k in keys)]
    is_last = text.rstrip().endswith(sec.rstrip())
    ok = words <= PAGE_WORD_LIMIT and est <= PAGE_LINE_LIMIT and not missing and is_last
    return _r("V20", "Agent geçiş planı (1 sayfayı geçmeyen) raporun sonunda", ok,
              f"{words} kelime (sınır {PAGE_WORD_LIMIT}), tahmini {est} satır (sınır {PAGE_LINE_LIMIT}; A4/11 pt ≈ 1 sayfa), "
              f"kapsanan konu {8 - len(missing)}/8" + (f" (eksik: {missing})" if missing else "") +
              f", raporun son bölümü: {'evet' if is_last else 'HAYIR'}")


def check_figure_captions(text: str) -> dict:
    lines = text.splitlines()
    imgs = [i for i, ln in enumerate(lines) if ln.startswith("![")]
    bad = []
    for i in imgs:
        window = "\n".join(lines[i + 1:i + 7])
        if "**Bulgu:**" not in window or "**Operasyonel anlam:**" not in window:
            bad.append(lines[i][:60])
    return _r("V21", "Her görselin altında bulgu ve operasyonel yorum var", bool(imgs) and not bad,
              f"'Bulgu' ve 'Operasyonel anlam' içeren görsel {len(imgs) - len(bad)}/{len(imgs)}" +
              (f"; eksik: {bad}" if bad else ""))


def check_report_extras(text: str) -> dict:
    s = load_json(C.SPLIT_JSON_PATH)
    dates = [pd.Timestamp(s[k][e]).strftime("%Y-%m-%d") for k in ("train", "val", "test") for e in ("start", "end")]
    need = {"tarih aralıkları": all(d in text for d in dates), "paket sürümleri": "Paket sürümleri" in text,
            "çalıştırma talimatı": "python run_all.py" in text, "veri sözlüğü": "Veri sözlüğü" in text,
            "deney tablosu": "Deney tablosu" in text, "nedensellik uyarısı": "nedensellik" in tr_lower(text)}
    missing = [k for k, v in need.items() if not v]
    return _r("V22", "Raporda tüm tarih aralıkları, veri sözlüğü, deney tablosu, sürümler, talimat, nedensellik uyarısı",
              not missing, "Tümü mevcut" if not missing else f"Eksik: {missing}")


def check_notebook() -> dict:
    if not C.NOTEBOOK_PATH.exists():
        return _r("V23", "Notebook çalıştırılmış ve çıktılı", False, "Notebook yok")
    nb = json.loads(C.NOTEBOOK_PATH.read_text(encoding="utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    executed = [c for c in code if c.get("execution_count")]
    errors = [c for c in code for o in c.get("outputs", []) if o.get("output_type") == "error"]
    ok = len(code) > 0 and len(executed) == len(code) and not errors
    return _r("V23", "Notebook çalıştırılmış ve çıktılı", ok,
              f"{len(executed)}/{len(code)} kod hücresi çalıştırılmış; hata çıktısı {len(errors)}", warn=not errors)


# ---------------------------------------------------------------------------
# Ana akış
# ---------------------------------------------------------------------------
def run(verbose: bool = True, write: bool = True) -> dict:
    raw, daily, ft = _load_core()
    text = _report_text()
    results = [
        check_required_files(), check_data_contract(raw), check_daily_records(daily), check_model_rows(ft),
        check_wh_kwh(raw, daily), check_no_zero_fill(daily), check_split(), check_leakage(raw, daily, ft),
        check_preprocessing_on_train(ft), check_test_once(), check_search_scope(), check_models_compared(),
        check_metrics(), check_figures(), check_gate(), check_holidays(),
        check_report_headings(text), check_report_source(text), check_report_limit(text), check_agent_plan(text),
        check_figure_captions(text), check_report_extras(text), check_notebook(),
    ]
    by_id = {r["id"]: r for r in results}
    q1 = by_id["V03"]["durum"] == PASS and by_id["V07"]["durum"] == PASS
    q2 = all(by_id[k]["durum"] == PASS for k in ("V17", "V18", "V19", "V20"))
    n_fail = sum(r["durum"] == FAIL for r in results)
    n_warn = sum(r["durum"] == WARN for r in results)
    out = {"checked_utc": pd.Timestamp.now(tz="UTC").isoformat(), "results": results,
           "q_daily_and_dates": q1, "q_report": q2, "n_fail": n_fail, "n_warn": n_warn}
    if write:
        md = ["# Doğrulama sonuçları", "",
              f"Çalıştırma: `python -m src.validate` · {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC", "",
              "## Zorunlu sorular", "",
              f"1. **Günlük kayıt sayısı >= 90 ve tarih aralıklarının çakışmadığı doğrulandı mı?** "
              f"{'**Evet.**' if q1 else '**Hayır.**'} {by_id['V03']['ayrinti']}. {by_id['V07']['ayrinti']}.",
              f"2. **`reports/final_report.md` içinde 1-14 başlık sırası, lisans/atıf/indirme tarihi (18 Aralık 2026, "
              f"`energydata_complete.csv`), \"otomatik ekipman kontrolü yoktur\" sınırı ve 1 sayfayı geçmeyen agent "
              f"geçiş planı var mı?** {'**Evet.**' if q2 else '**Hayır.**'} {by_id['V17']['ayrinti']}. "
              f"{by_id['V18']['ayrinti']}. {by_id['V19']['ayrinti']}. {by_id['V20']['ayrinti']}.", "",
              "## Tüm kontroller", "", "| ID | Kontrol | Durum | Ayrıntı |", "| --- | --- | --- | --- |"]
        for r in results:
            md.append(f"| {r['id']} | {r['kontrol']} | {r['durum']} | {r['ayrinti'].replace('|', '/')} |")
        md += ["", f"**Özet:** {len(results)} kontrol, {n_fail} KALDI, {n_warn} UYARI."]
        C.VALIDATION_MD_PATH.write_text("\n".join(md) + "\n", encoding="utf-8")
        save_json(out, C.VALIDATION_JSON_PATH)
    if verbose:
        for r in results:
            print(f"[{r['durum']:>5}] {r['id']} {r['kontrol']}")
        print(f"[doğrulama] {len(results)} kontrol: {n_fail} KALDI, {n_warn} UYARI -> {C.VALIDATION_MD_PATH.relative_to(C.PROJECT_ROOT)}")
    return out


def main() -> int:
    out = run()
    return 1 if out["n_fail"] else 0


if __name__ == "__main__":
    sys.exit(main())
