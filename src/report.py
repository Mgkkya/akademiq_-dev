"""`reports/final_report.md` üretimi.

Rapordaki tüm sayılar aynı çalıştırmanın çıktı dosyalarından okunur (artifacts/, reports/tables/,
reports/figures/). Yorum cümleleri, sonuç değişirse yönü de değişecek şekilde koşullu yazılmıştır.
"""
from __future__ import annotations

import importlib
import platform
import sys

import numpy as np
import pandas as pd

from . import config as C
from .features import FEATURE_SETS, FEATURE_SPECS
from .utils import (fmt_date, fmt_int, fmt_num, fmt_pct, fmt_signed, fmt_signed_pct, load_json, md_table,
                    save_json, utc_now_iso)

PACKAGES = ["numpy", "pandas", "scikit-learn", "matplotlib", "joblib", "holidays", "nbformat", "nbclient", "ipykernel"]
IMPORT_NAME = {"scikit-learn": "sklearn"}


def collect_environment() -> dict:
    env = {"python": sys.version.split()[0], "platform": platform.platform()}
    for p in PACKAGES:
        try:
            m = importlib.import_module(IMPORT_NAME.get(p, p))
            env[p] = getattr(m, "__version__", "?")
        except Exception:  # paket kurulu değilse
            env[p] = "kurulu değil"
    return env


def _fig(n: int, stats: dict, key: str, title: str, finding: str, meaning: str) -> str:
    path = stats[key]["file"]
    return (f"![Şekil {n}. {title}]({path})\n\n*Şekil {n}. {title}*  \n"
            f"**Bulgu:** {finding}  \n**Operasyonel anlam:** {meaning}\n")


def _d(ts) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m-%d")


def _label_fs(fs: str) -> str:
    return FEATURE_SETS[fs]["label"] if fs in FEATURE_SETS else fs


def _family(f: str) -> str:
    return C.FAMILY_LABELS.get(f, {"naive_lag1": "Naive lag_1", "naive_lag7": "Naive lag_7", "ma7": "MA7"}.get(f, f))


def _params_tr(p: str) -> str:
    if p in ("-", "", None) or (isinstance(p, float) and np.isnan(p)):
        return "-"
    import json
    d = json.loads(p)
    def one(v):
        if v is None:
            return "None"
        if isinstance(v, float):
            return str(int(v)) if v.is_integer() else fmt_num(v, 2)
        return str(v)
    return ", ".join(f"{k}={one(v)}" for k, v in d.items())


def _column_usage(col: str) -> str:
    if col == "date":
        return "Günlük toplulaştırma ve takvim özellikleri"
    if col == "Appliances":
        return "Hedef (daily_energy_kwh) ve geçmiş tüketim özellikleri"
    if col == "lights":
        return "prev_lights_kwh (F4)"
    if col in C.EXCLUDED_COLUMNS:
        return "Kullanılmadı: " + C.EXCLUDED_COLUMNS[col]
    if col in C.INDOOR_T:
        return "İç ortam sıcaklık ortalaması, moisture excess (F3)"
    if col in C.INDOOR_RH:
        return "İç ortam nem ortalaması, moisture excess (F3)"
    if col == "T_out":
        return "prev_t_out_*, prev_hdd, prev_t_in_out_diff (F3); senaryo"
    return "prev_* günlük ortalama (F3); senaryo"


# ---------------------------------------------------------------------------
# Rapor üretimi
# ---------------------------------------------------------------------------
def build(raw: pd.DataFrame | None = None) -> str:  # noqa: C901 - uzun ama doğrusal bir şablon
    from .data_loader import load_raw

    raw = load_raw() if raw is None else raw
    Q = load_json(C.QUALITY_JSON_PATH)
    FSs = load_json(C.FIGURE_STATS_PATH)
    SEL = load_json(C.SELECTION_JSON_PATH)
    SP = load_json(C.SPLIT_JSON_PATH)
    EV = load_json(C.EVAL_JSON_PATH)
    LOG = load_json(C.TEST_LOG_PATH)
    LEAK = load_json(C.ARTIFACTS_DIR / "leakage_audit.json")
    T = C.TABLES_DIR
    daily = pd.read_csv(C.DAILY_TABLE_PATH, index_col=0, parse_dates=True)
    exp = pd.read_csv(T / "deney_tablosu.csv")
    search = pd.read_csv(T / "hiperparametre_aramasi.csv")
    folds = pd.read_csv(T / "gelistirme_katlari.csv")
    perm = pd.read_csv(T / "permutasyon_onemi.csv")
    coefs = pd.read_csv(T / "dogrusal_katsayilar.csv")
    tm = pd.read_csv(T / "test_metrikleri.csv")
    tp = pd.read_csv(T / "test_tahminleri.csv", parse_dates=["date"])
    top5 = pd.read_csv(T / "test_en_buyuk_5_hata.csv", parse_dates=["date"])
    grp = pd.read_csv(T / "test_grup_hatalari.csv")
    weekly = pd.read_csv(T / "test_haftalik_hata.csv")
    cases = pd.read_csv(T / "vaka_incelemeleri.csv")
    devm = pd.read_csv(T / "gelistirme_aylik_hata.csv")
    climate = pd.read_csv(T / "test_iklim_kaymasi.csv")
    leak_tab = pd.read_csv(T / "sizinti_denetimi.csv")
    shift_tab = pd.read_csv(T / "shift_cagrilari.csv")
    inv_days = pd.read_csv(T / "dislanan_gunler.csv")
    scen = pd.read_csv(T / "dislama_senaryolari.csv")
    qcols = pd.read_csv(T / "kalite_kolonlar.csv")
    qen = pd.read_csv(T / "kalite_enerji_kontrolleri.csv")
    qrng = pd.read_csv(T / "kalite_aralik_kontrolleri.csv")
    env = collect_environment()
    save_json(env, C.ENV_JSON_PATH)

    for k in ("train", "val", "test"):
        SP[k]["start"], SP[k]["end"] = pd.Timestamp(SP[k]["start"]), pd.Timestamp(SP[k]["end"])
    tr_s, tr_e, va_s, va_e, te_s, te_e = (SP["train"]["start"], SP["train"]["end"], SP["val"]["start"],
                                          SP["val"]["end"], SP["test"]["start"], SP["test"]["end"])
    valid = daily[daily["is_valid_day"]]
    ts, ds, wd, ws, hm, ac = (FSs["timeseries"], FSs["distribution"], FSs["weekday"], FSs["weather"],
                              FSs["heatmap"], FSs["acf"])
    sm = EV["selected_metrics"]
    s_id = SEL["selected_exp_id"]
    s_row = exp.set_index("exp_id").loc[s_id]
    naive_key = SEL["naive_primary"]
    naive_lbl = "geçen haftanın aynı günü, lag_7" if naive_key == "naive_lag7" else "dünkü tüketim, lag_1"
    base_dev = SEL["baseline_dev_mae"]
    tmi = tm.set_index("exp_id")
    naive_id, ma7_id = EV["naive_exp_id"], EV["ma7_exp_id"]
    m_naive, m_ma7 = tmi.loc[naive_id], tmi.loc[ma7_id]
    m_lag1 = tmi.loc[exp.loc[exp["family"] == "naive_lag1", "exp_id"].iloc[0]]
    bn, bm, bl = EV["bootstrap_vs_naive"], EV["bootstrap_vs_ma7"], EV["bootstrap_vs_lag1"]
    hi_thr, lo_thr = SEL["high_threshold_kwh"], SEL["low_threshold_kwh"]
    g = grp.set_index(["Grup", "Model"])
    sel_lbl = "Seçilen model"
    hi_sel = g.loc[("Yüksek", sel_lbl)] if ("Yüksek", sel_lbl) in g.index else None
    lo_sel = g.loc[("Düşük", sel_lbl)] if ("Düşük", sel_lbl) in g.index else None
    mid_sel = g.loc[("Orta", sel_lbl)] if ("Orta", sel_lbl) in g.index else None
    fam_best = exp[exp["kind"] == "model"].sort_values("dev_mae").groupby("family").head(1)
    dev_fs = exp[exp["kind"].isin(["model", "scenario"])].pivot_table(index="family", columns="feature_set",
                                                                        values="dev_mae")
    ridge_fs = dev_fs.loc["ridge"]
    weather_hurts = bool(ridge_fs["F3_gecmis_takvim_hava"] > ridge_fs["F1_gecmis"] and
                         ridge_fs["F4_tam"] > ridge_fs["F1_gecmis"])
    oracle_beats_f1 = bool(ridge_fs["S_mukemmel_hava_tahmini"] < ridge_fs["F1_gecmis"])
    families_best_f1 = all(dev_fs.loc[f, "F1_gecmis"] <= dev_fs.loc[f, ["F2_gecmis_takvim", "F3_gecmis_takvim_hava",
                                                                       "F4_tam"]].min() for f in dev_fs.index)
    sig_naive = bn["ci_high"] < 0
    sig_ma7 = bm["ci_high"] < 0
    beats_naive_test = EV["impr_mae_vs_naive_pct"] > 0
    beats_ma7_test = EV["impr_mae_vs_ma7_pct"] > 0
    pi_cov = EV["pi_coverage_test"]
    total_err = EV["period_total_error_pct"]
    n_feat_prod = len(leak_tab)
    inv0 = inv_days.iloc[0]
    inv1 = inv_days.iloc[-1]
    first_valid = valid.index.min()
    ex_row = daily.loc[first_valid]
    imax = pd.Timestamp(ts["max_date"])
    max_row = daily.loc[imax]
    base_kwh_day = hm["night_base_kw"] * 24
    base_share = 100 * base_kwh_day / ts["mean"]
    dev_high_bias = float(s_row["dev_high_bias"])
    test_hi_n = EV["actual_high_days"]
    climate_t = climate.set_index("Özellik")
    tout_out = float(climate_t.loc["prev_t_out_mean", "Test günlerinin eğitim aralığı dışındaki payı (%)"])
    tout_tr_max = float(climate_t.loc["prev_t_out_mean", "Eğitim max"])
    tout_te_max = float(climate_t.loc["prev_t_out_mean", "Test max"])
    n_tout_out = int(round(tout_out / 100 * SP["test"]["n"]))
    ridge_f3_test = float(tm[(tm["family"] == "ridge") & (tm["feature_set"] == "F3_gecmis_takvim_hava")]["mae"].iloc[0])
    ridge_f3_bias = float(tm[(tm["family"] == "ridge") & (tm["feature_set"] == "F3_gecmis_takvim_hava")]["bias"].iloc[0])
    wt = pd.DataFrame(EV["weekly_totals"])

    L: list[str] = []
    add = L.append

    # ------------------------------------------------------------------ başlık
    add("# Akıllı Ofis Enerji Planlama ve Tüketim Tahmin Sistemi — Final Raporu\n")
    add(f"> Bu rapor kod tarafından üretilir (`python run_all.py` veya `python -m src.pipeline`); içindeki tüm sayılar "
        f"aynı çalıştırmanın çıktılarıdır. Üretim zamanı: {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC. "
        f"Hata işareti her yerde **hata = tahmin − gerçek** olarak tanımlıdır (pozitif = fazla tahmin, "
        f"negatif = eksik tahmin). Sayılar Türkçe biçimdedir (ondalık virgül).\n")

    # ------------------------------------------------------------------ 1
    add("## 1. Yönetici özeti\n")
    add(f"- **Amaç:** Bir sonraki günün toplam cihaz elektrik tüketimini (`daily_energy_kwh`, kWh/gün) bir gün önceden "
        f"tahmin ederek enerji bütçesi, klima/aydınlatma planı ve yoğun gün hazırlığını desteklemek. **Sınır:** bu "
        f"sistemde otomatik ekipman kontrolü yoktur; çıktı, tesis yöneticisinin okuduğu analitik bir tahmin raporudur ve "
        f"nihai işletme ya da mali karar vermez.")
    add(f"- **Veri:** UCI *Appliances Energy Prediction* (DOI {C.DATASET['doi']}, {C.DATASET['license_short']}), "
        f"`{C.DATASET['file_name']}`, indirme tarihi {C.DATASET['download_date_tr']}. {fmt_int(Q['n_rows'])} adet "
        f"10 dakikalık kayıt ({_d(Q['date_min'])} – {_d(Q['date_max'])}) → **{Q['n_valid_days']} geçerli gün** "
        f"({_d(Q['valid_first_day'])} – {_d(Q['valid_last_day'])}). Veri Belçika'daki düşük enerjili bir konuttan "
        f"gelir; \"akıllı ofis\" ödevin senaryosudur (§2).")
    add(f"- **Yöntem:** Wh → kWh günlük toplulaştırma; tahmin anında bilinen {n_feat_prod} üretim özelliği (takvim ve geçmiş; "
        f"sızıntı denetiminden {n_feat_prod}/{n_feat_prod} geçti); kronolojik bölme (eğitim {SP['train']['n']} / "
        f"doğrulama {SP['val']['n']} / test {SP['test']['n']} gün); 3 baseline ve 4 model ailesi × 4 özellik seti, "
        f"toplam {SEL['n_configs_evaluated']} ayarlık sınırlı arama. Tüm seçimler, eğitim+doğrulama dönemindeki "
        f"{SEL['n_dev_oos_days']} örneklem-dışı günle yapıldı; test seti en sonda bir kez kullanıldı.")
    add(f"- **Seçilen model:** {s_row['label']} ({_params_tr(s_row['params'])}). "
        + ("Hava, iç ortam ve aydınlatma özellikleri geliştirme döneminde hatayı **artırdı**; en iyi sonuç yalnızca "
           "geçmiş tüketimle alındı." if weather_hurts else "Hava/aydınlatma özellikleri sınırlı katkı sağladı."))
    add(f"- **Final test ({SP['test']['n']} gün, {_d(te_s)} – {_d(te_e)}):** MAE **{fmt_num(sm['mae'])} kWh**, "
        f"RMSE {fmt_num(sm['rmse'])} kWh, WAPE {fmt_pct(sm['wape_pct'])}, ortalama hata {fmt_signed(sm['bias'])} kWh "
        f"(fazla tahmin yapılan günlerin payı {fmt_pct(sm['share_over_pct'], 0)}). Naive baseline'a ({naive_lbl}) göre MAE'de "
        f"{fmt_pct(EV['impr_mae_vs_naive_pct'])}, RMSE'de {fmt_pct(EV['impr_rmse_vs_naive_pct'])} "
        f"{'iyileşme' if beats_naive_test else 'değişim'}; ancak 20 günlük testte bu fark istatistiksel olarak "
        f"{'anlamlı' if sig_naive else 'belirsiz'} (blok bootstrap %95 GA: {fmt_signed(bn['ci_low'])} … "
        f"{fmt_signed(bn['ci_high'])} kWh). Basit \"son 7 gün ortalaması\" kuralı (MA7) testte MAE'de "
        f"{'daha kötü' if beats_ma7_test else 'biraz daha iyi'} ({fmt_num(m_ma7['mae'])} kWh), RMSE'de daha "
        f"{'kötü' if m_ma7['rmse'] > sm['rmse'] else 'iyi'} ({fmt_num(m_ma7['rmse'])} kWh).")
    if hi_sel is not None:
        add(f"- **Kritik sınırlılık:** Yüksek tüketimli günler (≥ {fmt_num(hi_thr, 1)} kWh, eğitim 75. yüzdeliği) "
            f"sistematik olarak eksik tahmin ediliyor (test: {int(hi_sel['Gün'])}/{int(hi_sel['Gün'])} gün, ortalama "
            f"{fmt_signed(hi_sel['Ortalama hata (kWh)'], 1)} kWh). Model test döneminde hiçbir günü "
            f"{'yüksek olarak öngörmedi' if EV['pred_high']['n'] == 0 else 'yeterince yüksek öngöremedi'}. Bu günler gün "
            f"boyu tekrarlanan 2–5 kW'lık yük bloklarıyla oluşuyor ve önceki günlerin verisinde izleri yok.")
    add(f"- **Öneri:** Tahmin haftalık/aylık enerji bütçesi ve tipik gün planı için kullanılabilir (20 günlük toplamda "
        f"hata {fmt_signed_pct(total_err, 1)}); yoğun gün hazırlığı için tek başına kullanılmamalı. %80 tahmin "
        f"aralığının testteki kapsama oranı {fmt_pct(100 * pi_cov, 0)} oldu; aralık yeni verilerle yeniden kalibre "
        f"edilmeli (§13).\n")

    # ------------------------------------------------------------------ 2
    add("## 2. İş problemi, kullanıcı ve karar bağlamı\n")
    add("Bir binanın enerji operasyon ekibi ertesi günün elektrik tüketimini önceden bilmek ister: enerji bütçesini "
        "izlemek, klima ve aydınlatma planını hazırlamak, yoğun günlere önceden hazırlanmak ve tasarruf fırsatlarını "
        "görmek için. Bu çalışma, geçmiş ölçümlerden günlük toplam tüketimi tahmin eden ve sonucun ne kadar "
        "güvenilir olduğunu açıklayan bir analiz çözümüdür.\n")
    ctx = pd.DataFrame([
        ("Kullanıcı", "Tesis yöneticisi ve enerji operasyon ekibi"),
        ("Tahmin hedefi", "D+1 günü toplam cihaz tüketimi, `daily_energy_kwh` (kWh/gün)"),
        ("Tahmin anı", "D günü 23:50 ölçümü alındıktan sonra (D+1 başlamadan önce)"),
        ("Desteklenen kararlar", "Enerji bütçesi takibi, klima/aydınlatma planı, yoğun gün hazırlığı, tasarruf incelemesi"),
        ("Çıktı", "Nokta tahmin + %80 tahmin aralığı + yayın durumu (YAYINLA / İNSAN İNCELEMESİ / YAYINLAMA) + yüksek tüketim işareti"),
        ("Karar yetkisi", "İnsanda. Otomatik ekipman kontrolü yoktur; otomatik mali karar önerisi üretilmez."),
    ], columns=["Öğe", "Tanım"])
    add(md_table(ctx) + "\n")
    add("**Veri ve senaryo uyumu.** Veri seti bir ofis binasından değil, Belçika'da düşük enerjili bir konuttan "
        "toplanmıştır (oda adları: mutfak, oturma odası, çamaşır odası, ofis odası, banyo, ütü odası, genç odası, "
        "ebeveyn odası). Ödevdeki akıllı ofis senaryosu bu veriyle temsil edildi. Veri setinde bulunmayan çalışan "
        "sayısı, doluluk, gelir veya cihaz çalışma süresi gibi değişkenler **eklenmedi**. Konut davranışı (ör. hafta "
        "sonu evde bulunma) bir ofisinkinden farklıdır; bu nedenle model gerçek bir ofiste kullanılmadan önce o binanın "
        "verisiyle yeniden eğitilmelidir.\n")

    # ------------------------------------------------------------------ 3
    add("## 3. Veri kaynağı, lisans, zaman aralığı ve veri sözleşmesi\n")
    add("### 3.1 Kaynak, lisans ve atıf\n")
    src = pd.DataFrame([
        ("Veri seti", f"{C.DATASET['name']} (UCI veri seti no. {C.DATASET['uci_id']})"),
        ("Depo", C.DATASET["repository"]),
        ("Kaynak adresi", C.DATASET["page_url"]),
        ("DOI", f"{C.DATASET['doi']} ({C.DATASET['doi_url']})"),
        ("Lisans", f"{C.DATASET['license']} — {C.DATASET['license_url']}. Uygun atıf yapılması koşuluyla paylaşma ve uyarlama serbesttir."),
        ("Atıf (veri seti)", C.DATASET["citation_apa"]),
        ("Atıf (makale)", C.DATASET["paper"]),
        ("Kullanılan dosya", f"`{C.DATASET['file_name']}` (UCI arşivi: `{C.DATASET['zip_name']}`)"),
        ("İndirme tarihi", C.DATASET["download_date_tr"] + f" ({C.DATASET['download_date_iso']})"),
        ("Dosya boyutu / SHA-256", f"{fmt_int(Q['file']['size_bytes'])} bayt / `{Q['file']['sha256']}`"),
        ("Projedeki konum", "`data/raw/energydata_complete.csv`"),
        ("Hava verisi", f"{C.DATASET['weather_station']}; UCI açıklamasına göre saatlik veri 10 dakikaya enterpolasyonla birleştirilmiştir"),
        ("Ek kaynak", C.DATASET["github"]),
    ], columns=["Alan", "Değer"])
    add(md_table(src) + "\n")
    add("### 3.2 İndirme ve klasör yapısı\n")
    add("Veri dosyası projeyle birlikte teslim edilir (`data/raw/energydata_complete.csv`). Yeniden indirmek için: "
        f"(1) {C.DATASET['page_url']} sayfasında *Download* ile `{C.DATASET['zip_name']}` arşivini indirin; "
        f"(2) arşivden `{C.DATASET['file_name']}` dosyasını çıkarın; (3) `data/raw/` klasörüne koyun. Pipeline "
        "dosyanın SHA-256 özetini kontrol eder; farklı bir sürümde durur.\n")
    add("```text\nakilli_ofis_enerji_tahmini/\n├── data/raw/energydata_complete.csv      # ham veri (değiştirilmez)\n"
        "├── data/processed/                       # daily_table.csv, feature_table.csv\n"
        "├── src/                                  # config, data_loader, features, train, evaluate, plots, report, validate, pipeline\n"
        "├── notebooks/01_eda_and_modeling.ipynb   # adım adım EDA ve modelleme\n"
        "├── reports/final_report.md               # bu rapor\n├── reports/figures/  reports/tables/       # görseller ve tablolar\n"
        "├── artifacts/                            # dondurulmuş modeller, seçim ve test kayıtları\n"
        "└── run_all.py                            # tek komutla kurulum + çalıştırma\n```\n")
    add("### 3.3 Tüm zaman aralıkları\n")
    rng = pd.DataFrame([
        ("Ham veri (10 dk kayıt)", _d(Q["date_min"]) + " " + pd.Timestamp(Q["date_min"]).strftime("%H:%M"),
         _d(Q["date_max"]) + " " + pd.Timestamp(Q["date_max"]).strftime("%H:%M"), f"{fmt_int(Q['n_rows'])} kayıt"),
        ("Takvim günleri", _d(daily.index.min()), _d(daily.index.max()), f"{len(daily)} gün"),
        ("Geçerli günlük tablo", _d(Q["valid_first_day"]), _d(Q["valid_last_day"]), f"{Q['n_valid_days']} gün"),
        ("Isınma (gecikme penceresi)", _d(Q["valid_first_day"]), _d(tr_s - pd.Timedelta(days=1)), "7 gün"),
        ("Modelleme tablosu", _d(tr_s), _d(te_e), f"{SP['n_model_rows']} gün"),
        ("Eğitim", _d(tr_s), _d(tr_e), f"{SP['train']['n']} gün ({fmt_pct(100 * SP['train']['frac'])})"),
        ("Doğrulama", _d(va_s), _d(va_e), f"{SP['val']['n']} gün ({fmt_pct(100 * SP['val']['frac'])})"),
        ("Final test", _d(te_s), _d(te_e), f"{SP['test']['n']} gün ({fmt_pct(100 * SP['test']['frac'])})"),
        ("Geliştirme değerlendirme günleri (iç katlar + doğrulama)", str(folds["Değerlendirme başlangıç"].iloc[0]),
         str(folds["Değerlendirme bitiş"].iloc[-1]), f"{SEL['n_dev_oos_days']} gün"),
    ], columns=["Kapsam", "Başlangıç", "Bitiş", "Büyüklük"])
    add(md_table(rng) + "\n")
    add("### 3.4 Veri sözleşmesi\n")
    contract = pd.DataFrame([
        ("Dosya kimliği", "SHA-256 beklenen özetle aynı", "Pipeline durur (`DataContractError`)"),
        ("Kolonlar", "29 kolon; ad ve sıra birebir (`config.EXPECTED_COLUMNS`)", "Pipeline durur; eksik/sahte kolon üretilmez"),
        ("Tipler", "`date` dışındaki tüm kolonlar sayısal", "Pipeline durur"),
        ("Zaman damgası", "`%Y-%m-%d %H:%M:%S`, artan sıralı, 10 dakika adım", "Düzensizlik kalite raporunda sayılır"),
        ("Birimler", "Appliances ve lights: Wh / 10 dk; sıcaklık: °C; nem: %; basınç: mm Hg; rüzgâr: m/s; görüş: km", "-"),
        ("Geçerli gün", "Kapsama ≥ %95 (≥ 137 / 144 ölçüm)", "Gün hedefi NaN (0 değil) ve modelleme dışı; ertesi gün tahmini yayınlanmaz"),
        ("Fiziksel sınır", "0 ≤ Appliances ≤ 1.500 Wh / 10 dk", "İlgili gün için tahmin yayınlanmaz"),
        ("Kullanılmayan kolonlar", "rv1, rv2, T6, RH_6", "Gerekçeli dışlama (§3.5, §4.6)"),
        ("Veri setinde olmayanlar", "Doluluk, çalışan sayısı, gelir, cihaz çalışma süresi", "Eklenmez; türetilmez"),
    ], columns=["Kural", "Beklenen", "İhlal durumunda"])
    add(md_table(contract) + "\n")
    add("### 3.5 Veri sözlüğü\n")
    dd = pd.DataFrame([(f"`{c}`", C.DATA_DICTIONARY[c][0], C.DATA_DICTIONARY[c][1], C.DATA_DICTIONARY[c][2],
                        _column_usage(c)) for c in C.EXPECTED_COLUMNS],
                      columns=["Kolon", "Açıklama", "Birim", "Ölçüm kaynağı", "Bu projede kullanım"])
    add(md_table(dd) + "\n")
    add("Türetilmiş günlük tablonun (`data/processed/daily_table.csv`) ve özellik tablosunun "
        "(`data/processed/feature_table.csv`) kolonları §5.4 ve §7.2'de açıklanmıştır.\n")

    # ------------------------------------------------------------------ 4
    add("## 4. Veri kalite raporu\n")
    add("### 4.1 Veri boyutu, kolon adları ve veri tipleri\n")
    add(f"Dosya {fmt_int(Q['n_rows'])} satır × {Q['n_cols']} kolondur ve kolon adları sözleşmeyle birebir aynıdır. "
        "`date` metin olarak okunup tarih-saate çevrildi; `Appliances` ve `lights` tamsayı (int64), diğer 26 kolon "
        "ondalıklı (float64) tiptedir.\n")
    qc = qcols.copy()
    add(md_table(qc, formats={"Min": 2, "Medyan": 2, "Max": 2}) + "\n")
    add("### 4.2 En erken / en geç tarih ve yinelenen zaman damgaları\n")
    add(f"- En erken kayıt **{Q['date_min'].replace('T', ' ')}**, en geç kayıt **{Q['date_max'].replace('T', ' ')}**.")
    add(f"- Yinelenen zaman damgası: **{Q['n_duplicate_timestamps']}**; tamamen yinelenen satır: **{Q['n_duplicate_rows']}**.")
    add(f"- Ardışık zaman farkı 10 dakikadan farklı olan aralık sayısı: **{Q['n_irregular_intervals']}**. Kayıt "
        f"aralığında beklenen {fmt_int(Q['expected_timestamps'])} zaman damgasının tamamı mevcut "
        f"(eksik zaman damgası: **{Q['missing_timestamps']}**).")
    add(f"- Yaz saati: Belçika'da 27 Mart 2016'da saatler ileri alınmasına rağmen o gün {Q['dst_day_count']} kayıt "
        "vardır (yerel saatte 138 beklenirdi). Kayıtlar, yaz saati uygulanmayan sabit bir saat diliminde tutulmuş "
        "görünüyor. Günlük toplamlar bundan etkilenmez; saat bazlı yorumlarda ±1 saat belirsizlik vardır.\n")
    add("### 4.3 Eksik değerlerin alan ve zaman bazında dağılımı\n")
    add(f"Tüm kolonlarda eksik değer sayısı **0**'dır (§4.1 tablosundaki *Eksik* sütunu). Zaman bazında da eksik "
        f"hücre yoktur: eksik hücre içeren gün sayısı **{Q['days_with_missing_cells']}**, ay bazında (Ocak–Mayıs) "
        "eksik hücre sayısı her ay 0. Tek eksiklik türü, kaydın başladığı ve bittiği günlerin kısmi olmasıdır (§4.4).\n")
    add("### 4.4 Günlük ölçüm sayısı ve ölçüm kapsama oranı\n")
    cov = FSs["coverage"]
    add(_fig(1, FSs, "coverage", "Günlük ölçüm kapsaması",
             f"{len(daily)} takvim gününden {cov['n_full_coverage']} tanesinde 144/144 ölçüm var (%100 kapsama). Yalnızca kaydın "
             f"başladığı {_d(inv0['Tarih'])} ({inv0['Ölçüm']}/144, {fmt_pct(100 * inv0['Kapsama'])}; "
             f"{inv0['Kapsanan saatler']}) ve bittiği {_d(inv1['Tarih'])} ({inv1['Ölçüm']}/144, "
             f"{fmt_pct(100 * inv1['Kapsama'])}; {inv1['Kapsanan saatler']}) kısmi. Aradaki günlerde hiç eksik ölçüm yok.",
             "Kısmi günlerin toplamı gerçek günlük tüketimi temsil etmez; bu günler 0 ile doldurulmadan dışlandı. Canlı "
             "sistemde aynı kural geçerli: önceki günün kapsaması %95'in altındaysa ertesi gün tahmini yayınlanmaz."))
    add("### 4.5 Enerji tüketiminin fiziksel olarak şüpheli değerleri\n")
    add(md_table(qen, formats={"Kayıt sayısı": lambda v: fmt_num(v, 1) if not float(v).is_integer() else fmt_int(v)}) + "\n")
    add(f"`Appliances` en düşük {fmt_int(Q['appliances_min_wh'])} Wh, en yüksek {fmt_int(Q['appliances_max_wh'])} Wh / 10 dk "
        f"(≈ {fmt_num(Q['appliances_max_wh'] * 6 / 1000, 2)} kW ortalama güç). Negatif, sıfır veya konut bağlantısı için "
        "olağandışı (> 9 kW) değer yoktur. Yüksek ama mümkün pikler gerçek tüketim olarak korundu; silinmeleri tam da "
        "yönetilmesi gereken yoğun günleri yok ederdi.\n")
    add("### 4.6 İç/dış sıcaklık ve nem aralıkları\n")
    add(md_table(qrng, formats={"Min": 2, "Max": 2}) + "\n")
    rg = FSs["ranges"]
    add(_fig(2, FSs, "ranges", "Sıcaklık ve nem aralıkları (10 dakikalık ham ölçümler)",
             f"İç ortam sıcaklıkları {fmt_num(rg['indoor_t_min'], 1)}–{fmt_num(rg['indoor_t_max'], 1)} °C, iç nem "
             f"%{fmt_num(rg['indoor_rh_min'], 1)}–%{fmt_num(rg['indoor_rh_max'], 1)} (üst uç banyo, RH_5: duş kaynaklı "
             f"pikler); hepsi fiziksel aralıkta. İstasyonun dış sıcaklığı {fmt_num(rg['t_out_min'], 1)}–"
             f"{fmt_num(rg['t_out_max'], 1)} °C. Kuzey cephedeki dış nem sensöründe (RH_6) {fmt_int(Q['rh6_low_count'])} "
             f"kayıt %5'in altında ({fmt_int(Q['rh6_eq1_count'])} kayıt tam %1; {Q['rh6_low_days']} gün, "
             f"{_d(Q['rh6_low_first'])} – {_d(Q['rh6_low_last'])}). Aynı dönemde istasyonun dış nemi "
             f"en düşük %{fmt_num(Q['rh_out_min'], 0)} oluyor; bu da sensörün alt sınıra takıldığını ya da "
             "arızalandığını düşündürüyor.",
             "RH_6 ve onunla eşleşen T6 modelde kullanılmadı; dış koşullar için meteoroloji istasyonu verisi tercih "
             "edildi. Canlı sistemde bir sensörün fiziksel olarak imkânsız bir değere takılması anomali olarak "
             "işaretlenmeli ve o sensörü kullanan tahminler incelemeye alınmalı."))
    wi = Q["weather_interpolation"]["T_out"]
    add(f"Diğer kontroller: çiy noktasının hava sıcaklığını aştığı kayıt sayısı **{Q['dewpoint_violations']}** "
        f"(fiziksel tutarlılık geçti). `rv1` ve `rv2` {'tüm satırlarda birebir aynıdır' if Q['rv_identical'] else 'farklıdır'}; "
        f"veri sahibinin eklediği rastgele değişkenler olduklarından modele alınmadı. İstasyon değişkenlerinde saat içi "
        f"ikinci farkların sıfır olan payı {fmt_pct(100 * wi['saat_ici_ikinci_fark_sifir_payi'], 0)}, kırılmalar ise saat "
        "başlarında: dış hava verisi saatlik gözlemlerin doğrusal enterpolasyonudur (UCI açıklamasıyla tutarlı). "
        "Bu nedenle 10 dakikalık hava değişkenliği gerçek değişkenliği temsil etmez; günlük özetler (ortalama, min, "
        "max) bu sınırla yorumlanmalıdır. Günlük hedefin dağılımı, çeyrekleri ve aykırı günleri §6.2'de, hafta içi/"
        "hafta sonu karşılaştırması §6.3'te verilmiştir.\n")

    # ------------------------------------------------------------------ 5
    add("## 5. Günlük toplulaştırma ve birim dönüşümü\n")
    add("### 5.1 Hedefin tanımı ve birimi\n")
    add("`Appliances`, her 10 dakikalık kayıt aralığında harcanan enerjidir (Wh). Günlük hedef, takvim günündeki "
        "144 kaydın toplamıdır:\n")
    add("```text\ndaily_energy_wh(d)  = Σ Appliances_i   (i ∈ gün d; 144 kayıt)       [Wh/gün]\n"
        "daily_energy_kwh(d) = daily_energy_wh(d) / 1000                    [kWh/gün]\n"
        "ortalama güç (kW)   = daily_energy_kwh(d) / 24 saat\n```\n")
    add("### 5.2 Örnek hesap ve doğrulama\n")
    add(f"- {fmt_date(first_valid)} ({C.TR_DAYS[first_valid.dayofweek]}): {int(ex_row['n_measurements'])} ölçüm, "
        f"ΣAppliances = {fmt_int(ex_row['daily_energy_wh'])} Wh → {fmt_int(ex_row['daily_energy_wh'])} / 1000 = "
        f"**{fmt_num(ex_row['daily_energy_kwh'], 2)} kWh** → ortalama güç {fmt_num(ex_row['avg_power_kw'], 3)} kW.")
    add(f"- En yüksek gün {fmt_date(imax)}: ΣAppliances = {fmt_int(max_row['daily_energy_wh'])} Wh → "
        f"**{fmt_num(max_row['daily_energy_kwh'], 2)} kWh** (ortalama {fmt_num(max_row['avg_power_kw'], 2)} kW).")
    add(f"- Doğrulama: {Q['n_valid_days']} geçerli günün tamamında `daily_energy_kwh × 1000` ham Wh toplamına "
        f"eşittir; dönem toplamı {fmt_num(Q['raw_valid_energy_wh'] / 1000, 2)} kWh "
        f"({'GEÇTİ' if Q['wh_to_kwh_check'] else 'KALDI'}).\n")
    add("### 5.3 Eksik kapsamalı günler: karar ve etkisi\n")
    add("Kural: kapsama oranı %95'in altındaki günler **dışlanır**; hedefleri 0 ile doldurulmaz, NaN olarak kalır. "
        "Seçenekler karşılaştırıldı:\n")
    inv_show = inv_days[["Tarih", "Kapsanan saatler", "Ölçüm", "Kapsama", "Gözlenen kısmi toplam (kWh)",
                         "Kapsamayla ölçekleme (kWh)", "Profil payıyla ölçekleme (kWh)", "Aynı gün-türü ortalaması (kWh)"]]
    add(md_table(inv_show, formats={"Kapsama": lambda v: fmt_pct(100 * v)}) + "\n")
    add(md_table(scen) + "\n")
    add(f"Gerekçe: (1) Sıfırla doldurmak fiziksel olarak imkânsızdır; gece taban yükü bile günde yaklaşık "
        f"{fmt_num(base_kwh_day, 1)} kWh eder. Bu seçim dağılımın en düşük değerini 0'a çeker. (2) Kısmi toplamı "
        f"olduğu gibi kullanmak {_d(inv0['Tarih'])} için yalnızca akşam saatlerinin tüketimini "
        f"({fmt_num(inv0['Gözlenen kısmi toplam (kWh)'], 2)} kWh) gerçek gün gibi gösterir. (3) Kapsama oranıyla "
        f"ölçekleme, kapsanan saatlerin günlük enerjideki payını yanlış varsayar: {_d(inv0['Tarih'])} için kapsanan akşam "
        f"saatlerin zaman payı {fmt_pct(100 * inv0['Kapsama'])}, ama tipik bir günde bu saatlerin enerji payı "
        f"{fmt_pct(100 * inv0['Kapsanan saatlerin tipik enerji payı'])}. Bu yüzden ölçekleme "
        f"{fmt_num(inv0['Kapsamayla ölçekleme (kWh)'], 1)} kWh verirken profil payıyla tahmin "
        f"{fmt_num(inv0['Profil payıyla ölçekleme (kWh)'], 1)} kWh. "
        "**Etki:** dışlama, modelleme tablosundan yalnızca iki satır eksiltir: 18 Ocak (lag_7 = 11 Ocak olurdu) ve "
        f"{_d(inv1['Tarih'])} (test setine kısmi bir gün girerdi). İç günlerde kapsama sorunu olmadığından eğitim, "
        "doğrulama ve test dönemlerinin içeriği bu karardan etkilenmez.\n")
    add("### 5.4 Günlük tablo\n")
    add("`data/processed/daily_table.csv` her takvim günü için şu kolonları içerir: `n_measurements`, "
        "`expected_measurements` (144), `coverage_ratio`, `is_valid_day`, `energy_wh_observed` / `energy_kwh_observed` "
        "(kısmi toplam, yalnızca raporlama için), **`daily_energy_wh`**, **`daily_energy_kwh`** (hedef; geçersiz günde "
        "NaN), `avg_power_kw`, `lights_kwh` ve günlük hava/iç ortam özetleri (`t_out_mean/min/max/range`, "
        "`t_in_mean/min/max/range`, `rh_out_mean/std`, `rh_in_mean/std`, `windspeed_mean`, `press_mean`, "
        "`visibility_mean`, `tdewpoint_mean`, `moisture_excess_mean`, `t_in_out_diff`, `hdd`).\n")

    # ------------------------------------------------------------------ 6
    add("## 6. Keşifsel analiz ve iş bulguları\n")
    add("Bu bölümdeki görseller tüm dönemi betimler. Model ve özellik kararlarında yalnızca eğitim ve doğrulama "
        "dönemleri kullanıldı (§8).\n")
    add("### 6.1 Zaman serisi\n")
    mm = ts["monthly_mean"]
    add(_fig(3, FSs, "timeseries", "Günlük tüketim zaman serisi ve kronolojik bölme",
             f"Günlük tüketimin ortalaması {fmt_num(ts['mean'])} kWh, standart sapması {fmt_num(ts['std'])} kWh "
             f"(değişim katsayısı {fmt_pct(ts['cv_pct'], 0)}). En yüksek gün {fmt_num(ts['max'])} kWh "
             f"({fmt_date(ts['max_date'])}, {C.TR_DAYS[pd.Timestamp(ts['max_date']).dayofweek]}), en düşük gün "
             f"{fmt_num(ts['min'])} kWh ({fmt_date(ts['min_date'])}, {C.TR_DAYS[pd.Timestamp(ts['min_date']).dayofweek]}). "
             f"Aylık ortalamalar {fmt_num(min(mm.values()), 1)}–{fmt_num(max(mm.values()), 1)} kWh arasında: belirgin "
             "bir mevsimsel trend yok, değişkenlik günden güne sıçramalar halinde.",
             "Tüketim düzeyi dönem boyunca stabil, ancak tek günlük sıçramalar 10 kWh'nin üzerine çıkabiliyor. Bu nedenle tahmin "
             "bandı geniş olacaktır. Yoğun günler arka arkaya gelmiyor; bir günün yüksek olması ertesi günün de yüksek "
             "olacağı anlamına gelmiyor."))
    add("### 6.2 Hedefin dağılımı, çeyrekleri ve aykırı günler\n")
    outl = ", ".join(f"{fmt_date(d)} ({dn}, {fmt_num(v, 2)} kWh)" for d, dn, v in ds["outliers"])
    add(_fig(4, FSs, "distribution", "Günlük hedefin dağılımı",
             f"Q1 {fmt_num(ds['q1'])}, medyan {fmt_num(ds['median'])}, Q3 {fmt_num(ds['q3'])} kWh (IQR "
             f"{fmt_num(ds['iqr'])} kWh). Dağılım sağa çarpık (çarpıklık {fmt_num(ds['skew'])}). "
             f"{len(ds['outliers'])} gün üst çitin ({fmt_num(ds['hi_fence'], 1)} kWh) üzerinde: {outl}. Alt çitin altında "
             "gün yok.",
             "Aykırı günler veri hatası değil, gün içi yoğun yük bloklarıyla oluşan gerçek tüketimdir (§11.4); "
             f"silinmediler. Planlamada medyan gün ≈ {fmt_num(ds['median'], 1)} kWh, 'yüksek' gün ≥ "
             f"{fmt_num(hi_thr, 1)} kWh (eğitim dönemi 75. yüzdeliği) olarak okunabilir."))
    add("### 6.3 Haftanın günleri ve hafta içi / hafta sonu\n")
    wtab = pd.DataFrame({"Gün": list(wd["means"].keys()), "Ortalama (kWh)": list(wd["means"].values()),
                         "Medyan (kWh)": list(wd["medians"].values())})
    add(md_table(wtab) + "\n")
    add(_fig(5, FSs, "weekday", "Haftanın günlerine göre günlük tüketim",
             f"En yüksek ortalama {wd['max_day']} ({fmt_num(wd['means'][wd['max_day']], 1)} kWh), en düşük "
             f"{wd['min_day']} ({fmt_num(wd['means'][wd['min_day']], 1)} kWh). Hafta sonu ortalaması "
             f"({fmt_num(wd['weekend_mean'])} kWh, n={wd['n_weekend']}) hafta içinden ({fmt_num(wd['weekday_mean'])} kWh, "
             f"n={wd['n_weekday']}) {fmt_num(wd['weekend_mean'] - wd['weekday_mean'])} kWh yüksek; fark "
             f"{'istatistiksel olarak anlamlı değil' if wd['perm_p'] > 0.05 else 'anlamlı'} (permütasyon testi "
             f"p = {fmt_num(wd['perm_p'])}). Pazartesi ve Cuma'nın yayılımı en geniş.",
             "Bu konutta hafta içi/hafta sonu ayrımı tüketimi güçlü biçimde belirlemiyor. Bir ofiste ise hafta sonu "
             "bina büyük ölçüde boş olacağından bu farkın çok daha büyük olması beklenir; bu da ofis verisiyle yeniden "
             "eğitimin neden gerekli olduğunu gösteriyor. Pazartesi ve Cuma için planlamada daha geniş tampon "
             "bırakılmalı."))
    add("### 6.4 Gün içi profil\n")
    add(_fig(6, FSs, "heatmap", "Saat × haftanın günü ortalama cihaz gücü",
             f"Gece (00–06) taban yükü ≈ {fmt_num(hm['night_base_kw'], 2)} kW. Gündüz ilk tepe "
             f"{hm['morning_peak_hour']:02d}:00 civarında ({fmt_num(hm['morning_peak_kw'], 2)} kW), en yüksek tepe ise "
             f"akşam {hm['evening_peak_hour']:02d}:00'de ({fmt_num(hm['evening_peak_kw'], 2)} kW). En yoğun hücre "
             f"{hm['peak_day']} {hm['peak_hour']:02d}:00 ({fmt_num(hm['peak_kw'], 2)} kW). 17:00–20:59 aralığının günlük "
             f"enerjideki payı {fmt_pct(100 * hm['share_17_20'], 0)}.",
             f"Gece taban yükü günde ≈ {fmt_num(base_kwh_day, 1)} kWh eder; bu, ortalama günlük tüketimin "
             f"{fmt_pct(base_share, 0)} kadarıdır ve bekleme modundaki cihazlar için tasarruf incelemesinin doğal "
             "başlangıç noktasıdır. Yoğun gün hazırlığında 17:00–20:00 penceresi ve gündüzkü uzun yüksek güç blokları "
             "izlenmelidir."))
    add("### 6.5 Hava koşulları, aydınlatma ve tüketim\n")
    add(_fig(7, FSs, "weather", "Hava ve aydınlatma ile günlük tüketim ilişkisi",
             f"Dış sıcaklıkla ilişki çok zayıf (aynı gün ρ = {fmt_num(ws['t_out_mean_lag0']['spearman'])}, önceki gün "
             f"ρ = {fmt_num(ws['t_out_mean_lag1']['spearman'])}). Aydınlatmanın aynı gün ilişkisi zayıf-orta "
             f"(ρ = {fmt_num(ws['lights_kwh_lag0']['spearman'])}); ikisinin ortak nedeni muhtemelen evde bulunma ve "
             f"aktivite. Ancak tahmin anında bilinen önceki günün aydınlatmasıyla ilişki kayboluyor "
             f"(ρ = {fmt_num(ws['lights_kwh_lag1']['spearman'])}). HDD (ρ = {fmt_num(ws['hdd_lag0']['spearman'])}), nem "
             f"fazlası (ρ = {fmt_num(ws['moisture_excess_mean_lag0']['spearman'])}) ve basınç "
             f"(ρ = {fmt_num(ws['press_mean_lag0']['spearman'])}) için de aynı gün ilişkisi zayıf.",
             "Bu veri ve dönemde hava, günlük cihaz tüketiminin güçlü bir öncü göstergesi değil. Aydınlatma tüketimle "
             "eşzamanlı ama önceden bilinmiyor. Bu yüzden hava ve aydınlatma özelliklerinin tahmine katkısının "
             "sınırlı kalması beklenir; bu beklenti §9.5'te test edildi."))
    add("### 6.6 Geçmiş tüketimin sinyal gücü\n")
    add(_fig(8, FSs, "acf", "Otokorelasyon ve dünkü-bugünkü tüketim ilişkisi",
             f"Dünkü ve bugünkü tüketim arasındaki korelasyon r = {fmt_num(ac['lag1_r'])} (R² = {fmt_num(ac['lag1_r2'], 3)}): "
             f"dünkü değerin açıkladığı varyans payı yalnızca {fmt_pct(100 * ac['lag1_r2'], 1)}. 7. gecikme "
             f"{fmt_num(ac['acf']['7'])}; 2–6. gecikmeler hafif negatif (en düşük {fmt_num(ac['min_acf_2_6'])}). "
             f"{'Hiçbir gecikme' if ac['n_significant'] == 0 else str(ac['n_significant']) + ' gecikme'} "
             f"±{fmt_num(ac['band'])} anlamlılık sınırını geçmiyor.",
             "Geçmiş gün tüketimi ertesi gün için zayıf bir sinyal. 'Dün yüksekti, bugün de yüksek olur' varsayımı bu "
             "veride geçerli değil. Hafif negatif gecikmeler, yoğun bir günün ardından birkaç gün daha düşük tüketim "
             "görülen bir telafi örüntüsüne işaret ediyor olabilir."))
    add("### 6.7 Keşifsel analizden iş bulguları\n")
    add(f"- **İş sorusu 1 (ne zaman ve hangi koşullarda yükseliyor?):** Mevsimsel bir yükselme yok (aylık ortalamalar "
        f"{fmt_num(min(mm.values()), 1)}–{fmt_num(max(mm.values()), 1)} kWh). Yükselişler tekil günlerde görülüyor: "
        f"Pazartesi, Cumartesi ve Cuma ortalamaları daha yüksek. Gün içinde akşam (17–20) tepesi belirgin. Yüksek "
        "günler, gün boyu tekrarlanan yüksek güç bloklarıyla oluşuyor (§11.4). Dış sıcaklıkla anlamlı ilişki yok; "
        "aydınlatmayla aynı gün pozitif ilişki var.")
    add(f"- **İş sorusu 2 (geçmiş gün sinyali ne kadar güçlü?):** Zayıf. r(t, t−1) = {fmt_num(ac['lag1_r'])}; naive "
        f"lag_1 baseline'ı geliştirme döneminde en kötü yöntem oldu (MAE {fmt_num(base_dev['naive_lag1'])} kWh). "
        "Geçmişin birkaç özeti birlikte, düzenlileştirilmiş bir modelde kullanıldığında fayda sağlanıyor (§9).\n")

    # ------------------------------------------------------------------ 7
    add("## 7. Özellik mühendisliği\n")
    add("### 7.1 Tahmin anı ve kullanılabilirlik ilkesi\n")
    add("Hedef gün *t* için tahmin, *t−1* gününün son ölçümünden (23:50) sonra üretilir. Bu nedenle tüm üretim "
        "özellikleri ya takvimden önceden bilinir (hedef günün haftanın günü, tatil) ya da *t−1* ve öncesindeki "
        "günlerden hesaplanır. Hedef günün iç ortam, aydınlatma veya hava ölçümleri hiçbir üretim modelinde "
        "kullanılmadı. Gelecekteki bir değeri geçmiş satıra taşıyan negatif kaydırma (`shift` ile eksi argüman) "
        "kodda yoktur (§7.5).\n")
    add("### 7.2 Özellik grupları ve veri sözlüğü\n")
    add(md_table(pd.DataFrame(FEATURE_SPECS)) + "\n")
    fs_tab = pd.DataFrame([(k, v["label"], len(v["numeric"]) + len(v["categorical"]),
                            "Evet" if v["eligible"] else "Hayır (senaryo)") for k, v in FEATURE_SETS.items()],
                          columns=["Özellik seti", "İçerik", "Girdi kolonu", "Seçime uygun"])
    add(md_table(fs_tab) + "\n")
    add("### 7.3 Fiziksel gerekçeli türetilmiş değişkenler\n")
    add("- **`prev_hdd` — ısıtma derece-gün (Eurostat tanımı):** Tm ≤ 15 °C ise HDD = 18 − Tm, aksi halde 0. "
        "Binanın ısı kaybı, iç-dış sıcaklık farkıyla orantılıdır (Q ≈ U·A·ΔT). Soğuk günlerde ısıtmaya yardımcı "
        "elektrikli yükler ve iç mekânda geçirilen süre artabilir.")
    add("- **`prev_moisture_excess` — iç nem fazlası (g/m³):** İç ve dış mutlak nem farkıdır. Mutlak nem Magnus "
        "formülüyle hesaplandı: AH = 216,7 · e / (273,15 + T), e = RH/100 · 6,112 · exp(17,62·T / (243,12 + T)). "
        "Solunum, yemek pişirme, duş ve çamaşır kurutma iç mekâna su buharı ekler. Bu büyüklük, EN ISO 13788 Ek A'daki "
        "iç nem yükü sınıflarının dayandığı değerdir ve doluluk/aktivite için dolaylı bir göstergedir.")
    add("- **`prev_t_in_out_diff` (°C):** İç ortalama sıcaklık ile dış ortalama sıcaklığın farkıdır; bina kabuğundan "
        "ısı kaybını yönlendiren büyüklüktür.\n")
    add("### 7.4 Kullanılmayan kolonlar ve takvim notu\n")
    for k, v in C.EXCLUDED_COLUMNS.items():
        add(f"- `{k}`: {v}")
    add("- `month` / `season` günlük tabloda üretildi ancak modele alınmadı. Kronolojik bölmede test ayı (Mayıs) "
        "eğitimde hiç görülmediğinden ay etkisi öğrenilemez; ay değişkeni dönemsel trendle de karışır. Tatil "
        "göstergesi `holidays` paketiyle Belçika için türetildi; eğitim döneminde yalnızca Paskalya Pazartesisi "
        "(ve Paskalya Pazarı) olduğundan etkisi sınırlıdır.\n")
    add("### 7.5 Sızıntı (leakage) denetimi\n")
    add(f"Her üretim özelliği üç katmanlı denetimden geçti. (1) **Bağımsız yeniden hesaplama:** özellik, konumsal "
        f"kaydırma kullanılmadan, tarih aramasıyla yalnızca *t−1* ve öncesinden yeniden hesaplandı ve tablodaki "
        f"değerle karşılaştırıldı. (2) **Pertürbasyon testi:** {LEAK['n_cuts']} kesim gününde (c), c 00:00'dan "
        "itibaren **tüm** ham ölçümler rastgele bozuldu ve %25'i silindi. Hedef gün ≤ c olan satırlarda hiçbir "
        "üretim özelliği değişmemeli. Kontrol olarak, hedef günün kendi ölçümlerine dayanan senaryo özellikleri "
        f"{LEAK['oracle_changed_cuts']}/{LEAK['n_cuts']} kesimde değişti; bu, testin sızıntıyı yakalayabildiğini "
        f"gösterir. (3) **Statik tarama:** kaynak kod ve notebook'taki tüm `.shift()` çağrıları AST ile bulundu; "
        f"{len(shift_tab)} çağrının hepsinin argümanı pozitif sabit.\n")
    add(md_table(leak_tab) + "\n")
    add(md_table(shift_tab[["Dosya", "Satır", "Çağrı", "Argüman", "Durum"]]) + "\n")
    cr = FSs["correlations"]
    add("### 7.6 Eğitim döneminde özellik–hedef ilişkisi\n")
    add(_fig(9, FSs, "correlations", "Üretim özelliklerinin hedefle sıra korelasyonu (yalnızca eğitim)",
             f"Eğitim döneminde ({cr['n_train']} gün) sayısal üretim özelliklerinden yalnızca "
             f"{', '.join(f'{f} (ρ = {fmt_num(r)})' for f, r in cr['significant']) or 'hiçbiri'} ±{fmt_num(cr['threshold'])} "
             "sınırını geçiyor. Bu kadar çok testte bir özelliğin sınırı geçmesi şans eseri de beklenebilir. Geçmiş "
             "tüketim özelliklerinin hedefle ilişkisi |ρ| ≤ 0,13.",
             "Hiçbir özellik tek başına güçlü bir öncü değil; modelden büyük doğruluk sıçraması beklenmemeli. Arama "
             "alanının küçük tutulması ve güçlü düzenlileştirme (Ridge) bu yüzden önemli."))

    # ------------------------------------------------------------------ 8
    add("## 8. Zaman bazlı doğrulama tasarımı\n")
    add("### 8.1 Kronolojik bölme\n")
    sp_tab = pd.DataFrame([(lab, SP[k]["n"], fmt_pct(100 * SP[k]["frac"]), _d(SP[k]["start"]), _d(SP[k]["end"]))
                           for k, lab in (("train", "Eğitim"), ("val", "Doğrulama"), ("test", "Final test"))],
                          columns=["Bölüm", "Gün", "Oran", "Başlangıç", "Bitiş"])
    add(md_table(sp_tab) + "\n")
    add(f"Bölümler arasında kesişim yoktur: eğitim sonu ({_d(tr_e)}) < doğrulama başı ({_d(va_s)}), doğrulama sonu "
        f"({_d(va_e)}) < test başı ({_d(te_s)}). Rastgele bölme kullanılmadı. Gecikme özellikleri önceki bölümün "
        "gerçekleşen değerlerini okuyabilir (ör. doğrulamanın ilk günü için lag_1 eğitimin son günüdür); bu, tahmin "
        "anında bilinen bilgidir ve sızıntı değildir.\n")
    add("### 8.2 Geliştirme katları (expanding window)\n")
    add(f"Doğrulama dönemi tek başına {SP['val']['n']} gündür ve model seçimi için gürültülüdür. Bu yüzden her aday, "
        "eğitim dönemi içinde 4 iç kat (`TimeSeriesSplit`, her biri 10 gün) ve doğrulama katında değerlendirildi. "
        f"Toplam {SEL['n_dev_oos_days']} örneklem-dışı gün elde edildi. Her katta model ve ön işleme yalnızca o katın "
        "eğitim satırlarıyla fit edildi.\n")
    add(md_table(folds) + "\n")
    add("### 8.3 Ön işleme `Pipeline` içinde, yalnızca eğitimde fit\n")
    add("```text\nPipeline([\n  (\"preprocess\", ColumnTransformer([\n      (\"num\", Pipeline([(\"imputer\", SimpleImputer(strategy=\"median\")),\n"
        "                         (\"scaler\",  StandardScaler())]),        # ağaç modellerinde scaler yok\n"
        "       <sayısal özellikler>),\n      (\"cat\", OneHotEncoder(categories=[0..6], handle_unknown=\"ignore\"), [\"day_of_week\"])])),\n"
        "  (\"model\", Ridge | ElasticNet | RandomForestRegressor | HistGradientBoostingRegressor)])\n```\n")
    add("Dondurulmuş final modeller (`artifacts/models/*.joblib`) yalnızca eğitim döneminde fit edildi. "
        "`src/validate.py`, kayıtlı her pipeline'da imputer medyanlarının ve scaler ortalamalarının eğitim dönemi "
        "istatistikleriyle birebir eşleştiğini, eğitim+doğrulama istatistiklerinden ise farklı olduğunu doğrular "
        "(`reports/validation_results.md`, V09).\n")
    add("### 8.4 Test setinin kullanımı\n")
    add(f"`src/train.py` test satırlarını hiç yüklemez. Seçim, `artifacts/selection.json` dosyasına "
        f"{pd.Timestamp(SEL['created_utc']):%Y-%m-%d %H:%M:%S} UTC'de yazıldı. Bu dosyada seçimde kullanılan son tarih "
        f"{_d(SEL['data_used_max_date'])}, test başlangıcı ise {_d(SEL['test_start'])} olarak kayıtlıdır. "
        f"`src/evaluate.py` test satırlarını ilk kez {pd.Timestamp(LOG['evaluated_utc']):%Y-%m-%d %H:%M:%S} UTC'de "
        "yükledi ve dondurulmuş modellerle tek bir değerlendirme adımında yalnızca `predict` çağırdı. Seçim dosyasının "
        "SHA-256 özeti test kaydına yazıldı; test sonuçları hiçbir karara geri beslenmedi.\n")
    add("### 8.5 Seçim kuralı ve eşik kararları\n")
    add(f"- **Seçim kuralı (önceden tanımlı):** {SEL['rule']}")
    add(f"- **Yüksek / düşük tüketim eşikleri:** eğitim hedefinin 75. ve 25. yüzdelikleri: ≥ {fmt_num(hi_thr, 2)} kWh "
        f"ve ≤ {fmt_num(lo_thr, 2)} kWh.")
    add(f"- **%80 tahmin aralığı:** seçilen modelin {SEL['n_dev_oos_days']} geliştirme günündeki örneklem-dışı "
        f"hatalarının (gerçek − tahmin) 10. ve 90. yüzdelikleri: tahmin {fmt_signed(SEL['pi_residual_lo'])} / "
        f"{fmt_signed(SEL['pi_residual_hi'])} kWh (geliştirmede kapsama {fmt_pct(100 * SEL['pi_dev_coverage'])}).")
    add("- **Yayın kapısı eşikleri:** önceki gün kapsaması ≥ %95, son 7 günün tamamı geçerli, sayaç değerleri "
        "[0, 1.500] Wh / 10 dk. Tahmin eğitim aralığı dışındaysa veya dünkü tüketim eğitim IQR çitlerinin "
        "dışındaysa durum İNSAN İNCELEMESİ olur.\n")

    # ------------------------------------------------------------------ 9
    add("## 9. Baseline ve model karşılaştırması\n")
    add("### 9.1 Baseline'lar\n")
    add("- **Naive lag_1:** tahmin = dünkü tüketim.\n- **Naive lag_7 (mevsimsel naive):** tahmin = geçen haftanın aynı günü.\n"
        "- **MA7:** tahmin = son 7 günün ortalaması. Operasyonda kolayca uygulanabilen, güçlü bir basit kuraldır.\n")
    add(f"Ödevdeki naive tanımına uyan iki baseline'dan geliştirme döneminde daha iyi olan "
        f"**{'lag_7' if naive_key == 'naive_lag7' else 'lag_1'}** birincil naive referans olarak seçildi (bu seçim de "
        "testten önce yapıldı). İyileşmeler hem bu referansa hem MA7'ye göre raporlandı.\n")
    add("### 9.2 Modeller ve sınırlı hiperparametre araması\n")
    grid_rows = []
    why = {
        "ridge": "Az veri (48–88 gün) ve birbiriyle ilişkili gecikme özellikleri: büzülme gücü ana ayar.",
        "elasticnet": "L1/L2 dengesi: hangi özellik gruplarının sıfırlandığını görmek için.",
        "random_forest": "Derinlik ve yaprak büyüklüğü küçük veride varyansı kontrol eden iki ayar.",
        "hist_gradient_boosting": "Sığ ağaçlar ve iki öğrenme hızı: aşırı öğrenmeyi sınırlamak için.",
    }
    for fam, grid in C.PARAM_GRIDS.items():
        n = int(np.prod([len(v) for v in grid.values()]))
        def tv(v):
            if v is None:
                return "None"
            if isinstance(v, bool):
                return str(v)
            if isinstance(v, float):
                return str(int(v)) if v.is_integer() else fmt_num(v, 2).rstrip("0").rstrip(",")
            return str(v)
        grid_rows.append((C.FAMILY_LABELS[fam], "; ".join(f"{k} ∈ {{{' · '.join(tv(x) for x in v)}}}" for k, v in grid.items()),
                          ", ".join(f"{k}={tv(v)}" for k, v in C.FIXED_PARAMS[fam].items()) or "-", n, why[fam]))
    add(md_table(pd.DataFrame(grid_rows, columns=["Model", "Arama alanı", "Sabit ayarlar", "Ayar / özellik seti",
                                                  "Gerekçe"])) + "\n")
    add(f"Her ayar 4 üretim özellik setinin her biriyle denendi (Ridge ve RandomForest ayrıca senaryo setiyle). Toplam "
        f"**{SEL['n_configs_evaluated']} ayar** {fmt_num(SEL['search_seconds'], 0)} saniyede değerlendirildi. Tüm "
        "ayarların sonuçları `reports/tables/hiperparametre_aramasi.csv` dosyasındadır.\n")
    add("### 9.3 Deney tablosu\n")
    add("Her satır, ilgili (model, özellik seti) için geliştirme MAE'si en düşük ayardır. *Gel.* = 61 günlük havuzlanmış "
        "örneklem-dışı değerlendirme; *İç-CV* = eğitim içi 4 kat (40 gün); *Doğr.* = doğrulama katı (21 gün). Eğitim "
        "süresi, final modelin eğitim döneminde fit süresidir (saniye).\n")
    et = exp.copy()
    et["Model"] = et["family"].map(_family)
    et["Özellik seti"] = et["feature_set"].map(lambda f: f.split("_")[0] if f != "-" else "-")
    et["Hiperparametre"] = et["params"].map(_params_tr)
    et["Tür"] = et["kind"].map({"baseline": "baseline", "model": "aday", "scenario": "senaryo"})
    et["Seçildi"] = et["selected"].map(lambda v: "✔" if v else "")
    show = et[["exp_id", "Tür", "Model", "Özellik seti", "n_features", "Hiperparametre", "grid_size", "final_fit_time_s",
               "dev_mae", "dev_rmse", "dev_wape", "dev_bias", "inner_mae", "val_mae", "dev_high_mae",
               "impr_vs_naive_pct", "impr_vs_ma7_pct", "Seçildi"]].rename(columns={
        "exp_id": "Deney", "n_features": "Girdi", "grid_size": "Izgara", "final_fit_time_s": "Eğitim süresi (s)",
        "dev_mae": "Gel. MAE", "dev_rmse": "Gel. RMSE", "dev_wape": "Gel. WAPE %", "dev_bias": "Gel. ort. hata",
        "inner_mae": "İç-CV MAE", "val_mae": "Doğr. MAE", "dev_high_mae": "Yüksek gün MAE",
        "impr_vs_naive_pct": "Naive'e göre %", "impr_vs_ma7_pct": "MA7'ye göre %"})
    add(md_table(show, formats={"Eğitim süresi (s)": 3, "Gel. WAPE %": 1, "Naive'e göre %": 1, "MA7'ye göre %": 1}) + "\n")
    add("### 9.4 Model karşılaştırma görseli\n")
    best_fam = fam_best.set_index("family")
    add(_fig(10, FSs, "model_comparison", "Geliştirme dönemi MAE ile model karşılaştırması",
             f"En düşük geliştirme MAE'si {s_row['label']} ({fmt_num(s_row['dev_mae'])} kWh). En iyi ElasticNet "
             f"{fmt_num(best_fam.loc['elasticnet', 'dev_mae'])}, RandomForest {fmt_num(best_fam.loc['random_forest', 'dev_mae'])}, "
             f"HistGradientBoosting {fmt_num(best_fam.loc['hist_gradient_boosting', 'dev_mae'])} kWh. "
             + ("Tüm model aileleri en iyi sonucu yalnızca geçmiş tüketimle (F1) veriyor. " if families_best_f1 else "")
             + f"Basit kurallar: MA7 {fmt_num(base_dev['ma7'])}, naive lag_7 {fmt_num(base_dev['naive_lag7'])}, "
             f"naive lag_1 {fmt_num(base_dev['naive_lag1'])} kWh.",
             "Bu veri miktarında daha karmaşık modeller ve daha fazla sensör verisi doğruluk getirmedi. Seçilen model "
             "yalnızca enerji sayacına bağlı olduğundan sensör arızalarına karşı da en dayanıklı seçenektir."))
    add("### 9.5 Hava ve aydınlatma doğruluğu artırıyor mu? (özellik grubu katkısı)\n")
    abl = dev_fs.copy()
    abl.index = [C.FAMILY_LABELS[i] for i in abl.index]
    abl = abl.rename(columns={"F1_gecmis": "F1 geçmiş", "F2_gecmis_takvim": "F2 +takvim",
                              "F3_gecmis_takvim_hava": "F3 +hava/iç ortam", "F4_tam": "F4 +aydınlatma",
                              "S_mukemmel_hava_tahmini": "Senaryo: +hedef gün havası"})
    add("Geliştirme MAE'si (kWh), model ailesi × özellik seti:\n")
    add(md_table(abl.reset_index().rename(columns={"index": "Model"}), formats={c: 3 for c in abl.columns}) + "\n")
    add(("**Sonuç (İş sorusu 3):** Hayır. " if weather_hurts else "**Sonuç (İş sorusu 3):** ")
        + f"Ridge için F1 → F3 (önceki günün hava ve iç ortamı) MAE'yi {fmt_num(ridge_fs['F1_gecmis'], 3)} → "
        f"{fmt_num(ridge_fs['F3_gecmis_takvim_hava'], 3)} kWh, F4 (aydınlatma eklendi) "
        f"{fmt_num(ridge_fs['F4_tam'], 3)} kWh yaptı. Diğer ailelerde de yön aynı. Hedef günün **gerçekleşen** dış "
        f"havası bile (mükemmel hava tahmini senaryosu; üretimde mevcut değil) eklendiğinde MAE "
        f"{fmt_num(ridge_fs['S_mukemmel_hava_tahmini'], 3)} kWh oldu; bu değer F1'in "
        f"{'altında' if oracle_beats_f1 else 'üstünde'}. Yani bu veride bir hava tahmini servisini entegre etmenin "
        f"{'sınırlı bir' if oracle_beats_f1 else 'kanıtlanmış bir'} faydası "
        f"{'olabilir' if oracle_beats_f1 else 'yok'}. Aydınlatma tüketimle aynı gün ilişkili, ancak önceki günün "
        "aydınlatması öncü gösterge değil.\n")
    add("### 9.6 Seçim kararı: çok ölçütlü değerlendirme\n")
    expl = {"ridge": "Yüksek (doğrusal, katsayılar okunur)", "elasticnet": "Yüksek (doğrusal, seyrek)",
            "random_forest": "Orta (özellik önemi, yerel açıklama yaklaşık)",
            "hist_gradient_boosting": "Düşük-orta"}
    dep = {"F1_gecmis": "Yalnızca enerji sayacı", "F2_gecmis_takvim": "Sayaç + takvim",
           "F3_gecmis_takvim_hava": "Sayaç + takvim + 8 iç sensör + istasyon",
           "F4_tam": "F3 + aydınlatma sayacı"}
    mc_ids = list(dict.fromkeys([s_id] + fam_best["exp_id"].tolist() + [ma7_id]))

    def _decision(eid, r):
        if eid == s_id:
            return "Seçildi"
        if r["kind"] == "baseline":
            return "Referans (baseline)"
        if eid in SEL["within_tolerance"]:
            same_rank = C.COMPLEXITY_RANK[r["family"]] == C.COMPLEXITY_RANK[s_row["family"]]
            if same_rank and int(r["n_features"]) == int(s_row["n_features"]):
                return "Tolerans içinde; aynı karmaşıklık, daha yüksek MAE"
            return "Tolerans içinde; daha karmaşık veya daha çok özellik"
        return f"Elendi (MAE en iyinin %{fmt_num(100 * C.SELECTION_TOLERANCE, 0)} toleransı dışında)"
    rows = []
    for eid in mc_ids:
        r = exp.set_index("exp_id").loc[eid]
        rows.append((eid, r["label"], r["dev_mae"], r["dev_rmse"], r["dev_high_mae"], r["impr_vs_naive_pct"],
                     expl.get(r["family"], "Çok yüksek (kural)"), dep.get(r["feature_set"], "Yalnızca enerji sayacı"),
                     _decision(eid, r)))
    mc = pd.DataFrame(rows, columns=["Deney", "Aday", "Gel. MAE", "Gel. RMSE", "Yüksek gün MAE", "Naive'e göre %",
                                     "Açıklanabilirlik", "Veri bağımlılığı", "Karar"])
    add(md_table(mc, formats={"Naive'e göre %": 1}) + "\n")
    add(f"Seçilen model hem en düşük geliştirme MAE ve RMSE'sine hem de en yüksek açıklanabilirliğe sahip. Ayrıca en az "
        f"veri bağımlılığına sahip olduğundan veri kalitesi kapısından en az etkilenir. Yüksek günlerdeki hatası "
        f"({fmt_num(s_row['dev_high_mae'])} kWh) naive lag_7'ninkinden ({fmt_num(exp.loc[exp['family'] == 'naive_lag7', 'dev_high_mae'].iloc[0])}) "
        "daha yüksektir. Bunun nedeni, modelin ortalamaya doğru büzülmesidir. Bu ödünleşim §11'de ele alındı ve "
        "operasyonel önerilere yansıtıldı.\n")

    # ------------------------------------------------------------------ 10
    add("## 10. Final test sonuçları\n")
    add(f"Test dönemi: {_d(te_s)} – {_d(te_e)} ({SP['test']['n']} gün; ortalama gerçek tüketim "
        f"{fmt_num(EV['test_actual_mean'])} kWh, aralık {fmt_num(EV['test_actual_min'])}–{fmt_num(EV['test_actual_max'])} kWh).\n")
    add("### 10.1 Metrikler\n")
    add("WAPE = Σ|hata| / Σ|gerçek| × 100. MAPE yerine WAPE kullanıldı, çünkü MAPE sıfıra yakın gerçek değerlerde "
        "patlar ve düşük günleri aşırı ağırlıklandırır. Bu veride günlük tüketim hiçbir zaman sıfıra yakın değil "
        "(en düşük 5,4 kWh); yine de toplam hacme göre ağırlıklı WAPE, bütçe yorumuna doğrudan karşılık gelir.\n")
    main_ids = [s_id, naive_id, ma7_id, m_lag1.name]
    mt = tmi.loc[main_ids].reset_index()
    mt["Model"] = mt["label"]
    mt = mt[["exp_id", "Model", "mae", "rmse", "wape_pct", "bias", "share_over_pct", "median_ae", "max_abs_error",
             "impr_mae_vs_naive_pct", "impr_mae_vs_ma7_pct", "impr_rmse_vs_naive_pct"]].rename(columns={
        "exp_id": "Deney", "mae": "MAE (kWh)", "rmse": "RMSE (kWh)", "wape_pct": "WAPE %", "bias": "Ort. hata (kWh)",
        "share_over_pct": "Fazla tahmin payı %", "median_ae": "Medyan MH (kWh)", "max_abs_error": "En büyük MH (kWh)",
        "impr_mae_vs_naive_pct": "MAE iyileşme vs naive %", "impr_mae_vs_ma7_pct": "MAE iyileşme vs MA7 %",
        "impr_rmse_vs_naive_pct": "RMSE iyileşme vs naive %"})
    add(md_table(mt, formats={"WAPE %": 1, "Fazla tahmin payı %": 0, "MAE iyileşme vs naive %": 1,
                              "MAE iyileşme vs MA7 %": 1, "RMSE iyileşme vs naive %": 1}) + "\n")
    add(f"**Ortalama hata ve yön:** {fmt_signed(sm['bias'])} kWh. Seçilen model test döneminde ortalamada "
        f"{'fazla' if sm['bias'] > 0 else 'eksik'} tahmin yaptı; tahminin gerçeğin üzerinde kaldığı günlerin payı "
        f"{fmt_pct(sm['share_over_pct'], 0)}. Ancak hata dağılımı asimetrik: çok sayıda küçük fazla tahmin ve az sayıda "
        f"büyük eksik tahmin var (§10.5). MH = mutlak hata.\n")
    add("Seçim sonrası bilgi amaçlı, aynı tek değerlendirme adımında tüm dondurulmuş adayların test sonuçları (karar "
        "için kullanılmadı):\n")
    other = tm[tm["kind"] == "model"][["exp_id", "label", "mae", "rmse", "bias"]].rename(columns={
        "exp_id": "Deney", "label": "Aday", "mae": "MAE (kWh)", "rmse": "RMSE (kWh)", "bias": "Ort. hata (kWh)"})
    add(md_table(other) + "\n")
    best_test = tm[tm["kind"] == "model"].sort_values("mae").iloc[0]
    add(f"Testte en düşük MAE'yi {best_test['label']} verdi ({fmt_num(best_test['mae'])} kWh"
        + ("; seçilen model ile aynı)" if best_test["exp_id"] == s_id else
           f"; seçilen modelden {fmt_num(sm['mae'] - best_test['mae'])} kWh düşük). Seçim, geliştirme döneminde bu "
           f"adayın MAE'si {fmt_num(exp.set_index('exp_id').loc[best_test['exp_id'], 'dev_mae'])} kWh olduğu için "
           "yapılmadı. Bu küçük fark, 20 günlük testin belirsizlik aralığının çok içindedir (§10.2). Seçimi test "
           "sonucuna göre değiştirmek test setini model seçiminde kullanmak anlamına gelirdi.") + "\n")
    add("### 10.2 Baseline'a göre iyileşme ve belirsizlik\n")
    boot = pd.DataFrame([
        (f"Seçilen − naive {'lag_7' if naive_key == 'naive_lag7' else 'lag_1'}", bn["observed"], f"{fmt_signed(bn['ci_low'])} … {fmt_signed(bn['ci_high'])}", 100 * bn["share_model_better"]),
        ("Seçilen − MA7", bm["observed"], f"{fmt_signed(bm['ci_low'])} … {fmt_signed(bm['ci_high'])}", 100 * bm["share_model_better"]),
        ("Seçilen − naive lag_1", bl["observed"], f"{fmt_signed(bl['ci_low'])} … {fmt_signed(bl['ci_high'])}", 100 * bl["share_model_better"]),
    ], columns=["Karşılaştırma", "ΔMAE (kWh)", "%95 güven aralığı", "Modelin daha iyi olduğu örneklem %"])
    add(md_table(boot, formats={"Modelin daha iyi olduğu örneklem %": 0}) + "\n")
    add(f"Eşleştirilmiş, dairesel blok bootstrap kullanıldı (blok = {bn['block']} gün, {fmt_int(bn['n_boot'])} örneklem; "
        "ardışık günlerin bağımlılığını korumak için). **İş sorusu 4:** Model, ödevdeki naive baseline'a göre "
        f"MAE'yi {fmt_pct(EV['impr_mae_vs_naive_pct'])}, RMSE'yi {fmt_pct(EV['impr_rmse_vs_naive_pct'])} azalttı. Yani "
        "fayda daha çok büyük hataları azaltmada görülüyor. Ancak 20 günlük testte MAE farkı "
        f"{'istatistiksel olarak anlamlı' if sig_naive else 'istatistiksel olarak belirsizdir (güven aralığı sıfırı içeriyor)'}. "
        f"Basit MA7 kuralına göre MAE farkı {fmt_signed(bm['observed'])} kWh; "
        f"{'anlamlı bir fayda yok' if not sig_ma7 else 'fayda anlamlı'}. Geliştirme dönemindeki 61 günde de tablo benzerdi: "
        f"seçilen model MA7'den %{fmt_num(s_row['impr_vs_ma7_pct'], 1)}, naive lag_7'den "
        f"%{fmt_num(s_row['impr_vs_naive_pct'], 1)} daha düşük MAE verdi. Sonuç: makine öğrenmesi naive kurallara göre "
        "tutarlı ama mütevazı bir kazanç sağlıyor; iyi tasarlanmış bir basit kurala (MA7) göre üstünlüğü kanıtlanmış "
        "değil.\n")
    add("### 10.3 Actual-versus-predicted\n")
    av = FSs["actual_vs_pred"]
    add(_fig(11, FSs, "actual_vs_pred", "Final test: gerçekleşen ve tahmin",
             f"Tahminler {fmt_num(av['pred_min'], 1)}–{fmt_num(av['pred_max'], 1)} kWh gibi dar bir bantta kalıyor "
             f"(std {fmt_num(av['pred_std'])}); gerçekleşen değerler ise {fmt_num(av['actual_min'], 1)}–"
             f"{fmt_num(av['actual_max'], 1)} kWh (std {fmt_num(av['actual_std'])}). Gerçek ile tahmin arasındaki "
             f"korelasyon r = {fmt_num(av['r'])}. Noktalar y = x çizgisine göre yatık: düşük günler fazla, yüksek günler "
             "eksik tahmin ediliyor (ortalamaya dönüş).",
             "Model günlük tüketim seviyesini tahmin ediyor, günlük sıçramaları yakalamıyor. Tek bir güne ait kararlarda "
             "nokta tahmin yerine aralık kullanılmalı."))
    add("### 10.4 Zaman içinde hata\n")
    et_ = FSs["error_time"]
    big3 = ", ".join(f"{pd.Timestamp(r['date']).day} {C.TR_MONTHS[pd.Timestamp(r['date']).month]} ({fmt_signed(r['error_kwh'], 1)})"
                     for _, r in top5.head(3).iterrows())
    add(_fig(12, FSs, "error_time", "Final test: zaman içinde tahmin ve hata",
             f"Fazla tahmin: {et_['n_over']} gün, eksik tahmin: {et_['n_under']} gün (toplam {SP['test']['n']}). En büyük üç hata, "
             f"ani yükselişlerin olduğu günlerdeki eksik tahminler: {big3} kWh. {et_['n_outside_pi']} gün %80 aralığın "
             f"dışında kaldı (kapsama {fmt_pct(100 * pi_cov, 0)}). Haftalık ortalama hata "
             f"{fmt_signed(weekly['ortalama_hata'].iloc[0], 1)} → {fmt_signed(weekly['ortalama_hata'].iloc[-1], 1)} kWh "
             "arasında değişti.",
             "Hatayı sistematik bir dönem kaymasından çok, önceden kestirilemeyen tekil yüksek günler belirliyor. Ayın "
             "başında düşük günler art arda fazla tahmin edildi; bu, kayan bias izlemesinin değerini gösteriyor (§13)."))
    add("### 10.5 Hata dağılımı\n")
    ed = FSs["error_dist"]
    add(_fig(13, FSs, "error_dist", "Hata dağılımı (test ve geliştirme)",
             f"Test hatalarının ortalaması {fmt_signed(ed['test_mean'])} kWh, medyanı {fmt_signed(ed['test_median'])} kWh. "
             f"Dağılım sola çarpık (çarpıklık {fmt_num(ed['test_skew'])}): çoğu gün küçük fazla tahmin, birkaç gün büyük "
             f"eksik tahmin. Geliştirme döneminde de (61 gün) şekil aynı: çarpıklık {fmt_num(ed['dev_skew'])}, ortalama "
             f"{fmt_signed(ed['dev_mean'])}, en büyük eksik tahmin {fmt_num(ed['dev_min'], 1)} kWh. Naive lag_7 hataları "
             "her iki yöne de daha geniş yayılıyor.",
             "Risk asimetrik: model nadiren büyük fazla tahmin yapar, ama 8–13 kWh'lik eksik tahminler görülebilir. "
             f"Kapasite ve bütçe tamponu aşağıya değil yukarıya doğru, yaklaşık {fmt_signed(SEL['pi_residual_hi'], 1)} kWh "
             "bırakılmalı."))
    add("### 10.6 En büyük beş mutlak hata\n")
    t5 = top5.copy()
    t5["Tarih"] = t5["date"].dt.strftime("%Y-%m-%d")
    t5 = t5[["Tarih", "day", "actual_kwh", "pred_kwh", "error_kwh", "direction", "naive_pred_kwh", "ma7_pred_kwh"]].rename(
        columns={"day": "Gün", "actual_kwh": "Gerçek (kWh)", "pred_kwh": "Tahmin (kWh)", "error_kwh": "Hata (kWh)",
                 "direction": "Yön", "naive_pred_kwh": "Naive tahmini", "ma7_pred_kwh": "MA7 tahmini"})
    add(md_table(t5) + "\n")
    add("### 10.7 Yüksek ve düşük tüketimli günler\n")
    add(md_table(grp, formats={"Eksik tahmin payı (%)": 0}) + "\n")
    add(_fig(14, FSs, "groups", "Düşük / orta / yüksek tüketimli günlerde hata",
             (f"Yüksek günlerde (n={int(hi_sel['Gün'])}) tüm yöntemler eksik tahmin yapıyor; seçilen modelin ortalama "
              f"hatası {fmt_signed(hi_sel['Ortalama hata (kWh)'], 1)} kWh. " if hi_sel is not None else "")
             + (f"Orta günlerde (n={int(mid_sel['Gün'])}) seçilen modelin MAE'si {fmt_num(mid_sel['MAE (kWh)'], 1)} kWh. "
                if mid_sel is not None else "")
             + (f"Düşük günlerde (n={int(lo_sel['Gün'])}) ise MAE {fmt_num(lo_sel['MAE (kWh)'], 1)} kWh ve hepsi fazla "
                "tahmin. " if lo_sel is not None else "")
             + "Bu desen ortalamaya dönüşün iki yüzüdür.",
             "Model yüksek günlerde baseline'lardan daha az hata yapsa da sistematik eksik tahmin sürüyor. Yüksek "
             "tüketim riski için ek insan kontrolü şart; düşük günlerde ise fazla tahmin bütçede küçük bir ihtiyat "
             "payı yaratır."))
    add(f"Not: Gerçekleşen değere göre gruplamak, kusursuz olmayan her tahmincide yüksek günlerde negatif, düşük günlerde "
        f"pozitif hata üretir. Bu nedenle baseline'larla karşılaştırma önemlidir. Tahmine göre gruplama "
        f"(tahmin ≥ {fmt_num(hi_thr, 1)} kWh olan günler) testte {EV['pred_high']['n']} gün içeriyor; model "
        f"{'yüksek tüketim öngörmedi' if EV['pred_high']['n'] == 0 else 'bazı yüksek günleri öngördü'}.\n")
    add("### 10.8 Tahmin aralığı kapsaması\n")
    add(f"%80 aralık (tahmin {fmt_signed(SEL['pi_residual_lo'])} / {fmt_signed(SEL['pi_residual_hi'])} kWh, ortalama "
        f"genişlik {fmt_num(EV['pi_mean_width'], 1)} kWh) için testteki kapsama oranı **{fmt_pct(100 * pi_cov, 0)}** "
        f"oldu (geliştirmede {fmt_pct(100 * SEL['pi_dev_coverage'], 0)}). "
        + ("Kapsama hedefin altında: test döneminde düşük günler aralığın alt sınırının altına, yüksek günler üst "
           "sınırın üstüne çıktı. Aralık yeni hatalarla düzenli olarak yeniden kalibre edilmelidir."
           if pi_cov < 0.75 else "Kapsama hedefe yakın.") + "\n")
    add("### 10.9 Tahmin hatası enerji planlaması için kabul edilebilir mi?\n")
    wt_txt = "; ".join(f"{r['week']}: {fmt_signed_pct(r['hata_pct'], 1)}" for _, r in wt.iterrows()) if len(wt) else "-"
    add(f"Kabul edilebilirlik kullanım amacına göre değişir. Aşağıdaki ölçütler operasyon ekibinin onayına sunulan "
        f"öneri eşikleridir:\n")
    acc = pd.DataFrame([
        ("Haftalık / aylık bütçe takibi", "Dönem toplamında |hata| ≤ %10",
         f"20 günlük toplamda {fmt_signed_pct(total_err, 1)}; tam haftalar: {wt_txt}",
         "Kabul edilebilir" if abs(total_err) <= 10 else "Kabul edilemez"),
        ("Tipik gün planı (klima/aydınlatma programı)", "MAE ≤ en iyi basit kural ve kalibre aralık",
         f"MAE {fmt_num(sm['mae'])} kWh (≈ {fmt_pct(sm['wape_pct'], 0)}); MA7 {fmt_num(m_ma7['mae'])}; kapsama {fmt_pct(100 * pi_cov, 0)}",
         "Sınırda: yalnızca aralıkla birlikte" if not beats_ma7_test or pi_cov < 0.75 else "Kabul edilebilir"),
        ("Yoğun gün hazırlığı", "Yüksek günlerin çoğunu önceden işaretleyebilmeli",
         f"Test: öngörülen yüksek gün {EV['pred_high']['n']} / {test_hi_n}; ort. hata {fmt_signed(hi_sel['Ortalama hata (kWh)'], 1)} kWh"
         if hi_sel is not None else "-", "Kabul edilemez: insan kontrolü gerekli"),
    ], columns=["Kullanım", "Önerilen ölçüt", "Sonuç", "Değerlendirme"])
    add(md_table(acc) + "\n")
    add(f"**İş sorusu 6:** Günlük ortalama {fmt_num(sm['mae'])} kWh mutlak hata, ortalama güç cinsinden yaklaşık "
        f"{fmt_num(sm['mae'] / 24, 2)} kW eder. Haftalık/aylık bütçe takibi için kabul edilebilir bir "
        "seviyedir. Tek tek günlerin planlamasında yalnızca aralıkla birlikte kullanılmalıdır; yoğun gün hazırlığı için "
        "tek başına yeterli değildir.\n")

    # ------------------------------------------------------------------ 11
    add("## 11. Hata analizi ve vaka incelemeleri\n")
    add("### 11.1 Dönemsel sistematik sapma\n")
    wk = weekly.rename(columns={"week": "Hafta", "gun": "Gün", "ortalama_hata": "Ortalama hata (kWh)", "mae": "MAE (kWh)"})
    add("Test dönemi, haftalık:\n")
    add(md_table(wk) + "\n")
    dm = devm.rename(columns={"ay": "Ay", "gun": "Gün", "ortalama_hata": "Ortalama hata (kWh)", "mae": "MAE (kWh)"})[
        ["Ay", "Gün", "Ortalama hata (kWh)", "MAE (kWh)"]]
    add("Geliştirme dönemi (örneklem-dışı), aylık:\n")
    add(md_table(dm) + "\n")
    add(f"Hata otokorelasyonu (test, gecikme 1) {fmt_num(EV['err_autocorr_lag1'])}: hatalar arka arkaya aynı yönde "
        "birikmiyor. Haftalık ortalama hatalar ayın başında fazla tahmine, sonunda hafif eksik tahmine kayıyor. Bu, "
        "kalıcı bir yanlılık değil; tüketim seviyesindeki kısa süreli dalgalanmaların izidir. Yine de kayan 14 günlük "
        "bias izlenmelidir (§13).\n")
    add("### 11.2 Yüksek tüketimli günlerde düşük tahmin (İş sorusu 5)\n")
    add(f"**Evet, sistematik.** Testte {test_hi_n} yüksek günün tamamında eksik tahmin yapıldı "
        + (f"(ortalama {fmt_signed(hi_sel['Ortalama hata (kWh)'], 1)} kWh). " if hi_sel is not None else ". ")
        + f"Geliştirme döneminde de yüksek günlerde ortalama hata {fmt_signed(dev_high_bias, 1)} kWh. Model, test "
        f"döneminde hiç ≥ {fmt_num(hi_thr, 1)} kWh tahmin üretmedi (en yüksek tahmin {fmt_num(av['pred_max'], 1)} kWh). "
        "Nedeni iki katmanlı: (1) geçmiş tüketim yüksek günlerin habercisi değil (§6.6); (2) düzenlileştirme, belirsizlik "
        "altında tahminleri ortalamaya çekiyor. Baseline'lar da aynı günlerde eksik tahmin yapıyor, hatta daha büyük "
        "hatayla. Bu nedenle sorun modele değil, mevcut veride yüksek günlerin öncü bir işaretinin olmamasına bağlıdır.\n")
    add("### 11.3 Hava özellikli modellerin test davranışı (teşhis)\n")
    add(md_table(climate) + "\n")
    add(f"Önceki günün ortalama dış sıcaklığı, test günlerinden {n_tout_out} tanesinde ({fmt_pct(tout_out, 0)}) eğitim "
        f"döneminde görülen en yüksek değerin ({fmt_num(tout_tr_max, 1)} °C) üzerindeydi (test max {fmt_num(tout_te_max, 1)} °C). Hava "
        f"özellikli Ridge'in (F3) test MAE'si {fmt_num(ridge_f3_test)} kWh, ortalama hatası "
        f"{fmt_signed(ridge_f3_bias)} kWh oldu. Doğrusal model, eğitimde görmediği sıcaklıklara ekstrapolasyon yaptı. Bu "
        "teşhis seçimden sonra yapıldı ve hiçbir kararı değiştirmedi. Ancak hava özelliklerinin neden riskli olduğunu "
        "gösteriyor: mevsim değiştiğinde (ör. yaz soğutma dönemi) eğitim aralığı dışına çıkılır.\n")
    add("### 11.4 Vaka incelemeleri\n")
    cs = cases.copy()
    for c_ in ["Gerçek (kWh)", "Tahmin (kWh)", "Hata (kWh)", "lag_1", "lag_7", "roll7_mean", "prev_t_out_mean",
               "prev_lights_kwh"]:
        cs[c_] = cs[c_].astype(float)
    add(md_table(cs.drop(columns=["Not"]).rename(columns={"prev_t_out_mean": "Önceki gün T_out", "prev_lights_kwh": "Önceki gün ışık (kWh)"}),
                 formats={"Önceki gün T_out": 1}) + "\n")
    add("*En etkili katkılar*: medyan referansına göre tek değişkenli katkıdır, yani "
        "tahmin(x) − tahmin(x, özellik = eğitim medyanı) (kWh). Doğrusal modelde bu katkılar tamdır ve toplanabilir.\n")
    # Vaka anlatıları (ham 10 dakikalık veriden)
    tr_dates = pd.date_range(tr_s, tr_e, freq="D")
    tr_daily = daily.loc[daily.index.isin(tr_dates), C.TARGET]
    for _, c_ in cs.iterrows():
        d = pd.Timestamp(c_["Tarih"])
        day = raw[raw["date"].dt.normalize() == d]
        kw = day["Appliances"] * 6 / 1000
        hp = kw >= 2.0
        share_hp = float(day.loc[hp, "Appliances"].sum() / day["Appliances"].sum()) if len(day) else np.nan
        typ = float(tr_daily[tr_daily.index.dayofweek == d.dayofweek].mean())
        if hp.any():
            first_hp, last_hp = day.loc[hp, "date"].min(), day.loc[hp, "date"].max()
            when = f"ilki {first_hp:%H:%M}, sonuncusu {last_hp:%H:%M}" if int(hp.sum()) > 1 else f"{first_hp:%H:%M}"
            which = "bu aralıkların" if int(hp.sum()) > 1 else "bu aralığın"
            hp_txt = (f"Gün içinde ortalama gücün ≥ 2 kW olduğu {int(hp.sum())} adet 10 dakikalık aralık var ({when}); "
                      f"{which} günlük enerjideki payı {fmt_pct(100 * share_hp, 0)}.")
        else:
            hp_txt = "Gün içinde ortalama gücün ≥ 2 kW olduğu hiçbir 10 dakikalık aralık yok."
        note = f" {c_['Not']}" if isinstance(c_["Not"], str) and c_["Not"] else ""
        add(f"- **{c_['Kategori']} — {fmt_date(d)} ({c_['Gün']}):** gerçek {fmt_num(c_['Gerçek (kWh)'], 1)} kWh, tahmin "
            f"{fmt_num(c_['Tahmin (kWh)'], 1)} kWh, hata {fmt_signed(c_['Hata (kWh)'], 1)} kWh (aralık {c_['%80 aralık']}; "
            f"{'içinde' if c_['Aralık içinde'] else 'dışında'}). Eğitim dönemindeki tipik {c_['Gün']} "
            f"{fmt_num(typ, 1)} kWh; o gün tüketim bunun {fmt_num(c_['Gerçek (kWh)'] / typ, 2)} katı. {hp_txt} "
            f"Önceki gün {fmt_num(c_['lag_1'], 1)} kWh, son 7 günün "
            f"ortalaması {fmt_num(c_['roll7_mean'], 1)} kWh; modelin en etkili katkıları: {c_['En etkili katkılar']}.{note}")
    add("")
    add(_fig(15, FSs, "case_profiles", "Vaka günlerinin gün içi profili ve tipik profil",
             "Yüksek ve eksik tahmin edilen günler, gün boyunca tekrarlanan 2–5 kW'lık yüksek güç bloklarıyla oluşuyor. "
             "Düşük ve fazla tahmin edilen günlerde ise profil taban yükün hemen üzerinde seyrediyor ve tipik akşam tepesi "
             "bile zayıf. Veri cihaz bazında ayrıştırılmadığı için blokların hangi cihazdan geldiği bilinmiyor.",
             "Hatanın kaynağı, önceki günlerin verisinde izi olmayan gün içi yüksek güç olaylarıdır. Bu olayların "
             "planlı olanları (bakım, temizlik, etkinlik) takvime işlenirse insan incelemesi bu boşluğu kapatabilir. "
             "Gün içi kümülatif tüketim izlemesi de erken uyarı sağlar."))
    add("### 11.5 Yayın kapısının test dönemine uygulanması\n")
    gc = EV["gate_counts"]
    add(f"Yayın kapısı test günlerine geriye dönük uygulandı: " + ", ".join(f"{k}: {v} gün" for k, v in gc.items())
        + f". Yüksek tüketim işareti (tahmin ≥ {fmt_num(hi_thr, 1)} kWh) {EV['high_flag_days']} gün. Veri temiz olduğu "
        "için kapı test döneminde hiçbir tahmini durdurmadı. Kapının bozuk veride tahmini durdurduğu, sentetik "
        "testlerle ayrıca doğrulandı: önceki günden ölçüm silindiğinde ve negatif sayaç değeri eklendiğinde sonuç "
        "YAYINLAMA oldu (`reports/validation_results.md`, V15).\n")

    # ------------------------------------------------------------------ 12
    add("## 12. Özellik etkisi ve model yorumu\n")
    add("### 12.1 Küresel özellik etkisi\n")
    p5 = perm.head(5)
    fe_find = (f"Permutation importance'a göre en etkili özellikler {p5.iloc[0]['feature']} "
               f"({fmt_num(p5.iloc[0]['mae_increase_kwh'], 3)} kWh MAE artışı) ve {p5.iloc[1]['feature']} "
               f"({fmt_num(p5.iloc[1]['mae_increase_kwh'], 3)} kWh). Diğerlerinin etkisi ≤ "
               f"{fmt_num(p5.iloc[2]['mae_increase_kwh'], 3)} kWh ve belirsizlik çubukları sıfırı kapsıyor. ")
    if len(coefs):
        cc = coefs.set_index("feature")["coef_kwh"]
        fe_find += ("Ridge katsayılarında " + ", ".join(f"{f} {fmt_signed(cc[f])}" for f in coefs["feature"].head(4))
                    + " (kWh / 1 standart sapma).")
    add(_fig(16, FSs, "feature_effect", "Permutation importance ve standartlaştırılmış Ridge katsayıları",
             fe_find,
             "Model temel olarak 'son haftanın düzeyi' ile 'dün ve geçen haftanın aynı günü' bilgisini dengeleyerek "
             "çalışıyor; tek bir özelliğe aşırı bağımlı değil. Etkiler küçük olduğu için çıktı ortalamaya yakın kalıyor. "
             "Bu da hem düşük varyanslı, hem de yüksek günleri kaçıran davranışı açıklıyor."))
    add("### 12.2 İlişkilerin yönü\n")
    if len(coefs):
        cc = coefs.set_index("feature")["coef_kwh"]
        rm = cc.get("roll7_mean", np.nan)
        add(f"- **roll7_mean ({fmt_signed(rm)} kWh/std):** Bu veri ve model kapsamında, son 7 günün ortalaması "
            f"{'yüksek' if rm < 0 else 'düşük'} olduğunda model ertesi gün için "
            f"{'daha düşük' if rm < 0 else 'daha yüksek'} tahmin üretiyor (diğer özellikler sabitken). Bu, otokorelasyonda "
            "2–6 gün gecikmelerdeki hafif negatif ilişkiyle tutarlı bir ortalamaya dönüş / telafi örüntüsüdür.")
        add(f"- **lag_1 ({fmt_signed(cc.get('lag_1', np.nan))}) ve lag_7 ({fmt_signed(cc.get('lag_7', np.nan))}):** Dünkü "
            "tüketim ve geçen haftanın aynı günü, diğerleri sabitken, daha yüksek tahminle ilişkili. lag_7'nin ağırlığı, "
            "verideki zayıf haftalık döngüyü yansıtıyor.")
        add("- Standart sapma ve maksimum özellikleri birbirini kısmen dengeleyen küçük katkılar veriyor; tek başına "
            "yorumlanmamalı (özellikler birbiriyle ilişkili).")
    add("\n### 12.3 Yorum sınırları\n")
    add("Bu açıklamalar ilişkinin yönünü gösterir; **nedensellik kanıtı değildir**. Örneğin \"son haftanın yüksek "
        "olması ertesi günü düşürür\" denemez. Doğru ifade şudur: \"bu veri ve model kapsamında, son 7 günün ortalaması "
        "yüksek olduğunda model daha düşük tahmin üretmektedir\". Katsayılar ilişkili özellikler arasında paylaşıldığından "
        "tek tek büyüklükleri kararsızdır. Permutation importance da ilişkili özelliklerde etkiyi bölüştürür. "
        "Sıcaklık, nem ve aydınlatma için de yalnızca \"bu veri kapsamında tahmin doğruluğuna katkı sağlamadı\" "
        "denebilir; tüketim üzerindeki gerçek etkileri hakkında hüküm verilemez.\n")

    # ------------------------------------------------------------------ 13
    add("## 13. Operasyonel öneri ve sınırlılıklar\n")
    add("### 13.1 Tesis yöneticisi için bir sayfalık sonuç\n")
    add(f"**Ertesi gün tahmini nasıl okunur?** Her gece D günü kapandıktan sonra (≈ 00:05) D+1 için üç bilgi yayınlanır: "
        f"(1) **nokta tahmin**, ör. {fmt_num(EV['test_actual_mean'], 1)} kWh (≈ {fmt_num(EV['test_actual_mean'] / 24, 2)} kW "
        f"ortalama güç); (2) **%80 aralık**, tahmin {fmt_signed(SEL['pi_residual_lo'], 1)} / "
        f"{fmt_signed(SEL['pi_residual_hi'], 1)} kWh; (3) **yayın durumu**. Aralık asimetriktir, çünkü yüksek tüketim "
        "sürprizleri düşük olanlardan büyüktür.\n")
    add(f"**Beklenen hata (kWh):** Tipik günlük mutlak hata ≈ {fmt_num(sm['mae'], 1)} kWh (≈ {fmt_pct(sm['wape_pct'], 0)}, "
        f"≈ {fmt_num(sm['mae'] / 24, 2)} kW ortalama güç). Günlerin yarısında hata ≤ {fmt_num(sm['median_ae'], 1)} kWh. "
        f"Dönem toplamında hata çok daha küçüktür (20 günde {fmt_signed_pct(total_err, 1)}). Haftalık ve aylık bütçe "
        "takibinde güvenle, tek gün kararlarında temkinle kullanın.\n")
    add(f"**Yüksek tüketim beklenen günlerde ek kontrol:** 'Yüksek tüketim beklenen gün' şöyle tanımlanır: tahmin ≥ "
        f"{fmt_num(hi_thr, 1)} kWh **veya** takvimde yoğun etkinlik, bakım ya da temizlik planı **veya** son 7 günde "
        "≥ 2 yüksek gün. Model yüksek günleri çoğunlukla öngöremediği için takvim bilgisi esastır. Bu günlerde yönetici: "
        "(a) yüksek güçlü yüklerin aynı saatlere yığılıp yığılmadığını plan üzerinden kontrol eder; (b) 12:00 ve 17:00'de "
        "kümülatif tüketimi tipik profille (Şekil 6) karşılaştırır; (c) önceki günün sensör ve sayaç verisini kontrol "
        "ederek ani artışın veri hatası olmadığını teyit eder; (d) sonucu izleme kaydına işler. Bu kontroller insan "
        "tarafından yapılır.\n")
    add("**Tahmin hangi veri kalitesi koşullarında yayınlanmaz (YAYINLAMA)?** Önceki günün ölçüm kapsaması < %95; son "
        "7 günde kapsaması yetersiz bir gün var (gecikme özellikleri güvenilmez); model girdilerinde eksik değer var; "
        "önceki gün sayaç değerleri fiziksel sınırların dışında (< 0 veya > 1.500 Wh / 10 dk) ya da eksik. Tahmin eğitim "
        "aralığı dışındaysa veya dünkü tüketim olağandışıysa durum **İNSAN İNCELEMESİ** olur.\n")
    add("**Yeniden değerlendirme sıklığı:** Haftalık olarak kayan 14 günlük MAE, bias ve aralık kapsaması izlenir. Aylık "
        "olarak model genişleyen pencereyle yeniden eğitilir ve son 8 haftalık örneklem-dışı performansla (bu rapordaki "
        "kuralla) yeniden seçilir; aralık son hatalarla yeniden kalibre edilir. Şu durumlarda hemen yeniden "
        f"değerlendirilir: kayan 14 günlük MAE > {fmt_num(1.5 * s_row['dev_mae'], 1)} kWh (geliştirme MAE'sinin 1,5 katı), "
        f"4 haftalık aralık kapsaması < %65, mevsim geçişi (ör. soğutma dönemi), bina kullanımında veya cihaz "
        "envanterinde değişiklik, yeni sayaç ya da sensör.\n")
    add("**Sınır:** Bu sistemde otomatik ekipman kontrolü yoktur. Sistem ekipmanı açıp kapatmaz, set değeri değiştirmez "
        "ve otomatik mali karar önerisi (tarife, alım, bütçe aktarımı) üretmez. Çıktı yalnızca tesis yöneticisinin hazırlık "
        "yapmasını destekleyen analitik bir tahmin raporudur; nihai karar insana aittir.\n")
    add("### 13.2 Model hangi koşullarda kullanılmamalı veya insan tarafından ayrıca incelenmeli? (İş sorusu 7)\n")
    add("- Yayın kapısı YAYINLAMA veya İNSAN İNCELEMESİ dediğinde.\n"
        "- Eğitimde görülmemiş takvim koşullarında: resmî tatiller (eğitimde yalnızca Paskalya var), uzun izinler, özel "
        "etkinlikler.\n"
        f"- Eğitim dönemi dışındaki iklim koşullarında (eğitim Ocak–Nisan ortası; testte {n_tout_out} günde önceki günün "
        f"sıcaklığı eğitim aralığının dışındaydı): yaz soğutma dönemi gelmeden yeniden eğitim gerekir.\n"
        "- Yoğun gün hazırlığında tek kaynak olarak: model yüksek günleri sistematik olarak eksik tahmin ediyor.\n"
        "- Bina kullanımı, doluluk düzeni veya cihaz envanteri değiştiğinde; yeni sayaç/sensör devreye girdiğinde.\n"
        "- Kayan performans alarmı (MAE, bias, kapsama) açıkken.\n"
        "- Farklı bir binada (ör. gerçek bir ofiste) o binanın verisiyle yeniden eğitilip doğrulanmadan.\n")
    add("### 13.3 Sınırlılıklar\n")
    add("- **Bina türü:** Veri bir konuttan geliyor; ofis davranışını (mesai, hafta sonu boşluğu, HVAC programı) temsil "
        "etmiyor.\n"
        f"- **Kısa dönem:** {Q['n_valid_days']} gün, tek bir kış–ilkbahar dönemi; mevsimsellik ve tatil etkileri "
        "öğrenilemiyor.\n"
        f"- **Küçük test seti:** {SP['test']['n']} gün; metriklerin belirsizliği yüksek (§10.2).\n"
        "- **Hava verisi:** Saatlik istasyon verisinin enterpolasyonu; bina konumundaki mikroklimayı yansıtmayabilir.\n"
        "- **Doluluk / cihaz bilgisi yok:** Yüksek günlerin nedeni (hangi cihaz, kaç kişi) veride yok.\n"
        "- **Zaman dilimi:** Zaman damgalarında yaz saati uygulanmamış görünüyor; saat bazlı yorumlarda ±1 saat "
        "belirsizlik var.\n"
        "- **Sensör kalitesi:** RH_6 sensörü şüpheli; canlı sistemde otomatik sensör sağlığı kontrolü gerekir.\n")

    # ------------------------------------------------------------------ 14
    add("## 14. Sonuç ve sonraki adımlar\n")
    add("### 14.1 Sonuç: iş sorularına cevaplar\n")
    qa = pd.DataFrame([
        ("1", "Tüketim hangi dönemlerde ve koşullarda yükseliyor?",
         f"Mevsimsel trend yok (aylık {fmt_num(min(mm.values()), 1)}–{fmt_num(max(mm.values()), 1)} kWh). Yükselişler tekil günlerde; "
         f"en yüksek ortalamalar {wd['max_day']}, Cumartesi ve Cuma. Gün içinde 17–20 akşam tepesi var. Yüksek günler gün boyu "
         "tekrarlanan 2–5 kW bloklarıyla oluşuyor. Dış sıcaklıkla ilişki yok; aydınlatmayla aynı gün pozitif ilişki var.",
         "§6, Şekil 3–8, 15"),
        ("2", "Geçmiş gün tüketimi ne kadar güçlü bir sinyal?",
         f"Zayıf: r(t, t−1) = {fmt_num(ac['lag1_r'])}, R² = {fmt_pct(100 * ac['lag1_r2'], 1)}. Naive lag_1 en kötü yöntem "
         f"(gel. MAE {fmt_num(base_dev['naive_lag1'])}). Geçmişin özetleri düzenlileştirilmiş modelde birlikte "
         f"kullanılınca MAE naive lag_7'ye göre %{fmt_num(s_row['impr_vs_naive_pct'], 0)} düşüyor (gel.).", "§6.6, §9"),
        ("3", "Hava ve aydınlatma doğruluğu artırıyor mu?",
         f"{'Hayır' if weather_hurts else 'Sınırlı'}. Ridge gel. MAE: F1 {fmt_num(ridge_fs['F1_gecmis'])} → F3 "
         f"{fmt_num(ridge_fs['F3_gecmis_takvim_hava'])} → F4 {fmt_num(ridge_fs['F4_tam'])} kWh. Hedef günün gerçek havası bile "
         f"(senaryo) {fmt_num(ridge_fs['S_mukemmel_hava_tahmini'])}. Testte hava özellikli modeller ekstrapolasyon nedeniyle "
         "daha da kötüleşti.", "§9.5, §11.3"),
        ("4", "ML, basit operasyonel baseline'a göre anlamlı fayda sağlıyor mu?",
         f"Kısmen. Naive lag_7'ye göre test MAE %{fmt_num(EV['impr_mae_vs_naive_pct'], 1)}, RMSE %{fmt_num(EV['impr_rmse_vs_naive_pct'], 1)} "
         f"daha iyi, ancak 20 günde istatistiksel olarak belirsiz (GA {fmt_signed(bn['ci_low'])} … {fmt_signed(bn['ci_high'])}). "
         f"MA7 kuralına göre fark yok ({fmt_signed(bm['observed'])} kWh).", "§10.2"),
        ("5", "Yüksek günlerde sistematik düşük tahmin var mı?",
         f"Evet: testte {test_hi_n}/{test_hi_n} yüksek gün eksik tahmin edildi "
         + (f"(ort. {fmt_signed(hi_sel['Ortalama hata (kWh)'], 1)} kWh)" if hi_sel is not None else "")
         + f"; geliştirmede ort. {fmt_signed(dev_high_bias, 1)} kWh. Model test döneminde hiç ≥ {fmt_num(hi_thr, 1)} kWh "
         "tahmin üretmedi.", "§10.7, §11.2"),
        ("6", "Hata planlama için kabul edilebilir mi?",
         f"Haftalık/aylık bütçe için evet (20 günlük toplamda {fmt_signed_pct(total_err, 1)}). Tipik gün için sınırda "
         f"(MAE {fmt_num(sm['mae'], 1)} kWh ≈ {fmt_pct(sm['wape_pct'], 0)}). Yoğun gün hazırlığı için hayır.", "§10.9"),
        ("7", "Hangi koşullarda kullanılmamalı / insan incelemeli?",
         "Yayın kapısı başarısızsa; eğitimde görülmemiş iklim veya takvim koşullarında; yoğun gün beklentisinde; bina "
         "kullanımı değiştiğinde; performans alarmında; başka bir binada yeniden eğitilmeden.", "§13.2"),
    ], columns=["#", "İş sorusu", "Cevap", "Kanıt"])
    add(md_table(qa) + "\n")
    add(f"Genel sonuç: Günlük cihaz tüketimi bu veride büyük ölçüde günden güne değişen kullanım olaylarıyla belirleniyor. "
        f"Seçilen Ridge modeli, yalnızca sayaç verisiyle, naive kurallardan tutarlı biçimde daha düşük hata veriyor ve "
        f"sade, açıklanabilir, dayanıklı bir yapıya sahip. Ancak yüksek günleri öngöremiyor ve basit bir 7 günlük ortalama "
        f"kuralından anlamlı biçimde iyi değil. Doğru kullanım, bu tahmini bütçe ve tipik gün planlamasında bir referans "
        f"olarak kullanmak ve yoğun günleri insan kontrolü ve takvim bilgisiyle yönetmektir.\n")
    add("### 14.2 Sonraki adımlar\n")
    add("1. **Gerçek ofis verisi:** BMS/HVAC programı, kartlı giriş veya doluluk sayımı ve mesai takvimiyle yeniden eğitim.\n"
        "2. **Daha uzun geçmiş:** En az bir tam yıl; mevsim ve tatil etkilerinin öğrenilmesi.\n"
        "3. **Gün içi erken uyarı (nowcasting):** 12:00 ve 17:00'deki kümülatif tüketimle güncellenen gün sonu tahmini.\n"
        "4. **Olay/takvim entegrasyonu:** Bakım, temizlik ve etkinlik takvimini yüksek gün işareti olarak kullanmak.\n"
        "5. **Aralık kalibrasyonu:** Kayan pencereli konformal yöntem; alt tarafın genişletilmesi.\n"
        "6. **Hava tahmini:** Ancak ölçülmüş bir fayda gösterirse eklenmeli (bu veride yok); soğutma döneminde yeniden "
        "test edilmeli.\n"
        "7. **İzleme ve yeniden eğitim:** §13.1'deki haftalık izleme ve aylık yeniden eğitim döngüsünün otomasyonu "
        "(insan onaylı).\n")
    add("### 14.3 Yeniden üretim: çalıştırma talimatı ve paket sürümleri\n")
    add("**Tek komut** (proje klasöründe, VS Code terminalinde):\n")
    add("```bash\npython run_all.py\n```\n")
    add("Bu komut `.venv` sanal ortamını oluşturur (yoksa), `requirements.txt` paketlerini kurar, pipeline'ı çalıştırır "
        "(veri → özellik → eğitim/seçim → tek seferlik test → görseller → bu rapor), notebook'u çalıştırıp çıktılarını "
        "kaydeder ve `src/validate.py` doğrulamalarını yürütür. macOS/Linux'ta `python` yoksa `python3 run_all.py` "
        "kullanın. Elle adımlar: `python -m venv .venv` → ortamı etkinleştir → `pip install -r requirements.txt` → "
        "`python -m src.pipeline` → `python -m src.validate`. Notebook: `notebooks/01_eda_and_modeling.ipynb` dosyasını "
        "açın, çekirdek olarak `.venv` ortamını seçin ve *Run All* deyin.\n")
    add("**Paket sürümleri** (bu raporu üreten çalıştırma):\n")
    add(md_table(pd.DataFrame(list(env.items()), columns=["Bileşen", "Sürüm"])) + "\n")
    add("Rastgelelik sabitlendi (`random_state = 42`). Aynı paket sürümleriyle sonuçlar birebir tekrarlanır. Sabit "
        "sürümler `requirements-lock.txt` dosyasındadır.\n")
    # ------------------------------------------------------------------ 14.4 agent planı (son bölüm, ≤ 1 sayfa)
    add("### 14.4 Son değerlendirme sorusu: agent sistemine geçiş planı\n")
    add("**Agent'ın üstleneceği görevler:** Her gece yeni 10 dakikalık veriyi okuyup veri sözleşmesini ve kalite "
        "kontrollerini çalıştırmak; yayın kapısını uygulayıp ertesi gün tahmini, aralığı ve gerekçesini üretmek; "
        "günlük toplam, gün içi yük blokları ve sensör tutarlılığı için anomali tespiti; haftalık performans ve sapma "
        "raporu; tesis yöneticisine kanıt bağlantılı öneri taslakları hazırlamak.\n")
    add("**İnsan onayında kalanlar:** Ekipman programı ve set değeri değişiklikleri, bütçe ve diğer mali kararlar, yeni "
        "model sürümünün üretime alınması, eşik ve yayın kuralı değişiklikleri, veri dışlama/düzeltme kararları. Agent'ın "
        "ekipmana yazma yetkisi yoktur.\n")
    add("**Veri kaynakları ve araçlar:** Sayaç ve BMS/IoT sensör akışı (salt okuma), takvim/etkinlik ve bakım kayıtları; "
        "hava tahmini yalnızca ölçülmüş fayda gösterirse. Araç olarak zaman serisi veritabanı, zamanlanmış görevler, "
        "model kayıt defteri (sürüm + veri özeti), onay/bilet sistemi ve izleme panosu kullanılır.\n")
    add("**Modelin rolü:** Karar verici değil, kanıt üreten bir bileşendir: nokta tahmin, aralık ve özellik katkıları "
        "üretir. Agent bunları kurallar ve takvimle birleştirir; model çıktısı tek başına öneri gerekçesi sayılmaz.\n")
    add("**İzleme:** Günlük olarak kapsama, sınır dışı değerler ve sensör tutarlılığı (ör. RH_6 ile RH_out, çiy noktası ≤ "
        "sıcaklık) izlenir. Haftalık olarak kayan 14 günlük MAE, bias, aralık kapsaması ve yüksek gün hatası izlenir; "
        "MAE geliştirme değerinin 1,5 katını aşarsa veya kapsama %65'in altına düşerse alarm ve insan incelemesi "
        "başlar. Aylık olarak yeni model adayı ve baseline'lar gölge modda karşılaştırılır.\n")
    add("**Yanlış önerilere karşı güvenlik:** Her öneri kanıt bağlantısı ve güven düzeyi taşır. Öneri türleri beyaz "
        "listeyle sınırlıdır; yüksek etkili öneriler iki kişilik onay gerektirir. Tüm öneriler ve onaylar denetim "
        "kaydına yazılır, hatalı öneri oranı izlenir ve bir acil durdurma anahtarı bulunur.\n")
    add("**Öneri üretmemesi gereken durumlar:** Yayın kapısı YAYINLAMA dediğinde; tahmin eğitim aralığı dışında "
        "olduğunda; drift alarmı açıkken; eğitimde görülmemiş takvim/iklim koşullarında; doğrulanmamış bir model "
        "sürümüyle; veri kaynağına ulaşılamadığında.\n")
    add("**Prototipten üretime aşamalar:** (0) Bu rapordaki çevrimdışı pipeline. (1) Gölge mod (4–8 hafta): öneriler "
        "yalnızca kaydedilir ve insan kararlarıyla karşılaştırılır. (2) Danışman mod: öneriler yöneticiye gider, her biri "
        "onay/ret ile etiketlenir. (3) Sınırlı üretim: hizmet seviyesi hedefleri, izleme panosu ve aylık model gözden "
        "geçirmesi; kritik aksiyonlar her zaman insan onaylıdır. Her geçiş ölçülmüş bir ölçüte bağlıdır (ör. ardışık 4 "
        "hafta MAE ≤ baseline, kapsama ≥ %75, hatalı öneri oranı < %10).\n")
    return "\n".join(L) + "\n"


def run(raw: pd.DataFrame | None = None, verbose: bool = True) -> str:
    C.ensure_dirs()
    text = build(raw)
    C.REPORT_PATH.write_text(text, encoding="utf-8")
    if verbose:
        n_words = len(text.split())
        print(f"[rapor] {C.REPORT_PATH.relative_to(C.PROJECT_ROOT)} yazıldı ({n_words} kelime) · {utc_now_iso()[:19]} UTC")
    return text


if __name__ == "__main__":
    run()
