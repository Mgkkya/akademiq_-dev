"""Final test değerlendirmesi (tek sefer), hata analizi, vaka incelemeleri ve yayın kapısı.

Bu modül test satırlarını yükleyen TEK modüldür ve yalnızca model seçimi tamamlanıp
`artifacts/selection.json` yazıldıktan sonra çalışır. Test sonuçları hiçbir seçime geri
beslenmez: modeller eğitim döneminde fit edilip dondurulmuştur (joblib) ve burada yalnızca
`predict` çağrılır.
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .train import BASELINES, _rows_between, build_from_raw, get_development_data
from .utils import (fmt_num, fmt_signed, improvement_pct, load_json, regression_metrics, save_json, sha256_file,
                    utc_now_iso)


class SelectionNotFinalError(RuntimeError):
    """Model seçimi tamamlanmadan test değerlendirmesi istenirse."""


def _load_selection() -> tuple[dict, dict, pd.DataFrame]:
    if not C.SELECTION_JSON_PATH.exists():
        raise SelectionNotFinalError("Model seçimi yapılmamış: önce `python -m src.train` çalıştırılmalı.")
    sel = load_json(C.SELECTION_JSON_PATH)
    exp_path = C.TABLES_DIR / "deney_tablosu.csv"
    if sha256_file(exp_path) != sel["experiments_sha256"]:
        raise SelectionNotFinalError("Deney tablosu seçimden sonra değişmiş; seçim yeniden yapılmalı.")
    split = load_json(C.SPLIT_JSON_PATH)
    for part in ("train", "val", "test"):
        for k in ("start", "end"):
            split[part][k] = pd.Timestamp(split[part][k])
    return sel, split, pd.read_csv(exp_path)


# ---------------------------------------------------------------------------
# İstatistiksel yardımcılar
# ---------------------------------------------------------------------------
def block_bootstrap_mae_diff(abs_err_a: np.ndarray, abs_err_b: np.ndarray, n_boot: int = C.N_BOOTSTRAP,
                             block: int = C.BOOTSTRAP_BLOCK, seed: int = C.RANDOM_STATE) -> dict:
    """Eşleştirilmiş dairesel blok bootstrap: MAE(a) - MAE(b) için %95 aralık."""
    a, b = np.asarray(abs_err_a, float), np.asarray(abs_err_b, float)
    n = len(a)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n] % n
    diffs = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    return {"observed": float(a.mean() - b.mean()), "ci_low": float(np.quantile(diffs, 0.025)),
            "ci_high": float(np.quantile(diffs, 0.975)), "share_model_better": float(np.mean(diffs < 0)),
            "n_boot": n_boot, "block": block}


def local_attribution(model, x_row: pd.DataFrame, columns: list[str], train: pd.DataFrame) -> list[tuple[str, float]]:
    """Medyan referansına göre tek değişkenli katkı: tahmin(x) - tahmin(x, özellik=medyan_eğitim).

    Kategorik haftanın günü için referans, 7 günün ortalama tahminidir. Doğrusal modelde
    katkılar tam ve toplanabilirdir; ağaç modellerinde yaklaşıktır.
    """
    base = float(model.predict(x_row[columns])[0])
    out = []
    for c in columns:
        if c == "day_of_week":
            preds = []
            for d in range(7):
                xx = x_row.copy()
                xx[c] = d
                preds.append(float(model.predict(xx[columns])[0]))
            ref = float(np.mean(preds))
        else:
            xx = x_row.copy()
            xx[c] = float(train[c].median())
            ref = float(model.predict(xx[columns])[0])
        out.append((c, base - ref))
    return sorted(out, key=lambda t: -abs(t[1]))


def publication_gate(row: pd.Series, columns: list[str], raw_prev_day: pd.DataFrame, yhat: float,
                     sel: dict) -> tuple[str, list[str]]:
    """Tahminin yayınlanıp yayınlanmayacağını belirler (YAYINLA / İNSAN İNCELEMESİ / YAYINLAMA)."""
    reasons_block, reasons_review = [], []
    if not bool(row.get("prev_day_valid", False)) or not (row.get("prev_day_coverage", 0) >= C.GATE["min_coverage_prev_day"]):
        reasons_block.append(f"önceki gün ölçüm kapsaması %{100 * float(row.get('prev_day_coverage', 0) or 0):.0f} (< %95)")
    if not (row.get("lookback7_valid_days", 0) >= C.GATE["lookback_days"]):
        reasons_block.append("son 7 günde kapsaması yetersiz gün var (gecikme özellikleri güvenilmez)")
    feat_cols = [c for c in columns if c in row.index]
    if pd.isna(row[feat_cols]).any():
        reasons_block.append("model girdilerinde eksik değer")
    a = raw_prev_day["Appliances"] if len(raw_prev_day) else pd.Series(dtype=float)
    if len(a) and (a.isna().any() or (a < 0).any() or (a > C.PLAUSIBILITY["Appliances_hard_max_wh"]).any()):
        reasons_block.append("önceki gün sayaç değerlerinde fiziksel olarak şüpheli kayıt")
    if reasons_block:
        return "YAYINLAMA", reasons_block
    if not (sel["train_target_min"] <= yhat <= sel["train_target_max"]):
        reasons_review.append("tahmin eğitim döneminde görülen aralığın dışında")
    iqr = sel["train_target_q3"] - sel["train_target_q1"]
    lag1 = row.get("lag_1", np.nan)
    if pd.notna(lag1) and (lag1 > sel["train_target_q3"] + 1.5 * iqr or lag1 < sel["train_target_q1"] - 1.5 * iqr):
        reasons_review.append("dünkü tüketim olağandışı (eğitim IQR sınırı dışında)")
    if reasons_review:
        return "İNSAN İNCELEMESİ", reasons_review
    return "YAYINLA", []


# ---------------------------------------------------------------------------
# Ana akış
# ---------------------------------------------------------------------------
def run(ft: pd.DataFrame | None = None, raw: pd.DataFrame | None = None, save: bool = True,
        verbose: bool = True) -> dict:
    sel, split, exp = _load_selection()
    if ft is None or raw is None:
        from .data_loader import load_raw
        raw = load_raw() if raw is None else raw
        ft = build_from_raw() if ft is None else ft
    train, val = get_development_data(ft, split)
    test = _rows_between(ft, split["test"]["start"], split["test"]["end"])  # test burada ilk kez yüklenir
    assert len(test) == split["test"]["n"] and test.index.min() > val.index.max()
    y = test[C.TARGET].to_numpy(dtype=float)

    # Dondurulmuş modellerle tek seferlik tahmin
    try:
        bundles = {k: joblib.load(C.PROJECT_ROOT / v) for k, v in sel["model_files"].items()}
    except Exception as exc:  # modeller başka bir scikit-learn sürümüyle kaydedilmişse
        raise SelectionNotFinalError(
            f"Dondurulmuş modeller bu ortamda açılamadı ({type(exc).__name__}). Modeller farklı bir scikit-learn "
            "sürümüyle kaydedilmiş olabilir; `python -m src.pipeline` ile seçim ve modeller yeniden üretilmeli.") from exc
    preds = {k: np.asarray(b["model"].predict(test[b["columns"]]), dtype=float) for k, b in bundles.items()}
    id_of = {r["family"]: r["exp_id"] for _, r in exp[exp["kind"] == "baseline"].iterrows()}
    s_id = sel["selected_exp_id"]
    naive_id, ma7_id = id_of[sel["naive_primary"]], id_of["ma7"]

    rows = []
    for _, r in exp[exp["kind"] != "scenario"].iterrows():
        m = regression_metrics(y, preds[r["exp_id"]])
        rows.append({"exp_id": r["exp_id"], "kind": r["kind"], "family": r["family"],
                     "feature_set": r["feature_set"], "label": r["label"], **m,
                     "impr_mae_vs_naive_pct": improvement_pct(m["mae"], regression_metrics(y, preds[naive_id])["mae"]),
                     "impr_mae_vs_ma7_pct": improvement_pct(m["mae"], regression_metrics(y, preds[ma7_id])["mae"]),
                     "impr_rmse_vs_naive_pct": improvement_pct(m["rmse"], regression_metrics(y, preds[naive_id])["rmse"]),
                     "selected": r["exp_id"] == s_id})
    metrics = pd.DataFrame(rows)

    # Seçilen modelin ayrıntılı analizi
    yhat = preds[s_id]
    err = yhat - y
    lo, hi = yhat + sel["pi_residual_lo"], yhat + sel["pi_residual_hi"]
    pred_df = pd.DataFrame({
        "date": test.index, "day": [C.TR_DAYS[d] for d in test.index.dayofweek],
        "holiday": test["holiday_name"].fillna("").astype(str).to_numpy(),
        "actual_kwh": y, "pred_kwh": yhat, "pi_low_kwh": lo, "pi_high_kwh": hi,
        "error_kwh": err, "abs_error_kwh": np.abs(err),
        "naive_pred_kwh": preds[naive_id], "ma7_pred_kwh": preds[ma7_id],
        "naive_lag1_pred_kwh": preds[id_of["naive_lag1"]],
    })
    pred_df["direction"] = np.where(err > 0, "fazla tahmin", "eksik tahmin")
    top5 = pred_df.sort_values("abs_error_kwh", ascending=False).head(5).reset_index(drop=True)

    hthr, lthr = sel["high_threshold_kwh"], sel["low_threshold_kwh"]
    group = np.where(y >= hthr, "Yüksek", np.where(y <= lthr, "Düşük", "Orta"))
    grp_rows = []
    for g in ["Düşük", "Orta", "Yüksek"]:
        m = group == g
        for name, p in [("Seçilen model", yhat), ("Naive (" + sel["naive_primary"] + ")", preds[naive_id]),
                        ("MA7", preds[ma7_id])]:
            if m.sum() == 0:
                continue
            e = p[m] - y[m]
            grp_rows.append({"Grup": g, "Model": name, "Gün": int(m.sum()), "MAE (kWh)": float(np.mean(np.abs(e))),
                             "Ortalama hata (kWh)": float(np.mean(e)),
                             "Eksik tahmin payı (%)": float(100 * np.mean(e < 0))})
    groups = pd.DataFrame(grp_rows)
    ph = yhat >= hthr
    pred_high = {"n": int(ph.sum()),
                 "mae": float(np.mean(np.abs(err[ph]))) if ph.any() else None,
                 "bias": float(np.mean(err[ph])) if ph.any() else None}

    # Dönemsel sistematik sapma (haftalık) ve hata otokorelasyonu
    wk = pred_df.assign(week=pd.to_datetime(pred_df["date"]).dt.to_period("W-SUN").astype(str))
    weekly = wk.groupby("week").agg(gun=("error_kwh", "size"), ortalama_hata=("error_kwh", "mean"),
                                    mae=("abs_error_kwh", "mean")).reset_index()
    err_ac1 = float(pd.Series(err).autocorr(lag=1))

    # Bootstrap: seçilen model vs baseline'lar
    boot_naive = block_bootstrap_mae_diff(np.abs(err), np.abs(preds[naive_id] - y))
    boot_ma7 = block_bootstrap_mae_diff(np.abs(err), np.abs(preds[ma7_id] - y))
    boot_lag1 = block_bootstrap_mae_diff(np.abs(err), np.abs(preds[id_of["naive_lag1"]] - y))

    # Tahmin aralığı kapsaması
    inside = (y >= lo) & (y <= hi)

    # Vaka incelemeleri (4 farklı gün)
    model_s = bundles[s_id]["model"]
    cols_s = bundles[s_id]["columns"]
    cats = [
        ("En yüksek tüketimli gün", pred_df.sort_values("actual_kwh", ascending=False)["date"]),
        ("En düşük tüketimli gün", pred_df.sort_values("actual_kwh", ascending=True)["date"]),
        ("En büyük pozitif hata (fazla tahmin)", pred_df.sort_values("error_kwh", ascending=False)["date"]),
        ("En büyük negatif hata (eksik tahmin)", pred_df.sort_values("error_kwh", ascending=True)["date"]),
    ]
    chosen, case_rows = [], []
    for label, order in cats:
        first = order.iloc[0]
        d = next(x for x in order if x not in chosen)
        chosen.append(d)
        r = pred_df.set_index("date").loc[d]
        attrib = local_attribution(model_s, test.loc[[d]], cols_s, train)
        top = attrib[:3]
        case_rows.append({
            "Kategori": label, "Tarih": pd.Timestamp(d).strftime("%Y-%m-%d"), "Gün": r["day"],
            "Tatil": r["holiday"] or "-", "Gerçek (kWh)": r["actual_kwh"], "Tahmin (kWh)": r["pred_kwh"],
            "Hata (kWh)": r["error_kwh"], "%80 aralık": f"{fmt_num(r['pi_low_kwh'], 1)}–{fmt_num(r['pi_high_kwh'], 1)}",
            "Aralık içinde": bool(r["pi_low_kwh"] <= r["actual_kwh"] <= r["pi_high_kwh"]),
            "lag_1": float(test.at[d, "lag_1"]), "lag_7": float(test.at[d, "lag_7"]),
            "roll7_mean": float(test.at[d, "roll7_mean"]),
            "prev_t_out_mean": float(test.at[d, "prev_t_out_mean"]),
            "prev_lights_kwh": float(test.at[d, "prev_lights_kwh"]),
            "En etkili katkılar": "; ".join(f"{n} {fmt_signed(v, 2)}" for n, v in top),
            "Not": "" if d == first else f"İlk sıradaki gün ({pd.Timestamp(first):%Y-%m-%d}) başka kategoride incelendi; sıradaki gün alındı.",
        })
    cases = pd.DataFrame(case_rows)

    # Yayın kapısı (test günleri için geriye dönük uygulama)
    gate_status, gate_reason = [], []
    for d, yh in zip(test.index, yhat):
        prev_raw = raw[raw["date"].dt.normalize() == d - pd.Timedelta(days=1)]
        st, rs = publication_gate(test.loc[d], cols_s, prev_raw, float(yh), sel)
        gate_status.append(st)
        gate_reason.append("; ".join(rs))
    pred_df["gate_status"] = gate_status
    pred_df["gate_reason"] = gate_reason
    pred_df["high_flag"] = pred_df["pred_kwh"] >= hthr  # yüksek tüketim beklentisi -> ek kontrol listesi

    # Geliştirme dönemi aylık sistematik sapma (seçilen model)
    dev_oos = pd.read_csv(C.ARTIFACTS_DIR / "dev_oos_predictions.csv", parse_dates=["date"])
    dev_oos["err"] = dev_oos["selected_pred"] - dev_oos["y_true"]
    dev_monthly = dev_oos.groupby(dev_oos["date"].dt.month).agg(
        gun=("err", "size"), ortalama_hata=("err", "mean"), mae=("err", lambda e: float(np.mean(np.abs(e))))).reset_index()
    dev_monthly["ay"] = dev_monthly["date"].map(lambda m: C.TR_MONTHS[int(m)])

    # Dönem toplamı hatası (bütçe planlaması açısından) ve tam haftaların toplam hatası
    period_total_err_pct = float(100 * (yhat.sum() - y.sum()) / y.sum())
    wk_full = wk.groupby("week").filter(lambda g: len(g) == 7)
    weekly_totals = (wk_full.groupby("week")
                     .agg(gercek=("actual_kwh", "sum"), tahmin=("pred_kwh", "sum")).reset_index())
    weekly_totals["hata_pct"] = 100 * (weekly_totals["tahmin"] - weekly_totals["gercek"]) / weekly_totals["gercek"]

    # Teşhis (karar için kullanılmaz): test dönemindeki iklim, eğitim aralığının dışında mı?
    shift_rows = []
    for c in ["prev_t_out_mean", "prev_t_out_max", "prev_hdd", "prev_t_in_out_diff", "prev_lights_kwh"]:
        lo_tr, hi_tr = float(train[c].min()), float(train[c].max())
        out = float(np.mean((test[c] < lo_tr) | (test[c] > hi_tr)) * 100)
        shift_rows.append({"Özellik": c, "Eğitim min": lo_tr, "Eğitim max": hi_tr,
                           "Test min": float(test[c].min()), "Test max": float(test[c].max()),
                           "Test günlerinin eğitim aralığı dışındaki payı (%)": out})
    climate_shift = pd.DataFrame(shift_rows)

    sel_m = metrics.set_index("exp_id").loc[s_id]
    summary = {
        "period_total_error_pct": period_total_err_pct,
        "weekly_totals": weekly_totals.to_dict(orient="records"),
        "evaluated_utc": utc_now_iso(),
        "selected_exp_id": s_id, "naive_exp_id": naive_id, "ma7_exp_id": ma7_id,
        "test_start": split["test"]["start"], "test_end": split["test"]["end"], "n_test": int(len(test)),
        "selected_metrics": {k: sel_m[k] for k in ["mae", "rmse", "wape_pct", "bias", "median_ae",
                                                    "max_abs_error", "share_over_pct", "mean_actual"]},
        "impr_mae_vs_naive_pct": float(sel_m["impr_mae_vs_naive_pct"]),
        "impr_mae_vs_ma7_pct": float(sel_m["impr_mae_vs_ma7_pct"]),
        "impr_rmse_vs_naive_pct": float(sel_m["impr_rmse_vs_naive_pct"]),
        "bootstrap_vs_naive": boot_naive, "bootstrap_vs_ma7": boot_ma7, "bootstrap_vs_lag1": boot_lag1,
        "pi_coverage_test": float(inside.mean()), "pi_mean_width": float(np.mean(hi - lo)),
        "pred_high": pred_high, "err_autocorr_lag1": err_ac1,
        "gate_counts": pd.Series(gate_status).value_counts().to_dict(),
        "high_flag_days": int(pred_df["high_flag"].sum()),
        "actual_high_days": int((group == "Yüksek").sum()), "actual_low_days": int((group == "Düşük").sum()),
        "test_actual_mean": float(np.mean(y)), "test_actual_min": float(np.min(y)), "test_actual_max": float(np.max(y)),
    }
    log = {
        "evaluated_utc": summary["evaluated_utc"], "selection_created_utc": sel["created_utc"],
        "selection_sha256": sha256_file(C.SELECTION_JSON_PATH), "experiments_sha256": sel["experiments_sha256"],
        "test_start": split["test"]["start"], "test_end": split["test"]["end"], "n_test": int(len(test)),
        "models_evaluated": sorted(preds), "selected_exp_id": s_id,
        "note": ("Test seti, seçim dosyası yazıldıktan sonra tek bir değerlendirme adımında kullanıldı; "
                 "modeller yeniden eğitilmedi, test sonuçları hiçbir seçime geri beslenmedi."),
    }
    if save:
        metrics.to_csv(C.TABLES_DIR / "test_metrikleri.csv", index=False)
        pred_df.to_csv(C.TABLES_DIR / "test_tahminleri.csv", index=False)
        top5.to_csv(C.TABLES_DIR / "test_en_buyuk_5_hata.csv", index=False)
        groups.to_csv(C.TABLES_DIR / "test_grup_hatalari.csv", index=False)
        weekly.to_csv(C.TABLES_DIR / "test_haftalik_hata.csv", index=False)
        cases.to_csv(C.TABLES_DIR / "vaka_incelemeleri.csv", index=False)
        dev_monthly.to_csv(C.TABLES_DIR / "gelistirme_aylik_hata.csv", index=False)
        climate_shift.to_csv(C.TABLES_DIR / "test_iklim_kaymasi.csv", index=False)
        save_json(summary, C.EVAL_JSON_PATH)
        save_json(log, C.TEST_LOG_PATH)
    if verbose:
        sm = summary["selected_metrics"]
        print(f"[test] {summary['n_test']} gün ({split['test']['start']:%Y-%m-%d}..{split['test']['end']:%Y-%m-%d}) | "
              f"seçilen {s_id}: MAE={sm['mae']:.3f} kWh, RMSE={sm['rmse']:.3f}, WAPE=%{sm['wape_pct']:.1f}, "
              f"bias={sm['bias']:+.3f} | naive'e göre MAE iyileşme=%{summary['impr_mae_vs_naive_pct']:.1f}, "
              f"MA7'ye göre=%{summary['impr_mae_vs_ma7_pct']:.1f}")
    return {"metrics": metrics, "predictions": pred_df, "top5": top5, "groups": groups, "weekly": weekly,
            "cases": cases, "summary": summary, "log": log, "dev_monthly": dev_monthly,
            "climate_shift": climate_shift}


if __name__ == "__main__":
    run()
