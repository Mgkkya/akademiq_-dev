"""Kronolojik bölme, baseline'lar, sınırlı hiperparametre araması ve model seçimi.

ÖNEMLİ: Bu modül final test satırlarını HİÇ yüklemez. Tüm seçimler yalnızca eğitim ve
doğrulama dönemleriyle yapılır:

* Geliştirme değerlendirmesi (expanding-window, 5 kat):
  - 4 iç kat: eğitim dönemi içinde TimeSeriesSplit (her biri 10 gün değerlendirme),
  - 1 doğrulama katı: eğitim döneminin tamamıyla fit -> doğrulama dönemi (21 gün).
  Her katta ön işleme (imputer/scaler/encoder) yalnızca o katın eğitim satırlarında,
  `Pipeline` içinde fit edilir.
* Seçim skoru: 5 katın örneklem-dışı günlerinin hepsi üzerinden havuzlanmış MAE.
* Final modeller yalnızca EĞİTİM dönemiyle fit edilir ve dondurulur (joblib).
"""
from __future__ import annotations

import json
import time
import warnings
from itertools import product

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C
from .features import FEATURE_SETS, feature_columns
from .utils import improvement_pct, regression_metrics, save_json, sha256_file, utc_now_iso


# ---------------------------------------------------------------------------
# Baseline tahminciler (öğrenme yok; yalnızca geçmiş değerleri okur)
# ---------------------------------------------------------------------------
class ColumnBaseline(BaseEstimator, RegressorMixin):
    """Tahmin = verilen geçmiş-tüketim kolonu (ör. lag_1)."""

    def __init__(self, column: str = "lag_1"):
        self.column = column

    def fit(self, X, y=None):  # noqa: D401 - öğrenilecek parametre yok
        self.is_fitted_ = True
        return self

    def predict(self, X):
        return np.asarray(X[self.column], dtype=float)


BASELINES = {
    "naive_lag1": {"label": "Naive: dünkü tüketim (lag_1)", "column": "lag_1"},
    "naive_lag7": {"label": "Mevsimsel naive: geçen haftanın aynı günü (lag_7)", "column": "lag_7"},
    "ma7": {"label": "Basit kural: son 7 gün ortalaması (roll7_mean)", "column": "roll7_mean"},
}
NAIVE_KEYS = ("naive_lag1", "naive_lag7")  # ödevdeki tanım


# ---------------------------------------------------------------------------
# Kronolojik bölme
# ---------------------------------------------------------------------------
def build_from_raw() -> pd.DataFrame:
    """Özellik tablosunu ham veriden yeniden üretir (CSV yuvarlamasından bağımsız, birebir aynı sonuç)."""
    from .data_loader import aggregate_daily, load_raw
    from .features import build_feature_table

    return build_feature_table(aggregate_daily(load_raw()))


def compute_split(ft: pd.DataFrame) -> dict:
    """Model satırlarını kronolojik olarak eğitim / doğrulama / test olarak ayırır."""
    dates = ft.index[ft["is_model_row"]]
    n = len(dates)
    n_train = int(round(n * C.TRAIN_FRAC))
    n_val = int(round(n * C.VAL_FRAC))
    n_test = n - n_train - n_val
    parts = {
        "train": dates[:n_train],
        "val": dates[n_train:n_train + n_val],
        "test": dates[n_train + n_val:],
    }
    split = {"n_model_rows": n}
    for k, d in parts.items():
        split[k] = {"n": int(len(d)), "frac": len(d) / n, "start": d.min(), "end": d.max()}
    # Kronoloji ve çakışma kontrolleri
    assert split["train"]["end"] < split["val"]["start"] < split["val"]["end"] < split["test"]["start"]
    assert not (set(parts["train"]) & set(parts["val"])) and not (set(parts["val"]) & set(parts["test"]))
    for k, (lo, hi) in C.SPLIT_BOUNDS.items():
        assert lo <= split[k]["frac"] <= hi, f"{k} oranı {split[k]['frac']:.3f} sınır dışı"
    return split


def _rows_between(ft: pd.DataFrame, start, end) -> pd.DataFrame:
    m = ft[ft["is_model_row"]]
    return m.loc[(m.index >= pd.Timestamp(start)) & (m.index <= pd.Timestamp(end))]


def get_development_data(ft: pd.DataFrame, split: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Yalnızca eğitim ve doğrulama satırlarını döndürür (test satırları burada üretilmez)."""
    train = _rows_between(ft, split["train"]["start"], split["train"]["end"])
    val = _rows_between(ft, split["val"]["start"], split["val"]["end"])
    assert train.index.max() < val.index.min()
    return train, val


def development_folds(n_train: int, n_val: int) -> list[dict]:
    folds = []
    tss = TimeSeriesSplit(n_splits=C.INNER_N_SPLITS, test_size=C.INNER_TEST_SIZE)
    for k, (fit_idx, eval_idx) in enumerate(tss.split(np.arange(n_train))):
        folds.append({"fold": f"iç-{k + 1}", "kind": "inner", "fit": fit_idx, "eval": eval_idx})
    folds.append({"fold": "doğrulama", "kind": "val", "fit": np.arange(n_train),
                  "eval": np.arange(n_train, n_train + n_val)})
    return folds


# ---------------------------------------------------------------------------
# Pipeline fabrikası
# ---------------------------------------------------------------------------
def make_pipeline(family: str, params: dict, fs_name: str) -> Pipeline:
    fs = FEATURE_SETS[fs_name]
    linear = family in ("ridge", "elasticnet")
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if linear:
        num_steps.append(("scaler", StandardScaler()))
    transformers = [("num", Pipeline(num_steps), list(fs["numeric"]))]
    if fs["categorical"]:
        transformers.append(("cat", OneHotEncoder(categories=[list(range(7))], handle_unknown="ignore",
                                                  sparse_output=False), list(fs["categorical"])))
    pre = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
    fixed = dict(C.FIXED_PARAMS[family])
    if family == "ridge":
        est = Ridge(**fixed, **params)
    elif family == "elasticnet":
        est = ElasticNet(random_state=C.RANDOM_STATE, **fixed, **params)
    elif family == "random_forest":
        est = RandomForestRegressor(random_state=C.RANDOM_STATE, **fixed, **params)
    elif family == "hist_gradient_boosting":
        est = HistGradientBoostingRegressor(random_state=C.RANDOM_STATE, **fixed, **params)
    else:
        raise ValueError(family)
    return Pipeline([("preprocess", pre), ("model", est)])


def param_grid(family: str) -> list[dict]:
    grid = C.PARAM_GRIDS[family]
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in product(*(grid[k] for k in keys))]


def _params_str(params: dict) -> str:
    return ", ".join(f"{k}={'None' if v is None else v}" for k, v in params.items())


# ---------------------------------------------------------------------------
# Değerlendirme yardımcıları
# ---------------------------------------------------------------------------
def _summarize(y: np.ndarray, pred: np.ndarray, folds: list[dict], high_thr: float) -> dict:
    inner_idx = np.concatenate([f["eval"] for f in folds if f["kind"] == "inner"])
    val_idx = np.concatenate([f["eval"] for f in folds if f["kind"] == "val"])
    all_idx = np.concatenate([inner_idx, val_idx])
    m_all = regression_metrics(y[all_idx], pred[all_idx])
    m_in = regression_metrics(y[inner_idx], pred[inner_idx])
    m_val = regression_metrics(y[val_idx], pred[val_idx])
    hi = all_idx[y[all_idx] >= high_thr]
    m_hi = regression_metrics(y[hi], pred[hi]) if len(hi) else {"mae": np.nan, "bias": np.nan}
    return {
        "dev_mae": m_all["mae"], "dev_rmse": m_all["rmse"], "dev_wape": m_all["wape_pct"],
        "dev_bias": m_all["bias"], "inner_mae": m_in["mae"], "val_mae": m_val["mae"],
        "val_rmse": m_val["rmse"], "val_wape": m_val["wape_pct"], "val_bias": m_val["bias"],
        "dev_high_mae": m_hi["mae"], "dev_high_bias": m_hi["bias"], "dev_high_n": int(len(hi)),
        "n_dev_days": int(len(all_idx)),
    }


def _oos_predictions(make_model, dev: pd.DataFrame, y: np.ndarray, cols: list[str],
                     folds: list[dict]) -> tuple[np.ndarray, list[float], int]:
    pred = np.full(len(dev), np.nan)
    fit_times = []
    n_conv_warn = 0
    for f in folds:
        model = make_model()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            t0 = time.perf_counter()
            model.fit(dev.iloc[f["fit"]][cols], y[f["fit"]])
            fit_times.append(time.perf_counter() - t0)
            n_conv_warn += sum(issubclass(x.category, ConvergenceWarning) for x in w)
        pred[f["eval"]] = model.predict(dev.iloc[f["eval"]][cols])
    return pred, fit_times, n_conv_warn


def pooled_permutation_importance(family: str, params: dict, fs_name: str, dev: pd.DataFrame,
                                  y: np.ndarray, folds: list[dict], n_repeats: int = C.PERM_REPEATS) -> pd.DataFrame:
    """Permutation importance: her geliştirme katında o katın modeliyle hesaplanır, gün sayısıyla ağırlıklandırılır."""
    cols = feature_columns(fs_name)
    acc = {c: [] for c in cols}
    weights = []
    for f in folds:
        model = make_pipeline(family, params, fs_name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(dev.iloc[f["fit"]][cols], y[f["fit"]])
        r = permutation_importance(model, dev.iloc[f["eval"]][cols], y[f["eval"]],
                                   scoring="neg_mean_absolute_error", n_repeats=n_repeats,
                                   random_state=C.RANDOM_STATE)
        weights.append(len(f["eval"]))
        for j, c in enumerate(cols):
            acc[c].append(r.importances[j])
    w = np.asarray(weights, dtype=float) / np.sum(weights)
    rows = []
    for c in cols:
        per_fold_means = np.array([a.mean() for a in acc[c]])
        rows.append({"feature": c, "mae_increase_kwh": float(np.sum(w * per_fold_means)),
                     "std_kwh": float(np.std(np.concatenate(acc[c]))),
                     "share_positive_folds": float(np.mean(per_fold_means > 0))})
    return pd.DataFrame(rows).sort_values("mae_increase_kwh", ascending=False).reset_index(drop=True)


def linear_coefficients(pipe: Pipeline) -> pd.DataFrame:
    """Standartlaştırılmış özellikler için katsayılar (kWh / 1 std değişim; one-hot için kWh / kategori)."""
    names = pipe.named_steps["preprocess"].get_feature_names_out()
    coef = pipe.named_steps["model"].coef_
    df = pd.DataFrame({"feature": names, "coef_kwh": coef})
    df["abs"] = df["coef_kwh"].abs()
    return df.sort_values("abs", ascending=False).drop(columns="abs").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Ana akış
# ---------------------------------------------------------------------------
def run(ft: pd.DataFrame | None = None, save: bool = True, verbose: bool = True) -> dict:
    C.ensure_dirs()
    if ft is None:
        ft = build_from_raw()
    split = compute_split(ft)
    train, val = get_development_data(ft, split)
    dev = pd.concat([train, val])
    y = dev[C.TARGET].to_numpy(dtype=float)
    folds = development_folds(len(train), len(val))
    high_thr = float(train[C.TARGET].quantile(C.HIGH_Q))
    low_thr = float(train[C.TARGET].quantile(C.LOW_Q))

    search_rows, oos_store = [], {}
    t_start = time.perf_counter()

    # 1) Baseline'lar (aynı örneklem-dışı günlerde)
    for key, spec in BASELINES.items():
        pred, ft_times, _ = _oos_predictions(lambda s=spec: ColumnBaseline(s["column"]), dev, y,
                                             [spec["column"]], folds)
        summ = _summarize(y, pred, folds, high_thr)
        search_rows.append({"config_id": key, "kind": "baseline", "family": key, "feature_set": "-",
                            "params": "-", "n_features": 1, "eligible": False,
                            "fit_time_mean_s": 0.0, "convergence_warnings": 0, **summ})
        oos_store[key] = pred

    # 2) Modeller x özellik setleri x küçük ızgaralar
    for family in C.PARAM_GRIDS:
        for fs_name, fs in FEATURE_SETS.items():
            scenario = not fs["eligible"]
            if scenario and family not in ("ridge", "random_forest"):
                continue
            cols = feature_columns(fs_name)
            for params in param_grid(family):
                cid = f"{family}|{fs_name}|{json.dumps(params, sort_keys=True)}"
                pred, times, nwarn = _oos_predictions(
                    lambda fam=family, p=params, f=fs_name: make_pipeline(fam, p, f), dev, y, cols, folds)
                summ = _summarize(y, pred, folds, high_thr)
                search_rows.append({"config_id": cid, "kind": "scenario" if scenario else "model",
                                    "family": family, "feature_set": fs_name, "params": json.dumps(params),
                                    "n_features": len(cols), "eligible": not scenario,
                                    "fit_time_mean_s": float(np.mean(times)), "convergence_warnings": nwarn,
                                    **summ})
                oos_store[cid] = pred
    search = pd.DataFrame(search_rows)
    search_seconds = time.perf_counter() - t_start

    # 3) Her (aile, özellik seti) için en iyi ayar -> deney tablosu
    base = search[search["kind"] == "baseline"].copy()
    naive_best = base[base["family"].isin(NAIVE_KEYS)].sort_values("dev_mae").iloc[0]["family"]
    best_simple = base.sort_values("dev_mae").iloc[0]["family"]
    ref = {k: float(base.loc[base["family"] == k, "dev_mae"].iloc[0]) for k in BASELINES}

    winners = (search[search["kind"] != "baseline"]
               .sort_values(["family", "feature_set", "dev_mae"])
               .groupby(["family", "feature_set"], sort=False).head(1))
    grid_sizes = search[search["kind"] != "baseline"].groupby(["family", "feature_set"]).size()
    exp_rows = []
    for _, r in base.iterrows():
        exp_rows.append({**r.to_dict(), "grid_size": 1, "label": BASELINES[r["family"]]["label"]})
    fam_order = list(C.PARAM_GRIDS)
    fs_order = list(FEATURE_SETS)
    winners = winners.assign(_f=winners["family"].map(fam_order.index),
                             _s=winners["feature_set"].map(fs_order.index)).sort_values(["_f", "_s"])
    for _, r in winners.iterrows():
        d = r.drop(labels=["_f", "_s"]).to_dict()
        d["grid_size"] = int(grid_sizes.loc[(r["family"], r["feature_set"])])
        d["label"] = f"{C.FAMILY_LABELS[r['family']]} · {FEATURE_SETS[r['feature_set']]['label']}"
        exp_rows.append(d)
    exp = pd.DataFrame(exp_rows).reset_index(drop=True)
    exp.insert(0, "exp_id", [f"E{i + 1:02d}" for i in range(len(exp))])
    exp["impr_vs_naive_pct"] = [improvement_pct(v, ref[naive_best]) for v in exp["dev_mae"]]
    exp["impr_vs_ma7_pct"] = [improvement_pct(v, ref["ma7"]) for v in exp["dev_mae"]]

    # 4) Seçim kuralı (önceden tanımlı)
    cands = exp[(exp["kind"] == "model") & exp["eligible"]].copy()
    best_mae = float(cands["dev_mae"].min())
    within = cands[cands["dev_mae"] <= best_mae * (1 + C.SELECTION_TOLERANCE)].copy()
    within["_rank"] = within["family"].map(C.COMPLEXITY_RANK)
    within = within.sort_values(["_rank", "n_features", "dev_mae"])
    sel = within.iloc[0]
    exp["selected"] = exp["exp_id"] == sel["exp_id"]
    exp["within_tolerance"] = exp["exp_id"].isin(within["exp_id"])
    best_baseline_mae = ref[best_simple]
    ml_beats_baseline = bool(sel["dev_mae"] < best_baseline_mae)

    # 5) Final modeller: YALNIZCA eğitim dönemiyle fit, dondur
    model_files = {}
    final_fit_times = {}
    for _, r in exp.iterrows():
        if r["kind"] == "baseline":
            model = ColumnBaseline(BASELINES[r["family"]]["column"]).fit(train)
            cols = [BASELINES[r["family"]]["column"]]
            fs_name = "-"
            params = {}
            final_fit_times[r["exp_id"]] = 0.0
        elif r["kind"] == "model":
            params = json.loads(r["params"])
            fs_name = r["feature_set"]
            cols = feature_columns(fs_name)
            model = make_pipeline(r["family"], params, fs_name)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                t0 = time.perf_counter()
                model.fit(train[cols], train[C.TARGET].to_numpy(dtype=float))
                final_fit_times[r["exp_id"]] = time.perf_counter() - t0
        else:  # senaryo: üretim adayı değil, kaydedilmez
            final_fit_times[r["exp_id"]] = np.nan
            continue
        path = C.MODELS_DIR / f"{r['exp_id']}.joblib"
        if save:
            joblib.dump({"model": model, "exp_id": r["exp_id"], "family": r["family"],
                         "feature_set": fs_name, "columns": cols, "params": params,
                         "trained_on": "train", "train_start": split["train"]["start"],
                         "train_end": split["train"]["end"]}, path)
        model_files[r["exp_id"]] = str(path.relative_to(C.PROJECT_ROOT)).replace("\\", "/")
    exp["final_fit_time_s"] = exp["exp_id"].map(final_fit_times)

    # 6) Seçilen modelin geliştirme dönemi örneklem-dışı hataları -> tahmin aralığı
    sel_pred = oos_store[sel["config_id"]]
    eval_idx = np.concatenate([f["eval"] for f in folds])
    resid = y[eval_idx] - sel_pred[eval_idx]  # gerçek - tahmin
    q_lo, q_hi = np.quantile(resid, C.PI_QUANTILES)
    dev_cov = float(np.mean((y[eval_idx] >= sel_pred[eval_idx] + q_lo) & (y[eval_idx] <= sel_pred[eval_idx] + q_hi)))

    # 7) Yorum: permutation importance (geliştirme katlarında) ve doğrusal katsayılar
    sel_params = json.loads(sel["params"])
    perm = pooled_permutation_importance(sel["family"], sel_params, sel["feature_set"], dev, y, folds)
    lin_row = sel if sel["family"] in ("ridge", "elasticnet") else \
        exp[(exp["family"] == "ridge") & (exp["kind"] == "model")].sort_values("dev_mae").iloc[0]
    lin_pipe = joblib.load(C.PROJECT_ROOT / model_files[lin_row["exp_id"]])["model"] if save else None
    coefs = linear_coefficients(lin_pipe) if lin_pipe is not None else pd.DataFrame()

    # 8) Geliştirme dönemi tahminleri (grafikler ve hata analizi için)
    oos_df = pd.DataFrame({"date": dev.index[eval_idx], "y_true": y[eval_idx],
                           "fold": np.concatenate([[f["fold"]] * len(f["eval"]) for f in folds])})
    oos_df["selected_pred"] = sel_pred[eval_idx]
    for k in BASELINES:
        oos_df[f"{k}_pred"] = oos_store[k][eval_idx]

    fold_rows = []
    for f in folds:
        fold_rows.append({"Kat": f["fold"], "Eğitim başlangıç": dev.index[f["fit"][0]].date(),
                          "Eğitim bitiş": dev.index[f["fit"][-1]].date(), "Eğitim gün": len(f["fit"]),
                          "Değerlendirme başlangıç": dev.index[f["eval"][0]].date(),
                          "Değerlendirme bitiş": dev.index[f["eval"][-1]].date(),
                          "Değerlendirme gün": len(f["eval"])})
    folds_df = pd.DataFrame(fold_rows)

    selection = {
        "created_utc": utc_now_iso(),
        "rule": ("Aday = (model ailesi x üretim özellik seti) için geliştirme MAE'si en düşük ayar. "
                 f"En düşük geliştirme MAE'sinin %{C.SELECTION_TOLERANCE * 100:.0f} yakınındaki adaylar "
                 "arasından en basit aile (Ridge/ElasticNet < RandomForest < HGB), sonra en az özellik, "
                 "sonra en düşük MAE seçilir."),
        "selected_exp_id": sel["exp_id"], "selected_config_id": sel["config_id"],
        "selected_family": sel["family"], "selected_feature_set": sel["feature_set"],
        "selected_params": sel_params, "selected_label": sel["label"],
        "selected_dev_mae": float(sel["dev_mae"]), "best_candidate_dev_mae": best_mae,
        "best_candidate_exp_id": cands.sort_values("dev_mae").iloc[0]["exp_id"],
        "within_tolerance": within["exp_id"].tolist(),
        "naive_primary": naive_best, "best_simple_baseline": best_simple,
        "baseline_dev_mae": ref, "ml_beats_best_baseline_dev": ml_beats_baseline,
        "production_choice": sel["exp_id"] if ml_beats_baseline else
        exp.loc[(exp["family"] == best_simple), "exp_id"].iloc[0],
        "high_threshold_kwh": high_thr, "low_threshold_kwh": low_thr,
        "train_target_min": float(train[C.TARGET].min()), "train_target_max": float(train[C.TARGET].max()),
        "train_target_q1": float(train[C.TARGET].quantile(0.25)),
        "train_target_q3": float(train[C.TARGET].quantile(0.75)),
        "pi_quantiles": list(C.PI_QUANTILES), "pi_residual_lo": float(q_lo), "pi_residual_hi": float(q_hi),
        "pi_dev_coverage": dev_cov, "n_dev_oos_days": int(len(eval_idx)),
        "data_used_max_date": dev.index.max(), "test_start": split["test"]["start"],
        "test_rows_loaded_in_train_py": False,
        "model_files": model_files,
        "search_seconds": search_seconds,
        "sklearn_version": __import__("sklearn").__version__,
        "n_configs_evaluated": int((search["kind"] != "baseline").sum()),
    }

    if save:
        save_json(split, C.SPLIT_JSON_PATH)
        exp.to_csv(C.TABLES_DIR / "deney_tablosu.csv", index=False)
        search.to_csv(C.TABLES_DIR / "hiperparametre_aramasi.csv", index=False)
        folds_df.to_csv(C.TABLES_DIR / "gelistirme_katlari.csv", index=False)
        perm.to_csv(C.TABLES_DIR / "permutasyon_onemi.csv", index=False)
        coefs.to_csv(C.TABLES_DIR / "dogrusal_katsayilar.csv", index=False)
        oos_df.to_csv(C.ARTIFACTS_DIR / "dev_oos_predictions.csv", index=False)
        selection["experiments_sha256"] = sha256_file(C.TABLES_DIR / "deney_tablosu.csv")
        selection["coef_source_exp_id"] = lin_row["exp_id"]
        save_json(selection, C.SELECTION_JSON_PATH)
    if verbose:
        print(f"[eğitim] bölme: eğitim={split['train']['n']} ({split['train']['start']:%Y-%m-%d}..{split['train']['end']:%Y-%m-%d}), "
              f"doğrulama={split['val']['n']} ({split['val']['start']:%Y-%m-%d}..{split['val']['end']:%Y-%m-%d}), "
              f"test={split['test']['n']} ({split['test']['start']:%Y-%m-%d}..{split['test']['end']:%Y-%m-%d})")
        print(f"[eğitim] {selection['n_configs_evaluated']} ayar {search_seconds:.1f} sn'de değerlendirildi; "
              f"seçilen={sel['exp_id']} {sel['label']} ({_params_str(sel_params)}), "
              f"geliştirme MAE={sel['dev_mae']:.3f} kWh; en iyi basit baseline ({best_simple}) MAE={best_baseline_mae:.3f}")
    return {"split": split, "experiments": exp, "search": search, "selection": selection,
            "folds": folds_df, "perm": perm, "coefs": coefs, "dev_oos": oos_df}


if __name__ == "__main__":
    run()
