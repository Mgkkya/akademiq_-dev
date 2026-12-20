"""Tüm EDA ve model değerlendirme görselleri (statik PNG).

Görsel dili: sakin, ince işaretler; tek eksen; kategorik renkler sabit sırada
(yeşil, ahududu, kehribar); kutupluluk için yeşil<->mor; metinler veri rengi taşımaz.
Matplotlib'in nesne yönelimli `Figure` API'si kullanılır (pyplot durumu yok), böylece
modül hem komut satırında hem notebook'ta aynı çıktıyı üretir.
"""
from __future__ import annotations

import json

import matplotlib as mpl
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator

from . import config as C
from .features import FEATURE_SETS, PREV_INDOOR, PREV_OPS, PREV_WEATHER, HISTORY_FEATURES
from .utils import fmt_num, load_json, save_json

# ---------------------------------------------------------------------------
# Stil
# ---------------------------------------------------------------------------
INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
S1, S2, S3 = "#2f6f4f", "#d1495b", "#e09f3e"   # kategorik slot 1-3 (doğrulanmış sıra)
NEG = "#8e3b8f"                                # ıraksak kutup (kırmızı)
CRITICAL = "#dc3c3d"                           # durum: kritik (etiketle birlikte)
CONTEXT, CONTEXT_DARK = "#c9c9c9", "#9c9c9c"
BLUE_RAMP = ["#d5e8dc", "#bcdcc8", "#a1cfb2", "#85c09b", "#69b084", "#4f9d6e", "#3d8a5d",
             "#2f6f4f", "#265c42", "#1d4a35", "#153828", "#0e271c", "#0a1f16"]
WASH = 0.10

RC = {
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10, "axes.titleweight": "normal",
    "axes.titlecolor": INK2, "axes.titlelocation": "left", "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-", "xtick.color": INK2,
    "ytick.color": INK2, "xtick.major.size": 3, "ytick.major.size": 0, "xtick.major.width": 0.8,
    "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 1.8, "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round", "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "figure.titlesize": 12.5, "figure.titleweight": "bold",
}


def _tick(v, _pos=None) -> str:
    if v is None or not np.isfinite(v):
        return ""
    if float(v).is_integer():
        return fmt_num(v, 0)
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return s.replace(".", ",")


TR_FMT = FuncFormatter(_tick)


def _date_fmt(x, _pos=None) -> str:
    d = mdates.num2date(x)
    return f"{d.day} {C.TR_MONTHS_SHORT[d.month]}"


DATE_FMT = FuncFormatter(_date_fmt)


def _new(figsize, nrows=1, ncols=1, **kw):
    fig = Figure(figsize=figsize, layout="constrained")
    axes = fig.subplots(nrows, ncols, **kw)
    return fig, axes


def _style(ax, ygrid=True, xgrid=False, yfmt=True, xfmt=False):
    if ygrid:
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    if xgrid:
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if yfmt:
        ax.yaxis.set_major_formatter(TR_FMT)
    if xfmt:
        ax.xaxis.set_major_formatter(TR_FMT)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)


def _title(fig, title, subtitle=None):
    fig.suptitle(title, x=0.01, ha="left", color=INK)
    if subtitle:
        fig.text(0.01, 0.0, subtitle, ha="left", va="top", fontsize=8.5, color=INK2,
                 transform=fig.transFigure)


def _refline(ax, value, label, orient="v", ypos=0.97, color=INK2, ha="left"):
    if orient == "v":
        ax.axvline(value, color=color, lw=1.2, ls=(0, (6, 4)), zorder=1)
        ax.text(value, ypos, f" {label}", transform=ax.get_xaxis_transform(), color=INK2, fontsize=8.5,
                ha=ha, va="top")
    else:
        ax.axhline(value, color=color, lw=1.2, ls=(0, (6, 4)), zorder=1)
        ax.text(0.995, value, f"{label} ", transform=ax.get_yaxis_transform(), color=INK2, fontsize=8.5,
                ha="right", va="bottom")


def _save(fig, name) -> str:
    path = C.FIGURES_DIR / name
    fig.savefig(path, dpi=160)
    return f"figures/{name}"


def _date_axis(ax, interval="month"):
    if interval == "month":
        ax.xaxis.set_major_locator(mdates.MonthLocator())
    elif interval == "week":
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
    else:
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=int(interval)))
    ax.xaxis.set_major_formatter(DATE_FMT)


def _hbox(ax, data, **kw):
    """Yatay kutu grafiği (matplotlib >= 3.10 'orientation', eski sürümlerde 'vert')."""
    try:
        return ax.boxplot(data, orientation="horizontal", **kw)
    except TypeError:
        return ax.boxplot(data, vert=False, **kw)


def _ols(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    b, a = np.polyfit(x[m], y[m], 1)
    return a, b


def _spearman(x, y):
    s = pd.DataFrame({"x": x, "y": y}).dropna()
    return float(s["x"].rank().corr(s["y"].rank())), int(len(s))


# ---------------------------------------------------------------------------
# EDA görselleri
# ---------------------------------------------------------------------------
def fig_coverage(daily: pd.DataFrame) -> dict:
    with mpl.rc_context(RC):
        fig, ax = _new((10.5, 3.3))
        x, n = daily.index, daily["n_measurements"]
        v = daily["is_valid_day"]
        ax.scatter(x[v], n[v], s=14, color=S1, edgecolor=SURFACE, linewidth=0.6, zorder=3,
                   label=f"Geçerli gün (kapsama ≥ %95): {int(v.sum())} gün")
        ax.scatter(x[~v], n[~v], s=46, color=CRITICAL, edgecolor=SURFACE, linewidth=1.2, zorder=4,
                   marker="X", label=f"Dışlanan kısmi gün: {int((~v).sum())} gün")
        for d in x[~v]:
            row = daily.loc[d]
            ax.annotate(f"{d.day} {C.TR_MONTHS_SHORT[d.month]}: {int(row['n_measurements'])}/144 "
                        f"(%{fmt_num(100 * row['coverage_ratio'], 1)})", (d, row["n_measurements"]),
                        xytext=(8 if d == x.min() else -8, -4), textcoords="offset points",
                        ha="left" if d == x.min() else "right", va="top", fontsize=8.5, color=INK)
        thr = C.COVERAGE_MIN * C.EXPECTED_PER_DAY
        ax.axhline(thr, color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=1)
        ax.text(0.08, thr - 3, f"geçerlilik eşiği: %95 × 144 = {fmt_num(thr, 1)} → en az 137 ölçüm", transform=ax.get_yaxis_transform(),
                color=INK2, fontsize=8.5, ha="left", va="top")
        ax.set_ylim(0, 160)
        ax.set_ylabel("Günlük ölçüm sayısı")
        _date_axis(ax)
        _style(ax)
        ax.legend(loc="lower center", ncols=2, bbox_to_anchor=(0.5, 0.02))
        _title(fig, "Günlük ölçüm kapsaması: beklenen 144 ölçüm / gün (10 dakikalık aralık)")
        path = _save(fig, "01_olcum_kapsamasi.png")
    inv = daily[~daily["is_valid_day"]]
    return {"file": path, "n_valid": int(v.sum()), "n_invalid": int((~v).sum()),
            "invalid": [{"date": d.strftime("%Y-%m-%d"), "n": int(r["n_measurements"]),
                         "coverage": float(r["coverage_ratio"])} for d, r in inv.iterrows()],
            "n_full_coverage": int((daily["n_measurements"] == C.EXPECTED_PER_DAY).sum())}


def fig_timeseries(daily: pd.DataFrame, ft: pd.DataFrame, split: dict) -> dict:
    y = daily[C.TARGET]
    roll = y.shift(1).rolling(7, min_periods=7).mean()  # tahmin anında bilinen 7 günlük ortalama
    with mpl.rc_context(RC):
        fig, ax = _new((11, 4.3))
        tones = {"train": ("#f6f6f6", "Eğitim"), "val": ("#ececec", "Doğrulama"), "test": ("#e2e2e2", "Test")}
        for k, (col, lab) in tones.items():
            s, e = pd.Timestamp(split[k]["start"]), pd.Timestamp(split[k]["end"])
            ax.axvspan(s - pd.Timedelta(hours=12), e + pd.Timedelta(hours=12), color=col, zorder=0, lw=0)
            ax.text(s + (e - s) / 2, 0.985, f"{lab}\n{split[k]['n']} gün", transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=8.5, color=INK2)
        ax.plot(y.index, y.values, color=S1, lw=1.6, label="Günlük tüketim (kWh)", zorder=3)
        ax.plot(roll.index, roll.values, color=S2, lw=2.0, label="Son 7 günün ortalaması (tahmin anında bilinen)", zorder=4)
        inv = daily[~daily["is_valid_day"]]
        ax.scatter(inv.index, inv["energy_kwh_observed"], marker="X", s=44, color=CRITICAL, zorder=5,
                   edgecolor=SURFACE, linewidth=1.0, label="Kısmi gün (dışlandı; kısmi toplam)")
        hol = ft[(ft["is_holiday"] == 1)]
        hol = hol[(hol.index >= y.index.min()) & (hol.index <= y.index.max())]
        ymin = 0
        for d, r in hol.iterrows():
            ax.plot([d], [ymin + 0.6], marker="^", ms=6, color=INK2, zorder=5)
        imax, imin = y.idxmax(), y.idxmin()
        for d, txt, off in [(imax, f"en yüksek {fmt_num(y[imax], 2)} kWh\n{imax.day} {C.TR_MONTHS_SHORT[imax.month]}", (8, 0)),
                            (imin, f"en düşük {fmt_num(y[imin], 2)} kWh\n{imin.day} {C.TR_MONTHS_SHORT[imin.month]}", (8, -2))]:
            ax.scatter([d], [y[d]], s=40, color=S1, edgecolor=SURFACE, linewidth=1.5, zorder=6)
            ax.annotate(txt, (d, y[d]), xytext=off, textcoords="offset points", fontsize=8.5, color=INK,
                        va="center")
        first_valid = daily.index[daily["is_valid_day"]].min()
        ws = pd.Timestamp(split["train"]["start"])
        ax.text(first_valid + (ws - first_valid) / 2, 0.985, "ısınma\n7 gün", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=8, color=INK2)
        ax.set_ylim(0, max(32, float(y.max()) + 6))
        ax.set_ylabel("kWh / gün")
        _date_axis(ax)
        _style(ax)
        handles, labels = ax.get_legend_handles_labels()
        handles.append(Line2D([], [], marker="^", ls="", color=INK2, ms=6))
        labels.append("Belçika resmî tatili")
        fig.legend(handles, labels, loc="outside lower center", ncols=4, fontsize=8.5)
        _title(fig, "Günlük cihaz tüketimi (daily_energy_kwh) ve kronolojik bölme")
        path = _save(fig, "02_gunluk_zaman_serisi.png")
    valid = y.dropna()
    monthly = valid.groupby(valid.index.month).mean()
    return {"file": path, "max_date": imax.strftime("%Y-%m-%d"), "max": float(y[imax]),
            "min_date": imin.strftime("%Y-%m-%d"), "min": float(y[imin]), "mean": float(valid.mean()),
            "std": float(valid.std()), "cv_pct": float(100 * valid.std() / valid.mean()),
            "monthly_mean": {C.TR_MONTHS[int(k)]: float(v) for k, v in monthly.items()},
            "holidays": [(d.strftime("%Y-%m-%d"), r["holiday_name"]) for d, r in hol.iterrows()]}


def fig_distribution(daily: pd.DataFrame) -> dict:
    y = daily[C.TARGET].dropna()
    q1, med, q3 = y.quantile([0.25, 0.5, 0.75])
    iqr = q3 - q1
    lo_f, hi_f = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    out = y[(y < lo_f) | (y > hi_f)].sort_values(ascending=False)
    with mpl.rc_context(RC):
        fig, (axb, axh) = _new((10.5, 4.8), 2, 1, sharex=True, gridspec_kw={"height_ratios": [1, 3.2]})
        bins = np.arange(np.floor(y.min()) - 1, np.ceil(y.max()) + 2, 1.0)
        counts, _, _ = axh.hist(y, bins=bins, color=S1, edgecolor=SURFACE, linewidth=1.5)
        axh.set_ylim(0, float(counts.max()) * 1.32)
        for val, lab, ypos in [(q1, f"Q1 {fmt_num(q1, 1)}", 0.99), (med, f"medyan {fmt_num(med, 1)}", 0.91),
                               (q3, f"Q3 {fmt_num(q3, 1)}", 0.99), (hi_f, f"üst çit {fmt_num(hi_f, 1)}", 0.99)]:
            _refline(axh, val, lab, ypos=ypos)
        axh.set_xlabel("Günlük tüketim (kWh)")
        axh.set_ylabel("Gün sayısı")
        axh.yaxis.set_major_locator(MaxNLocator(integer=True))
        _style(axh, xfmt=True)
        bp = _hbox(axb, y, widths=0.5, whis=1.5, patch_artist=True, showfliers=False)
        for b in bp["boxes"]:
            b.set(facecolor="#d5e8dc", edgecolor=S1, linewidth=1.2)
        for k in ("whiskers", "caps"):
            for el in bp[k]:
                el.set(color=S1, linewidth=1.2)
        for el in bp["medians"]:
            el.set(color=INK, linewidth=1.6)
        axb.scatter(out.values, np.ones(len(out)), s=38, color=S2, edgecolor=SURFACE, linewidth=1.2, zorder=4)
        for i, (d, v) in enumerate(out.items()):
            axb.annotate(f"{d.day} {C.TR_MONTHS_SHORT[d.month]}", (v, 1), xytext=(0, 9 if i % 2 == 0 else -14),
                         textcoords="offset points", ha="center", fontsize=8, color=INK)
        axb.set_yticks([])
        axb.spines["left"].set_visible(False)
        axb.set_title(f"Kutu grafiği: turuncu noktalar IQR kuralına göre aykırı günler ({len(out)} gün)")
        _title(fig, f"Günlük hedefin dağılımı ({len(y)} geçerli gün)")
        path = _save(fig, "03_hedef_dagilimi.png")
    skew = float(((y - y.mean()) ** 3).mean() / y.std(ddof=0) ** 3)
    return {"file": path, "n": int(len(y)), "q1": float(q1), "median": float(med), "q3": float(q3),
            "iqr": float(iqr), "lo_fence": float(lo_f), "hi_fence": float(hi_f), "mean": float(y.mean()),
            "std": float(y.std()), "min": float(y.min()), "max": float(y.max()), "skew": skew,
            "outliers": [(d.strftime("%Y-%m-%d"), C.TR_DAYS[d.dayofweek], float(v)) for d, v in out.items()]}


def _perm_test_diff(a, b, n=10000, seed=C.RANDOM_STATE) -> float:
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    obs = abs(a.mean() - b.mean())
    pooled = np.concatenate([a, b])
    cnt = 0
    for _ in range(n):
        rng.shuffle(pooled)
        if abs(pooled[:len(a)].mean() - pooled[len(a):].mean()) >= obs - 1e-12:
            cnt += 1
    return (cnt + 1) / (n + 1)


def fig_weekday(daily: pd.DataFrame) -> dict:
    y = daily[C.TARGET].dropna()
    dow = y.index.dayofweek
    groups = [y[dow == d].to_numpy() for d in range(7)]
    with mpl.rc_context(RC):
        fig, ax = _new((10.5, 4.4))
        cols = [S1] * 5 + [S2] * 2
        washes = ["#d5e8dc"] * 5 + ["#f6d3d8"] * 2
        bp = ax.boxplot(groups, positions=range(7), widths=0.45, patch_artist=True, showfliers=False, whis=1.5)
        for i, b in enumerate(bp["boxes"]):
            b.set(facecolor=washes[i], edgecolor=cols[i], linewidth=1.2)
        for i in range(7):
            for el in (bp["whiskers"][2 * i], bp["whiskers"][2 * i + 1], bp["caps"][2 * i], bp["caps"][2 * i + 1]):
                el.set(color=cols[i], linewidth=1.2)
            bp["medians"][i].set(color=INK, linewidth=1.6)
        rng = np.random.default_rng(0)
        for i, g in enumerate(groups):
            ax.scatter(i + rng.uniform(-0.16, 0.16, len(g)), g, s=12, color=cols[i], alpha=0.55,
                       edgecolor="none", zorder=3)
            ax.text(i, float(np.max(g)) + 0.8, f"ort. {fmt_num(np.mean(g), 1)}", ha="center", fontsize=8.5, color=INK)
        ax.set_xticks(range(7), [f"{C.TR_DAYS[i]}\n(n={len(groups[i])})" for i in range(7)])
        ax.set_ylabel("Günlük tüketim (kWh)")
        ax.set_ylim(0, float(y.max()) + 3)
        _style(ax)
        ax.legend(handles=[Patch(facecolor="#d5e8dc", edgecolor=S1, label="Hafta içi"),
                           Patch(facecolor="#f6d3d8", edgecolor=S2, label="Hafta sonu")],
                  loc="lower right", ncols=2)
        wd, we = y[dow < 5], y[dow >= 5]
        p = _perm_test_diff(wd, we)
        _title(fig, "Haftanın günlerine göre günlük tüketim")
        ax.set_title(f"Hafta içi ort. {fmt_num(wd.mean(), 2)} kWh · hafta sonu ort. {fmt_num(we.mean(), 2)} kWh · "
                     f"fark {fmt_num(we.mean() - wd.mean(), 2)} kWh (permütasyon testi p = {fmt_num(p, 2)})")
        path = _save(fig, "04_haftanin_gunleri.png")
    means = {C.TR_DAYS[i]: float(np.mean(g)) for i, g in enumerate(groups)}
    medians = {C.TR_DAYS[i]: float(np.median(g)) for i, g in enumerate(groups)}
    return {"file": path, "means": means, "medians": medians, "weekday_mean": float(wd.mean()),
            "weekend_mean": float(we.mean()), "weekday_median": float(wd.median()), "weekend_median": float(we.median()),
            "n_weekday": int(len(wd)), "n_weekend": int(len(we)), "perm_p": float(p),
            "max_day": max(means, key=means.get), "min_day": min(means, key=means.get)}


def fig_weather(daily: pd.DataFrame) -> dict:
    d = daily[daily["is_valid_day"]].copy()
    full = daily.copy()
    y = full[C.TARGET]
    panels = [
        ("t_out_mean", 0, "Aynı gün dış sıcaklık ort. (°C)", "aynı gün · tahmin anında BİLİNMEZ"),
        ("t_out_mean", 1, "Önceki gün dış sıcaklık ort. (°C)", "önceki gün · tahmin anında bilinir"),
        ("lights_kwh", 0, "Aynı gün aydınlatma (kWh)", "aynı gün · tahmin anında BİLİNMEZ"),
        ("lights_kwh", 1, "Önceki gün aydınlatma (kWh)", "önceki gün · tahmin anında bilinir"),
    ]
    stats = {}
    with mpl.rc_context(RC):
        fig, axes = _new((10.5, 7.2), 2, 2, sharey=True)
        for ax, (col, lag, xlabel, note) in zip(axes.ravel(), panels):
            x = full[col].shift(1) if lag == 1 else full[col]  # önceki gün (tahmin anında bilinen) ya da aynı gün
            m = y.notna() & x.notna()
            xv, yv = x[m].to_numpy(), y[m].to_numpy()
            rho, n = _spearman(xv, yv)
            r = float(np.corrcoef(xv, yv)[0, 1])
            ax.scatter(xv, yv, s=22, color=S1, edgecolor=SURFACE, linewidth=0.8, alpha=0.9, zorder=3)
            a, b = _ols(xv, yv)
            xs = np.linspace(xv.min(), xv.max(), 50)
            ax.plot(xs, a + b * xs, color=INK2, lw=1.4, zorder=4)
            ax.set_title(f"{note}   ρ = {fmt_num(rho, 2)}, n = {n}", fontsize=9)
            ax.set_xlabel(xlabel)
            _style(ax, xfmt=True)
            stats[f"{col}_lag{lag}"] = {"spearman": rho, "pearson": r, "n": n, "slope": float(b)}
        axes[0, 0].set_ylabel("Günlük tüketim (kWh)")
        axes[1, 0].set_ylabel("Günlük tüketim (kWh)")
        _title(fig, "Hava ve aydınlatma ile günlük tüketim ilişkisi (gri çizgi: doğrusal eğilim)")
        path = _save(fig, "05_hava_tuketim_iliskisi.png")
    # ek bilgi: HDD ve nem fazlası ile ilişki (aynı gün)
    for col in ["hdd", "moisture_excess_mean", "rh_out_mean", "press_mean"]:
        rho, n = _spearman(d[col].to_numpy(), d[C.TARGET].to_numpy())
        stats[f"{col}_lag0"] = {"spearman": rho, "n": n}
    return {"file": path, **stats}


def fig_hourly_heatmap(raw: pd.DataFrame, daily: pd.DataFrame) -> dict:
    valid_days = daily.index[daily["is_valid_day"]]
    r = raw[raw["date"].dt.normalize().isin(valid_days)]
    kw = r["Appliances"] * 6 / 1000.0  # Wh / 10 dk -> ortalama kW
    tab = kw.groupby([r["date"].dt.dayofweek, r["date"].dt.hour]).mean().unstack()
    cmap = LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)
    with mpl.rc_context(RC):
        fig, ax = _new((11, 3.9))
        im = ax.imshow(tab.to_numpy(), aspect="auto", cmap=cmap, vmin=0)
        ax.set_yticks(range(7), C.TR_DAYS)
        ax.set_xticks(range(0, 24, 2), [f"{h:02d}:00" for h in range(0, 24, 2)])
        ax.set_xlabel("Saat (kayıt zaman damgası)")
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(axis="y", length=0)
        pk = np.unravel_index(np.nanargmax(tab.to_numpy()), tab.shape)
        ax.scatter([pk[1]], [pk[0]], s=140, facecolor="none", edgecolor=SURFACE, linewidth=1.8)
        ax.set_title(f"Halka: en yüksek hücre ({C.TR_DAYS[pk[0]]} {pk[1]:02d}:00, {fmt_num(tab.iat[pk], 2)} kW)")
        cb = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.01)
        cb.set_label("Ortalama güç (kW)", color=INK2)
        cb.formatter = TR_FMT
        cb.update_ticks()
        cb.outline.set_visible(False)
        _title(fig, "Saat x haftanın günü: ortalama cihaz gücü (geçerli günler)")
        path = _save(fig, "06_saatlik_profil_isi_haritasi.png")
    hourly = kw.groupby(r["date"].dt.hour).mean()
    night = float(hourly.loc[[0, 1, 2, 3, 4, 5]].mean())
    return {"file": path, "peak_day": C.TR_DAYS[pk[0]], "peak_hour": int(pk[1]), "peak_kw": float(tab.iat[pk]),
            "night_base_kw": night, "evening_peak_hour": int(hourly.idxmax()), "evening_peak_kw": float(hourly.max()),
            "morning_peak_kw": float(hourly.loc[9:12].max()), "morning_peak_hour": int(hourly.loc[9:12].idxmax()),
            "share_17_20": float(r.loc[r["date"].dt.hour.between(17, 20), "Appliances"].sum() / r["Appliances"].sum())}


def fig_acf(daily: pd.DataFrame) -> dict:
    y = daily[C.TARGET]
    lags = list(range(1, 22))
    acf = [float(y.autocorr(lag=k)) for k in lags]
    n = int(y.notna().sum())
    band = 1.96 / np.sqrt(n)
    with mpl.rc_context(RC):
        fig, (a1, a2) = _new((11, 4.0), 1, 2, gridspec_kw={"width_ratios": [1.5, 1]})
        a1.axhspan(-band, band, color=INK2, alpha=WASH, lw=0)
        a1.text(21.4, band, f"±{fmt_num(band, 2)} (%95 sınırı)", fontsize=8, color=INK2, ha="right", va="bottom")
        a1.vlines(lags, 0, acf, color=S1, lw=2)
        a1.scatter(lags, acf, s=26, color=S1, edgecolor=SURFACE, linewidth=1.2, zorder=3)
        a1.axhline(0, color=AXIS, lw=0.8)
        for k in (1, 7):
            a1.annotate(f"gecikme {k}: {fmt_num(acf[k - 1], 2)}", (k, acf[k - 1]), xytext=(4, 10),
                        textcoords="offset points", fontsize=8.5, color=INK)
        a1.set_xticks([1, 7, 14, 21])
        a1.set_xlabel("Gecikme (gün)")
        a1.set_ylabel("Otokorelasyon")
        a1.set_ylim(-0.45, 0.45)
        a1.set_title("Otokorelasyon fonksiyonu (geçerli günler)")
        _style(a1)
        x1 = y.shift(1)
        m = y.notna() & x1.notna()
        a2.scatter(x1[m], y[m], s=20, color=S1, edgecolor=SURFACE, linewidth=0.8)
        a, b = _ols(x1[m].to_numpy(), y[m].to_numpy())
        xs = np.linspace(x1[m].min(), x1[m].max(), 20)
        a2.plot(xs, a + b * xs, color=INK2, lw=1.4)
        r1 = float(np.corrcoef(x1[m], y[m])[0, 1])
        a2.set_xlabel("Dünkü tüketim y(t-1), kWh")
        a2.set_ylabel("Bugünkü tüketim y(t), kWh")
        a2.set_title(f"y(t) ~ y(t-1): r = {fmt_num(r1, 2)}, R² = {fmt_num(r1 ** 2, 3)}")
        _style(a2, xfmt=True)
        _title(fig, "Geçmiş tüketimin sinyal gücü")
        path = _save(fig, "07_otokorelasyon.png")
    return {"file": path, "acf": dict(zip(lags, acf)), "band": float(band), "n": n, "lag1_r": r1,
            "lag1_r2": r1 ** 2, "neg_lags_2_6": [k for k in range(2, 7) if acf[k - 1] < 0],
            "min_acf_2_6": float(min(acf[1:6])), "n_significant": int(sum(abs(v) > band for v in acf))}


def fig_ranges(raw: pd.DataFrame, quality: dict | None = None) -> dict:
    tcols = C.INDOOR_T + ["T6", "T_out"]
    hcols = C.INDOOR_RH + ["RH_6", "RH_out"]
    color_of = lambda c: S2 if c in ("T6", "RH_6") else (S3 if c in ("T_out", "RH_out") else S1)  # noqa: E731
    wash_of = lambda c: "#f6d3d8" if c in ("T6", "RH_6") else ("#f8e7c9" if c in ("T_out", "RH_out") else "#d5e8dc")  # noqa: E731
    with mpl.rc_context(RC):
        fig, (a1, a2) = _new((11, 4.6), 1, 2)
        for ax, cols, ylabel in [(a1, tcols, "Sıcaklık (°C)"), (a2, hcols, "Bağıl nem (%)")]:
            bp = ax.boxplot([raw[c].to_numpy() for c in cols], positions=range(len(cols)), widths=0.5,
                            patch_artist=True, whis=(0, 100), showfliers=False)
            for i, c in enumerate(cols):
                bp["boxes"][i].set(facecolor=wash_of(c), edgecolor=color_of(c), linewidth=1.1)
                for el in (bp["whiskers"][2 * i], bp["whiskers"][2 * i + 1], bp["caps"][2 * i], bp["caps"][2 * i + 1]):
                    el.set(color=color_of(c), linewidth=1.1)
                bp["medians"][i].set(color=INK, linewidth=1.4)
            ax.set_xticks(range(len(cols)), cols, rotation=0, fontsize=8.5)
            ax.set_ylabel(ylabel)
            _style(ax)
        low = raw["RH_6"] < C.PLAUSIBILITY["rh6_suspicious_below"]
        a2.annotate(f"RH_6 < %5: {int(low.sum()):,} kayıt\n(şüpheli; istasyon RH_out min %{raw['RH_out'].min():g})".replace(",", "."),
                    (8, 1.5), xytext=(-150, 18), textcoords="offset points", fontsize=8.5, color=INK,
                    arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8})
        a1.set_title("Kutular çeyrekleri, bıyıklar min-max aralığını gösterir")
        fig.legend(handles=[Patch(facecolor="#d5e8dc", edgecolor=S1, label="İç ortam odaları"),
                            Patch(facecolor="#f6d3d8", edgecolor=S2, label="Bina dışı kuzey cephe sensörü (T6/RH_6)"),
                            Patch(facecolor="#f8e7c9", edgecolor=S3, label="Meteoroloji istasyonu (T_out/RH_out)")],
                   loc="outside lower center", ncols=3)
        _title(fig, "İç / dış sıcaklık ve nem aralıkları (10 dakikalık ham ölçümler)")
        path = _save(fig, "08_sicaklik_nem_araliklari.png")
    return {"file": path, "rh6_low": int(low.sum()),
            "indoor_t_min": float(raw[C.INDOOR_T].min().min()), "indoor_t_max": float(raw[C.INDOOR_T].max().max()),
            "indoor_rh_min": float(raw[C.INDOOR_RH].min().min()), "indoor_rh_max": float(raw[C.INDOOR_RH].max().max()),
            "t_out_min": float(raw["T_out"].min()), "t_out_max": float(raw["T_out"].max()),
            "rh5_max": float(raw["RH_5"].max())}


def fig_feature_correlations(train: pd.DataFrame) -> dict:
    feats = HISTORY_FEATURES + ["is_weekend", "is_holiday"] + PREV_WEATHER + PREV_INDOOR + PREV_OPS
    rows = []
    for f in feats:
        rho, n = _spearman(train[f].to_numpy(dtype=float), train[C.TARGET].to_numpy(dtype=float))
        rows.append((f, rho))
    df = pd.DataFrame(rows, columns=["feature", "rho"]).dropna().sort_values("rho")
    n = len(train)
    thr = 1.96 / np.sqrt(n - 1)
    with mpl.rc_context(RC):
        fig, ax = _new((10, 7.2))
        colors = [S1 if v >= 0 else NEG for v in df["rho"]]
        ax.barh(df["feature"], df["rho"], height=0.6, color=colors)
        for v in (-thr, thr):
            ax.axvline(v, color=INK2, lw=1.2, ls=(0, (6, 4)))
        ax.text(thr, 1.0, f"±{fmt_num(thr, 2)}: yaklaşık %95\nanlamlılık sınırı ", transform=ax.get_xaxis_transform(),
                fontsize=8.5, color=INK2, va="bottom", ha="right")
        ax.axvline(0, color=AXIS, lw=0.8)
        ax.set_xlabel("Spearman ρ (hedef ile; yalnızca eğitim dönemi)")
        ax.tick_params(axis="y", labelsize=8.5)
        _style(ax, ygrid=False, xgrid=True, yfmt=False, xfmt=True)
        ax.legend(handles=[Patch(color=S1, label="pozitif ilişki"), Patch(color=NEG, label="negatif ilişki")],
                  loc="lower right")
        _title(fig, f"Üretim özelliklerinin hedefle sıra korelasyonu (eğitim: {n} gün)")
        path = _save(fig, "09_ozellik_korelasyonlari_egitim.png")
    top = df.reindex(df["rho"].abs().sort_values(ascending=False).index).head(6)
    return {"file": path, "n_train": n, "threshold": float(thr),
            "n_significant": int((df["rho"].abs() > thr).sum()),
            "significant": [(r.feature, float(r.rho)) for r in df[df["rho"].abs() > thr].itertuples()],
            "top": [(r.feature, float(r.rho)) for r in top.itertuples()]}


# ---------------------------------------------------------------------------
# Model görselleri
# ---------------------------------------------------------------------------
def _short_label(r) -> str:
    if r["kind"] == "baseline":
        return {"naive_lag1": "Naive lag_1", "naive_lag7": "Naive lag_7", "ma7": "MA7 (7 gün ort.)"}[r["family"]]
    fam = C.FAMILY_LABELS[r["family"]]
    fs = r["feature_set"].split("_")[0]
    return f"{fam} · {fs}" + (" (senaryo)" if r["kind"] == "scenario" else "")


def fig_model_comparison(exp: pd.DataFrame, sel: dict) -> dict:
    df = exp.copy()
    df["short"] = df.apply(_short_label, axis=1)
    df = df.sort_values("dev_mae", ascending=False)
    ma7 = float(df.loc[df["family"] == "ma7", "dev_mae"].iloc[0])
    with mpl.rc_context(RC):
        fig, ax = _new((10.5, 7.2))
        colors = []
        for _, r in df.iterrows():
            if r["exp_id"] == sel["selected_exp_id"]:
                colors.append(S1)
            elif r["kind"] == "baseline":
                colors.append(S2)
            elif r["kind"] == "scenario":
                colors.append("#e3e3e3")
            else:
                colors.append(CONTEXT)
        ax.barh(df["short"], df["dev_mae"], height=0.62, color=colors)
        for i, (_, r) in enumerate(df.iterrows()):
            ax.text(r["dev_mae"] + 0.03, i, fmt_num(r["dev_mae"], 2), va="center", fontsize=8.5, color=INK,
                    bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 0.6})
        _refline(ax, ma7, f"MA7 baseline {fmt_num(ma7, 2)}", ypos=1.0)
        ax.set_xlim(0, float(df["dev_mae"].max()) * 1.12)
        ax.set_xlabel("Geliştirme dönemi MAE (kWh) · 61 örneklem-dışı gün (4 iç kat + doğrulama)")
        ax.tick_params(axis="y", labelsize=8.5)
        _style(ax, ygrid=False, xgrid=True, yfmt=False, xfmt=True)
        fig.legend(handles=[Patch(color=S1, label="Seçilen model"), Patch(color=S2, label="Baseline"),
                            Patch(color=CONTEXT, label="Diğer adaylar"),
                            Patch(color="#e3e3e3", label="Senaryo (hedef gün havası; tahmin anında yok)")],
                   loc="outside lower center", ncols=4, fontsize=8.5)
        _title(fig, "Model karşılaştırması: geliştirme dönemi MAE (düşük daha iyi)")
        path = _save(fig, "10_model_karsilastirma_gelistirme.png")
    return {"file": path, "ranking": df.sort_values("dev_mae")[["exp_id", "short", "dev_mae"]].values.tolist()}


def fig_actual_vs_pred(pred: pd.DataFrame, sel: dict, eval_sum: dict) -> dict:
    y, p, nb = pred["actual_kwh"], pred["pred_kwh"], pred["naive_pred_kwh"]
    lim = (min(y.min(), p.min(), nb.min()) - 1.5, max(y.max(), p.max(), nb.max()) + 1.5)
    with mpl.rc_context(RC):
        fig, ax = _new((7.4, 6.6))
        ax.plot(lim, lim, color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=1)
        ax.text(lim[1] - 0.3, lim[1] - 0.9, "y = x (mükemmel tahmin)", ha="right", va="top", fontsize=8.5,
                color=INK2, rotation=45, rotation_mode="anchor", transform_rotates_text=True)
        ax.scatter(y, nb, s=30, color=S2, edgecolor=SURFACE, linewidth=1.0, zorder=3,
                   label=f"Naive baseline ({sel['naive_primary']})")
        ax.scatter(y, p, s=44, color=S1, edgecolor=SURFACE, linewidth=1.4, zorder=4, label="Seçilen model (Ridge · F1)")
        for _, r in pred.sort_values("abs_error_kwh", ascending=False).head(3).iterrows():
            d = pd.Timestamp(r["date"])
            ax.annotate(f"{d.day} {C.TR_MONTHS_SHORT[d.month]}", (r["actual_kwh"], r["pred_kwh"]), xytext=(6, -12),
                        textcoords="offset points", fontsize=8.5, color=INK)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect("equal")
        ax.set_xlabel("Gerçekleşen (kWh)")
        ax.set_ylabel("Tahmin (kWh)")
        _style(ax, xgrid=True, xfmt=True)
        ax.legend(loc="upper left")
        sm = eval_sum["selected_metrics"]
        ax.set_title(f"Seçilen model: MAE {fmt_num(sm['mae'], 2)} · RMSE {fmt_num(sm['rmse'], 2)} kWh")
        _title(fig, f"Final test: gerçekleşen ve tahmin ({eval_sum['n_test']} gün)")
        path = _save(fig, "11_gercek_vs_tahmin_test.png")
    r = float(np.corrcoef(y, p)[0, 1])
    return {"file": path, "r": r, "pred_min": float(p.min()), "pred_max": float(p.max()),
            "actual_min": float(y.min()), "actual_max": float(y.max()), "pred_std": float(p.std()),
            "actual_std": float(y.std())}


def fig_error_over_time(pred: pd.DataFrame) -> dict:
    d = pd.to_datetime(pred["date"])
    with mpl.rc_context(RC):
        fig, (a1, a2) = _new((11, 6.0), 2, 1, sharex=True, gridspec_kw={"height_ratios": [2.1, 1.3]})
        a1.fill_between(d, pred["pi_low_kwh"], pred["pi_high_kwh"], color=S1, alpha=WASH + 0.02, lw=0,
                        label="%80 tahmin aralığı")
        a1.plot(d, pred["actual_kwh"], color=INK, lw=1.6, marker="o", ms=4.5, label="Gerçekleşen")
        a1.plot(d, pred["pred_kwh"], color=S1, lw=2.0, marker="o", ms=4.5, label="Tahmin (seçilen model)")
        a1.set_ylabel("kWh / gün")
        a1.set_ylim(0, max(pred["actual_kwh"].max(), pred["pi_high_kwh"].max()) + 3)
        _style(a1)
        a1.legend(loc="upper left", ncols=3)
        e = pred["error_kwh"]
        a2.bar(d, e, width=0.6, color=np.where(e > 0, S1, NEG))
        a2.axhline(0, color=AXIS, lw=0.8)
        for _, r in pred.sort_values("abs_error_kwh", ascending=False).head(3).iterrows():
            a2.text(pd.Timestamp(r["date"]), r["error_kwh"] + (0.4 if r["error_kwh"] > 0 else -0.4),
                    fmt_num(r["error_kwh"], 1), ha="center", va="bottom" if r["error_kwh"] > 0 else "top",
                    fontsize=8.5, color=INK)
        a2.set_ylabel("Hata = tahmin - gerçek (kWh)")
        a2.set_ylim(min(e.min() - 2.5, -3), max(e.max() + 2.5, 3))
        _style(a2)
        _date_axis(a2, interval=2)
        a2.legend(handles=[Patch(color=S1, label="fazla tahmin (+)"), Patch(color=NEG, label="eksik tahmin (−)")],
                  loc="lower left", ncols=2)
        _title(fig, "Final test: zaman içinde tahmin ve hata")
        path = _save(fig, "12_zaman_icinde_hata_test.png")
    return {"file": path, "n_over": int((e > 0).sum()), "n_under": int((e < 0).sum()),
            "n_outside_pi": int(((pred["actual_kwh"] < pred["pi_low_kwh"]) | (pred["actual_kwh"] > pred["pi_high_kwh"])).sum())}


def fig_error_distribution(pred: pd.DataFrame, dev_oos: pd.DataFrame, eval_sum: dict, sel: dict) -> dict:
    e = pred["error_kwh"].to_numpy()
    en = (pred["naive_pred_kwh"] - pred["actual_kwh"]).to_numpy()
    ed = (dev_oos["selected_pred"] - dev_oos["y_true"]).to_numpy()
    lo = np.floor(min(e.min(), en.min(), ed.min())) - 1
    hi = np.ceil(max(e.max(), en.max(), ed.max())) + 1
    bins = np.arange(lo, hi + 1.5, 1.5)
    with mpl.rc_context(RC):
        fig, (a1, a2) = _new((11, 4.2), 1, 2, sharex=True)
        c1, _, _ = a1.hist(e, bins=bins, color=S1, edgecolor=SURFACE, linewidth=1.5, label=f"Seçilen model (n={len(e)})")
        c2, _, _ = a1.hist(en, bins=bins, histtype="step", color=S2, linewidth=2.0, label=f"Naive {sel['naive_primary']}")
        a1.set_ylim(0, max(c1.max(), c2.max()) * 1.4)
        _refline(a1, 0, "0 ", ypos=0.99, ha="right")
        _refline(a1, float(e.mean()), f"ort. hata {fmt_num(e.mean(), 2)}", ypos=0.92)
        a1.set_title("Final test (20 gün)")
        a1.set_xlabel("Hata = tahmin - gerçek (kWh)")
        a1.set_ylabel("Gün sayısı")
        a1.yaxis.set_major_locator(MaxNLocator(integer=True))
        _style(a1, xfmt=True)
        a1.legend(loc="upper right", fontsize=8.5)
        c3, _, _ = a2.hist(ed, bins=bins, color=CONTEXT_DARK, edgecolor=SURFACE, linewidth=1.5,
                           label=f"Seçilen model, geliştirme (n={len(ed)})")
        a2.set_ylim(0, c3.max() * 1.4)
        _refline(a2, 0, " 0", ypos=0.99)
        _refline(a2, float(ed.mean()), f"ort. hata {fmt_num(ed.mean(), 2)} ", ypos=0.92, ha="right")
        a2.set_title("Geliştirme dönemi örneklem-dışı (61 gün) · bağlam için")
        a2.set_xlabel("Hata = tahmin - gerçek (kWh)")
        a2.yaxis.set_major_locator(MaxNLocator(integer=True))
        _style(a2, xfmt=True)
        a2.legend(loc="upper right", fontsize=8.5)
        _title(fig, "Hata dağılımı: sola uzun kuyruk = yüksek günlerde eksik tahmin")
        path = _save(fig, "13_hata_dagilimi_test.png")
    skew = float(((e - e.mean()) ** 3).mean() / e.std() ** 3)
    skew_dev = float(((ed - ed.mean()) ** 3).mean() / ed.std() ** 3)
    return {"file": path, "test_mean": float(e.mean()), "test_std": float(e.std(ddof=1)), "test_skew": skew,
            "dev_mean": float(ed.mean()), "dev_std": float(ed.std(ddof=1)), "dev_skew": skew_dev,
            "test_median": float(np.median(e)), "dev_min": float(ed.min()), "dev_max": float(ed.max())}


def fig_group_errors(groups: pd.DataFrame, sel: dict) -> dict:
    order = ["Düşük", "Orta", "Yüksek"]
    models = list(dict.fromkeys(groups["Model"]))
    colors = [S1, S2, S3]
    with mpl.rc_context(RC):
        fig, (a1, a2) = _new((11, 4.2), 1, 2)
        w = 0.24
        for j, m in enumerate(models):
            g = groups[groups["Model"] == m].set_index("Grup").reindex(order)
            x = np.arange(3) + (j - 1) * w
            a1.bar(x, g["MAE (kWh)"], width=w * 0.9, color=colors[j], label=m)
            a2.bar(x, g["Ortalama hata (kWh)"], width=w * 0.9, color=colors[j], label=m)
            for xi, v in zip(x, g["MAE (kWh)"]):
                a1.text(xi, v + 0.15, fmt_num(v, 1), ha="center", va="bottom", fontsize=8, color=INK)
            for xi, v in zip(x, g["Ortalama hata (kWh)"]):
                a2.text(xi, v + (0.2 if v >= 0 else -0.2), fmt_num(v, 1), ha="center",
                        va="bottom" if v >= 0 else "top", fontsize=8, color=INK)
        n = groups[groups["Model"] == models[0]].set_index("Grup").reindex(order)["Gün"].fillna(0).astype(int)
        labels = [f"{g}\n(n={n[g]})" for g in order]
        for ax in (a1, a2):
            ax.set_xticks(range(3), labels)
            _style(ax)
        a2.axhline(0, color=AXIS, lw=0.8)
        a1.set_ylabel("MAE (kWh)")
        a2.set_ylabel("Ortalama hata = tahmin - gerçek (kWh)")
        a1.set_title(f"Gruplar eğitim eşikleriyle: düşük ≤ {fmt_num(sel['low_threshold_kwh'], 1)}, "
                     f"yüksek ≥ {fmt_num(sel['high_threshold_kwh'], 1)} kWh")
        a2.set_title("Negatif değer = sistematik eksik tahmin")
        a1.legend(loc="upper left", fontsize=8.5)
        lo = float(groups["Ortalama hata (kWh)"].min())
        hi = float(groups["Ortalama hata (kWh)"].max())
        a2.set_ylim(lo - 2, hi + 2)
        _title(fig, "Final test: düşük / orta / yüksek tüketimli günlerde hata")
        path = _save(fig, "14_yuksek_dusuk_gun_hatalari.png")
    return {"file": path}


def fig_feature_effect(perm: pd.DataFrame, coefs: pd.DataFrame, sel: dict) -> dict:
    p = perm.sort_values("mae_increase_kwh").tail(15)
    c = coefs.copy()
    c = c.reindex(c["coef_kwh"].abs().sort_values().index).tail(15)
    with mpl.rc_context(RC):
        fig, (a1, a2) = _new((11, 4.8), 1, 2)
        a1.barh(p["feature"], p["mae_increase_kwh"], height=0.6, color=S1, xerr=p["std_kwh"],
                error_kw={"ecolor": INK2, "elinewidth": 1.0, "capsize": 2})
        a1.axvline(0, color=AXIS, lw=0.8)
        a1.set_xlabel("Karıştırınca MAE artışı (kWh) · çubuk: ±1 std")
        a1.set_title("Permutation importance (geliştirme katları, 30 tekrar)")
        _style(a1, ygrid=False, xgrid=True, yfmt=False, xfmt=True)
        a2.barh(c["feature"], c["coef_kwh"], height=0.6, color=[S1 if v >= 0 else NEG for v in c["coef_kwh"]])
        a2.axvline(0, color=AXIS, lw=0.8)
        a2.set_xlabel("Katsayı (kWh / 1 standart sapma artış)")
        a2.set_title(f"Standartlaştırılmış Ridge katsayıları ({sel['coef_source_exp_id']})")
        _style(a2, ygrid=False, xgrid=True, yfmt=False, xfmt=True)
        a2.legend(handles=[Patch(color=S1, label="tahmini artırır"), Patch(color=NEG, label="tahmini azaltır")],
                  loc="lower right", fontsize=8.5)
        _title(fig, "Seçilen modelde özellik etkisi (ilişki yönü; nedensellik değildir)")
        path = _save(fig, "15_ozellik_etkisi.png")
    return {"file": path, "perm_top": perm.head(5)[["feature", "mae_increase_kwh"]].values.tolist(),
            "coef_top": coefs.head(8)[["feature", "coef_kwh"]].values.tolist()}


def fig_case_profiles(raw: pd.DataFrame, cases: pd.DataFrame, train_dates: pd.DatetimeIndex) -> dict:
    tr = raw[raw["date"].dt.normalize().isin(train_dates)].copy()
    tr["tod"] = tr["date"].dt.hour * 6 + tr["date"].dt.minute // 10
    typical = (tr.assign(kw=tr["Appliances"] * 6 / 1000).groupby([tr["date"].dt.dayofweek, "tod"])["kw"].mean())
    with mpl.rc_context(RC):
        fig, axes = _new((11, 6.6), 2, 2, sharey=True)
        ymax = 0
        for ax, (_, cs) in zip(axes.ravel(), cases.iterrows()):
            d = pd.Timestamp(cs["Tarih"])
            day = raw[raw["date"].dt.normalize() == d]
            tod = (day["date"].dt.hour * 6 + day["date"].dt.minute // 10).to_numpy() / 6
            kw = day["Appliances"].to_numpy() * 6 / 1000
            ty = typical.loc[d.dayofweek]
            ax.plot(ty.index.to_numpy() / 6, ty.to_numpy(), color=CONTEXT_DARK, lw=1.4,
                    label="Eğitim dönemi, aynı haftanın günü ortalama profili")
            ax.plot(tod, kw, color=S1, lw=1.5, label="O günün 10 dk profili")
            ymax = max(ymax, float(kw.max()))
            ax.set_title(f"{cs['Kategori']}\n{d:%Y-%m-%d} {cs['Gün']} · gerçek {fmt_num(cs['Gerçek (kWh)'], 1)} · "
                         f"tahmin {fmt_num(cs['Tahmin (kWh)'], 1)} · hata {fmt_num(cs['Hata (kWh)'], 1)} kWh",
                         fontsize=9)
            ax.set_xticks(range(0, 25, 6), [f"{h:02d}:00" for h in range(0, 25, 6)])
            _style(ax)
        for ax in axes[:, 0]:
            ax.set_ylabel("Ortalama güç (kW)")
        for ax in axes.ravel():
            ax.set_ylim(0, ymax * 1.08)
        axes[0, 0].legend(loc="upper left", fontsize=8.5)
        _title(fig, "Vaka günleri: gün içi tüketim profili ve tipik profil")
        path = _save(fig, "16_vaka_gunleri_profil.png")
    return {"file": path}


# ---------------------------------------------------------------------------
# Ana akış
# ---------------------------------------------------------------------------
def run(raw: pd.DataFrame | None = None, daily: pd.DataFrame | None = None, ft: pd.DataFrame | None = None,
        verbose: bool = True) -> dict:
    from .data_loader import aggregate_daily, load_raw
    from .features import build_feature_table
    from .train import get_development_data

    C.ensure_dirs()
    raw = load_raw() if raw is None else raw
    daily = aggregate_daily(raw) if daily is None else daily
    ft = build_feature_table(daily) if ft is None else ft
    split = load_json(C.SPLIT_JSON_PATH)
    split_ts = {k: ({kk: pd.Timestamp(vv) if kk in ("start", "end") else vv for kk, vv in v.items()}
                    if isinstance(v, dict) else v) for k, v in split.items()}
    sel = load_json(C.SELECTION_JSON_PATH)
    exp = pd.read_csv(C.TABLES_DIR / "deney_tablosu.csv")
    train, _ = get_development_data(ft, split_ts)

    stats = {}
    stats["coverage"] = fig_coverage(daily)
    stats["timeseries"] = fig_timeseries(daily, ft, split)
    stats["distribution"] = fig_distribution(daily)
    stats["weekday"] = fig_weekday(daily)
    stats["weather"] = fig_weather(daily)
    stats["heatmap"] = fig_hourly_heatmap(raw, daily)
    stats["acf"] = fig_acf(daily)
    stats["ranges"] = fig_ranges(raw)
    stats["correlations"] = fig_feature_correlations(train)
    stats["model_comparison"] = fig_model_comparison(exp, sel)

    have_test = C.EVAL_JSON_PATH.exists()
    if have_test:
        ev = load_json(C.EVAL_JSON_PATH)
        pred = pd.read_csv(C.TABLES_DIR / "test_tahminleri.csv", parse_dates=["date"])
        groups = pd.read_csv(C.TABLES_DIR / "test_grup_hatalari.csv")
        cases = pd.read_csv(C.TABLES_DIR / "vaka_incelemeleri.csv")
        dev_oos = pd.read_csv(C.ARTIFACTS_DIR / "dev_oos_predictions.csv", parse_dates=["date"])
        stats["actual_vs_pred"] = fig_actual_vs_pred(pred, sel, ev)
        stats["error_time"] = fig_error_over_time(pred)
        stats["error_dist"] = fig_error_distribution(pred, dev_oos, ev, sel)
        stats["groups"] = fig_group_errors(groups, sel)
        stats["case_profiles"] = fig_case_profiles(raw, cases, train.index)
    perm = pd.read_csv(C.TABLES_DIR / "permutasyon_onemi.csv")
    coefs = pd.read_csv(C.TABLES_DIR / "dogrusal_katsayilar.csv")
    stats["feature_effect"] = fig_feature_effect(perm, coefs, sel)
    save_json(stats, C.FIGURE_STATS_PATH)
    if verbose:
        print(f"[görsel] {len(stats)} görsel üretildi -> {C.FIGURES_DIR.relative_to(C.PROJECT_ROOT)}")
    return stats


if __name__ == "__main__":
    run()
