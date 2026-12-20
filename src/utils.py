"""Ortak yardımcılar: metrikler, Türkçe sayı biçimi, JSON ve Markdown tablo üretimi."""
from __future__ import annotations

import hashlib
import json
import math
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from . import config as C


# ---------------------------------------------------------------------------
# Metrikler (hata = tahmin - gerçek; pozitif => fazla tahmin, negatif => eksik tahmin)
# ---------------------------------------------------------------------------
def regression_metrics(y_true: Iterable[float], y_pred: Iterable[float]) -> dict:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    err = yp - yt
    abs_err = np.abs(err)
    denom = np.sum(np.abs(yt))
    return {
        "n": int(yt.size),
        "mae": float(np.mean(abs_err)),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "wape_pct": float(100.0 * np.sum(abs_err) / denom) if denom > 0 else float("nan"),
        "bias": float(np.mean(err)),
        "median_ae": float(np.median(abs_err)),
        "max_abs_error": float(np.max(abs_err)),
        "share_over_pct": float(100.0 * np.mean(err > 0)),
        "mean_actual": float(np.mean(yt)),
    }


def improvement_pct(model_value: float, baseline_value: float) -> float:
    """Baseline'a göre yüzde iyileşme (pozitif = model daha iyi)."""
    if baseline_value == 0 or not np.isfinite(baseline_value):
        return float("nan")
    return float(100.0 * (baseline_value - model_value) / baseline_value)


# ---------------------------------------------------------------------------
# Türkçe biçimlendirme
# ---------------------------------------------------------------------------
def fmt_num(x: Any, nd: int = 2) -> str:
    """Türkçe sayı biçimi: 1.234,56"""
    if x is None:
        return "–"
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not math.isfinite(xf):
        return "–"
    s = f"{xf:,.{nd}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def fmt_int(x: Any) -> str:
    return fmt_num(x, 0)


def fmt_pct(x: Any, nd: int = 1) -> str:
    """Türkçe yüzde: %12,3"""
    s = fmt_num(x, nd)
    return s if s == "–" else f"%{s}"


def fmt_signed(x: Any, nd: int = 2) -> str:
    s = fmt_num(x, nd)
    if s == "–":
        return s
    return s if s.startswith("-") else f"+{s}"


def fmt_signed_pct(x: Any, nd: int = 1) -> str:
    """İşaretli Türkçe yüzde: +%4,9 / -%3,0"""
    s = fmt_num(abs(float(x)), nd) if x is not None else "–"
    if s == "–":
        return s
    return ("+" if float(x) >= 0 else "-") + "%" + s


def fmt_date(ts: Any, long: bool = True) -> str:
    ts = pd.Timestamp(ts)
    if long:
        return f"{ts.day} {C.TR_MONTHS[ts.month]} {ts.year}"
    return ts.strftime("%Y-%m-%d")


def fmt_date_dow(ts: Any) -> str:
    ts = pd.Timestamp(ts)
    return f"{ts.strftime('%Y-%m-%d')} ({C.TR_DAYS[ts.dayofweek]})"


# ---------------------------------------------------------------------------
# Markdown tablo
# ---------------------------------------------------------------------------
def md_table(df: pd.DataFrame, formats: dict | None = None, index: bool = False,
             default_nd: int = 2) -> str:
    """DataFrame'i Markdown tabloya çevirir (tabulate bağımlılığı olmadan)."""
    formats = formats or {}
    data = df.reset_index() if index else df.copy()
    cols = [str(c) for c in data.columns]
    lines = ["| " + " | ".join(cols) + " |",
             "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in data.iterrows():
        cells = []
        for c in data.columns:
            v = row[c]
            f = formats.get(c)
            if callable(f):
                cell = f(v)
            elif isinstance(v, (bool, np.bool_)):
                cell = "Evet" if v else "Hayır"
            elif isinstance(v, (int, np.integer)):
                cell = fmt_int(v)
            elif isinstance(v, (float, np.floating)):
                cell = fmt_num(v, f if isinstance(f, int) else default_nd)
            elif isinstance(v, (pd.Timestamp, datetime, date)):
                cell = pd.Timestamp(v).strftime("%Y-%m-%d")
            elif v is None or (isinstance(v, float) and math.isnan(v)):
                cell = "–"
            else:
                cell = str(v)
            cells.append(cell.replace("|", "\\|").replace("\n", " "))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# JSON ve dosya yardımcıları
# ---------------------------------------------------------------------------
def _to_jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_to_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, float):
        return None if not math.isfinite(o) else o
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp, datetime, date)):
        return pd.Timestamp(o).isoformat()
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, np.ndarray):
        return [_to_jsonable(v) for v in o.tolist()]
    return o


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_to_jsonable(obj), ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def utc_now_iso() -> str:
    """Mikro saniye çözünürlüklü UTC zaman damgası (sıra kontrolleri için)."""
    return pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def rel(path: Path) -> str:
    """Proje köküne göre göreli yol (raporlar için)."""
    try:
        return str(Path(path).resolve().relative_to(C.PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)
