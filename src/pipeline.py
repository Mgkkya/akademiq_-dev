"""Uçtan uca pipeline: veri -> özellik + sızıntı denetimi -> eğitim/seçim -> tek seferlik test -> görseller -> rapor.

Çalıştırma: `python -m src.pipeline`
"""
from __future__ import annotations

import time

from . import config as C


def run(verbose: bool = True) -> dict:
    from . import data_loader, evaluate, features, plots, report, train

    t0 = time.perf_counter()
    C.ensure_dirs()
    d = data_loader.run(verbose=verbose)                                   # 1) yükleme, kalite, günlük tablo
    f = features.run(daily=d["daily"], raw=d["raw"], verbose=verbose)      # 2) özellikler + sızıntı denetimi
    t = train.run(ft=f["feature_table"], verbose=verbose)                  # 3) bölme, arama, seçim (test yok)
    e = evaluate.run(ft=f["feature_table"], raw=d["raw"], verbose=verbose)  # 4) final test (tek adım)
    p = plots.run(raw=d["raw"], daily=d["daily"], ft=f["feature_table"], verbose=verbose)  # 5) görseller
    r = report.run(raw=d["raw"], verbose=verbose)                          # 6) final rapor
    if verbose:
        print(f"[pipeline] tamamlandı: {time.perf_counter() - t0:.1f} sn")
    return {"data": d, "features": f, "train": t, "evaluate": e, "plots": p, "report": r}


if __name__ == "__main__":
    run()
