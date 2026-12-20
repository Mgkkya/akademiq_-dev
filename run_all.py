#!/usr/bin/env python3
"""Tek komutla kurulum ve tüm analiz:  python run_all.py

1) `.venv` sanal ortamı yoksa oluşturur ve `requirements.txt` paketlerini kurar
   (requirements değişmediyse kurulumu atlar).
2) Pipeline: veri -> özellik + sızıntı denetimi -> eğitim/seçim -> tek seferlik final test
   -> görseller -> reports/final_report.md
3) notebooks/01_eda_and_modeling.ipynb dosyasını çalıştırıp çıktılarıyla kaydeder.
4) Zorunlu doğrulamaları çalıştırır -> reports/validation_results.md

Seçenekler:
  --no-venv        Sanal ortam oluşturmadan mevcut Python ortamını kullan
  --skip-install   Paket kurulumunu atla
  --skip-notebook  Notebook çalıştırmayı atla
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
REQ = ROOT / "requirements.txt"
MARK = VENV / ".requirements.sha256"


def venv_python() -> Path:
    return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def sh(cmd: list) -> int:
    print("$ " + " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run([str(c) for c in cmd], cwd=ROOT).returncode


def install(py: Path) -> None:
    digest = hashlib.sha256(REQ.read_bytes()).hexdigest()
    marker = MARK if str(py).startswith(str(VENV)) else ROOT / ".requirements.sha256"
    if marker.exists() and marker.read_text().strip() == digest:
        print("[kurulum] Paketler güncel; kurulum atlandı.")
        return
    print("[kurulum] Paketler kuruluyor (ilk seferde birkaç dakika sürebilir)...")
    sh([py, "-m", "pip", "install", "--upgrade", "pip"])
    if sh([py, "-m", "pip", "install", "-r", REQ]) != 0:
        sys.exit("[hata] Paket kurulumu başarısız. İnternet bağlantısını ve Python sürümünü (3.10+) kontrol edin; "
                 "sabit sürümler için: pip install -r requirements-lock.txt")
    marker.write_text(digest)


def ensure_venv() -> Path:
    py = venv_python()
    if not py.exists():
        print(f"[kurulum] Sanal ortam oluşturuluyor: {VENV}")
        try:
            venv.EnvBuilder(with_pip=True).create(VENV)
        except Exception as exc:  # ör. Debian/Ubuntu'da python3-venv eksik
            sys.exit(f"[hata] Sanal ortam oluşturulamadı ({exc}). Ubuntu/Debian'da `sudo apt install python3-venv` "
                     "kurun ya da `python run_all.py --no-venv` ile mevcut ortamı kullanın.")
    return py


def main() -> int:
    ap = argparse.ArgumentParser(description="Kurulum + pipeline + notebook + doğrulama")
    ap.add_argument("--no-venv", action="store_true", help="Mevcut Python ortamını kullan")
    ap.add_argument("--skip-install", action="store_true", help="Paket kurulumunu atla")
    ap.add_argument("--skip-notebook", action="store_true", help="Notebook çalıştırmayı atla")
    args = ap.parse_args()

    if sys.version_info < (3, 10):
        sys.exit(f"[hata] Python 3.10 veya üzeri gerekli (mevcut: {sys.version.split()[0]}).")
    inside = Path(sys.prefix).resolve() == VENV.resolve()
    py = Path(sys.executable) if (args.no_venv or inside) else ensure_venv()
    if not args.skip_install:
        install(py)

    print("\n=== 1/3 Pipeline ===")
    if sh([py, "-m", "src.pipeline"]) != 0:
        return 1
    if not args.skip_notebook:
        print("\n=== 2/3 Notebook ===")
        if sh([py, "-m", "src.run_notebook"]) != 0:
            print("[uyarı] Notebook çalıştırılamadı; pipeline çıktıları yine de geçerlidir. "
                  "VS Code'da notebook'u açıp `.venv` çekirdeğiyle 'Run All' diyebilirsiniz.")
    print("\n=== 3/3 Doğrulama ===")
    rc = sh([py, "-m", "src.validate"])
    print("\nÇıktılar:")
    for p in ["reports/final_report.md", "reports/validation_results.md", "reports/figures/",
              "notebooks/01_eda_and_modeling.ipynb"]:
        print(f"  - {p}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
