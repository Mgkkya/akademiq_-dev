"""Notebook'u baştan sona çalıştırıp çıktılarıyla kaydeder: `python -m src.run_notebook`"""
from __future__ import annotations

import asyncio
import sys
import warnings

from . import config as C


def run(path=C.NOTEBOOK_PATH, timeout: int = 1800) -> None:
    import nbformat
    from nbclient import NotebookClient

    if sys.platform == "win32":  # pyzmq, Windows'ta seçici (selector) olay döngüsüyle daha kararlı çalışır
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            try:
                asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
            except Exception:
                pass
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(nb, timeout=timeout, kernel_name="python3",
                            resources={"metadata": {"path": str(path.parent)}})
    client.execute()
    nbformat.write(nb, path)
    print(f"[notebook] çalıştırıldı ve kaydedildi: {path.relative_to(C.PROJECT_ROOT)}")


if __name__ == "__main__":
    run()
