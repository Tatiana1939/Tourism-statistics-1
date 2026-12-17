"""Обновить подготовленные данные, графики и результаты из файлов в inputs."""
from pathlib import Path

import nbformat
from nbclient import NotebookClient

folder = Path(__file__).resolve().parent
path = folder / "Туризм_сезонность.ipynb"
notebook = nbformat.read(path, as_version=4)
NotebookClient(notebook, timeout=180, kernel_name="python3",
               resources={"metadata": {"path": str(folder)}}).execute()
nbformat.write(notebook, path)
print("Ноутбук выполнен. Результаты сохранены в prepared.")
