"""Rutas del proyecto sin rutas absolutas.

- La raíz del repo se busca subiendo desde este fichero hasta encontrar el `Makefile` y `ml/`.
- `CTX_DATA_DIR` (variable de entorno o `.env` en la raíz) permite tener los datos en otra carpeta,
  por ejemplo la carpeta compartida. Si es relativa, se interpreta desde la raíz del repo.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "Makefile").is_file() and (parent / "ml").is_dir():
            return parent
    return Path.cwd()


def _load_dotenv() -> None:
    env_file = repo_root() / ".env"
    if not env_file.is_file():
        return
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def data_dir() -> Path:
    _load_dotenv()
    value = os.environ.get("CTX_DATA_DIR", "").strip()
    if not value:
        return repo_root() / "data"
    path = Path(value).expanduser()
    return path if path.is_absolute() else repo_root() / path


def raw_dir() -> Path:
    return data_dir() / "raw"


def interim_dir() -> Path:
    return data_dir() / "interim"


def results_dir() -> Path:
    return repo_root() / "results"


def artifacts_dir() -> Path:
    return repo_root() / "ml" / "artifacts"
