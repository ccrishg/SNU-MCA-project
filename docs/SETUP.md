# Puesta en marcha del entorno

Instrucciones para dejar el proyecto funcionando en los dos ordenadores (el Mac de Cristina y el de Hugo).

## 1. Requisitos

- **macOS con Apple Silicon** para todo (Python + Xcode + iPhone).
- **Linux o WSL** solo para la parte de Python: entrena y evalúa, pero los tests de Core ML (`predict`) y Xcode no funcionan. En ese caso, los `.mlpackage` los genera el Mac.
- **Git** y una cuenta con acceso al repo `ccrishg/SNU-MCA-project`.
- No hace falta instalar Python a mano: `uv` descarga Python 3.11.

## 2. Instalar uv

```bash
# macOS
brew install uv
# o, en cualquier sistema:
curl -LsSf https://astral.sh/uv/install.sh | sh
```

`uv` queda en `~/.local/bin/uv`. El `Makefile` lo encuentra aunque no esté en el PATH.

## 3. Clonar y preparar el entorno Python

```bash
git clone https://github.com/ccrishg/SNU-MCA-project.git
cd SNU-MCA-project
make setup        # crea ml/.venv con las versiones exactas de ml/uv.lock
make test         # debería terminar en verde
make smoke        # prueba PyTorch -> Core ML (solo hace la conversión completa en macOS)
```

### Sin uv (alternativa)

```bash
python3.11 -m venv ml/.venv
make requirements                      # genera ml/requirements.txt desde el lock
ml/.venv/bin/pip install -r ml/requirements.txt
ml/.venv/bin/pip install -e ml
make test PY=ml/.venv/bin/python
```

## 4. Datos

Los datos no van en git. Se comparten por una carpeta compartida (Drive, etc.).

- **Grabaciones de la SNU:** copiar la carpeta `data/raw/sensorlogger/` y los zips de `data/` desde la carpeta compartida.
- **SHL:** cada ordenador lo descarga con `make shl` (unos 3,3 GB; servidor lento). No se comparte por git ni por el manifiesto.
- **Dónde están los datos:** si no están en `data/`, crear un `.env` en la raíz a partir de `.env.example` con `CTX_DATA_DIR=/ruta/a/la/carpeta/compartida`.
- **Comprobar que los dos tenéis lo mismo:**
  ```bash
  make manifest     # en el ordenador que tiene los datos buenos: escribe data/manifest.csv (va en git)
  make check-data   # en el otro: comprueba tamaños y sha256
  ```

## 5. Xcode (solo Mac)

1. Abrir `ios/ContextTunes.xcodeproj` (lo crea la T7).
2. Crear `ios/Config/Signing.local.xcconfig` a partir de `Signing.example.xcconfig` con tu `DEVELOPMENT_TEAM` y un sufijo de bundle id. Ese fichero está en `.gitignore`.
3. Xcode 26.2 vale para iOS 26 y 27. Si al instalar en un iPhone con iOS 27 falla, instalar Xcode 27.2.

## 6. Flujo de trabajo

- `git pull --rebase origin main` antes de cada tarea.
- Ramas `hugo/<task>` y `cristina/<task>`.
- Una tarea se da por hecha cuando `make test` (y `swift test` si toca) está en verde; entonces merge a `main`, push y una línea en `docs/PROGRESS.md`.
- El reparto y los prompts para cada agente están en `docs/PROMPTS.md`.
