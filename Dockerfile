# Container image for the Streamlit demo of contract-agent.
#
# Built in the cloud with `az acr build` (see deploy/README.md), so Docker does not
# need to be installed locally. It also works with a plain `docker build -t contract-agent .`.
#
# Only classic Dockerfile instructions are used (no BuildKit-only features such as
# `RUN --mount` or `COPY --chmod`), so any builder can run it.
#
# No secret is ever copied into the image: API keys and the access code are given to
# the container at runtime as environment variables (Azure Container Apps secrets).

FROM python:3.13-slim

# uv, pinned to the same version as the one used to write uv.lock.
COPY --from=ghcr.io/astral-sh/uv:0.11.21 /uv /uvx /bin/

# UV_COMPILE_BYTECODE: compile .py files at install time, so the app starts faster.
# UV_LINK_MODE=copy: copy packages into the venv instead of hard-linking them from uv's
#   cache (hard links fail when the cache is on another filesystem, as in a build).
# UV_NO_CACHE: do not keep downloaded wheels inside the image (smaller image).
# UV_PYTHON_DOWNLOADS=never: use the Python of the base image, never download another one.
# PYTHONUNBUFFERED: print logs immediately, so `az containerapp logs show` sees them.
# HOME: fixed home of the non-root user. Chroma stores its ONNX embedding model in
#   $HOME/.cache/chroma, so build time and runtime must use the same HOME.
# DATA_DIR: where the app finds the vector index and the registry (see config.py).
# PATH: the project virtual environment comes first, so `python` and `streamlit`
#   are the ones installed by `uv sync`. We call them directly instead of `uv run`,
#   because `uv run` would check (and by default re-sync) the environment at every start.
# STREAMLIT_*: no "open a browser" / e-mail prompt in a server, and no usage statistics
#   sent to Streamlit.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    HOME=/home/app \
    DATA_DIR=/app/data \
    PATH="/app/.venv/bin:$PATH" \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# Run as a non-root user: if the app were compromised, the attacker would not be root.
# /app/data (index, registry, usage log) and /app/docker are written to by that user,
# so we create them now with the right owner: a COPY into a missing folder may create
# that folder owned by root, and the `app` user could then not write into it.
RUN useradd --create-home --home-dir /home/app --uid 1000 app \
    && mkdir -p /app/data /app/docker \
    && chown -R app:app /app

WORKDIR /app
USER app

# 1) Dependencies only. This layer is reused by a local Docker build as long as
#    pyproject.toml and uv.lock do not change, even if the source code changes.
#    --frozen: install exactly what uv.lock says, fail if it is out of date.
#    --no-dev: skip pytest and ruff, they are not needed to run the app.
COPY --chown=app:app pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project

# 2) The project itself. `uv sync` installs it in editable mode (a .pth file pointing
#    to /app/src), so config.PROJECT_ROOT is /app and the data paths resolve correctly.
COPY --chown=app:app src/ src/
COPY --chown=app:app scripts/ scripts/
COPY --chown=app:app data/cuad_subset/ data/cuad_subset/
COPY --chown=app:app .streamlit/ .streamlit/
COPY --chown=app:app streamlit_app.py ./
RUN uv sync --frozen --no-dev

# 3) Build the vector index now, at build time, so the container starts in seconds.
#    This also downloads the embedding model (~80 MB) into $HOME/.cache/chroma.
#    Both end up in the image and belong to the `app` user, who can read them at runtime.
RUN python scripts/ingest.py

# 4) Start script. `sed` removes Windows line endings (CRLF) in case the file was
#    edited or checked out on Windows: with a CR at the end of the first line,
#    Linux could not find `/bin/sh` and the container would not start.
COPY --chown=app:app docker/entrypoint.sh docker/entrypoint.sh
RUN sed -i 's/\r$//' docker/entrypoint.sh \
    && chmod +x docker/entrypoint.sh

EXPOSE 8501

# No HEALTHCHECK: Azure Container Apps ignores it and uses its own probes (by default a
# TCP check on the ingress target port). Streamlit answers "ok" on /_stcore/health,
# which can be used for an HTTP probe, e.g. locally:
#   HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

ENTRYPOINT ["/app/docker/entrypoint.sh"]
