FROM ghcr.io/astral-sh/uv:0.14.0-python3.12-trixie-slim

WORKDIR /app
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1

# Dependencies change rarely, so they get their own layer and are cached.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

COPY README.md ./
COPY src ./src
RUN uv sync --locked --no-dev --no-editable

# Do not run the service as root.
RUN useradd --system app
USER app

CMD ["/app/.venv/bin/uvicorn", "archaeologist.api:app", "--host", "0.0.0.0", "--port", "8000"]
