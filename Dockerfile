FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.14 /uv /bin/uv
RUN useradd --create-home app && mkdir -p /app /cache && chown app /app /cache
USER app
WORKDIR /app
# UV_NO_CACHE keeps a second copy of every package out of the image.
ENV UV_NO_CACHE=1 UV_COMPILE_BYTECODE=1 CACHE_DIR=/cache PATH="/app/.venv/bin:$PATH"
COPY --chown=app pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-dev --no-install-project
COPY --chown=app . .
RUN uv sync --frozen --no-dev
EXPOSE 8000 8501
CMD ["uvicorn", "finagent.api:app", "--host", "0.0.0.0", "--port", "8000"]
