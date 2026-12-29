.PHONY: setup db api dashboard up test lint eval
setup:      ; uv sync && test -f .env || cp .env.example .env
db:         ; docker compose up -d --wait db
api:        ; uv run uvicorn finagent.api:app --port 8000
dashboard:  ; uv run streamlit run app/dashboard.py
up:         ; docker compose up --build
test:       ; uv run pytest
lint:       ; uv run ruff check . && uv run ruff format --check .
eval:       ; uv run python eval/run_eval.py
