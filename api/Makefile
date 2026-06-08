.PHONY: install run build

install:
	uv sync

run:
	uv run python -m app.main

build:
	docker build -t rag-agent-api .
