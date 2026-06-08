run-docker:
	docker compose up -d --build

load-model:
	docker compose exec ollama ollama pull gemma3:12b-it-q4_K_M
