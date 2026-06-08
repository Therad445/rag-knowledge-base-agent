# rag-agent
# База знаний со встроенным RAG
База знаний, где хранится документация различных сервисов, API, систем и прочего. Для увеличения эффективности поиска информации внутри базы знаний присутствует чат-бот, которого можно спросить об интересующей теме, на что он ответит исходя из данных внутри базы знаний, предоставив ссылки на конкретный раздел. Проект создан в рамках дисциплины "Быстрое создание MVP в Data Science" в НИУ "ВШЭ".

> Командный учебный проект. При публикации в личном GitHub важно сохранить указание авторов и не публиковать реальные API-ключи, `.env`, индексы FAISS и локальные кэши моделей.

<img width="1328" height="569" alt="rag91" src="https://github.com/user-attachments/assets/18632235-1af4-4d2e-87a9-6c40ea4d4c2d" />

## Содержание
- [Минимальные требования](#минимальные-требования)
- [Технологии](#технологии)
- [Использование](#использование)
- [Разработка](#разработка)
- [FAQ](#faq)
- [Команда проекта](#команда-проекта)

## Минимальные требования

- Docker и Docker Compose
- Для локальной модели `gemma3:12b-it-q4_K_M` размер весов около 8 GB.
- Для работы на GPU требуется 16–24 GB VRAM.



## Технологии
- [Open WebUI](https://docs.openwebui.com/)
- [MkDocs](https://www.mkdocs.org/)
- [FastAPI](https://fastapi.tiangolo.com/) 
- [FAISS](https://github.com/facebookresearch/faiss) 
- [LangChain](https://python.langchain.com/)
- [Ollama](https://ollama.com/)

- Модели:
  - [gemma3:12b](https://ollama.com/library/gemma3:12b)
  - [ai-forever/sbert_large_nlu_ru](https://huggingface.co/ai-forever/sbert_large_nlu_ru)


### Архитектура

| Сервис | Технология | Порт (по умолчанию) |
|--------|------------|---------------------|
| Сайт документации | MkDocs Material | `PORT_DOCS`:8020 |
| RAG API | FastAPI + FAISS + LangChain | `PORT_API`:8021 |
| Чат | Open WebUI | `PORT_CHAT`:8022 |
| Локальная LLM | Ollama | - |


**Модели чата, доступные в выпадающем списке UI:**

- `RAG91` — FAISS-поиск + локальная модель через Ollama (по умолчанию `gemma3:12b-it-q4_K_M`)
- `RAG91-Yandex` — FAISS-поиск + внешняя модель через Yandex/OpenAI‑compatible API (по умолчанию YandexGPT Lite)

---
## Использование

### Запуск

#### 1. Добавьте Markdown‑документацию

Файлы документации в формате Markdown (`.md`) должны быть размещены в папке `./api/data/docs/`.

#### 2. Настройка файлов `.env`

Создайте корневой `.env` рядом с `docker-compose.yml` на основе `.env.example`:

```env
SERVER_HOST=localhost
PORT_DOCS=8020
PORT_API=8021
PORT_CHAT=8022
YANDEX_API_KEY=your_api_key_here
YC_FOLDER_ID=your_folder_id_here
```

Для полностью локального режима можно оставить внешние ключи пустыми, но тогда нужно убедиться, что установлены зависимости для локальных Hugging Face embeddings.

Для API используйте отдельный файл `api/.env` (шаблон: `api/.env.example`).

#### 3. Запуск всех сервисов

```bash
make run-docker
```

#### 4. Загрузка локальной модели (только при первом запуске)

```bash
make load-model
```

> Вместо gemma3 можно выбрать другую модель (её можно изменить в `docker-compose.yml` в переменной `OLLAMA_MODEL`).

#### 5. Построение FAISS‑индекса

```bash
curl -X POST http://localhost:${PORT_API}/reindex
```



### Важное замечание про локальные эмбеддинги

Если вы запускаете проект без внешнего API эмбеддингов, fallback использует `HuggingFaceEmbeddings`. Для такого режима может потребоваться явно добавить пакет `sentence-transformers` и обновить lock-файл:

```bash
cd api
uv add sentence-transformers
```

Если используются Yandex/OpenAI-compatible embeddings, достаточно заполнить `YANDEX_API_KEY` и `YC_FOLDER_ID` в корневом `.env`.

### Справочник API

| Метод | Эндпоинт | Описание |
|-------|----------|----------|
| `GET` | `/health` | Возвращает `{"ok": true}`, если сервис работает. |
| `POST` | `/reindex` | Пересобирает векторный индекс FAISS по файлам из `./api/data/docs/`. |
| `POST` | `/chat` | Выполняет RAG‑запрос (внутренний эндпоинт). |
| `GET` | `/v1/models` | Возвращает список доступных моделей. |
| `POST` | `/v1/chat/completions` | Возвращает ответы чата через OpenAI‑совместимый API. |

### Конфигурация

Порты задаются в корневом `.env`, параметры API — в `api/.env` (локальный запуск) или в `docker-compose.yml` (`api.environment`):

| Переменная | Значение по умолчанию | Описание |
|------------|------------------------|----------|
| `PORT_DOCS` | `8020` | Порт хоста для сайта MkDocs. |
| `PORT_API` | `8021` | Порт хоста для RAG API. |
| `PORT_CHAT` | `8022` | Порт хоста для Open WebUI. |
| `DOCS_PATH` | `/data/docs` | Путь до markdown-документов внутри API контейнера. |
| `INDEX_DIR` | `/data/storage/faiss` | Путь хранения индекса FAISS внутри API контейнера. |
| `HF_HOME` | `/data/storage/hf` | Кэш моделей Hugging Face внутри API контейнера. |
| `EMB_MODEL` | `ai-forever/sbert_large_nlu_ru` | Модель эмбеддингов для FAISS (после изменения нужен `/reindex`). |
| `EXTERNAL_EMB_URL` | `http://.../v1` | URL внешнего OpenAI-совместимого API эмбеддингов. |
| `EXTERNAL_EMB_MODEL` | `some-model` | Имя внешней модели эмбеддингов. |
| `EXTERNAL_EMB_API_KEY` | `***` | API-ключ внешнего API эмбеддингов. |
| `CHUNK_SIZE` | `900` | Размер фрагмента текста (в символах). |
| `CHUNK_OVERLAP` | `150` | Перекрытие между фрагментами. |
| `K` | `6` | Сколько фрагментов извлекать для ответа. |
| `PROMPT` | *(промпт)* | Системный промпт: стиль и ограничения ответа. |
| `LOCAL_BASE_URL` | `http://ollama:11434/v1` | Адрес локального OpenAI-совместимого API (Ollama). |
| `LOCAL_MODEL` | `gemma3:12b-it-q4_K_M` | Локальная модель, используемая **RAG91**. |
| `LOCAL_API_KEY` | `dummy` | API-ключ для локального API (часто фиктивный). |
| `EXTERNAL_BASE_URL` | `http://.../v1` | Базовый URL внешнего OpenAI-совместимого API. |
| `EXTERNAL_MODEL` | `some-model` | Имя внешней модели. |
| `EXTERNAL_API_KEY` | *(из `api/.env` или `docker-compose.yml`)* | API‑ключ для внешней модели. |
| `MODEL_OLLAMA_ID` | `RAG91` | Название, которое показывается в списке моделей WebUI. |
| `MODEL_EXTERNAL_ID` | `some-model-id` | Название, которое показывается в списке моделей WebUI. |
| `DOCS_WEB_URL` | `http://{host}:${PORT_DOCS}` | Базовый URL для ссылок на источники в ответах. |

---
## Разработка

Локальная разработка API через `uv`:

```bash
cd api
cp .env.example .env
uv sync
uv run python -m app.main
```

или:

```bash
cd api
make install
make run
```

---
## FAQ 


---
## Команда проекта

- Акимов Никита - @sovsem_ne_kit
- Исламов Радмир - @Rad445
- Тухлин Никита - @nikitaasket
- Чурилова Анна - @heathrowghost
