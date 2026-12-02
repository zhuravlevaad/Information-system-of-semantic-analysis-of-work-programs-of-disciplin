# Антиплагиат — проверка РПД на уникальность

Прототип для сравнения рабочих программ дисциплин (РПД) по смысловой близости.
Стек: FastAPI, SQLite, PyMuPDF, RAG (numpy), MCP, эмбеддинги и необязательный LLM через Ollama.

## Две базы

Загруженный PDF сравнивается сразу с двумя базами:

| База | Что хранит | Где лежит | Как пополняется |
|---|---|---|---|
| Внутренняя | РПД, ранее загруженные через сайт; история проверок | `data/app.db`, индекс `data/rag_index/` | автоматически: каждый проверенный PDF добавляется в базу после проверки |
| Эталонная SQLite | тексты РПД университета (HTML из Word, только чтение) | `data/rpd_reference.sqlite`, индекс `data/rag_index_reference/` | вручную, один раз: `python scripts/build_reference_index.py` |

Файл эталонной базы открывается в режиме «только чтение» и не изменяется. Из неё берутся только текстовые
колонки (список — `SOURCES` в `app/services/reference_db.py`); HTML очищается, одинаковые тексты
(один раздел в РПД разных лет) берутся один раз.

## Установка (Windows, VS Code)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Нужна запущенная Ollama с моделями из `.env` (`EMBED_MODEL`, `OLLAMA_MODEL`).

## Подключение эталонной SQLite-базы

1. Распакуйте `rpd_selected_sqlite.gz` в `data/rpd_reference.sqlite`:

   ```powershell
   python -c "import gzip,shutil; shutil.copyfileobj(gzip.open(r'C:\путь\rpd_selected_sqlite.gz','rb'), open(r'data\rpd_reference.sqlite','wb'))"
   ```

2. Посмотрите, сколько получится фрагментов (Ollama не нужна, 1–3 минуты):

   ```powershell
   python scripts/build_reference_index.py --check
   ```

3. Постройте индекс. Для пробы возьмите 10 % текстов, потом можно достроить до 100 %:

   ```powershell
   python scripts/build_reference_index.py --percent 10
   python scripts/build_reference_index.py
   ```

   Прерывание безопасно: посчитанные векторы сохраняются каждые 5 минут и повторно не считаются.

## Запуск

```powershell
python run_all.py
```

Откройте <http://127.0.0.1:8000>. Если индекс эталонной базы не построен, приложение работает
только по загруженным РПД и пишет предупреждение в консоль.

## Как работает проверка

1. PyMuPDF извлекает текст PDF по страницам, исключённые разделы (`EXCLUDED_SECTION_PATTERNS`) отбрасываются.
2. Текст делится на перекрывающиеся фрагменты (`CHUNK_SIZE_WORDS`, `CHUNK_OVERLAP_WORDS`).
3. Каждый фрагмент кодируется один раз и ищется в обоих индексах; из объединённого списка берутся
   `TOP_K` лучших совпадений. Поиск идёт через MCP-сервер, при его недоступности — локально.
4. Совпадения выше `SEMANTIC_THRESHOLD` попадают в отчёт с пометкой, из какой базы найден источник.
5. LLM (если включена) коротко объясняет самые сильные совпадения; процент оригинальности она не считает.
6. После проверки PDF добавляется во внутреннюю базу (иначе он нашёл бы сам себя).

## Настройки `.env`

`SEMANTIC_THRESHOLD`, `CHUNK_SIZE_WORDS`, `CHUNK_OVERLAP_WORDS`, `TOP_K`, `EXCLUDED_SECTION_PATTERNS`,
`OLLAMA_*`, `LLM_*` — как раньше. Для второй базы: `REFERENCE_DB_PATH`, `REFERENCE_INDEX_DIR`,
`REFERENCE_SAMPLE_PERCENT`, `REFERENCE_MIN_WORDS`. `UNIVERSITY_API_URL` / `UNIVERSITY_API_TOKEN` —
необязательная синхронизация с внешним API (кнопка «Синхронизация базы»), записывает во внутреннюю базу.

## Служебные скрипты

- `scripts/build_index.py` — полная пересборка индекса внутренней базы;
- `scripts/build_reference_index.py` — индекс эталонной SQLite-базы;
- `scripts/ingest_uploads.py` — добавить во внутреннюю базу все PDF из `data/uploads`;
- `scripts/calibrate_threshold.py` — подбор порога по внутренней базе;
- `scripts/mock_university_api.py` — заглушка университетского API для проверки синхронизации.

## Тесты

```powershell
python -m pytest -q
```

Сканированные PDF без текстового слоя требуют OCR; в текущей версии OCR нет.
