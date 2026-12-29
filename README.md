# call-translator

Локальное приложение для перевода телефонных разговоров в реальном времени: речь собеседника по-английски распознаётся и показывается на экране крупным русским текстом. Работает поверх звонков **Phone Link** (Windows ↔ Android): системный звук звонка захватывается через WASAPI loopback, распознаётся стримингом в Deepgram и переводится в OpenAI.

## Как это работает

```text
Телефон ──Bluetooth──► ПК (Phone Link)
                          │  системный звук звонка (WASAPI loopback)
                          ▼
                 16 кГц mono PCM (по 100 мс)
                          │  WebSocket
                          ▼
                 Deepgram Nova-3 (streaming STT)
                          │  финальные фразы
                          ▼
                 OpenAI (Responses API, gpt-6-luna)
                          │  перевод EN → RU
                          ▼
                 Окно субтитров поверх всех окон
```

Мой голос в захват не попадает — loopback записывает только вывод (собеседника).

## Установка

Требуется Python 3.12 и [uv](https://docs.astral.sh/uv/).

```powershell
uv sync
Copy-Item .env.example .env   # и вписать свои ключи
```

Ключи:
- `DEEPGRAM_API_KEY` — console.deepgram.com ($200 стартового кредита, карта не нужна)
- `OPENAI_API_KEY` — platform.openai.com, ключ с ограничениями: Responses API (Write) + модели `gpt-6-luna` и `gpt-6.1-terra`

## Использование

Все команды ниже выполняются из папки проекта (там, где лежат `pyproject.toml` и `.venv`). Чтобы не зависеть от текущей папки, используйте лаунчер `start_translator.cmd` — он сам переходит в папку проекта:

```powershell
.\start_translator.cmd                        # живой звонок через Phone Link
.\start_translator.cmd --test-file recordings\call_test.wav   # демо на записи
```

Или напрямую:

```powershell
# 0) Проверить ключи, доступность модели и сети (делает крошечный тестовый запрос)
.\.venv\Scripts\python.exe scripts\live_translate.py --check

# 1) Посмотреть доступные устройства захвата (если звук не ловится)
.\.venv\Scripts\python.exe scripts\live_translate.py --list-devices

# 2) Демо на сохранённой записи (окно субтитров, без звонка)
.\.venv\Scripts\python.exe scripts\live_translate.py --test-file recordings\call_test.wav

# 3) Живой звонок через Phone Link: запустить и звонить
.\.venv\Scripts\python.exe scripts\live_translate.py

# Консольный режим без окна (для отладки): добавить --headless
# Другое устройство вывода: --device "C-Media"
# Другая модель перевода: --openai-model gpt-6.1-terra
# Своя папка для транскрипций: --transcript-dir D:\calls
```

Окно всегда поверх других, тёмная тема:

- шапка: логотип, название, кнопки **«Пауза» / «Продолжить»** и **«Очистить»**;
- статусная строка: цветной индикатор (подключение, ошибки), текст статуса и уровень входа;
- область субтитров: переведённые фразы крупным шрифтом, английский оригинал — мелким серым, «живой» черновик распознавания — внизу.

**Пауза** останавливает захват звука и закрывает соединение с Deepgram (во время паузы аудио не отправляется и не тарифицируется). **Продолжить** заново подключается к Deepgram и возобновляет перевод. Закрытие окна завершает программу.

## Сохранение транскрипции

Каждый звонок сохраняется в Markdown-файл `call_ГГГГ-ММ-ДД_ЧЧММСС.md`: заголовок (дата, модели) и пары «время — перевод RU / оригинал EN».

Папка выбирается по приоритету:

1. аргумент `--transcript-dir <путь>`;
2. переменная `TRANSCRIPT_DIR` в `.env` (абсолютный путь или относительно папки проекта);
3. по умолчанию — `transcripts/` в папке проекта.

Файлы транскрипций содержат текст звонков и в `.gitignore`.

## Уведомления о сбоях

Все ошибки показываются в статусной строке окна (и пишутся в `logs/`):

- **лимит бюджета/квоты OpenAI исчерпан** (429 insufficient_quota) — перевод остановлен с пояснением;
- **модель снята с поддержки** (404) — подсказка обновить `OPENAI_MODEL` в `.env`;
- **ключ неверен/отозван** (401 OpenAI; 401/403 Deepgram);
- **нет прав у ключа** на Responses API или на модель (403 OpenAI);
- **кредит Deepgram исчерпан** (402 / сообщения о балансе);
- **обрывы связи** — Deepgram автоматически переподключается (до 5 попыток), OpenAI повторяет запросы с паузой;
- **нет сети/DNS** — понятно сформулировано, без трейсбэков;
- **тишина на входе 20+ с** — подсказка: звонок идёт через ПК? выбран правильный выход звука?
- любые неожиданные исключения — с текстом и записью в лог.

После фатальной ошибки перевод останавливается до перезапуска, чтобы не спамить.

## Стоимость

- Deepgram Nova-3 streaming: ~$0,0048/мин (из стартового кредита)
- OpenAI gpt-6-luna: ~1–3 цента на час разговора
- Рекомендация: месячный лимит бюджета на platform.openai.com (например, $5)

## Приватность

- Аудио звонков не записывается; текст разговора сохраняется локально в `transcripts/` (папку можно изменить). `.env` с ключами, `recordings/`, `logs/` и `transcripts/` в `.gitignore`.
- Голос собеседника уходит в Deepgram (STT), текст — в OpenAI (перевод). Для чувствительных звонков помните об этом.
- Локальный офлайн-вариант распознавания: `scripts/transcribe_file.py` (faster-whisper) — запасной путь без интернета.

## Разработка и проверки

```powershell
uv sync                  # установить зависимости (включая dev: pytest, ruff)
task ci                  # ruff check + ruff format --check + pytest
task lint                # только ruff check
task format              # автоформатирование ruff
task test                # только pytest
```

`task` — это [Task](https://taskfile.dev/) (`winget install Task.Task`). Без него те же проверки запускаются напрямую:

```powershell
uv run ruff check scripts tests
uv run ruff format --check scripts tests
uv run pytest -q
```

Тесты (`tests/`) офлайн: не требуют сети, ключей и реального звука. В GitHub Actions (`.github/workflows/ci.yml`) те же проверки выполняются на `windows-latest` для каждого PR и push в `main`; статус-чек `ci` можно сделать обязательным в защите ветки `main`.

## Структура

- `scripts/live_translate.py` — основной конвейер (захват → Deepgram → OpenAI → субтитры), окно, пауза, транскрипции
- `start_translator.cmd` — запуск из любой папки (переходит в папку проекта)
- `assets/logo.png` — логотип окна
- `tests/` — офлайн-юнит-тесты
- `Taskfile.yml` — задачи `lint`, `format`, `format-check`, `test`, `ci`
- `.github/workflows/ci.yml` — CI на GitHub Actions
- `scripts/loopback_test.py` — тест захвата системного звука
- `scripts/transcribe_file.py` — офлайн-распознавание файла (faster-whisper)
- `scripts/deepgram_test.py` — batch-проверка Deepgram на WAV-файле
- `scripts/deepgram_stream_test.py` — стриминг-проверка Deepgram на WAV-файле
- `record_call_test.cmd` — записать 15 с системного звука во время звонка

## Ограничения окружения

- Windows 11 + включённый Smart App Control: `numpy` новее 2.2.6 блокируется политикой; версия закреплена `numpy==2.2.6`.
- `faster-whisper==1.2.1` несовместим с `av==19.x`; версия закреплена `av<19` (сейчас 18.1.1).
- Захват возможен только с устройств вывода, которые Windows видит (динамики ПК; Bluetooth-гарнитура как «Headphones» не даёт loopback для чужого звука).

## Лицензия

MIT — см. [LICENSE](LICENSE).
