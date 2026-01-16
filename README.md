# USD/UZS Forecast

Система прогнозирования направления движения курса USD/UZS с использованием машинного обучения.

## Обзор

Система предоставляет **вероятностную оценку направления** движения курса (не точное значение):
- **UP** - рост более 0.3%
- **DOWN** - падение более 0.3%
- **FLAT** - изменение в пределах ±0.3%

### Горизонты прогноза
- 1 день
- 7 дней
- 30 дней

### Честные ограничения
- Валютные рынки сложно предсказуемы
- Ожидаемая точность: **55-65%** (не 90%+)
- Система — аналитический инструмент, **не торговый бот**

## Быстрый старт

### 1. Установка

```bash
cd usd_uzs_forecast
python -m venv venv
source venv/bin/activate  # Linux/Mac
# или: venv\Scripts\activate  # Windows

pip install -r requirements.txt
```

### 2. Сбор данных и обучение

```bash
# Полный пайплайн (сбор данных + обучение)
python run_pipeline.py --full

# Или по шагам:
python run_pipeline.py --collect-only   # Только сбор данных
python run_pipeline.py --process-only   # Только обработка
python run_pipeline.py --train-only     # Только обучение
```

⚠️ **Важно**: Сбор данных с ЦБ Узбекистана может занять несколько часов (по одному запросу на день).

### 3. Запуск API

```bash
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

Документация API: http://localhost:8000/docs

## Docker (рекомендуется)

Запуск всего проекта одной командой с автоматическим обновлением данных.

### Быстрый старт с Docker

```bash
cd usd_uzs_forecast

# Первый запуск (инициализация данных + обучение + API + планировщик)
docker compose --profile init up -d

# Обычный запуск (API + планировщик)
docker compose up -d
```

После запуска:
- API доступен на http://localhost:8000
- Документация: http://localhost:8000/docs
- Данные обновляются автоматически каждые 3 дня

### Docker-сервисы

| Сервис | Описание | Порт |
|--------|----------|------|
| `api` | FastAPI сервер | 8000 |
| `scheduler` | Cron для автообновления (каждые 3 дня в 6:00 UTC) | - |
| `init` | Инициализация данных (первый запуск) | - |
| `update` | Ручное обновление данных | - |

### Управление контейнерами

```bash
# Статус контейнеров
docker compose ps

# Логи API
docker compose logs -f api

# Логи планировщика
docker compose logs -f scheduler

# Ручное обновление данных
docker compose --profile update up update

# Остановка всех контейнеров
docker compose down

# Пересборка после изменений кода
docker compose build --no-cache
docker compose up -d
```

### Хранение данных

Данные сохраняются на хост-машине через volumes:
- `./data/` - сырые данные, фичи и модели
- `./logs/` - логи приложения и планировщика

При удалении контейнеров данные сохраняются.

## API Endpoints

### POST /predict
Получить прогноз направления курса.

**Запрос:**
```json
{
  "horizon": "7d",
  "include_features": false
}
```

**Ответ:**
```json
{
  "date": "2025-01-15",
  "horizon": "7d",
  "current_rate": 12750.50,
  "prediction": {
    "direction": "up",
    "probabilities": {
      "up": 0.58,
      "flat": 0.27,
      "down": 0.15
    },
    "expected_range_pct": [-0.5, 1.8],
    "confidence": "medium"
  },
  "model_info": {
    "version": "1.0.0",
    "last_trained": "2025-01-01"
  },
  "disclaimer": "Это вероятностная оценка, не финансовый совет."
}
```

### POST /predict/batch
Получить прогнозы для всех горизонтов сразу.

### GET /health
Проверка состояния сервиса.

### GET /rate/current
Текущий курс USD/UZS.

### GET /rate/history?days=30
История курса.

## Структура проекта

```
usd_uzs_forecast/
├── config.py                 # Конфигурация
├── requirements.txt          # Зависимости
├── run_pipeline.py           # Скрипт запуска пайплайна
├── Dockerfile                # Docker образ
├── docker-compose.yml        # Docker Compose конфигурация
│
├── data/
│   ├── raw/                  # Сырые данные
│   ├── processed/            # Обработанные данные
│   └── models/               # Сохранённые модели
│
├── logs/                     # Логи приложения
│
├── scripts/
│   ├── update_data.py        # Скрипт обновления данных
│   └── scheduler_entrypoint.sh # Entrypoint для планировщика
│
├── src/
│   ├── data_collection/      # Сбор данных
│   │   ├── cbu_fetcher.py    # Загрузка с ЦБ Узбекистана
│   │   ├── yahoo_fetcher.py  # Загрузка с Yahoo Finance
│   │   └── fred_fetcher.py   # Загрузка с FRED
│   │
│   ├── data_processing/      # Обработка данных
│   │   ├── cleaner.py        # Очистка данных
│   │   ├── feature_engineer.py # Создание фичей
│   │   └── validator.py      # Проверка на leakage
│   │
│   ├── models/               # Модели
│   │   ├── base_model.py     # Baseline модели
│   │   ├── lgbm_model.py     # LightGBM
│   │   └── ensemble.py       # Ансамбль и калибровка
│   │
│   ├── training/             # Обучение
│   │   └── trainer.py        # Walk-forward validation
│   │
│   └── api/                  # FastAPI
│       ├── main.py           # Приложение
│       └── schemas.py        # Pydantic модели
│
└── tests/                    # Тесты
```

## Источники данных

| Данные | Источник | Частота |
|--------|----------|---------|
| Курс USD/UZS | ЦБ Узбекистана | Daily |
| DXY (индекс доллара) | Yahoo Finance | Daily |
| Золото | Yahoo Finance | Daily |
| Нефть Brent | Yahoo Finance | Daily |
| VIX | Yahoo Finance | Daily |
| Ставка ФРС | Hardcoded fallback | При изменении |
| Ставка ЦБ УЗ | Hardcoded fallback | При изменении |

## Фичи модели

- **Ценовые**: изменения за 1/7/30 дней, MA7/MA30, волатильность, RSI
- **Глобальные**: изменения DXY, золота, нефти, уровень VIX, спред ставок
- **Временные**: день недели, день месяца, конец месяца/квартала

## Метрики

| Метрика | Описание | Цель |
|---------|----------|------|
| Direction Accuracy | % правильных up/down/flat | > 50% |
| Binary Accuracy | % правильных up vs down | > 55% |
| Baseline Beat | улучшение над naive | > 5% |

## Запуск тестов

```bash
pytest tests/ -v
```

## Ограничения

1. **Data Leakage Prevention**
   - Все фичи используют только прошлые данные
   - Train/test split только по времени
   - Walk-forward validation для честной оценки

2. **Модель может ошибаться**
   - Валютные рынки непредсказуемы
   - Черные лебеди не учитываются
   - Не используйте для реальной торговли

## Переобучение модели

Рекомендуется переобучать модель:
- Минимум раз в месяц
- При значительном падении accuracy
- При изменении рыночных условий

```bash
# Локально
python run_pipeline.py --train-only

# Docker
docker compose --profile update up update
```

При использовании Docker планировщик автоматически обновляет данные и переобучает модели каждые 3 дня.

## Лицензия

MIT

## Disclaimer

**Это вероятностная оценка, не финансовый совет.**
Используйте на свой риск. Авторы не несут ответственности за финансовые потери.
