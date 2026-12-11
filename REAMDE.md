# Lamoda — Buyout Rate Prediction

Прогнозирование доли выкупа заказа на основе состава корзины, истории клиента и статистики товаров. Модель — CatBoostRegressor, 99 признаков.

## Структура проекта

```text
├── data/                 # Данные и рассчитанные признаки
├── notebooks/            # EDA, эксперименты и интерпретация
├── src/
│   ├── features.py       # Построение признаков
│   ├── validation.py     # Временная валидация и baseline
│   ├── train.py          # Обучение и сохранение модели
│   └── predict.py        # Инференс
├── artifacts/            # Модель и предсказания
├── main.py               # Запуск обучения и инференса
├── requirements.txt
└── README.md
```

## Установка

```bash
git clone https://github.com/d-inozemtsev/expected_income_lamoda.git
cd expected_income_lamoda

python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

## Данные

Скачать данные с общего диска команды и положить в `data/`:

- `project_orders.parquet` — история заказов
- `products.parquet` — информация о товарах
- `features.parquet` — рассчитанные признаки (необязательно)

Если `features.parquet` отсутствует, признаки рассчитываются автоматически. При изменении `features.py` или исходных данных необходимо удалить старый файл признаков.

## Обучение

```bash
python3 main.py train
```

Результаты сохраняются в `artifacts/`:

- `model.cbm` — обученная модель
- `model_info.json` — параметры модели и список признаков

По умолчанию используется CPU. Для обучения на GPU необходимо передать `task_type='GPU'` при вызове `train_model()`.

## Инференс

```bash
python3 main.py predict
```

Предсказания на отложенной тестовой выборке сохраняются в `artifacts/predictions.csv`.

Для инференса необходимы `model.cbm` и `model_info.json`. Повторное обучение не требуется.

## Валидация

Четыре временных фолда: сентябрь — декабрь 2021 года. При расчёте исторических признаков и разбиении выборок учитывается 14-дневная задержка доступности таргета.

Основная метрика — MAE в процентных пунктах.
Отложенный тест начинается 15 января 2022 года.