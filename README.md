# AstroVision: класифікація типів зір (розгортання моделі через FastAPI)

Лабораторна робота №4 «Розгортання моделі». Сервіс навчає модель багатокласової класифікації типів зір на даних із SQLite-бази і робить передбачення через HTTP-запити. Усі дії логуються в базу даних.

Типи зір (7 класів): Brown Dwarf, Red Dwarf, Main Sequence, White Dwarf, Giant, Supergiant, Hypergiant.

## Структура проєкту

```
Лабораторна 4/
├── app/
│   ├── main.py            # створення FastAPI-застосунку, підключення роутерів
│   ├── training.py        # POST /train-model
│   ├── inference.py       # POST /predict
│   ├── preprocessing.py   # підготовка даних (однакова для навчання і передбачення)
│   ├── db.py              # підключення до SQLite, створення таблиць
│   └── config.py          # шляхи до бази та папки models/
├── src/                   # ноутбуки з попередніх лабораторних (main.ipynb)
├── models/                # збережена модель (створюється після /train-model)
├── data/                  # astrovision.db, star_classification_dataset.csv
├── docs/                  # опис проєкту
├── requirements.txt
└── README.md
```

## Запуск

1. Створіть і активуйте віртуальне середовище, встановіть залежності (у корені проєкту):

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

2. Запустіть сервер:

```
uvicorn app.main:app --reload
```

3. Відкрийте інтерактивну документацію (Swagger UI): http://127.0.0.1:8000/docs

Під час старту застосунок сам створює потрібні таблиці в базі даних, якщо їх ще немає.

## Виклик `POST /train-model`

Ендпоінт нічого не приймає. Через Swagger: `POST /train-model` → **Try it out** → **Execute**. Через термінал:

```
curl -X POST http://127.0.0.1:8000/train-model
```

Що відбувається після виклику:

1. Усі записи читаються з таблиці `stars` (разом із назвою типу з `star_types`).
2. Дані діляться на `train` і `new_input` у співвідношенні **90 : 10** (стратифіковано за типом зорі, `random_state=42`).
3. На `train` підбираються параметри підготовки даних: медіани та моди для пропусків, словники кодування категорій, `RobustScaler`.
4. Навчається Random Forest із найкращими гіперпараметрами з лабораторної №3 (`n_estimators=200`, `max_depth=30`, `min_samples_leaf=3`, `max_features=0.5`).
5. У папку `models/` зберігаються: `random_forest.joblib` (модель), `preprocessor.joblib` (параметри підготовки даних), `meta.json` (версія моделі, назви класів).
6. Передбачення на train-даних записуються в таблицю `predictions` із `source = 'train'`. Ідентифікатори об'єктів із `new_input` зберігаються в таблиці `new_input_ids`.

У відповіді повертаються кількість рядків у train та new_input, метрики та список збережених файлів. Результат запуску:

- рядків у train: `<9000>`, у new_input: `<1000>`;
- Macro F1 на `new_input`: `<значення з відповіді>`.

## Виклик `POST /predict`

Ендпоінт приймає JSON із сирими характеристиками зорі (не масштабованими і не закодованими). Усі поля необов'язкові, але якщо порожніх більше половини, запит відхиляється.

Приклад запиту:

```
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Star_ID": "NEW_0001",
    "Temperature_K": 4941.457,
    "Luminosity_L_Sun": 161.574,
    "Radius_R_Sun": 1.11,
    "Mass_M_Sun": 2.419,
    "Distance_LY": 70.259,
    "Apparent_Magnitude": 5.975,
    "Absolute_Magnitude": -0.691,
    "Age_Million_Years": 1969.922,
    "Metallicity": 0.06,
    "Rotation_Speed_KM_S": 2.54,
    "Surface_Gravity": 537.951,
    "Spectral_Class": "K",
    "Variable_Star": "No",
    "Star_Color": "Orange",
    "Constellation": "Lyra"
  }'
```

Приклад відповіді:

```json
{
  "prediction_id": 9002,
  "input_id": 2,
  "predicted_type_id": 1,
  "predicted_class": "Giant",
  "confidence": 1.0,
  "model_version": "rf-20261109-130257"
}
```

Що робить ендпоінт:

1. Завантажує модель і параметри підготовки даних із папки `models/`.
2. Застосовує до вхідних даних ті самі перетворення, що й під час навчання: пропуски заповнюються медіаною/модою train-вибірки, категорії кодуються тими самими словниками, числа масштабуються збереженим `RobustScaler`. Невідома категорія кодується як `-1`.
3. Робить передбачення і ймовірність класу.
4. Записує вхідні параметри в `inference_inputs`, а результат у `predictions` із `source = 'inference'`.

Обробка помилок:

| Ситуація | Відповідь |
|---|---|
| Порожній запит `{}` або майже всі поля порожні | `422` із поясненням |
| Некоректне значення (наприклад, від'ємна температура, невідомий спектральний клас) | `422` |
| Модель ще не навчена | `409` із підказкою викликати `/train-model` |

## Структура бази даних (`data/astrovision.db`)

| Таблиця | Призначення |
|---|---|
| `stars` | Початкові дані про зорі (10 000 рядків), містить `timestamp` |
| `star_types` | Довідник типів зір (`Type_ID`, `Type_Name`) |
| `stars_prepared` | Підготовлені дані з лабораторної №2 (до неї додано `timestamp`) |
| `predictions` | Результати передбачень: `source = 'train'` (навчання) або `'inference'` (запити до API) |
| `inference_inputs` | Усі вхідні параметри з HTTP-запитів на передбачення |
| `new_input_ids` | `Star_ID` об'єктів із 10% вибірки `new_input` |
| `predictions_lab3` | Стара таблиця `predictions` з лабораторної №3 (збережена для історії) |

Колонки `predictions`: `prediction_id`, `Star_ID`, `input_id` (зв'язок з `inference_inputs`), `model_name`, `source`, `y_true`, `y_pred`, `class_name`, `confidence`, `created_at`.

Колонки `inference_inputs`: `input_id`, `Star_ID`, 11 числових ознак, `Spectral_Class`, `Variable_Star`, `Star_Color`, `Constellation`, `created_at`.

## Приклади збережених передбачень

Запит у DB Browser for SQLite:

```sql
SELECT prediction_id, Star_ID, source, y_pred, class_name, confidence, created_at
FROM predictions
WHERE source = 'inference'
ORDER BY prediction_id DESC
LIMIT 5;
```

Результат (підставте свої рядки):

| prediction_id | Star_ID | source | y_pred | class_name | confidence | created_at |
|---|---|---|---|---|---|---|
| `<9002>` | `<NEW_0001>` | inference | `<1>` | `<Giant>` | `<1.0>` | `<дата>` |

## Тестові приклади

У Swagger у запит можна підставляти реальні об'єкти з таблиці `stars` (по одному на кожен тип). Це дає змогу показати, що сервіс розрізняє всі 7 класів.