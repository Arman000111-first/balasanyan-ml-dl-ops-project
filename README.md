# ML/DL Ops project

Учебный проект по дисциплине ML/DL Ops

## Описание проекта

В проекте решается задача регрессии. Модель предсказывает цену объявления по характеристикам жилья

## Данные

Данные Inside Airbnb хранятся в учебном S3-хранилище

В prepared/listings.csv 20 151 строка за три даты. В prepared/train.csv 5 724 строки за 21.03.2026

Для обучения используем listings.csv. Целевая переменная - price. Последний срез данных оставляем для тестирования

## Структура проекта

- 01_training.ipynb - обучение модели
- 01_read_data.ipynb - чтение данных из S3 и проверка локальной копии
- 02_pipeline.ipynb - сохранение и загрузка Pipeline
- 03_mlflow.ipynb - сравнение экспериментов
- 04_statistics.ipynb - сравнение ошибок моделей
- mlops - функции подготовки данных, обучения и API
- tests - тесты проекта
- app.py - приложение Streamlit

## Установка библиотек

Для запуска нужен Python 3.12. Команды выполняются в PowerShell из папки проекта

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

## Подключение к S3

Если файла .env ещё нет, его можно создать из шаблона

~~~powershell
Copy-Item .env.example .env
~~~

В .env укажите переменные AWS_ACCESS_KEY_ID и AWS_SECRET_ACCESS_KEY. Ключи доступа предоставлены преподавателем. Файл .env добавлен в .gitignore

Параметры подключения

- Endpoint - https://storage.yandexcloud.net
- Bucket - mlops26-course-bucket
- Key - prepared/listings.csv

## Чтение данных

В 01_read_data.ipynb данные загружаются из S3. Если файла data/train.csv ещё нет, ноутбук сохраняет копию локально

Для проверки перехода на копию используется ключ отсутствующего объекта. При ошибке доступа или сети read_data может прочитать файл, путь к которому передан в функцию

## Обучение модели

Обучение проводится в 01_training.ipynb. Для запуска JupyterLab

~~~powershell
.\.venv\Scripts\python.exe -m jupyterlab
~~~

Данные загружаются из S3. Числовые признаки масштабируются, категориальные кодируются с помощью OneHotEncoder. Из признаков удаляются listing_id и snapshot_date

Метрики модели на тестовой выборке

- MAE - 60,67
- R2 - 0,682

## Pipeline

В 02_pipeline.ipynb предобработка и модель объединены в sklearn Pipeline. Для обработки признаков используется ColumnTransformer

В ноутбуке модель сохраняется в artifacts/model.pkl, затем загружается для расчёта метрик на тестовой выборке. Совпадение прогнозов до и после сохранения проверяется в tests/test_pipeline.py

## Docker Batch

Обучение запускается из mlops.train. Для сборки образа используется Dockerfile.train

Команда запуска

~~~powershell
docker compose up --build --exit-code-from train train
~~~

Контейнер загружает данные из S3, обучает модель и сохраняет её в общий volume. При проверке train завершился с кодом 0

## Docker API

API находится в mlops/api.py. Для сборки используется Dockerfile.api

~~~powershell
docker compose up --build
~~~

Сначала запускается train. После его завершения api загружает модель из общего volume

Для проверки откройте http://localhost:8000/docs и выберите POST /predict. Пример запроса

~~~json
{"features": {"latitude": 40.7, "longitude": -74.0, "accommodates": 2, "bathrooms": 1, "bedrooms": 1, "beds": 1, "minimum_nights": 2, "neighbourhood_cleansed": "Manhattan", "property_type": "Apartment", "room_type": "Entire home/apt"}}
~~~

При проверке API вернул прогноз 135,73

Для остановки контейнеров

~~~powershell
docker compose stop
~~~

## MLflow

Эксперименты проводятся в 03_mlflow.ipynb. В MLflow сохраняются параметры, метрики и обученные модели

В ноутбуке сравниваются два запуска с разной глубиной дерева

## Тестирование

Тесты находятся в папке tests. Проверяются подготовка данных, работа Pipeline, сохранение модели и запрос к API

Для тестов используется небольшой набор данных. Доступ к S3 и запуск Docker не требуются

~~~powershell
.\.venv\Scripts\python.exe -m pytest -q
~~~

При локальной проверке прошли 11 тестов

## GitHub Actions

Для автоматического тестирования используется GitHub Actions. Workflow находится в .github/workflows/tests.yml

При push и pull_request устанавливаются зависимости и запускаются тесты

## Streamlit

Приложение находится в app.py

~~~powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
~~~

В приложении можно загрузить CSV с прогнозами и базовую выборку. Отображаются число объектов, статистики и графики распределений

## Статистика

В 04_statistics.ipynb сравниваются ошибки двух моделей. При бутстрэпе объявления с одинаковым listing_id берутся целиком

MAE снизилась с 117,98 до 60,67. Для независимой проверки нужен новый срез данных

## Пакетный прогноз

Сначала выполните 02_pipeline.ipynb, чтобы сохранить модель локально. Создайте папку data и положите в неё свой файл new.csv с колонкой listing_id и всеми признаками из примера запроса к API

Команда сохраняет в predictions.csv две колонки - listing_id и prediction. Этот файл можно загрузить в Streamlit

~~~powershell
.\.venv\Scripts\python.exe -m mlops.batch --input data/new.csv --output artifacts/predictions.csv --id listing_id
~~~
