# hw2: рекомендательный пайплайн на данных Дзена

ФИО: Дробин Максим Андреевич, Б05-331д


# Данные

Архив Дзена: _вставьте ссылку_. Положите `user_ratings.gz` (userId, trainRatings, testRatings) и `item_meta.gz` (itemId, title, content) в `data/`.

# Запуск:
```
pip install -r requirements.txt
python make_notebook.py
jupyter nbconvert --to notebook --execute --inplace experiments.ipynb
```
Параметры: `config.json`. Без временных меток история делится внутри пользователя по фиксированному seed: hist/attr/val = 60/25/15%. Тест используется только для метрик. Загрузчик понимает JSON Lines, JSON и CSV (словари в JSON-строках); при другом формате правьте `models/data.py`.
