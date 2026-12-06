# Технические заметки Участника №5: Архитектура и интеграция

## 1. Архитектура и поток данных
Реализован единый воспроизводимый контур интеграции — скрипт `run_pipeline.py` и эквивалентный ноутбук `notebook.ipynb`:

`XLSB → src/prep.py → train_clean.csv / test_clean.csv → src/eda.py (EDA) + src/popularity.py + src/rules.py (обучение на train) → src/metrics.py (оценка на test, seed=42, K=3,5,10) → metrics.csv, outputs/metrics_no_pack.csv, recommendations.csv, outputs/figures/`

## 2. Согласованные архитектурные решения
1. **Разделение `evaluate_model` и `compute_coverage`:** сигнатура `evaluate_model(test_df, recommend_fn, k=5, seed=42)` сохранена строго по разделу 4 ТЗ, покрытие каталога вынесено в `compute_coverage(test_df, recommend_fn, train_item_ids, k=5, seed=42)`.
2. **Симметричная политика упаковки:**
   - В `src/popularity.py` по замечанию интеграции убрана жёсткая фильтрация упаковки из `build_popularity()` (возвращаются все 1 671 SKU).
   - Основной файл `metrics.csv` и график `outputs/figures/model_comparison_main.png` считаются строго по разделу 8 ТЗ без `filter_packaging()` (обе модели на всех 1 671 SKU, 925 тестовых случаев).
   - Вариант с `filter_packaging(train_df, rules_data, pop_data)` вынесен отдельно в `outputs/metrics_no_pack.csv` и `outputs/figures/model_comparison_no_packaging.png` с подписью *«дополнительный анализ, не по протоколу ТЗ»* (обе модели без упаковки, 1 669 SKU).
3. **Защита от утечек и воспроизводимость:**
   - ID (`receipt_id`, `item_id`, `store_id`) всегда читаются как `str`, `date` — как `datetime`.
   - `validate_contract(train_df, test_df)` проверяет 11 колонок, отсутствие дублей `(receipt_id, item_id)`, непересечение `receipt_id` и порядок `train.date.max() <= test.date.min()`.
   - Поддерживаются два явных режима (`--mode real` и `--mode demo`); синтетический набор хранится в `data/demo/` (45 чеков: 36 train / 9 test, ID `i1..i13, i_new`) и не подменяет реальные результаты.
   - В `recommendations.csv` колонка `basket` сериализована в JSON-строку, реальные `receipt_id` не раскрываются.

## 3. Итог интеграции и проверок
- **Тесты (`python -m pytest -v`):** **47 passed** (`test_metrics.py` — 25, `test_rules.py` — 13, `test_popularity.py` — 8, `test_prep.py` — 1).
- **Реальный прогон (`run_pipeline.py` и `notebook.ipynb`):**
  - `train_clean.csv`: 15 750 строк, 7 026 чеков, 1 671 SKU; `test_clean.csv`: 3 812 строк, 1 757 чеков (925 тестовых случаев).
  - Сгенерированы симметричные `metrics.csv` (6 строк) и `outputs/metrics_no_pack.csv` (6 строк), `recommendations.csv` (40 строк, 4 корзины × 2 модели × 5 позиций) и 18 графиков в `outputs/figures/`.
- **Готовые артефакты интеграции:** `src/metrics.py`, `tests/test_metrics.py`, `run_pipeline.py`, `notebook.ipynb`, `data/demo/`, `requirements.txt`, `README.md`, `eda_report.md`, `business_case.md`, `notes/notes_4.md`, `notes/notes_5.md`.
