# Рекомендательная система Cross-sell для зоомагазина (Эвотор ОФД, датасет №14)

Воспроизводимый программный прототип рекомендательной системы Cross-sell на обезличенных кассовых чеках зоомагазина (`store_34`). По товарам текущей корзины система формирует ранжированный TOP-K дополнительных товаров и текстовые объяснения причин рекомендации.

## Структура проекта

```text
TOP1reco/
├── data/
│   ├── demo/                  # синтетические train_clean.csv и test_clean.csv (40–50 чеков)
│   └── processed/             # локальные train_clean.csv, test_clean.csv, returns_summary.csv (в .gitignore)
├── src/
│   ├── __init__.py
│   ├── prep.py                # Участник №1: очистка XLSB и временной split 80/20
│   ├── eda.py                 # Участник №2: EDA и графики
│   ├── popularity.py          # Участник №2: baseline Popularity
│   ├── rules.py               # Участник №3: ассоциативные правила + filter_packaging + объяснения
│   └── metrics.py             # Участник №4: протокол оценки (раздел 8 ТЗ) + compute_coverage
├── tests/
│   ├── test_prep.py
│   ├── test_popularity.py
│   ├── test_rules.py
│   └── test_metrics.py
├── notes/
│   ├── notes_1.md ... notes_5.md
├── outputs/
│   └── figures/               # графики EDA и сравнения моделей
├── run_pipeline.py            # полный воспроизводимый интеграционный скрипт (эквивалент notebook.ipynb)
├── requirements.txt
├── README.md
├── eda_report.md
├── business_case.md
├── metrics.csv                # основной протокол раздела 8 ТЗ (6 строк: 2 модели x K=3,5,10)
└── recommendations.csv        # 3–5 примеров корзин с названиями и объяснениями