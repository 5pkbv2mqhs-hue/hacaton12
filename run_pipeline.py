"""Единый интеграционный скрипт пайплайна Cross-sell (роль №5).

Воспроизводит все шаги итогового notebook.ipynb:
1. Явный выбор режима данных (demo или real) и загрузка CSV со строковыми ID.
2. Проверка единого контракта данных (раздел 3 ТЗ).
3. Вызов EDA (src/eda.py) и сохранение графиков.
4. Обучение Popularity (src/popularity.py) и Association Rules (src/rules.py) строго на train.
5. Оценка обеих моделей на test для K = 3, 5, 10 (seed = 42) строго по разделу 8 ТЗ
   -> сохранение metrics.csv и графика сравнения.
6. Отдельный блок «дополнительный анализ, не по протоколу ТЗ» с filter_packaging
   -> сохранение outputs/metrics_no_pack.csv и отдельного графика.
7. Формирование 3–5 примеров корзин с названиями из train и объяснениями
   (без раскрытия реальных receipt_id) -> сохранение recommendations.csv.

Запуск:
    python run_pipeline.py --mode real --data-dir data/processed
    python run_pipeline.py --mode demo --data-dir data/demo
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import pandas as pd

from src.eda import run_eda
from src.metrics import compute_coverage, evaluate_model
from src.popularity import build_popularity, recommend_popularity
from src.rules import build_rules, explain_rules, filter_packaging, recommend_rules

EXPECTED_COLUMNS: list[str] = [
    "receipt_id",
    "date",
    "item_id",
    "product_name",
    "category_1",
    "category_2",
    "unit_price",
    "quantity",
    "total_price",
    "store_id",
    "payment_method",
]
K_VALUES: tuple[int, ...] = (3, 5, 10)
SEED: int = 42


def load_csv(path: str | Path) -> pd.DataFrame:
    """Загружает CSV строго по контракту раздела 3 ТЗ (ID как str, date как datetime)."""
    return pd.read_csv(
        path,
        dtype={"receipt_id": str, "item_id": str, "store_id": str},
        parse_dates=["date"],
    )


def validate_contract(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Проверяет соблюдение единого контракта данных (раздел 3 ТЗ)."""
    for name, df in (("train", train_df), ("test", test_df)):
        if list(df.columns) != EXPECTED_COLUMNS:
            raise ValueError(
                f"Нарушение схемы {name}: ожидались колонки {EXPECTED_COLUMNS}, "
                f"получены {list(df.columns)}"
            )
        if df.duplicated(["receipt_id", "item_id"]).any():
            raise ValueError(f"В {name} обнаружены дубликаты пары (receipt_id, item_id).")

    if not set(train_df["receipt_id"]).isdisjoint(set(test_df["receipt_id"])):
        raise ValueError("Обнаружено пересечение receipt_id между train и test.")

    if train_df["date"].max() > test_df["date"].min():
        raise ValueError(
            f"Нарушен временной split: train.date.max()={train_df['date'].max()} > "
            f"test.date.min()={test_df['date'].min()}"
        )


def evaluate_models_grid(
    test_df: pd.DataFrame,
    models: dict[str, Callable[[list[str], int], list[str]]],
    train_item_ids: set[str],
    k_values: tuple[int, ...] = K_VALUES,
    seed: int = SEED,
) -> pd.DataFrame:
    """Прогоняет словарь моделей для всех K и возвращает итоговую таблицу метрик."""
    rows: list[dict[str, object]] = []
    for model_name, recommend_fn in models.items():
        for k in k_values:
            metrics = evaluate_model(test_df, recommend_fn, k=k, seed=seed)
            coverage = compute_coverage(
                test_df, recommend_fn, train_item_ids=train_item_ids, k=k, seed=seed
            )
            rows.append(
                {
                    "model": model_name,
                    "k": k,
                    "HitRate@K": metrics["HitRate@K"],
                    "Precision@K": metrics["Precision@K"],
                    "Recall@K": metrics["Recall@K"],
                    "MAP@K": metrics["MAP@K"],
                    "NDCG@K": metrics["NDCG@K"],
                    "MRR@K": metrics["MRR@K"],
                    "n_test_cases": metrics["n_test_cases"],
                    "coverage": coverage,
                }
            )
    return pd.DataFrame(rows)


def plot_metrics_comparison(
    metrics_df: pd.DataFrame,
    output_path: Path,
    title: str,
) -> None:
    """Строит и сохраняет сравнительный график HitRate@K, Precision@K и NDCG@K."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    metrics_to_plot = ("HitRate@K", "Precision@K", "NDCG@K")

    for ax, metric in zip(axes, metrics_to_plot):
        pivot = metrics_df.pivot(index="k", columns="model", values=metric)
        pivot.plot(kind="bar", ax=ax, rot=0)
        ax.set_title(metric)
        ax.set_xlabel("K")
        ax.set_ylabel("Значение")
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        ax.legend(title="Модель")

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def build_demo_recommendations(
    train_df: pd.DataFrame,
    pop_data: pd.DataFrame,
    rules_data: pd.DataFrame,
    k: int = 5,
) -> pd.DataFrame:
    """Формирует 3–5 показательных корзин без раскрытия реальных receipt_id."""
    product_names = (
        train_df.drop_duplicates("item_id")
        .set_index("item_id")["product_name"]
        .to_dict()
    )

    antecedent_counts = (
        rules_data["antecedent"].value_counts()
        if not rules_data.empty
        else pd.Series(dtype=int)
    )
    strong_item = (
        antecedent_counts.index[0]
        if len(antecedent_counts) > 0
        else pop_data["item_id"].iloc[0]
    )

    partial_candidates = antecedent_counts[
        (antecedent_counts >= 1) & (antecedent_counts < k)
    ]
    partial_item = (
        partial_candidates.index[0]
        if len(partial_candidates) > 0
        else pop_data["item_id"].iloc[min(1, len(pop_data) - 1)]
    )

    items_with_rules = set(antecedent_counts.index)
    rare_candidates = pop_data.loc[~pop_data["item_id"].isin(items_with_rules), "item_id"]
    rare_item = (
        rare_candidates.iloc[-1]
        if len(rare_candidates) > 0
        else pop_data["item_id"].iloc[-1]
    )

    second_item = pop_data["item_id"].iloc[min(2, len(pop_data) - 1)]
    if second_item == strong_item and len(pop_data) > 3:
        second_item = pop_data["item_id"].iloc[3]

    example_baskets: list[tuple[str, list[str]]] = [
        ("ex_1", [strong_item]),
        ("ex_2", [partial_item]),
        ("ex_3", [rare_item]),
        ("ex_4", [strong_item, second_item]),
    ]

    rows: list[dict[str, object]] = []
    for example_id, basket in example_baskets:
        basket_json = json.dumps(basket, ensure_ascii=False)

        pop_recs = recommend_popularity(basket, pop_data, k=k)
        for rank, item_id in enumerate(pop_recs, start=1):
            rows.append(
                {
                    "example_id": example_id,
                    "model": "Popularity",
                    "basket": basket_json,
                    "rank": rank,
                    "item_id": item_id,
                    "product_name": product_names.get(item_id, "unknown"),
                    "reason": "Популярный товар по числу чеков обучающего периода",
                }
            )

        rule_recs = recommend_rules(basket, rules_data, pop_data, k=k)
        rule_reasons = explain_rules(basket, rule_recs, rules_data, pop_data)
        for rank, (item_id, reason) in enumerate(zip(rule_recs, rule_reasons), start=1):
            rows.append(
                {
                    "example_id": example_id,
                    "model": "Association Rules",
                    "basket": basket_json,
                    "rank": rank,
                    "item_id": item_id,
                    "product_name": product_names.get(item_id, "unknown"),
                    "reason": reason,
                }
            )

    return pd.DataFrame(rows)


def run_pipeline(mode: str, data_dir: Path, figures_dir: Path) -> None:
    print(f"=== Запуск интеграционного пайплайна (режим: {mode}, каталог: {data_dir}) ===")

    train_df = load_csv(data_dir / "train_clean.csv")
    test_df = load_csv(data_dir / "test_clean.csv")
    validate_contract(train_df, test_df)
    print(
        f"Данные загружены и проверены: train={len(train_df)} строк "
        f"({train_df['receipt_id'].nunique()} чеков, {train_df['item_id'].nunique()} SKU), "
        f"test={len(test_df)} строк ({test_df['receipt_id'].nunique()} чеков)."
    )

    returns_path = data_dir / "returns_summary.csv"
    if returns_path.exists():
        returns_df = pd.read_csv(returns_path)
        print("Сводка возвратов (returns_summary.csv):")
        print(returns_df.to_string(index=False))

    figures_dir.mkdir(parents=True, exist_ok=True)
    # Итоговый описательный EDA по всему очищенному периоду (раздел 6 ТЗ);
    # обучение моделей ниже выполняется строго на train_df без утечки из test.
    full_clean_df = pd.concat([train_df, test_df], ignore_index=True)
    eda_stats = run_eda(full_clean_df, output_dir=str(figures_dir))
    print("EDA выполнен, ключи статистики:", list(eda_stats.keys()))

    pop_data = build_popularity(train_df)
    rules_data = build_rules(train_df)
    train_item_ids = set(train_df["item_id"].unique())
    print(
        f"Обучено на train: Popularity={len(pop_data)} SKU, "
        f"Association Rules={len(rules_data)} правил."
    )

    # 1) Основной протокол оценки строго по разделу 8 ТЗ -> metrics.csv
    models_main = {
        "Popularity": lambda basket, k: recommend_popularity(basket, pop_data, k),
        "Association Rules": lambda basket, k: recommend_rules(basket, rules_data, pop_data, k),
    }
    metrics_df = evaluate_models_grid(test_df, models_main, train_item_ids=train_item_ids)
    metrics_df.to_csv("metrics.csv", index=False)
    print("\n=== Основная таблица метрик (metrics.csv, строго по разделу 8 ТЗ) ===")
    print(metrics_df.to_string(index=False))
    plot_metrics_comparison(
        metrics_df,
        figures_dir / "model_comparison_main.png",
        title="Сравнение моделей (основной протокол раздела 8 ТЗ)",
    )

    # 2) Дополнительный анализ с фильтром упаковки (не смешивается с основным metrics.csv)
    rules_no_pack, pop_no_pack = filter_packaging(train_df, rules_data, pop_data)
    models_no_pack = {
        "Popularity (без упаковки)": lambda basket, k: recommend_popularity(basket, pop_no_pack, k),
        "Association Rules (без упаковки)": lambda basket, k: recommend_rules(
            basket, rules_no_pack, pop_no_pack, k
        ),
    }
    metrics_no_pack_df = evaluate_models_grid(
        test_df, models_no_pack, train_item_ids=train_item_ids
    )
    Path("outputs").mkdir(parents=True, exist_ok=True)
    metrics_no_pack_df.to_csv("outputs/metrics_no_pack.csv", index=False)
    print("\n=== Дополнительный анализ, не по протоколу ТЗ (с filter_packaging) ===")
    print(metrics_no_pack_df.to_string(index=False))
    plot_metrics_comparison(
        metrics_no_pack_df,
        figures_dir / "model_comparison_no_packaging.png",
        title="Сравнение моделей с filter_packaging (дополнительный анализ, не по протоколу ТЗ)",
    )

    # 3) Демонстрация рекомендаций -> recommendations.csv
    recs_df = build_demo_recommendations(train_df, pop_no_pack, rules_no_pack, k=5)
    recs_df.to_csv("recommendations.csv", index=False)
    print(f"\nСохранено recommendations.csv ({len(recs_df)} строк).")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Интеграционный пайплайн Cross-sell (роль №5).")
    parser.add_argument("--mode", choices=("demo", "real"), default="real", help="Режим данных.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Папка с train_clean.csv и test_clean.csv (по умолчанию data/processed или data/demo).",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("outputs/figures"),
        help="Папка для сохранения графиков.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    default_dir = Path("data/processed") if args.mode == "real" else Path("data/demo")
    run_pipeline(mode=args.mode, data_dir=args.data_dir or default_dir, figures_dir=args.figures_dir)