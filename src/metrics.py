"""Модуль офлайн-оценки качества рекомендательных моделей (роль №4).

Протокол оценки соответствует разделам 4 и 8 ТЗ:
- Учитываются только чеки test_df с >= 2 различными товарами (item_id).
- Чеки сортируются по receipt_id, товары внутри чека — по item_id.
- В каждом подходящем чеке скрывается ровно один товар с помощью локального
  генератора random.Random(seed). Остальные товары составляют basket,
  скрытый товар — target.
- Неизвестные в train цели (холодный старт) не исключаются.
- Нарушения контракта рекомендаций (не list[str], дубликаты, товары из basket,
  длина > k) вызывают исключение, а не исправляются скрыто.
"""

from __future__ import annotations

import math
import random
from typing import Callable, Iterable, Sequence

import pandas as pd

REQUIRED_COLUMNS: tuple[str, str] = ("receipt_id", "item_id")
METRIC_KEYS: tuple[str, ...] = (
    "HitRate@K",
    "Precision@K",
    "Recall@K",
    "MAP@K",
    "NDCG@K",
    "MRR@K",
    "n_test_cases",
)


def _validate_k(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError(
            f"Параметр k должен быть положительным целым числом, получено: {k!r}"
        )


def _validate_seed(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"Параметр seed должен быть целым числом, получено: {seed!r}")


def _validate_non_empty_str(value: object, field_name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(
            f"Значение {field_name} должно иметь тип str, получено: {type(value).__name__}."
        )
    if value.strip() == "":
        raise ValueError(f"Значение {field_name} не должно быть пустой строкой.")


def _validate_test_df(test_df: pd.DataFrame) -> None:
    if not isinstance(test_df, pd.DataFrame):
        raise TypeError(
            f"test_df должен быть pandas.DataFrame, получено: {type(test_df).__name__}"
        )

    missing = [col for col in REQUIRED_COLUMNS if col not in test_df.columns]
    if missing:
        raise ValueError(f"В test_df отсутствуют обязательные колонки: {missing}")

    if test_df.empty:
        raise ValueError("В test_df нет строк для формирования тестовых случаев.")

    for col in REQUIRED_COLUMNS:
        series = test_df[col]
        if series.isna().any():
            raise ValueError(f"Колонка {col!r} в test_df содержит пропуски (NaN/None).")
        values = series.tolist()
        if not all(isinstance(val, str) for val in values):
            raise TypeError(
                f"Все значения в колонке {col!r} должны иметь тип str (не числа)."
            )
        if any(val.strip() == "" for val in values):
            raise ValueError(
                f"Колонка {col!r} в test_df содержит пустые или пробельные строки."
            )


def prepare_test_cases(
    test_df: pd.DataFrame,
    seed: int = 42,
) -> list[tuple[str, list[str], str]]:
    """Формирует детерминированный список тестовых случаев (receipt_id, basket, target).

    Входной DataFrame не изменяется.
    """
    _validate_test_df(test_df)
    _validate_seed(seed)

    receipt_items: dict[str, set[str]] = {}
    for receipt_id, item_id in zip(
        test_df["receipt_id"].tolist(),
        test_df["item_id"].tolist(),
    ):
        receipt_items.setdefault(receipt_id, set()).add(item_id)

    qualifying_receipts = sorted(
        rid for rid, items in receipt_items.items() if len(items) >= 2
    )
    if not qualifying_receipts:
        raise ValueError(
            "В test_df нет подходящих чеков (требуется >= 2 различных товаров в чеке)."
        )

    rng = random.Random(seed)
    cases: list[tuple[str, list[str], str]] = []
    for receipt_id in qualifying_receipts:
        sorted_items = sorted(receipt_items[receipt_id])
        target = rng.choice(sorted_items)
        basket = [item for item in sorted_items if item != target]
        cases.append((receipt_id, basket, target))

    return cases


def validate_recommendations(
    recommendations: list[str],
    basket: Sequence[str],
    k: int,
    receipt_id: str | None = None,
) -> None:
    """Проверяет соблюдение контракта выдачи рекомендаций (разделы 4 и 8 ТЗ)."""
    _validate_k(k)
    ctx = f" (чек {receipt_id!r})" if receipt_id is not None else ""

    if not isinstance(recommendations, list):
        raise TypeError(
            f"Нарушение контракта{ctx}: рекомендации должны быть list[str], "
            f"получено {type(recommendations).__name__}."
        )

    if len(recommendations) > k:
        raise ValueError(
            f"Нарушение контракта{ctx}: длина выдачи {len(recommendations)} превышает K={k}."
        )

    if not all(isinstance(item, str) for item in recommendations):
        raise TypeError(
            f"Нарушение контракта{ctx}: все ID в рекомендациях должны быть типа str."
        )

    if any(item.strip() == "" for item in recommendations):
        raise ValueError(
            f"Нарушение контракта{ctx}: рекомендации содержат пустой ID."
        )

    if len(set(recommendations)) != len(recommendations):
        raise ValueError(
            f"Нарушение контракта{ctx}: в рекомендациях обнаружены дубликаты."
        )

    basket_set = set(basket)
    overlap = [item for item in recommendations if item in basket_set]
    if overlap:
        raise ValueError(
            f"Нарушение контракта{ctx}: рекомендации содержат товары из входной корзины: {overlap}."
        )


def score_single_case(
    recommendations: list[str],
    target: str,
    k: int,
) -> dict[str, float]:
    """Рассчитывает метрики качества для одного тестового чека с одним скрытым товаром.

    Проверяет контракт выдачи (list[str], непустые ID, без дубликатов, длина <= k),
    чтобы прямой вызов функции не засчитывал попадания за пределами TOP-K.
    """
    _validate_k(k)
    _validate_non_empty_str(target, "target")
    validate_recommendations(recommendations, basket=(), k=k)

    if target in recommendations:
        rank = recommendations.index(target) + 1
        return {
            "HitRate@K": 1.0,
            "Precision@K": 1.0 / k,
            "Recall@K": 1.0,
            "MAP@K": 1.0 / rank,
            "NDCG@K": 1.0 / math.log2(rank + 1),
            "MRR@K": 1.0 / rank,
        }

    return {
        "HitRate@K": 0.0,
        "Precision@K": 0.0,
        "Recall@K": 0.0,
        "MAP@K": 0.0,
        "NDCG@K": 0.0,
        "MRR@K": 0.0,
    }


def evaluate_model(
    test_df: pd.DataFrame,
    recommend_fn: Callable[[list[str], int], list[str]],
    k: int = 5,
    seed: int = 42,
) -> dict[str, float | int]:
    """Оценивает рекомендательную функцию на test_df по протоколу раздела 8 ТЗ.

    Параметры
    ---------
    test_df : pd.DataFrame
        Тестовая выборка с колонками receipt_id (str) и item_id (str).
    recommend_fn : Callable[[list[str], int], list[str]]
        Функция вида recommend_fn(basket, k) -> list[str].
    k : int, default=5
        Размер TOP-K выдачи (положительное целое).
    seed : int, default=42
        Зерно локального генератора random.Random для скрытия одного товара в чеке.

    Возвращает
    ----------
    dict[str, float | int]
        Словарь с ключами HitRate@K, Precision@K, Recall@K, MAP@K, NDCG@K, MRR@K,
        n_test_cases.
    """
    _validate_k(k)
    _validate_seed(seed)
    if not callable(recommend_fn):
        raise TypeError("recommend_fn должна быть вызываемой функцией.")

    cases = prepare_test_cases(test_df, seed=seed)

    totals = {
        "HitRate@K": 0.0,
        "Precision@K": 0.0,
        "Recall@K": 0.0,
        "MAP@K": 0.0,
        "NDCG@K": 0.0,
        "MRR@K": 0.0,
    }

    for receipt_id, basket, target in cases:
        recs = recommend_fn(list(basket), k)
        validate_recommendations(recs, basket, k, receipt_id=receipt_id)
        case_scores = score_single_case(recs, target, k)
        for metric_name, value in case_scores.items():
            totals[metric_name] += value

    n_cases = len(cases)
    result: dict[str, float | int] = {
        metric_name: total / n_cases for metric_name, total in totals.items()
    }
    result["n_test_cases"] = n_cases
    return result


def compute_coverage(
    test_df: pd.DataFrame,
    recommend_fn: Callable[[list[str], int], list[str]],
    train_item_ids: Iterable[str],
    k: int = 5,
    seed: int = 42,
) -> float:
    """Вычисляет покрытие каталога train рекомендациями модели на test_df.

    Формула (раздел 8 ТЗ):
        coverage = |уникальные рекомендованные ID| / |уникальные ID каталога train|

    Параметры
    ---------
    test_df : pd.DataFrame
        Тестовая выборка с колонками receipt_id (str) и item_id (str).
    recommend_fn : Callable[[list[str], int], list[str]]
        Функция вида recommend_fn(basket, k) -> list[str].
    train_item_ids : Iterable[str]
        Набор ID товаров каталога train (все элементы типа str).
    k : int, default=5
        Размер TOP-K выдачи (положительное целое).
    seed : int, default=42
        Зерно локального генератора random.Random (совпадает с evaluate_model).

    Возвращает
    ----------
    float
        Доля уникальных товаров каталога train, появившихся в рекомендациях, в [0.0, 1.0].
    """
    _validate_k(k)
    _validate_seed(seed)
    if not callable(recommend_fn):
        raise TypeError("recommend_fn должна быть вызываемой функцией.")

    catalog_list = list(train_item_ids)
    if not catalog_list:
        raise ValueError("train_item_ids не может быть пустым.")
    if not all(isinstance(item, str) for item in catalog_list):
        raise TypeError("Все элементы train_item_ids должны иметь тип str.")
    if any(item.strip() == "" for item in catalog_list):
        raise ValueError("train_item_ids содержит пустые или пробельные строки.")
    train_catalog = set(catalog_list)

    cases = prepare_test_cases(test_df, seed=seed)
    recommended_union: set[str] = set()

    for receipt_id, basket, _ in cases:
        recs = recommend_fn(list(basket), k)
        validate_recommendations(recs, basket, k, receipt_id=receipt_id)
        unknown_recs = set(recs) - train_catalog
        if unknown_recs:
            raise ValueError(
                f"Нарушение контракта (чек {receipt_id!r}): модель рекомендовала товары "
                f"вне каталога train: {sorted(unknown_recs)}."
            )
        recommended_union.update(recs)

    return len(recommended_union) / len(train_catalog)