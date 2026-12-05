"""Автоматические тесты для модуля src/metrics.py (роль №4).

Совместимы с запуском через pytest (`python -m pytest -v tests/test_metrics.py`)
и стандартный unittest (`python -m unittest -v tests/test_metrics.py`).
"""

from __future__ import annotations

import math
import random
import unittest

import pandas as pd

from src.metrics import (
    METRIC_KEYS,
    compute_coverage,
    evaluate_model,
    prepare_test_cases,
    score_single_case,
    validate_recommendations,
)


def _sample_test_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "receipt_id": ["r01", "r01", "r02", "r02", "r02", "r03"],
            "item_id": ["001", "002", "001", "003", "004", "005"],
        }
    )


class TestMetrics(unittest.TestCase):
    def test_manual_hit_at_rank_2_k5(self) -> None:
        """Ручной пример из раздела 8 ТЗ: K=5, попадание на 2-е место."""
        scores = score_single_case(["i1", "i2", "i3", "i4", "i5"], target="i2", k=5)
        self.assertEqual(scores["HitRate@K"], 1.0)
        self.assertAlmostEqual(scores["Precision@K"], 0.2, places=12)
        self.assertEqual(scores["Recall@K"], 1.0)
        self.assertAlmostEqual(scores["MAP@K"], 0.5, places=12)
        self.assertAlmostEqual(scores["NDCG@K"], 1.0 / math.log2(3), places=12)
        self.assertAlmostEqual(scores["NDCG@K"], 0.6309297535714575, places=12)
        self.assertAlmostEqual(scores["MRR@K"], 0.5, places=12)

        df = pd.DataFrame({"receipt_id": ["r1", "r1"], "item_id": ["a", "b"]})
        _, _, target = prepare_test_cases(df, seed=42)[0]
        res = evaluate_model(
            df,
            lambda basket, k: ["x1", target, "x2", "x3", "x4"][:k],
            k=5,
            seed=42,
        )
        self.assertEqual(set(res.keys()), set(METRIC_KEYS))
        self.assertEqual(res["n_test_cases"], 1)
        self.assertEqual(res["HitRate@K"], 1.0)
        self.assertAlmostEqual(res["Precision@K"], 0.2, places=12)
        self.assertEqual(res["Recall@K"], 1.0)
        self.assertAlmostEqual(res["MAP@K"], 0.5, places=12)
        self.assertAlmostEqual(res["NDCG@K"], 1.0 / math.log2(3), places=12)
        self.assertAlmostEqual(res["MRR@K"], 0.5, places=12)

    def test_manual_miss_k5(self) -> None:
        """Ручной пример из раздела 8 ТЗ: промах -> все метрики 0."""
        df = pd.DataFrame({"receipt_id": ["r1", "r1"], "item_id": ["a", "b"]})
        res = evaluate_model(
            df,
            lambda basket, k: ["x1", "x2", "x3", "x4", "x5"][:k],
            k=5,
            seed=42,
        )
        self.assertEqual(res["n_test_cases"], 1)
        for key in ("HitRate@K", "Precision@K", "Recall@K", "MAP@K", "NDCG@K", "MRR@K"):
            self.assertEqual(res[key], 0.0)

    def test_hit_at_rank_1_and_rank_3(self) -> None:
        s1 = score_single_case(["t", "x", "y"], target="t", k=3)
        self.assertEqual(s1["HitRate@K"], 1.0)
        self.assertAlmostEqual(s1["Precision@K"], 1.0 / 3.0, places=12)
        self.assertEqual(s1["Recall@K"], 1.0)
        self.assertEqual(s1["MAP@K"], 1.0)
        self.assertEqual(s1["NDCG@K"], 1.0)
        self.assertEqual(s1["MRR@K"], 1.0)

        s3 = score_single_case(["x", "y", "t"], target="t", k=3)
        self.assertAlmostEqual(s3["MAP@K"], 1.0 / 3.0, places=12)
        self.assertAlmostEqual(s3["MRR@K"], 1.0 / 3.0, places=12)
        self.assertAlmostEqual(s3["NDCG@K"], 0.5, places=12)  # 1 / log2(4) = 0.5

    def test_score_single_case_rejects_overflow_and_invalid_inputs(self) -> None:
        """Прямой вызов score_single_case не допускает длину > k, дубли и невалидные типы."""
        with self.assertRaises(ValueError):
            score_single_case(["a", "b", "c", "target"], target="target", k=3)
        with self.assertRaises(ValueError):
            score_single_case(["a", "a"], target="a", k=3)
        with self.assertRaises(ValueError):
            score_single_case(["a"], target="   ", k=3)
        with self.assertRaises(TypeError):
            score_single_case(("a", "b"), target="a", k=3)  # type: ignore[arg-type]

    def test_precision_divides_by_k_when_fewer_than_k_returned(self) -> None:
        """Precision@K = hit / K даже если выдано меньше K рекомендаций."""
        df = pd.DataFrame({"receipt_id": ["r1", "r1"], "item_id": ["a", "b"]})
        _, _, target = prepare_test_cases(df, seed=42)[0]
        res = evaluate_model(
            df,
            lambda basket, k: ["x1", target],  # длина 2 при K=5
            k=5,
            seed=42,
        )
        self.assertEqual(res["HitRate@K"], 1.0)
        self.assertAlmostEqual(res["Precision@K"], 0.2, places=12)
        self.assertAlmostEqual(res["MRR@K"], 0.5, places=12)

    def test_empty_recommendations_allowed(self) -> None:
        df = _sample_test_df()
        res = evaluate_model(df, lambda basket, k: [], k=5, seed=42)
        self.assertEqual(res["n_test_cases"], 2)
        for key in ("HitRate@K", "Precision@K", "Recall@K", "MAP@K", "NDCG@K", "MRR@K"):
            self.assertEqual(res[key], 0.0)

    def test_single_item_receipts_and_repeated_rows_in_receipt(self) -> None:
        """Чеки с < 2 уникальными товарами исключаются (даже при повторе строк)."""
        df = pd.DataFrame(
            {
                "receipt_id": ["r1", "r1", "r2", "r2", "r2", "r3"],
                "item_id": ["i1", "i1", "i1", "i2", "i2", "i3"],
            }
        )
        cases = prepare_test_cases(df, seed=42)
        self.assertEqual(len(cases), 1)
        rid, basket, target = cases[0]
        self.assertEqual(rid, "r2")
        self.assertEqual(sorted(basket + [target]), ["i1", "i2"])

    def test_error_when_no_qualifying_receipts(self) -> None:
        df_single = pd.DataFrame(
            {"receipt_id": ["r1", "r2", "r2"], "item_id": ["i1", "i2", "i2"]}
        )
        with self.assertRaises(ValueError):
            evaluate_model(df_single, lambda b, k: [], k=5, seed=42)

        df_empty = pd.DataFrame(
            {"receipt_id": pd.Series(dtype=str), "item_id": pd.Series(dtype=str)}
        )
        with self.assertRaises(ValueError):
            evaluate_model(df_empty, lambda b, k: [], k=5, seed=42)

    def test_reproducibility_and_row_order_independence(self) -> None:
        df = _sample_test_df()
        df_shuffled = df.iloc[::-1].reset_index(drop=True)

        random.seed(999)
        before_state = random.getstate()

        cases_1 = prepare_test_cases(df, seed=42)
        cases_2 = prepare_test_cases(df_shuffled, seed=42)

        after_state = random.getstate()
        self.assertEqual(before_state, after_state)
        self.assertEqual(cases_1, cases_2)

        fn = lambda b, k: [x for x in ["001", "002", "003", "004"] if x not in b][:k]
        r1 = evaluate_model(df, fn, k=3, seed=42)
        r2 = evaluate_model(df_shuffled, fn, k=3, seed=42)
        self.assertEqual(r1, r2)

    def test_same_cases_across_models_and_k(self) -> None:
        df = _sample_test_df()
        seen_k3: list[list[str]] = []
        seen_k10: list[list[str]] = []

        def model_a(basket: list[str], k: int) -> list[str]:
            seen_k3.append(list(basket))
            return []

        def model_b(basket: list[str], k: int) -> list[str]:
            seen_k10.append(list(basket))
            return []

        evaluate_model(df, model_a, k=3, seed=42)
        evaluate_model(df, model_b, k=10, seed=42)
        self.assertEqual(seen_k3, seen_k10)

    def test_cold_start_target_not_excluded(self) -> None:
        """Неизвестные в train цели не исключаются из оценки и дают 0 при промахе."""
        df = pd.DataFrame(
            {"receipt_id": ["r1", "r1"], "item_id": ["known_in_train", "brand_new_item"]}
        )
        cases = prepare_test_cases(df, seed=42)
        self.assertEqual(cases, [("r1", ["known_in_train"], "brand_new_item")])

        res = evaluate_model(
            df,
            lambda b, k: [x for x in ["known_in_train", "other_train_item"] if x not in b][:k],
            k=5,
            seed=42,
        )
        self.assertEqual(res["n_test_cases"], 1)
        for key in ("HitRate@K", "Precision@K", "Recall@K", "MAP@K", "NDCG@K", "MRR@K"):
            self.assertEqual(res[key], 0.0)

    def test_contract_violation_duplicates_raises(self) -> None:
        df = _sample_test_df()
        with self.assertRaises(ValueError):
            evaluate_model(df, lambda b, k: ["x1", "x1"][:k], k=3, seed=42)

    def test_contract_violation_basket_item_raises(self) -> None:
        df = _sample_test_df()
        with self.assertRaises(ValueError):
            evaluate_model(df, lambda b, k: [b[0]], k=3, seed=42)

    def test_contract_violation_length_gt_k_raises(self) -> None:
        df = _sample_test_df()
        with self.assertRaises(ValueError):
            evaluate_model(df, lambda b, k: ["x1", "x2", "x3", "x4"], k=3, seed=42)

    def test_contract_violation_types_raises(self) -> None:
        df = _sample_test_df()
        with self.assertRaises(TypeError):
            evaluate_model(df, lambda b, k: "x1", k=3, seed=42)  # type: ignore[arg-type,return-value]
        with self.assertRaises(TypeError):
            evaluate_model(df, lambda b, k: [1, 2], k=3, seed=42)  # type: ignore[arg-type,return-value]
        with self.assertRaises(TypeError):
            validate_recommendations({"x1"}, ["a"], k=3)  # type: ignore[arg-type]

    def test_empty_and_whitespace_ids_raise(self) -> None:
        """Пустые и пробельные строки в ID не допускаются."""
        df_empty_item = pd.DataFrame({"receipt_id": ["r1", "r1"], "item_id": ["001", "  "]})
        with self.assertRaises(ValueError):
            evaluate_model(df_empty_item, lambda b, k: [], k=3, seed=42)

        df_empty_rid = pd.DataFrame({"receipt_id": ["", ""], "item_id": ["001", "002"]})
        with self.assertRaises(ValueError):
            evaluate_model(df_empty_rid, lambda b, k: [], k=3, seed=42)

        df = _sample_test_df()
        with self.assertRaises(ValueError):
            evaluate_model(df, lambda b, k: [""], k=3, seed=42)
        with self.assertRaises(ValueError):
            compute_coverage(df, lambda b, k: [], ["001", " "], k=3, seed=42)

    def test_input_df_not_mutated_and_basket_isolated(self) -> None:
        df = _sample_test_df()
        df_copy = df.copy(deep=True)

        def mutating_model(basket: list[str], k: int) -> list[str]:
            basket.append("mutated_item")
            return ["z1", "z2"][:k]

        evaluate_model(df, mutating_model, k=3, seed=42)
        compute_coverage(df, mutating_model, train_item_ids=["z1", "z2", "z3"], k=3, seed=42)
        pd.testing.assert_frame_equal(df, df_copy)

    def test_non_string_ids_in_test_df_raises(self) -> None:
        df_int = pd.DataFrame({"receipt_id": [1, 1], "item_id": [10, 20]})
        with self.assertRaises(TypeError):
            evaluate_model(df_int, lambda b, k: [], k=3, seed=42)

    def test_invalid_k_and_missing_columns_raise(self) -> None:
        df = _sample_test_df()
        for bad_k in (0, -3, True, 2.5):
            with self.assertRaises(ValueError):
                evaluate_model(df, lambda b, k: [], k=bad_k, seed=42)  # type: ignore[arg-type]

        df_bad_cols = pd.DataFrame({"receipt_id": ["r1", "r1"]})
        with self.assertRaises(ValueError):
            evaluate_model(df_bad_cols, lambda b, k: [], k=3, seed=42)

        df_nan = pd.DataFrame({"receipt_id": ["r1", "r1"], "item_id": ["001", None]})
        with self.assertRaises(ValueError):
            evaluate_model(df_nan, lambda b, k: [], k=3, seed=42)

    def test_compute_coverage_values(self) -> None:
        df = _sample_test_df()
        train_ids = ["001", "002", "003", "004"]

        cov_zero = compute_coverage(df, lambda b, k: [], train_ids, k=3, seed=42)
        self.assertEqual(cov_zero, 0.0)

        cov_half = compute_coverage(
            df,
            lambda b, k: [x for x in ["003", "004"] if x not in b][:k],
            train_ids,
            k=3,
            seed=42,
        )
        self.assertAlmostEqual(cov_half, 0.5, places=12)

        cov_full = compute_coverage(
            df,
            lambda b, k: [x for x in train_ids if x not in b][:k],
            train_ids,
            k=3,
            seed=42,
        )
        self.assertAlmostEqual(cov_full, 1.0, places=12)

    def test_compute_coverage_contract_violations(self) -> None:
        df = _sample_test_df()
        with self.assertRaises(ValueError):
            compute_coverage(df, lambda b, k: [], [], k=3, seed=42)
        with self.assertRaises(TypeError):
            compute_coverage(df, lambda b, k: [], [1, 2], k=3, seed=42)  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            compute_coverage(df, lambda b, k: ["not_in_train"], ["001", "002"], k=3, seed=42)

    def test_tz_section8_stub_example(self) -> None:
        """Точная проверка примера с заглушкой из раздела 8 ТЗ."""
        df = pd.DataFrame(
            {
                "receipt_id": ["r1", "r1", "r2", "r2", "r2"],
                "item_id": ["i1", "i2", "i1", "i3", "i4"],
            }
        )
        # При seed=42 в обоих чеках скрывается i1, а заглушка ставит i1 на 1-е место
        res = evaluate_model(
            df,
            lambda basket, k: [i for i in ["i1", "i2", "i3"] if i not in basket][:k],
            k=3,
            seed=42,
        )
        self.assertEqual(set(res.keys()), set(METRIC_KEYS))
        self.assertEqual(res["n_test_cases"], 2)
        self.assertAlmostEqual(res["HitRate@K"], 1.0, places=12)
        self.assertAlmostEqual(res["Precision@K"], 1.0 / 3.0, places=12)
        self.assertAlmostEqual(res["Recall@K"], 1.0, places=12)
        self.assertAlmostEqual(res["MAP@K"], 1.0, places=12)
        self.assertAlmostEqual(res["NDCG@K"], 1.0, places=12)
        self.assertAlmostEqual(res["MRR@K"], 1.0, places=12)

    def test_multi_receipt_averaging_k4(self) -> None:
        """Ручной тест 1: усреднение по 3 чекам (rank=1, rank=3, miss; K=4) + одиночный чек."""
        df = pd.DataFrame(
            {
                "receipt_id": ["r1", "r1", "r2", "r2", "r3", "r3", "r4"],
                "item_id": ["a", "b", "c", "d", "e", "f", "g"],
            }
        )

        def model(basket: list[str], k: int) -> list[str]:
            s = set(basket)
            if s & {"a", "b"}:
                other = ({"a", "b"} - s).pop()
                return [other, "z1", "z2", "z3"][:k]
            if s & {"c", "d"}:
                other = ({"c", "d"} - s).pop()
                return ["z1", "z2", other, "z3"][:k]
            return ["z1", "z2", "z3", "z4"][:k]

        res = evaluate_model(df, model, k=4, seed=42)
        self.assertEqual(res["n_test_cases"], 3)
        self.assertAlmostEqual(res["HitRate@K"], 2.0 / 3.0, places=12)
        self.assertAlmostEqual(res["Precision@K"], 1.0 / 6.0, places=12)
        self.assertAlmostEqual(res["Recall@K"], 2.0 / 3.0, places=12)
        self.assertAlmostEqual(res["MAP@K"], 4.0 / 9.0, places=12)
        self.assertAlmostEqual(res["NDCG@K"], 0.5, places=12)
        self.assertAlmostEqual(res["MRR@K"], 4.0 / 9.0, places=12)

    def test_short_recommendations_and_repeated_rows_k10(self) -> None:
        """Ручной тест 2: короткая выдача (len=2 и len=0 при K=10) + повторы строк в чеках."""
        df = pd.DataFrame(
            {
                "receipt_id": ["r1", "r1", "r1", "r2", "r2", "r3", "r3"],
                "item_id": ["p1", "p1", "p2", "p3", "p4", "p5", "p5"],
            }
        )

        def model(basket: list[str], k: int) -> list[str]:
            s = set(basket)
            if s & {"p1", "p2"}:
                other = ({"p1", "p2"} - s).pop()
                return ["q1", other]
            return []

        res = evaluate_model(df, model, k=10, seed=42)
        self.assertEqual(res["n_test_cases"], 2)
        self.assertAlmostEqual(res["HitRate@K"], 0.5, places=12)
        self.assertAlmostEqual(res["Precision@K"], 0.05, places=12)
        self.assertAlmostEqual(res["Recall@K"], 0.5, places=12)
        self.assertAlmostEqual(res["MAP@K"], 0.25, places=12)
        self.assertAlmostEqual(res["NDCG@K"], 1.0 / (2.0 * math.log2(3)), places=12)
        self.assertAlmostEqual(res["MRR@K"], 0.25, places=12)

    def test_guaranteed_cold_start_and_overlapping_coverage(self) -> None:
        """Ручной тест 3: гарантированный cold-start + coverage с пересечением выдач."""
        df = pd.DataFrame(
            {
                "receipt_id": ["r1", "r1", "r2", "r2"],
                "item_id": ["t1", "t2", "cold1", "cold2"],
            }
        )
        train_catalog = ["t1", "t2", "t3", "t4", "t5"]

        def model(basket: list[str], k: int) -> list[str]:
            if set(basket) & {"t1", "t2"}:
                return ["t3", "t4"][:k]
            return ["t4", "t5"][:k]

        res = evaluate_model(df, model, k=3, seed=42)
        cov = compute_coverage(df, model, train_catalog, k=3, seed=42)

        self.assertEqual(res["n_test_cases"], 2)
        for key in ("HitRate@K", "Precision@K", "Recall@K", "MAP@K", "NDCG@K", "MRR@K"):
            self.assertEqual(res[key], 0.0)
        self.assertAlmostEqual(cov, 0.6, places=12)


if __name__ == "__main__":
    unittest.main()