import pandas as pd
from src.prep import EXPECTED_COLUMNS, split_data


def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(
        path,
        dtype={"receipt_id": str, "item_id": str, "store_id": str},
        parse_dates=["date"],
    )


def test_contract_and_splits():
    train_df = load_csv("data/processed/train_clean.csv")
    test_df = load_csv("data/processed/test_clean.csv")
    returns_df = pd.read_csv("data/processed/returns_summary.csv")

    # 1. Проверка строгого списка и порядка 11 колонок
    assert list(train_df.columns) == EXPECTED_COLUMNS
    assert list(test_df.columns) == EXPECTED_COLUMNS
    assert list(returns_df.columns) == ["month", "n_returns", "return_amount"]

    # 2. Проверка отсутствия пересечения чеков и соблюдения времени
    assert set(train_df["receipt_id"]).isdisjoint(set(test_df["receipt_id"]))
    assert train_df["date"].max() <= test_df["date"].min()

    # 3. Проверка отсутствия дублей и некорректных значений
    full_df = pd.concat([train_df, test_df], ignore_index=True)
    assert not full_df.duplicated(["receipt_id", "item_id"]).any()
    assert (full_df["quantity"] > 0).all()
    assert (full_df["total_price"] > 0).all()
