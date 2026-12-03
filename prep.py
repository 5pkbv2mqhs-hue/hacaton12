import os
import pandas as pd

EXPECTED_COLUMNS = [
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


def extract_returns_summary(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Сохраняет агрегаты по возвратам по месяцам до фильтрации."""
    df = raw_df.copy()
    df["date"] = pd.to_datetime(
        df["req_doc_date_time"], unit="D", origin="1899-12-30", errors="coerce"
    ).dt.round("s")

    total_receipts = df["receipt_id"].nunique()
    is_return = df["operation_type"] == "Возврат прихода"
    returns_df = df[is_return].copy()

    return_receipts = returns_df["receipt_id"].nunique()
    print(f"Чеков с возвратами: {return_receipts} из {total_receipts} ({return_receipts / total_receipts:.2%})")

    returns_df["month"] = returns_df["date"].dt.to_period("M").astype(str)
    returns_summary = (
        returns_df.groupby("month", as_index=False)
        .agg(
            n_returns=("receipt_id", "nunique"),
            return_amount=("line_total", lambda x: round(float(x.abs().sum()), 2)),
        )
        .sort_values("month")
    )
    return returns_summary


def clean_data(file_path: str) -> pd.DataFrame:
    """Контрактная функция №1: загрузка, аудит и очистка данных (11 колонок)."""
    raw_df = pd.read_excel(file_path, engine="pyxlsb")
    print(f"Исходный размер: {raw_df.shape}, уникальных чеков: {raw_df['receipt_id'].nunique()}")

    # Оставляем только продажи ('Приход')
    df = raw_df[raw_df["operation_type"] == "Приход"].copy()
    print(f"После исключения возвратов: {len(df)} строк")

    # Переименование полей строго по Единому контракту данных (Раздел 3)
    df = df.rename(
        columns={
            "pn_id_external": "item_id",
            "product_name_cleaned": "product_name",
            "line_total": "total_price",
            "shop_num": "store_id",
            "pay_method": "payment_method",
        }
    )

    # Приведение идентификаторов к строковому типу (ID не преобразовывать в числа!)
    for id_col in ["receipt_id", "item_id", "store_id"]:
        df[id_col] = df[id_col].astype(str).str.strip()

    # Преобразование числовой даты Excel
    df["date"] = pd.to_datetime(
        df["req_doc_date_time"], unit="D", origin="1899-12-30", errors="coerce"
    ).dt.round("s")
    assert not df["date"].isna().any(), "Обнаружены некорректные даты (NaT)!"

    # Исключение служебной позиции «Сборка заказа»
    before_service = len(df)
    is_service = df["product_name"].astype(str).str.contains("сборка заказа", case=False, na=False)
    df = df[~is_service].copy()
    print(f"Удалено служебных позиций ('Сборка заказа'): {before_service - len(df)}")

    # Удаление пропусков в ключевых полях и заполнение категорий 'unknown' при необходимости
    df = df.dropna(subset=["receipt_id", "date", "item_id", "quantity", "total_price"])
    df["product_name"] = df["product_name"].fillna("unknown").astype(str)
    df["category_1"] = df["category_1"].fillna("unknown").astype(str)
    df["category_2"] = df["category_2"].fillna("unknown").astype(str)
    df["store_id"] = df["store_id"].fillna("unknown").astype(str)
    df["payment_method"] = df["payment_method"].fillna("unknown").astype(str)

    # Фильтрация нулевых и отрицательных значений
    df = df[(df["quantity"] > 0) & (df["total_price"] > 0)].copy()

    # Удаление подтверждённых полных технических дублей по исходным полям
    before_exact = len(df)
    df = df.drop_duplicates()
    print(f"Удалено полных технических дублей: {before_exact - len(df)}")

    # Проверка стабильности названий для одного item_id
    name_variants = df.groupby("item_id")["product_name"].nunique()
    print(f"Товаров с несколькими вариантами названия: {(name_variants > 1).sum()}")

    # Агрегация повторных позиций одного товара внутри одного чека
    before_agg = len(df)
    clean_df = df.groupby(["receipt_id", "item_id"], as_index=False).agg(
        date=("date", "min"),
        product_name=("product_name", "first"),
        category_1=("category_1", "first"),
        category_2=("category_2", "first"),
        quantity=("quantity", "sum"),
        total_price=("total_price", "sum"),
        store_id=("store_id", "first"),
        payment_method=("payment_method", "first"),
    )

    clean_df["quantity"] = clean_df["quantity"].astype(float)
    clean_df["total_price"] = clean_df["total_price"].astype(float).round(2)
    clean_df["unit_price"] = (clean_df["total_price"] / clean_df["quantity"]).round(2).astype(float)
    print(f"Схлопнуто повторных позиций в чеке: {before_agg - len(clean_df)}")

    # Фиксированный порядок 11 столбцов строго по контракту
    clean_df = clean_df[EXPECTED_COLUMNS].sort_values(["date", "receipt_id", "item_id"]).reset_index(drop=True)
    print(f"Итого чистых строк: {len(clean_df)}, чеков: {clean_df['receipt_id'].nunique()}")
    return clean_df


def split_data(df: pd.DataFrame, train_ratio: float = 0.8) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Контрактная функция №2: разделение чеков по времени без пересечений."""
    receipt_times = (
        df.groupby("receipt_id", as_index=False)["date"]
        .min()
        .sort_values(["date", "receipt_id"])
        .reset_index(drop=True)
    )

    split_idx = int(len(receipt_times) * train_ratio)
    cutoff_date = receipt_times.loc[split_idx, "date"]

    # Переносим граничную группу времени целиком в test, чтобы не было пересечения по дате
    train_receipts = set(receipt_times[receipt_times["date"] < cutoff_date]["receipt_id"])

    train_df = df[df["receipt_id"].isin(train_receipts)].copy().reset_index(drop=True)
    test_df = df[~df["receipt_id"].isin(train_receipts)].copy().reset_index(drop=True)

    # Обязательные проверки целостности из Раздела 5
    assert set(train_df.receipt_id).isdisjoint(test_df.receipt_id), "Ошибка: чеки пересекаются!"
    assert train_df.date.max() <= test_df.date.min(), "Ошибка: нарушен порядок времени!"
    assert len(train_df) + len(test_df) == len(df), "Ошибка: потеряны строки!"
    assert not df.duplicated(["receipt_id", "item_id"]).any(), "Ошибка: остались дубли!"

    print(f"Разделение завершено: Train = {train_df['receipt_id'].nunique()} чеков, Test = {test_df['receipt_id'].nunique()} чеков")
    return train_df, test_df


def prepare_data(file_path: str, output_dir: str = "data/processed") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Контрактная функция №3: полный пайплайн подготовки и сохранения CSV."""
    os.makedirs(output_dir, exist_ok=True)

    raw_df = pd.read_excel(file_path, engine="pyxlsb")
    returns_summary = extract_returns_summary(raw_df)

    clean_df = clean_data(file_path)
    train_df, test_df = split_data(clean_df, train_ratio=0.8)

    train_df.to_csv(os.path.join(output_dir, "train_clean.csv"), index=False, encoding="utf-8")
    test_df.to_csv(os.path.join(output_dir, "test_clean.csv"), index=False, encoding="utf-8")
    returns_summary.to_csv(os.path.join(output_dir, "returns_summary.csv"), index=False, encoding="utf-8")
    print(f"Файлы сохранены в {output_dir}/")
    return train_df, test_df


if __name__ == "__main__":
    prepare_data("data/raw/zoo_shop.xlsb", output_dir="data/processed")
