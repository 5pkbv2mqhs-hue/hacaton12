import pandas as pd
from textwrap import fill
import matplotlib.pyplot as plt
from pathlib import Path
from collections import Counter
from itertools import combinations

# Сохраняем каждый рисунок отдельно.
def save(ax, folder, name, title, xlabel, ylabel):
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    fig = ax.get_figure()
    for bar in ax.patches:
        bar.set_facecolor("#187659")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(folder / name, dpi=180, bbox_inches="tight")
    plt.close(fig)

# Из строк товаров собираем целые чеки.
def make_receipts(df):
    return df.groupby("receipt_id").agg(
        receipt_total=("total_price", "sum"),
        n_items=("item_id", "nunique"),
        date=("date", "min"),
        payment_method=("payment_method", "first"),
        store_id=("store_id", "first")
    ).reset_index()

# Считаем показатели магазина и корзин.
def make_summary(df, receipts):
    n = len(receipts)
    m = df.item_id.nunique()
    filled = len(df[["receipt_id", "item_id"]].drop_duplicates())
    return {
        "rows": len(df), "receipts": n, "products": int(m),
        "stores": int(df.store_id.nunique()),
        "categories": int(df.category_1.nunique()),
        "revenue": round(float(receipts.receipt_total.sum()), 2),
        "mean_receipt": round(float(receipts.receipt_total.mean()), 2),
        "median_receipt": round(float(receipts.receipt_total.median()), 2),
        "mean_items": round(float(receipts.n_items.mean()), 4),
        "single_share": float((receipts.n_items == 1).mean()),
        "sparsity": 1 - filled / (n * m),
    }


def product_rank(df):
    counts = (df.groupby("item_id")["receipt_id"].nunique()
              .reset_index(name="receipt_count"))
    names = df[["item_id", "product_name"]].drop_duplicates("item_id")
    return counts.merge(names, on="item_id").sort_values(
        ["receipt_count", "item_id"], ascending=[False, True]
    ).reset_index(drop=True)

# Отдельный срез для поиска полезных допродаж.
def without_packaging(df):
    ids = set(df.loc[df.category_1 == "Упаковочные материалы", "item_id"])
    return df.loc[~df.item_id.isin(ids)].copy()

# Число чеков и выручка — разные показатели.
def category_stats(df, column):
    return df.groupby(column).agg(
        receipt_count=("receipt_id", "nunique"),
        revenue=("total_price", "sum"),
        quantity=("quantity", "sum")
    ).sort_values("receipt_count", ascending=False)

# Для рисунка берём только 10 лидеров.
def rank_plot(rank, folder, name, title):
    top = rank.head(10).copy()
    top["label"] = top.product_name.map(lambda name: fill(name, 43))
    ax = top.sort_values("receipt_count").plot.barh(
        x="label", y="receipt_count", legend=False, figsize=(12, 7))
    save(ax, folder, name, title, "Количество чеков", "")

# Анализируем категории и подкатегории.
def category_plots(df, folder):
    for column in ("category_1", "category_2"):
        stats = category_stats(df, column)
        for metric, label in [("receipt_count", "Чеки"),
                              ("revenue", "Выручка, руб.")]:
            top = stats[metric].nlargest(15).sort_values()
            ax = top.plot.barh(figsize=(11, 7))
            save(ax, folder, f"{column}_{metric}.png",
                 f"{column}: {label} (до 15 лидеров)", label, "")


def time_stats(receipts):
    r = receipts.copy()
    r["month"] = r.date.dt.to_period("M").astype(str)
    monthly = r.groupby("month").agg(
        receipt_count=("receipt_id", "nunique"),
        revenue=("receipt_total", "sum"))
    daily = r.groupby(r.date.dt.normalize()).size()
    daily = daily.reindex(pd.date_range(daily.index.min(),
                                       daily.index.max()), fill_value=0)
    hours = r.groupby(r.date.dt.hour).size().reindex(range(24), fill_value=0)
    weekday = daily.groupby(daily.index.dayofweek).mean().reindex(range(7))
    weekday.index = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]
    return monthly, daily, hours, weekday

# Из рассчитанных таблиц строим графики.
def time_plots(receipts, folder):
    monthly, daily, hours, weekday = time_stats(receipts)
    for metric, label in [("receipt_count", "Чеки"),
                          ("revenue", "Выручка, руб.")]:
        ax = monthly[metric].plot.bar(figsize=(9, 4), rot=0)
        save(ax, folder, f"monthly_{metric}.png", label + " по месяцам",
             "Месяц", label)
    ax = daily.plot(figsize=(11, 4))
    save(ax, folder, "daily_sales.png", "Покупки по дням", "Дата", "Чеки")
    ax = hours.plot.bar(figsize=(10, 4), rot=0)
    save(ax, folder, "hourly_sales.png", "Покупки по часам", "Час", "Чеки")
    ax = weekday.plot.bar(figsize=(8, 4), rot=0)
    save(ax, folder, "weekday_sales.png", "Средние покупки по дням недели",
         "День недели", "Чеков за календарный день")


def pair_table(df):
    counts = Counter()
    for items in df.groupby("receipt_id")["item_id"]:
        counts.update(combinations(sorted(set(items[1])), 2))
    names = df.drop_duplicates("item_id").set_index("item_id").product_name
    rows = [(a, b, names.loc[a], names.loc[b], n)
            for (a, b), n in counts.items()]
    return pd.DataFrame(rows, columns=["a", "b", "product_1",
        "product_2", "receipt_count"]).sort_values(
        ["receipt_count", "a", "b"], ascending=[False, True, True])

# Показываем десять наиболее частых пар.
def pair_plot(df, folder, name, title):
    top = pair_table(df).head(10).copy()
    if top.empty:
        return
    top["pair"] = (top.product_1 + " + " + top.product_2).map(lambda name: fill(name, 54))
    ax = top.sort_values("receipt_count").plot.barh(
        x="pair", y="receipt_count", legend=False, figsize=(13, 7))
    save(ax, folder, name, title, "Совместных чеков", "")


def run_eda(df, output_dir="outputs/figures"):
    if df.empty:
        raise ValueError("Нет данных для EDA")
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    receipts = make_receipts(df)
    summary = make_summary(df, receipts)
    # Строим графики, сохраняя все продажи для EDA.
    ax = receipts.receipt_total.hist(bins=50, figsize=(9, 5))
    save(ax, folder, "receipt_distribution.png", "Стоимость чеков",
         "Сумма, руб.", "Чеки")
    ax = receipts.n_items.value_counts().sort_index().plot.bar(
        figsize=(9, 5), rot=0)
    save(ax, folder, "basket_size.png", "Число разных товаров в чеке",
         "Различных товаров", "Чеки")
    rank_plot(product_rank(df), folder, "top_products.png", "Топ-10 товаров")
    useful = without_packaging(df)
    if not useful.empty:
        rank_plot(product_rank(useful), folder, "top_without_packaging.png",
                  "Топ-10 без упаковки")
    category_plots(df, folder)
    time_plots(receipts, folder)
    ax = receipts.payment_method.value_counts().plot.bar(figsize=(8, 4))
    save(ax, folder, "payment_methods.png", "Способы оплаты", "", "Чеки")
    pair_plot(df, folder, "pairs.png", "Частые пары товаров")
    pair_plot(useful, folder, "pairs_without_packaging.png",
              "Частые пары без упаковки")
    return summary


def run_returns_eda(returns, output_dir="outputs/figures",
                    raw_receipt_count=None, months=None):
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    r = returns.set_index("month").sort_index()
    if months is not None:
        r = r.reindex(sorted(set(months) | set(r.index)), fill_value=0)
    n = int(r.n_returns.sum())
    total = round(float(r.return_amount.sum()), 2)
    for metric, label in [("n_returns", "Чеки возврата"),
                          ("return_amount", "Сумма возвратов, руб.")]:
        if not r.empty:
            ax = r[metric].plot.bar(figsize=(8, 4), rot=0)
            save(ax, folder, f"returns_{metric}.png", label + " по месяцам",
                 "Месяц", label)
    return {"n_returns": n, "return_amount": total,
            "return_share": (n / raw_receipt_count
                             if raw_receipt_count else None)}
