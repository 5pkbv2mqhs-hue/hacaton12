"""Базовая рекомендательная модель Popularity."""

# Сначала создаём рейтинг, без текущей корзины.
def build_popularity(train_df):
    """Рейтинг по количеству уникальных обучающих чеков."""
    popularity = (train_df.groupby('item_id')['receipt_id']
                  .nunique().reset_index(name='receipt_count'))
    return popularity.sort_values(
        ['receipt_count', 'item_id'], ascending=[False, True]
    ).reset_index(drop=True)

# Затем выбираем товары под конкретную корзину.
def recommend_popularity(basket, pop_data, k=5):
    """До k уникальных популярных товаров вне корзины."""
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError('k должно быть положительным целым числом')
    ranking = pop_data.sort_values(
        ['receipt_count', 'item_id'], ascending=[False, True]
    )
    return (ranking.loc[~ranking['item_id'].isin(basket), 'item_id']
            .drop_duplicates().head(k).tolist())
