import pandas as pd
import pytest
from src.popularity import build_popularity, recommend_popularity

# Искусственные данные с заранее известным ответом.
def make_data():
    return pd.DataFrame({
        'receipt_id': ['1', '1', '1', '2', '2', '3', '3', '4'],
        'item_id': ['A', 'A', 'B', 'A', 'C', 'B', 'P', 'P'],
        'category_1': ['Товары'] * 6 + ['Упаковочные материалы'] * 2
    })


def test_build_popularity():
    pop = build_popularity(make_data())
    assert pop.item_id.tolist() == ['A', 'B', 'P', 'C']
    assert pop.receipt_count.tolist() == [2, 2, 2, 1]

# Один тест запускается для пяти разных корзин.
@pytest.mark.parametrize('basket,k,expected', [
    ([], 2, ['A', 'B']),
    (['A'], 2, ['B', 'P']),
    (['X'], 2, ['A', 'B']),
    (['A', 'B'], 5, ['P', 'C']),
    (['A', 'B', 'C', 'P'], 5, []),
])
def test_recommend(basket, k, expected):
    pop = build_popularity(make_data())
    assert recommend_popularity(basket, pop, k) == expected


def test_packaging():
    train = make_data()
    pop = build_popularity(train)
    assert set(pop.item_id) == set(train.item_id)
    assert pop.loc[pop.item_id == 'P', 'receipt_count'].tolist() == [2]


def test_invalid_k():
    with pytest.raises(ValueError):
        recommend_popularity([], build_popularity(make_data()), 0)
