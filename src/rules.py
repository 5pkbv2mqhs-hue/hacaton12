"""Парные ассоциативные правила для cross-sell."""
from collections import Counter
from itertools import combinations
import pandas as pd

MIN_PAIR_COUNT = 2
MIN_CONFIDENCE = 0.02
MIN_LIFT = 1.0
COLUMNS = ['antecedent', 'consequent', 'pair_count', 'support', 'confidence', 'lift']


def build_rules(train_df):
    """Построить направленные правила только по обучающим чекам."""
    baskets = train_df.groupby('receipt_id')['item_id'].apply(lambda x: sorted(set(x)))
    n = len(baskets)
    item_counts, pair_counts = Counter(), Counter()
    for basket in baskets:
        item_counts.update(basket)
        pair_counts.update(combinations(basket, 2))
    rows = []
    for (a, b), count in pair_counts.items():
        if count < MIN_PAIR_COUNT:
            continue
        for source, target in ((a, b), (b, a)):
            confidence = count / item_counts[source]
            lift = confidence / (item_counts[target] / n)
            # Целочисленное сравнение исключает погрешность около lift=1.
            if confidence >= MIN_CONFIDENCE and count * n > item_counts[source] * item_counts[target]:
                rows.append((source, target, count, count / n, confidence, lift))
    return pd.DataFrame(rows, columns=COLUMNS).sort_values(
        ['confidence', 'pair_count', 'lift', 'antecedent', 'consequent'],
        ascending=[False, False, False, True, True]).reset_index(drop=True)


def _best_rules(basket, rules_data):
    """Выбрать одно реальное правило на каждый товар-кандидат."""
    candidates = rules_data.loc[rules_data.antecedent.isin(basket) &
                                ~rules_data.consequent.isin(basket)]
    candidates = candidates.sort_values(
        ['confidence', 'pair_count', 'lift', 'antecedent'],
        ascending=[False, False, False, True]).drop_duplicates('consequent')
    return candidates.sort_values(
        ['confidence', 'pair_count', 'lift', 'consequent'],
        ascending=[False, False, False, True])


def recommend_rules(basket, rules_data, pop_data, k=5):
    """Вернуть до k уникальных ID; при нехватке правил дополнить рейтингом."""
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError('k должно быть положительным целым числом')
    result = _best_rules(basket, rules_data).consequent.head(k).tolist()
    excluded = set(basket) | set(result)
    if len(result) < k:
        ranking = pop_data.sort_values(['receipt_count', 'item_id'], ascending=[False, True])
        for item in ranking.item_id:
            if item not in excluded:
                result.append(item)
                excluded.add(item)
                if len(result) == k:
                    break
    return result


def explain_rules(basket, recommendations, rules_data, pop_data):
    """Объяснить результаты recommend_rules в исходном порядке."""
    best = _best_rules(basket, rules_data).set_index('consequent')
    counts = pop_data.set_index('item_id').receipt_count.to_dict()
    explanations = []
    for item in recommendations:
        if item in best.index:
            rule = best.loc[item]
            explanations.append(f'В {rule.confidence:.1%} чеков с товаром {rule.antecedent} '
                                f'встречался этот товар ({rule.pair_count} совместных чеков).')
        elif item in counts:
            explanations.append(f'Популярный товар по числу чеков обучающего периода ({counts[item]} чеков).')
        else:
            raise ValueError(f'Неизвестная рекомендация: {item}')
    return explanations


def filter_packaging(train_df, rules_data, pop_data):
    packaging_ids = set(
        train_df.loc[
            train_df["category_1"] == "Упаковочные материалы",
            "item_id"
        ]
    )

    filtered_rules = rules_data[
        ~rules_data["consequent"].isin(packaging_ids)
    ].copy()

    filtered_pop = pop_data[
        ~pop_data["item_id"].isin(packaging_ids)
    ].copy()

    return filtered_rules, filtered_pop