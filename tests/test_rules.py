import pandas as pd
import pytest
from src.rules import build_rules, recommend_rules, explain_rules, COLUMNS
from src.rules import filter_packaging

@pytest.fixture
def data():
    baskets = [['a','b','b']]*3 + [['a']]*2 + [['b']] + [['c']]*4
    train = pd.DataFrame([(str(i), x) for i,b in enumerate(baskets) for x in b], columns=['receipt_id','item_id'])
    pop = train.groupby('item_id').receipt_id.nunique().rename('receipt_count').reset_index()
    return train, pop

def test_formulas_and_directions(data):
    train, _ = data
    rules = build_rules(train).set_index(['antecedent','consequent'])
    assert len(rules) == 2
    r = rules.loc[('a','b')]
    assert r.pair_count == 3
    assert r.support == pytest.approx(.3)
    assert r.confidence == pytest.approx(.6)
    assert r.lift == pytest.approx(1.5)
    assert rules.loc[('b','a')].confidence == pytest.approx(.75)

def test_fallback_and_explanation(data):
    train,pop = data
    rules = build_rules(train)
    rec = recommend_rules(['a'],rules,pop,5)
    assert rec == ['b','c']
    why = explain_rules(['a'],rec,rules,pop)
    assert len(why)==2 and '60.0%' in why[0] and 'Популярный' in why[1]

@pytest.mark.parametrize('basket',[[],['unknown']])
def test_cold_start(data,basket):
    train,pop=data
    assert recommend_rules(basket,build_rules(train),pop,5)==['a','b','c']

def test_empty_rules(data):
    train,pop=data
    rules=build_rules(train.iloc[:0])
    assert rules.empty and list(rules.columns)==COLUMNS
    assert recommend_rules(['a','b'],rules,pop,5)==['c']

def test_multiple_rules_and_ties(data):
    _,pop=data
    rules=pd.DataFrame([('z','c',4,.4,.8,2),('a','c',3,.3,.8,2),('a','b',4,.4,.8,2),('z','b',4,.4,.8,2)],columns=COLUMNS)
    assert recommend_rules(['z','a'],rules,pop,2)==['b','c']
    why=explain_rules(['z','a'],['b','c'],rules,pop)
    assert 'товаром a ' in why[0] and 'товаром z ' in why[1]
    assert recommend_rules(['z','a'],rules.iloc[::-1],pop,2)==['b','c']

def test_exclusion_and_no_mutation(data):
    train,pop=data
    original=train.copy(deep=True)
    rules=build_rules(train)
    assert recommend_rules(['a','b','c','a'],rules,pop,5)==[]
    pd.testing.assert_frame_equal(train,original)

def test_independence_and_min_count():
    train=pd.DataFrame([(str(i),x) for i,b in enumerate([['a','b']]*3) for x in b],columns=['receipt_id','item_id'])
    assert build_rules(train).empty
    assert build_rules(train.iloc[:4]).empty

def test_invalid_k(data):
    train,pop=data
    with pytest.raises(ValueError):
        recommend_rules([],build_rules(train),pop,0)



def test_new_pair_threshold():
    df = pd.DataFrame([
        ("1", "a"),
        ("1", "b"),
        ("2", "a"),
        ("2", "b"),
        ("3", "c"),
        ("3", "d"),
        ("4", "e"),
        ("5", "f")
    ], columns=["receipt_id", "item_id"])

    rules = build_rules(df)

    pairs = set(zip(
        rules["antecedent"],
        rules["consequent"]
    ))

    assert ("a", "b") in pairs
    assert ("b", "a") in pairs

    assert ("c", "d") not in pairs
    assert ("d", "c") not in pairs

def test_new_ranking_order():
    rules = pd.DataFrame([
        ("a", "b", 4, 0.04, 0.5, 10.0),
        ("c", "d", 8, 0.08, 0.5, 5.0)
    ], columns=COLUMNS)

    pop = pd.DataFrame(
        columns=["item_id", "receipt_count"]
    )

    result = recommend_rules(
        ["a", "c"], rules, pop, k=2
    )

    assert result == ["d", "b"]

def test_new_confidence_threshold():
    rows = []

    for i in range(100):
        rows.append((str(i), "a"))

        if i < 2:
            rows.append((str(i), "b"))

    for i in range(100, 200):
        rows.append((str(i), "c"))

    df = pd.DataFrame(
        rows, columns=["receipt_id", "item_id"]
    )

    rules = build_rules(df)

    pairs = set(zip(
        rules["antecedent"],
        rules["consequent"]
    ))

    assert ("a", "b") in pairs

def test_filter_packaging():
    train = pd.DataFrame([
        ("a", "Корм"),
        ("b", "Упаковочные материалы"),
        ("c", "Лакомства")
    ], columns=["item_id", "category_1"])

    rules = pd.DataFrame([
        ("a", "b", 5, 0.05, 0.5, 3.0),
        ("a", "c", 4, 0.04, 0.4, 2.0),
        ("b", "a", 5, 0.05, 0.5, 3.0)
    ], columns=COLUMNS)

    pop = pd.DataFrame([
        ("b", 100),
        ("a", 50),
        ("c", 30)
    ], columns=["item_id", "receipt_count"])

    filtered_rules, filtered_pop = filter_packaging(
        train, rules, pop
    )

    assert "b" not in filtered_rules["consequent"].values
    assert "b" not in filtered_pop["item_id"].values

    assert "b" in filtered_rules["antecedent"].values

    assert len(rules) == 3
    assert len(pop) == 3

    result = recommend_rules(
        ["a"], filtered_rules, filtered_pop, k=5
    )

    assert result == ["c"]