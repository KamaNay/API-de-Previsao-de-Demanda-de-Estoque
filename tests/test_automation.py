"""Testes da simulação de vendas e das checagens da automação. Rodam sem banco e sem rede."""
from datetime import date

import pytest
from daily_job import check_batch_response, load_profile, simulate_sales

DAY = date(2018, 1, 1)  # segunda-feira
PAIRS = [(s, i) for s in range(1, 11) for i in range(1, 21)]  # 200 séries


def make_profile(level=50.0, dow=None, month=None):
    return {
        "level": {p: level for p in PAIRS},
        "dow": dow or {d: 1.0 for d in range(1, 8)},
        "month": month or {m: 1.0 for m in range(1, 13)},
    }


def test_same_day_gives_same_sales():
    profile = make_profile()
    assert simulate_sales(profile, PAIRS, DAY) == simulate_sales(profile, PAIRS, DAY)


def test_result_does_not_depend_on_pair_order():
    profile = make_profile()
    assert simulate_sales(profile, PAIRS, DAY) == simulate_sales(profile, PAIRS[::-1], DAY)


def test_other_day_gives_other_sales():
    profile = make_profile()
    assert simulate_sales(profile, PAIRS, DAY) != simulate_sales(profile, PAIRS, date(2018, 1, 2))


def test_sales_are_non_negative_whole_numbers():
    sales = simulate_sales(make_profile(level=3.0), PAIRS, DAY)
    assert all(v >= 0 and v == int(v) for v in sales.values())


def test_mean_follows_level_and_factors():
    # Média de 200 séries Poisson(50 x 1,5): erro padrão ~0,6, então 3 é uma margem larga
    profile = make_profile(dow={**{d: 1.0 for d in range(1, 8)}, 1: 1.5})
    sales = simulate_sales(profile, PAIRS, DAY)  # segunda = isoweekday 1
    assert abs(sum(sales.values()) / len(sales) - 75.0) < 3


class FakeCursor:
    """Devolve, em ordem, o resultado de cada consulta de load_profile."""

    def __init__(self, results):
        self.results = list(results)
        self.current = None

    def execute(self, query, params=None):
        self.current = self.results.pop(0)

    def fetchall(self):
        return self.current

    def fetchone(self):
        return self.current[0]


def test_load_profile_normalizes_factors_by_overall_mean():
    cur = FakeCursor([
        [(1, 1, 40.0), (1, 2, 60.0)],            # nível por série
        [(50.0,)],                               # média geral
        [(d, 50.0 if d != 7 else 75.0) for d in range(1, 8)],  # domingo 50% acima
        [(m, 50.0) for m in range(1, 13)],
    ])
    profile = load_profile(cur)
    assert profile["level"] == {(1, 1): 40.0, (1, 2): 60.0}
    assert profile["dow"][7] == pytest.approx(1.5)
    assert profile["month"][3] == pytest.approx(1.0)


def test_load_profile_rejects_incomplete_base_period():
    cur = FakeCursor([[(1, 1, 40.0)], [(50.0,)], [(1, 50.0)], [(1, 50.0)]])
    with pytest.raises(RuntimeError):
        load_profile(cur)


def batch_response(pairs, date_str="2018-01-01", errors=None):
    return {
        "prediction_date": date_str,
        "predictions": [{"store": s, "item": i, "demand_forecast": 10.0} for s, i in pairs],
        "errors": errors or [],
    }


def test_check_batch_response_accepts_a_complete_batch():
    predicted = check_batch_response(batch_response(PAIRS), PAIRS, DAY)
    assert set(predicted) == set(PAIRS)


@pytest.mark.parametrize(
    "result",
    [
        batch_response(PAIRS, date_str="2018-01-02"),
        batch_response(PAIRS, errors=[{"store": 1, "item": 1, "reason": "incomplete_history"}]),
        batch_response(PAIRS[:-1]),
    ],
    ids=["data errada", "série com erro", "série faltando"],
)
def test_check_batch_response_rejects_anything_unexpected(result):
    with pytest.raises(RuntimeError):
        check_batch_response(result, PAIRS, DAY)
