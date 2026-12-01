"""Lambda de automação diária: pede as previsões, simula a venda real do dia e avança a data simulada.

A venda "real" é sintética. Valor esperado = nível da série em 2017 x fator do dia da semana x fator do mês,
tudo calculado só com os dados originais de 2017. A variação vem de um sorteio de Poisson com semente fixa
por (loja, item, data), então rodar o mesmo dia de novo gera o mesmo valor. Nada do que a simulação grava
no banco volta para o perfil.
"""
import json
import os
import urllib.request
from datetime import date, timedelta

import numpy as np

BASE_START = date(2017, 1, 1)
BASE_END = date(2017, 12, 31)
API_TIMEOUT_S = 90

_BASE = "FROM sales_history WHERE sale_date BETWEEN %s AND %s"


def load_profile(cur):
    """Perfil de vendas calculado só com 2017: nível por série e fatores de dia da semana e de mês."""
    window = (BASE_START, BASE_END)

    cur.execute(f"SELECT store, item, AVG(sale) {_BASE} GROUP BY store, item", window)
    level = {(s, i): float(m) for s, i, m in cur.fetchall()}

    cur.execute(f"SELECT AVG(sale) {_BASE}", window)
    overall = float(cur.fetchone()[0])

    # ISODOW: 1 = segunda ... 7 = domingo, o mesmo que date.isoweekday()
    cur.execute(f"SELECT EXTRACT(ISODOW FROM sale_date)::int, AVG(sale) {_BASE} GROUP BY 1", window)
    dow = {int(k): float(m) / overall for k, m in cur.fetchall()}

    cur.execute(f"SELECT EXTRACT(MONTH FROM sale_date)::int, AVG(sale) {_BASE} GROUP BY 1", window)
    month = {int(k): float(m) / overall for k, m in cur.fetchall()}

    if not level or len(dow) != 7 or len(month) != 12:
        raise RuntimeError("Perfil de 2017 incompleto no banco.")
    return {"level": level, "dow": dow, "month": month}


def simulate_sales(profile, pairs, day):
    """Venda simulada de `day` para cada (loja, item). Determinística para a mesma data."""
    factor = profile["dow"][day.isoweekday()] * profile["month"][day.month]
    sales = {}
    for store, item in pairs:
        expected = profile["level"][(store, item)] * factor
        rng = np.random.default_rng([store, item, day.toordinal()])
        sales[(store, item)] = float(rng.poisson(expected))
    return sales


def predict_batch(api_url, api_key, pairs):
    body = json.dumps({"series": [{"store": s, "item": i} for s, i in pairs]}).encode()
    request = urllib.request.Request(
        api_url.rstrip("/") + "/predict/batch",
        data=body,
        headers={"x-api-key": api_key, "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=API_TIMEOUT_S) as response:
        return json.load(response)


def check_batch_response(result, pairs, target):
    """Devolve {(loja, item): previsão}. Recusa o lote inteiro se qualquer coisa estiver fora do esperado:
    gravar só parte das séries deixaria o dia incompleto e quebraria o histórico de 365 dias da próxima rodada."""
    if result["prediction_date"] != target.isoformat():
        raise RuntimeError(f"A API previu {result['prediction_date']}, esperado {target}.")
    if result["errors"]:
        raise RuntimeError(f"A API recusou {len(result['errors'])} série(s): {result['errors'][:3]}")
    predicted = {(p["store"], p["item"]): float(p["demand_forecast"]) for p in result["predictions"]}
    if set(predicted) != set(pairs):
        raise RuntimeError("As séries previstas não batem com as pedidas.")
    return predicted


def run(conn, api_url, api_key):
    """Avança um dia da simulação. Ou grava tudo (previsões, vendas e nova data) ou não grava nada."""
    conn.autocommit = True  # leitura e chamada HTTP sem manter transação aberta
    with conn.cursor() as cur:
        cur.execute("SELECT simulated_date FROM sim_state WHERE id = 1")
        row = cur.fetchone()
        if row is None:
            raise RuntimeError("sim_state sem a linha inicial.")
        current = row[0]
        profile = load_profile(cur)

    target = current + timedelta(days=1)
    pairs = sorted(profile["level"])
    predicted = check_batch_response(predict_batch(api_url, api_key, pairs), pairs, target)
    actual = simulate_sales(profile, pairs, target)

    conn.autocommit = False
    # imports aqui para os testes rodarem sem o psycopg2 instalado
    from psycopg2.extras import execute_values

    with conn, conn.cursor() as cur:  # `with conn` faz commit no sucesso e rollback em qualquer erro
        cur.execute("SELECT simulated_date FROM sim_state WHERE id = 1 FOR UPDATE")
        if cur.fetchone()[0] != current:
            raise RuntimeError("A data simulada mudou durante a execução. Nada foi gravado.")

        execute_values(
            cur,
            "INSERT INTO store_pred (store, item, forecast_date, predicted_sales) VALUES %s",
            [(s, i, target, predicted[(s, i)]) for s, i in pairs],
        )
        # O UPDATE dispara o trigger que copia a venda real para sales_history
        execute_values(
            cur,
            """UPDATE store_pred p SET actual_sales = v.actual
               FROM (VALUES %s) AS v (store, item, forecast_date, actual)
               WHERE p.store = v.store AND p.item = v.item AND p.forecast_date = v.forecast_date""",
            [(s, i, target, actual[(s, i)]) for s, i in pairs],
            template="(%s::int, %s::int, %s::date, %s::float8)",
        )
        cur.execute("UPDATE sim_state SET simulated_date = %s WHERE id = 1", (target,))

    return {"simulated_date": target.isoformat(), "series": len(pairs)}


def handler(event, context):
    import psycopg2

    conn = psycopg2.connect(os.environ["DATABASE_URL"], connect_timeout=5)
    try:
        result = run(conn, os.environ["API_URL"], os.environ["API_KEY"])
    finally:
        conn.close()
    print(json.dumps(result))
    return result
