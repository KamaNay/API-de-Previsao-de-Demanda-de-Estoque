"""Testes do endpoint HTTP e do acesso ao banco.

Usam o modelo real (src/lambda_api/model.pkl, copiado por scripts/sync_shared_code.py) e nunca
conectam no banco: o histórico é falso e qualquer tentativa de conexão falha.
"""
from datetime import date, timedelta

import db
import handler
import numpy as np
import pandas as pd
import psycopg2
import pytest
from fastapi.testclient import TestClient

from features import HISTORY_DAYS

KEY = "chave-de-teste"
SIM_DATE = date(2017, 12, 31)
HEADERS = {"x-api-key": KEY}


@pytest.fixture(autouse=True)
def no_real_database(monkeypatch):
    """Toda tentativa de conexão falha e é contada. Os testes que precisam de dados trocam as
    funções de leitura no handler, então só os testes de falha chegam até aqui."""
    attempts = []

    def refuse():
        attempts.append(1)
        raise psycopg2.OperationalError("sem banco nos testes")

    monkeypatch.setattr(db, "get_connection", refuse)
    monkeypatch.setattr(handler, "API_KEY", KEY)
    return attempts


@pytest.fixture
def client():
    return TestClient(handler.app)


def history(store, item, end=SIM_DATE, days=HISTORY_DAYS, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "store": store,
        "item": item,
        "date": pd.date_range(end=pd.Timestamp(end), periods=days),
        "sales": rng.integers(10, 80, days).astype(float),
    })


@pytest.fixture
def fake_db(monkeypatch):
    """Banco falso: data simulada fixa e histórico completo para as séries em `series`."""
    series = {(1, 1): history(1, 1, seed=1), (2, 7): history(2, 7, seed=2)}
    monkeypatch.setattr(handler, "get_simulated_date", lambda: SIM_DATE)
    monkeypatch.setattr(
        handler, "get_sales_history",
        lambda store, item, *a: series.get((store, item), history(store, item, days=0)),
    )
    monkeypatch.setattr(
        handler, "get_sales_history_batch",
        lambda pairs, *a: pd.concat([series[p] for p in pairs if p in series] or [history(1, 1, days=0)],
                                    ignore_index=True),
    )
    return series


# --- autenticação ---

@pytest.mark.parametrize("headers", [{}, {"x-api-key": "errada"}], ids=["sem chave", "chave errada"])
def test_rejects_missing_or_wrong_key(client, fake_db, headers):
    assert client.post("/predict", json={"store": 1, "item": 1}, headers=headers).status_code == 403


def test_rejects_every_key_when_server_has_none(client, fake_db, monkeypatch):
    monkeypatch.setattr(handler, "API_KEY", None)
    assert client.post("/predict", json={"store": 1, "item": 1}, headers=HEADERS).status_code == 403


# --- /predict ---

def test_predict_returns_forecast_for_the_next_simulated_day(client, fake_db):
    r = client.post("/predict", json={"store": 1, "item": 1}, headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert body["prediction_date"] == (SIM_DATE + timedelta(days=1)).isoformat()
    assert (body["store"], body["item"]) == (1, 1)
    assert np.isfinite(body["demand_forecast"])


def test_unknown_store_is_rejected_before_touching_the_database(client, no_real_database):
    r = client.post("/predict", json={"store": 99, "item": 1}, headers=HEADERS)
    assert r.status_code == 422
    assert no_real_database == []


@pytest.mark.parametrize("hist", [
    history(1, 1, days=0),
    history(1, 1).drop(index=100),                     # falta um dia no meio
    history(1, 1, end=SIM_DATE - timedelta(days=1)),   # termina no dia errado
], ids=["vazio", "buraco", "termina antes"])
def test_incomplete_history_is_rejected(client, fake_db, monkeypatch, hist):
    monkeypatch.setattr(handler, "get_sales_history", lambda *a: hist)
    assert client.post("/predict", json={"store": 1, "item": 1}, headers=HEADERS).status_code == 422


def test_missing_sim_state_returns_500(client, fake_db, monkeypatch):
    monkeypatch.setattr(handler, "get_simulated_date", lambda: None)
    assert client.post("/predict", json={"store": 1, "item": 1}, headers=HEADERS).status_code == 500


def test_unavailable_database_returns_503_after_3_attempts(client, no_real_database):
    r = client.post("/predict", json={"store": 1, "item": 1}, headers=HEADERS)
    assert r.status_code == 503
    assert r.json() == {"detail": "Database is unavailable."}  # sem detalhes internos
    assert len(no_real_database) == 3


# --- /predict/batch ---

def test_batch_separates_valid_series_from_errors(client, fake_db):
    body = {"series": [{"store": 1, "item": 1}, {"store": 2, "item": 7},
                       {"store": 99, "item": 1}, {"store": 3, "item": 3}]}
    r = client.post("/predict/batch", json=body, headers=HEADERS)
    assert r.status_code == 200
    out = r.json()
    assert {(p["store"], p["item"]) for p in out["predictions"]} == {(1, 1), (2, 7)}
    assert {(e["store"], e["item"], e["reason"]) for e in out["errors"]} == {
        (99, 1, "unknown_category"), (3, 3, "empty_history"),
    }


def test_batch_and_single_give_the_same_forecast(client, fake_db):
    single = client.post("/predict", json={"store": 2, "item": 7}, headers=HEADERS).json()
    batch = client.post("/predict/batch", json={"series": [{"store": 1, "item": 1}, {"store": 2, "item": 7}]},
                        headers=HEADERS).json()
    by_series = {(p["store"], p["item"]): p["demand_forecast"] for p in batch["predictions"]}
    assert by_series[(2, 7)] == pytest.approx(single["demand_forecast"])


@pytest.mark.parametrize("series", [
    [],
    [{"store": 1, "item": 1}] * 2,
    [{"store": 1, "item": i} for i in range(1001)],
], ids=["vazio", "repetido", "acima de 1000"])
def test_batch_rejects_invalid_body(client, fake_db, series):
    assert client.post("/predict/batch", json={"series": series}, headers=HEADERS).status_code == 422


# --- reconexão com o banco ---

class FakeConnection:
    def __init__(self, error=None):
        self.error = error

    def cursor(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, query, params=None):
        if self.error:
            raise self.error

    def fetchall(self):
        return [("ok",)]


def test_connection_error_is_retried_with_a_new_connection(monkeypatch):
    results = [psycopg2.OperationalError("caiu"), FakeConnection()]
    calls = []

    def connect():
        calls.append(1)
        r = results.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(db, "get_connection", connect)
    assert db.fetch_all("SELECT 1") == [("ok",)]
    assert len(calls) == 2


def test_sql_error_is_not_retried(monkeypatch):
    calls = []

    def connect():
        calls.append(1)
        return FakeConnection(error=psycopg2.ProgrammingError("coluna não existe"))

    monkeypatch.setattr(db, "get_connection", connect)
    with pytest.raises(psycopg2.ProgrammingError):
        db.fetch_all("SELECT coluna_errada")
    assert len(calls) == 1
