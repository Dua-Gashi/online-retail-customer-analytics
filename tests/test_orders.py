import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.orders import (  # noqa: E402
    as_of_view, attribute_returns_to_sale_date, cancellation_report, classify_cancellations, cut_at,
    match_cancellations, split_cancellations, stream_report, validate_matches, validate_streams,
)


def _frame(rows):
    df = pd.DataFrame(rows, columns=["Invoice", "Customer ID", "StockCode", "Quantity", "InvoiceDate", "Price"])
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["Customer ID"] = df["Customer ID"].astype("Int64")
    df["Date"] = df["InvoiceDate"].dt.normalize()
    df["Revenue"] = df["Quantity"] * df["Price"]
    return df


def make_data():
    sales = _frame([
        ("S1", 1, "10001", 100, "2011-01-18 10:01", 2.0),
        ("S2", 1, "10002", 5, "2011-01-10 09:00", 4.0),
        ("S3", 2, "10001", 3, "2011-01-05 12:00", 2.0),
        ("S4", None, "10001", 2, "2011-01-18 11:00", 2.0),
    ])
    returns = _frame([
        ("C1", 1, "10001", -100, "2011-01-18 10:17", 2.0),   # full, 16 minuta me vone
        ("C2", 1, "10002", -2, "2011-01-20 08:00", 4.0),     # partial, 10 dite para
        ("C3", 2, "10001", -10, "2011-01-06 12:00", 2.0),    # kerkon me shume se sa u shit
        ("C4", 3, "10001", -1, "2011-01-07 12:00", 2.0),     # nuk ka shitje
        ("C5", None, "10001", -1, "2011-01-08 12:00", 2.0),  # pa Customer ID
    ])
    returns.index = range(100, 105)  # indeks qe nuk fillon nga 0, si ne te dhenat reale
    return sales, returns


def test_match_types():
    sales, returns = make_data()
    m = match_cancellations(sales, returns)
    assert m["match_type"].tolist() == ["full", "partial", "exceeds_sale", "no_sale_found", "no_customer"]
    assert m["matched"].tolist() == [True, True, False, False, False]
    assert m.loc[100, "sale_invoice"] == "S1"
    assert abs(m.loc[100, "lag_hours"] - 16 / 60) < 1e-9
    assert m.index.equals(returns.index)


def test_attribution_moves_only_matched_returns():
    sales, returns = make_data()
    m = match_cancellations(sales, returns)
    r = attribute_returns_to_sale_date(returns, m)
    assert r.loc[101, "Date"] == pd.Timestamp("2011-01-10")      # u kthye te data e shitjes
    assert r.loc[102, "Date"] == pd.Timestamp("2011-01-06")      # pa cift: mbetet
    assert (r["RecordedDate"] == returns["Date"]).all()
    assert returns.loc[101, "Date"] == pd.Timestamp("2011-01-20")  # origjinali nuk u ndryshua


def test_as_of_hides_future_cancellations():
    sales, returns = make_data()
    m = match_cancellations(sales, returns)
    s, r = as_of_view(sales, returns, m, "2011-01-18 10:10")   # para anulimit C1
    assert "C1" not in r["Invoice"].tolist() and "S1" in s["Invoice"].tolist()
    s2, r2 = as_of_view(sales, returns, m, "2011-01-18 10:30")  # pas anulimit C1
    assert "C1" in r2["Invoice"].tolist()
    assert "C2" not in r2["Invoice"].tolist()                    # vjen me 20 janar


def test_validate_and_report():
    sales, returns = make_data()
    m = match_cancellations(sales, returns)
    validate_matches(sales, returns, m)
    rep, types = cancellation_report(returns, m)
    assert rep["cifteuar (% e rreshtave)"] == 40.0
    assert types["full"] == 1 and types["partial"] == 1 and types.sum() == 5


def test_no_returns_with_customer():
    sales, returns = make_data()
    returns = returns[returns["Customer ID"].isna()]
    m = match_cancellations(sales, returns)
    assert (m["match_type"] == "no_customer").all() and not m["matched"].any()


def _with_adjustment(returns):
    extra = _frame([("C6", 1, "POST", -1, "2011-01-19 09:00", 18.0)])   # kod qe nuk eshte produkt
    extra.index = [105]
    return pd.concat([returns, extra])


def test_split_streams():
    sales, returns = make_data()
    returns = _with_adjustment(returns)
    m = match_cancellations(sales, returns)
    voids, rets, adj, kind = split_cancellations(returns, m, void_hours=24)
    assert kind.tolist() == ["void", "return", "return", "return", "return", "adjustment"]
    assert voids.index.tolist() == [100] and adj.index.tolist() == [105]
    assert voids.loc[100, "Date"] == pd.Timestamp("2011-01-18")
    assert rets.loc[101, "Date"] == pd.Timestamp("2011-01-20")       # kthimi mbetet ne daten e regjistrimit
    validate_streams(returns, voids, rets, adj)


def test_threshold_changes_void_definition():
    sales, returns = make_data()
    m = match_cancellations(sales, returns)
    assert (classify_cancellations(returns, m, void_hours=0.1) == "void").sum() == 0     # 16 min > 0.1 ore
    assert (classify_cancellations(returns, m, void_hours=24 * 30) == "void").sum() == 2  # C1 dhe C2


def test_stream_report_percentages():
    sales, returns = make_data()
    returns = _with_adjustment(returns)
    m = match_cancellations(sales, returns)
    voids, rets, adj, kind = split_cancellations(returns, m)
    rep = stream_report(sales, returns, kind)
    assert rep.loc["void", "rreshta"] == 1 and rep.loc["adjustment", "rreshta"] == 1
    assert abs(rep["vlera"].sum() - returns["Revenue"].abs().sum()) < 1e-9


def test_cut_at_keeps_index_aligned():
    sales, returns = make_data()
    m = match_cancellations(sales, returns)
    s, r, mm = cut_at(sales, returns, m, "2011-01-18 10:30")
    assert mm.index.equals(r.index) and r["InvoiceDate"].max() <= pd.Timestamp("2011-01-18 10:30")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK  ", name)