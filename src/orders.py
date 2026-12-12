"""Qifton anulimet me shitjet origjinale dhe jep pamje 'ne nje cast te dhene'"""

import numpy as np
import pandas as pd

MATCH_TYPES = ("full", "partial", "exceeds_sale", "no_sale_found", "no_customer")
MATCHED_TYPES = ("full", "partial")

def match_cancellations(sales, returns, max_age_days=365):
    """Qifton qdo rresht anulimi me rreshtin e shitjes qe po anulohet.
    
    Rregulla: e njejta Customer Id dhe StockCod, shitja me e fundit para anulimit, brenda max_age_days dite.
    Tiparet e rezultatit:
        full            sasia e anulur = sasia e shitur
        partial         sasia e anuluar < sasia e shitur
        exceeds_sale    sasia e anuluar > sasia e shitjes se gjetur (nuk qifton)
        no_sale_found   nuk ka shitje te meparshme per kete klient dhe produkt
        no_customer     anulimi nuk ka Customer ID (nuk qifton)
    Kthen nje tabel me te njejtin index si 'returns'
    """
    
    out = pd.DataFrame(index=returns.index)
    out["matched"] = False
    out["match_type"] = "no_customer"
    out["sale_invoice"] = pd.Series(pd.NA, index=returns.index, dtype="object")
    out["sale_time"] = pd.NaT
    out["sale_date"] = pd.NaT
    out["lag_hours"] = np.nan
    
    cols = ["Customer ID", "StockCode", "InvoiceDate", "Quantity"]
    ret = returns.loc[returns["Customer ID"].notna(), cols].copy()
    if ret.empty:
        return out

    left = ret.assign(ret_id=ret.index).astype({"Customer ID": "int64", "StockCode": "str"})
    left = left.sort_values("InvoiceDate")

    sold = sales.loc[sales["Customer ID"].notna(), ["Customer ID", "StockCode", "InvoiceDate", "Invoice", "Quantity", "Date"]]
    sold = sold.astype({"Customer ID": "int64", "StockCode": "str"}).rename(
        columns={"Invoice": "sale_invoice", "Quantity": "sale_qty", "Date": "sale_date"})
    sold["sale_time"] = sold["InvoiceDate"]
    sold = sold.sort_values("InvoiceDate")

    merged = pd.merge_asof(
        left, sold, on="InvoiceDate", by=["Customer ID", "StockCode"],
        direction="backward", tolerance=pd.Timedelta(days=max_age_days),
    ).set_index("ret_id")

    has_sale = merged["sale_invoice"].notna()
    returned = -merged["Quantity"]
    covers = has_sale & (merged["sale_qty"] >= returned)
    mtype = np.select(
        [~has_sale, covers & (merged["sale_qty"] == returned), covers],
        ["no_sale_found", "full", "partial"],
        default="exceeds_sale",
    )
    merged["match_type"] = mtype
    merged["matched"] = merged["match_type"].isin(MATCHED_TYPES)
    merged["lag_hours"] = (merged["InvoiceDate"] - merged["sale_time"]).dt.total_seconds() / 3600

    keep = merged["matched"]
    out.loc[merged.index, "match_type"] = merged["match_type"]
    out.loc[keep[keep].index, "matched"] = True
    out.loc[keep[keep].index, "sale_invoice"] = merged.loc[keep, "sale_invoice"]
    out.loc[keep[keep].index, "sale_time"] = merged.loc[keep, "sale_time"]
    out.loc[keep[keep].index, "sale_date"] = merged.loc[keep, "sale_date"]
    out.loc[keep[keep].index, "lag_hours"] = merged.loc[keep, "lag_hours"]
    return out


def attribute_returns_to_sale_date(returns, matches):
    """Kthen nje kopje te 'returns' ku anulimet e cifteuara i takojne dites se shitjes origjinale.

    Anulimet pa cift mbeten ne diten kur u regjistruan. Data origjinale ruhet te 'RecordedDate'.
    """
    r = returns.copy()
    r["RecordedDate"] = r["Date"]
    m = matches["matched"].reindex(r.index).fillna(False).astype(bool)
    r.loc[m, "Date"] = pd.to_datetime(matches.loc[m, "sale_date"]).values
    if "YearMonth" in r.columns:
        r["YearMonth"] = r["Date"].dt.to_period("M").astype(str)
    if "Year" in r.columns:
        r["Year"] = r["Date"].dt.year
    if "Month" in r.columns:
        r["Month"] = r["Date"].dt.month
    return r


def as_of_view(sales, returns, matches, as_of):
    """Gjendja e te dhenave ashtu sic ishte ne nje cast: vetem ngjarjet me kohe <= as_of."""
    as_of = pd.Timestamp(as_of)
    s = sales[sales["InvoiceDate"] <= as_of]
    mask = returns["InvoiceDate"] <= as_of
    r = attribute_returns_to_sale_date(returns[mask], matches.loc[returns.index[mask]])
    return s, r


def cancellation_report(returns, matches):
    """Permbledhje: sa anulime cifteohen dhe sa shpejt vijne."""
    m = matches[matches["matched"]]
    value = returns["Revenue"].abs()
    lag = m["lag_hours"]
    rep = {
        "anulime (rreshta)": len(returns),
        "vlera e anulimeve (£)": float(value.sum()),
        "cifteuar (% e rreshtave)": float(matches["matched"].mean() * 100),
        "cifteuar (% e vleres)": float(value[matches["matched"]].sum() / value.sum() * 100) if value.sum() else 0.0,
        "brenda 1 ore (% e te cifteuarve)": float((lag <= 1).mean() * 100) if len(m) else 0.0,
        "brenda 24 oreve (% e te cifteuarve)": float((lag <= 24).mean() * 100) if len(m) else 0.0,
        "brenda 7 diteve (% e te cifteuarve)": float((lag <= 24 * 7).mean() * 100) if len(m) else 0.0,
        "brenda 30 diteve (% e te cifteuarve)": float((lag <= 24 * 30).mean() * 100) if len(m) else 0.0,
        "vonesa mediane (ore)": float(lag.median()) if len(m) else 0.0,
        "vonesa 95% (dite)": float(lag.quantile(0.95) / 24) if len(m) else 0.0,
        "vonesa 99% (dite)": float(lag.quantile(0.99) / 24) if len(m) else 0.0,
    }
    by_type = matches["match_type"].value_counts().reindex(MATCH_TYPES, fill_value=0)
    return pd.Series(rep), by_type


def validate_matches(sales, returns, matches):
    """Kontrolle automatike te ciftimit."""
    assert matches.index.equals(returns.index), "Indeksi i ciftimeve nuk perputhet me anulimet"
    assert matches["match_type"].isin(MATCH_TYPES).all(), "Tip ciftimi i panjohur"
    m = matches[matches["matched"]]
    assert (m["lag_hours"] >= 0).all(), "Ka anulim para shitjes se tij"
    assert m["sale_invoice"].isin(sales["Invoice"]).all(), "Fature shitjeje qe nuk ekziston"
    assert (matches["matched"] == matches["match_type"].isin(MATCHED_TYPES)).all(), "matched nuk perputhet me match_type"
    print("Kontrollet e ciftimit te anulimeve: OK")