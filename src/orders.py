"""Qifton anulimet me shitjet origjinale dhe jep pamje 'ne nje cast te dhene'"""

import numpy as np
import pandas as pd

MATCH_TYPES = ("full", "partial", "exceeds_sale", "no_sale_found", "no_customer")
MATCHED_TYPES = ("full", "partial")
PRODUCT_CODE = r"^\d{5}"
KINDS = ("void", "return", "adjustment")


def match_cancellations(sales, returns, max_age_days=365):
    """Cifton cdo rresht anulimi me rreshtin e shitjes qe po anulohet.

    Rregulla: e njejta Customer ID dhe StockCode, shitja me e fundit para anulimit,
    brenda max_age_days dite. Tipet e rezultatit:
      full           sasia e anuluar = sasia e shitur
      partial        sasia e anuluar < sasia e shitur
      exceeds_sale   sasia e anuluar > sasia e shitjes se gjetur (nuk cifton)
      no_sale_found  nuk ka shitje te meparshme per kete klient dhe produkt
      no_customer    anulimi nuk ka Customer ID (nuk cifton)
    Kthen nje tabele me te njejtin indeks si 'returns'.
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


def classify_cancellations(returns, matches, void_hours=24):
    """Ndan cdo anulim ne nje nga tre rrjedhat:
      void        produkt, i cifteuar me shitjen, anuluar brenda void_hours (sikur shitja te mos kishte ndodhur)
      return      produkt, i anuluar me vone ose pa cift (kthim: proces tjeter, me vonese)
      adjustment  kod qe nuk eshte produkt (tarifa, rregullime manuale, postim)
    """
    is_product = returns["StockCode"].astype(str).str.match(PRODUCT_CODE).to_numpy()
    is_void = (matches["matched"] & (matches["lag_hours"] <= void_hours)).reindex(returns.index).fillna(False).to_numpy()
    kind = np.select([~is_product, is_void], ["adjustment", "void"], default="return")
    return pd.Series(kind, index=returns.index, name="kind")


def split_cancellations(returns, matches, void_hours=24):
    """Kthen (voids, returns, adjustments, kind).

    voids i takojne dites se shitjes (zbriten aty), returns mbeten ne daten e regjistrimit,
    adjustments nuk perzihen me shitjet.
    """
    kind = classify_cancellations(returns, matches, void_hours)
    is_void = (kind == "void").to_numpy()
    voids = attribute_returns_to_sale_date(returns[is_void], matches.loc[returns.index[is_void]])
    return voids, returns[(kind == "return").to_numpy()].copy(), returns[(kind == "adjustment").to_numpy()].copy(), kind


def cut_at(sales, returns, matches, as_of):
    """Te dhenat ashtu sic ishin ne nje cast: vetem ngjarjet me kohe <= as_of (pa ndryshuar datat)."""
    as_of = pd.Timestamp(as_of)
    mask = (returns["InvoiceDate"] <= as_of).to_numpy()
    return sales[sales["InvoiceDate"] <= as_of], returns[mask], matches.loc[returns.index[mask]]


def stream_report(sales, returns, kind):
    """Sa peshon secila rrjedhe, ne rreshta, ne vlere dhe si % e shitjeve bruto."""
    gross = float(sales["Revenue"].sum())
    t = returns.assign(kind=kind, abs_value=returns["Revenue"].abs()).groupby("kind")["abs_value"].agg(rreshta="size", vlera="sum")
    t = t.reindex(list(KINDS)).fillna(0)
    t["% e shitjeve bruto"] = t["vlera"] / gross * 100
    return t


def validate_streams(returns, voids, rets, adj):
    """Kontrolle: tri rrjedhat ndajne te gjitha anulimet, pa mbivendosje."""
    assert len(voids) + len(rets) + len(adj) == len(returns), "Rrjedhat nuk e mbulojne gjithe anulimet"
    ids = list(voids.index) + list(rets.index) + list(adj.index)
    assert len(set(ids)) == len(ids), "Nje anulim eshte ne me shume se nje rrjedhe"
    assert (voids["Date"] <= voids["RecordedDate"]).all(), "Void me date shitjeje pas dates se anulimit"
    assert not adj["StockCode"].astype(str).str.match(PRODUCT_CODE).any(), "Rregullim me kod produkti"
    print("Kontrollet e rrjedhave te anulimeve: OK")