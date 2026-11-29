from pathlib import Path

import numpy as np
import pandas as pd

from src.forecasting import backtest_horizons, full_model_comaprison, horizon_summary, weekly_total_error

POWERBI_DIR = Path(__file__).resolve().parent.parent / "powerbi" / "data"
SEGMENT_ORDER = {"VIP": 1, "Champions": 2, "At risk": 3, "Recent": 4, "Lost": 5}

def daily_table(daily):
    """Seria ditore me kolona ndihmese per Power BI"""
    out = daily.reset_index()
    out["Year"] = out["Date"].dt.year
    out["YearMonth"] = out["Date"].dt.strftime("%Y-%m")
    out["Weekday"] = out["Date"].dt.day_name()
    out["WeekdayNum"] = out["Date"].dt.dayofweek + 1
    return out

def monthly_table(sales, returns, last_date):
    """Nje rresht per muaj, deri te data e fundit e plote"""
    
    s = sales[sales["Date"] <= last_date]
    r = returns[returns["Date"] <= last_date]
    monthly = pd.concat(
        [
            s.groupby("YearMonth")["Revenue"].sum().rename("revenue"),
            r.groupby("YearMonth")["Revenue"].sum().rename("refunds"),
            s.groupby("YearMonth")["Invoice"].nunique().rename("orders"),
            s.dropna(subset=["Customer ID"]).groupby("YearMonth")["Customer ID"].nunique().rename("active_customers"),
        ],
        axis=1,
    ).fillna(0).sort_index()
    monthly["net_revenue"] = monthly["revenue"] + monthly["refunds"]
    monthly = monthly.astype({"orders": int, "active_customers": int}).reset_index()
    monthly["MonthStart"] = pd.to_datetime(monthly["YearMonth"] + "-01")
    return monthly

def country_table(sales, last_date):
    """Te ardhurat, porosite dhe klientet per vend"""
    s = sales[sales["Date"] <= last_date]
    return (
        s.groupby("Country")
        .agg(revenue=("Revenue", "sum"), orders=("Invoice", "nunique"), customers=("Customer ID", "nunique"))
        .sort_values("revenue", ascending=False)
        .reset_index()
    )
    
def timeline_table(daily, forecast):
    """Te ardhurat reale dhe parashikimi ne nje tabele; parashikimi fillon nga pika e fundit reale"""
    
    actual = daily["net_revenue"].rename("actual")
    fc = forecast["forecast"].rename("forecast")
    timeline = pd.concat([actual, fc], axis=1).sort_index()
    timeline.index.name = "Date"
    last_actual = actual.index.max()
    timeline.loc[last_actual, "forecast"] = timeline.loc[last_actual, "actual"]
    return timeline.reset_index()

def export_powerbi_tables(sales, returns, segments, daily, forecast, folder=POWERBI_DIR):
    """Ruan tabelat CSV per dashborad-in ne Power BI"""
    
    folder.mkdir(parents=True, exist_ok=True)
    last_date = daily.index.max()
    
    tables = {
        "daily.csv": daily_table(daily),
        "monthly.csv": monthly_table(sales, returns, last_date),
        "countries.csv": country_table(sales, last_date),
        "timeline.csv": timeline_table(daily, forecast),
        "forecast.csv": forecast_table(forecast),
    }
    for name, table in tables.items():
        table.to_csv(folder / name, index=False)
        
    seg = segments.reset_index()
    seg["SegmentOrder"] = seg["Segment"].map(SEGMENT_ORDER)
    seg.to_csv(folder / "customers_segments.csv", index=False)

    print(f"U ruajten {len(tables) + 1} tabela te {folder}")


def validate_export(folder=POWERBI_DIR):
    """Kontrollon qe tabelat e eksportuara jane te qendrueshme me njera-tjetren."""
    daily = pd.read_csv(folder / "daily.csv")
    monthly = pd.read_csv(folder / "monthly.csv")
    seg = pd.read_csv(folder / "customers_segments.csv")
    assert np.isclose(daily["net_revenue"].sum(), monthly["net_revenue"].sum()), "Te ardhurat neto: ditore dhe mujore nuk perputhen"
    assert daily["orders"].sum() == monthly["orders"].sum(), "Porosite: ditore dhe mujore nuk perputhen"
    assert seg["Customer ID"].is_unique, "Customer ID i perseritur"
    assert seg["Segment"].notna().all() and seg["SegmentOrder"].notna().all(), "Ka kliente pa segment"
    print("Kontrollet e eksportit: OK")
    



def forecast_table(forecast):
    """Parashikimi per Power BI, me nje etikete qe rendit kronologjikisht (dd.mm dita)"""
    
    fc = forecast.reset_index().rename(columns={"date": "Date", "day": "Weekday"})
    fc["Label"] = fc["Date"].dt.strftime("%d.%m %a")
    return fc

def export_forecast_tables(daily, forecast, folder=POWERBI_DIR):
    """Ruan tabelat e vleresimit te modelit per faqen e parshikimit ne Power BI"""
    
    folder.mkdir(parents=True, exist_ok=True)
    comparison = full_model_comaprison(daily)
    hz = backtest_horizons(daily)
    horizon = horizon_summary(hz).reset_index()
    weekly = weekly_total_error(hz)
    summary = pd.DataFrame([{
        "forecast_start": forecast.index.min().date(),
        "forecast_end": forecast.index.max().date(),
        "forecast_total_7_days": float(forecast["forecast"].sum()),
        "backtest_total_error": weekly["gabimi_mesatar_total"],
        "backtest_avg_weekly_actual": weekly["total_mesatar_real"],
        "backtest_error_pct": weekly["gabimi_mesatar_total"] / weekly["total_mesatar_real"],
        "backtest_origins": weekly["origjina"],
    }])   
    comparison.to_csv(folder / "model_comparison.csv", index=False)
    horizon.to_csv(folder / "horizon_error.csv", index=False)
    summary.to_csv(folder / "forecast_summary.csv", index=False)
    print("U ruajten 3 tabela te vleresimit te parashikimit te", folder)
    
def validate_forecast_export(folder=POWERBI_DIR):
    """Kontrollon tabelat e vleresimit te parashikimit."""
    comparison = pd.read_csv(folder / "model_comparison.csv")
    horizon = pd.read_csv(folder / "horizon_error.csv")
    summary = pd.read_csv(folder / "forecast_summary.csv")
    forecast = pd.read_csv(folder / "forecast.csv")
    assert len(comparison) == 6, "model_comparison.csv duhet te kete 6 rreshta"
    assert horizon["h"].tolist() == list(range(1, 8)), "horizon_error.csv duhet te kete h = 1..7"
    assert len(summary) == 1, "forecast_summary.csv duhet te kete nje rresht"
    assert np.isclose(summary.loc[0, "forecast_total_7_days"], forecast["forecast"].sum()), "Totali i parashikimit nuk perputhet"
    assert (comparison["MAE"] > 0).all(), "MAE duhet te jete pozitive"
    tuned = comparison.loc[comparison["Model"] == "Random Forest (tuned)", "MAE_dite_me_shitje"].iloc[0]
    print("Kontrollet e eksportit te parashikimit: OK")
    print(f"  MAE tuned (dite me shitje): {tuned:,.0f} | parashikimi 7 dite: {summary.loc[0, 'forecast_total_7_days']:,.0f} | gabimi i totalit: {summary.loc[0, 'backtest_error_pct']:.1%}")