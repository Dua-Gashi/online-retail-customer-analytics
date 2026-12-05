# Online Retail Customer Analytics

Customer segmentation and daily sales forecasting for a UK-based online retailer, built with Python, scikit-learn and Power BI.

![Dashboard overview](reports/figures/dashboard_page1.png)

## Overview

This project analyses two years of real transaction data (about 1 million rows) to answer five business questions:

1. Who are the most valuable customers, and how concentrated are sales?
2. Which customer groups exist, based on how people buy?
3. Which customers are at risk of leaving?
4. How much will the shop sell in the coming days?
5. Which factors influence daily sales the most?

Everything runs end to end with one command (`python main.py`): load, clean, validate, build customer features, segment customers, forecast sales, evaluate, and export the tables behind a three-page Power BI dashboard.

## Key results

- **A small group of customers drives most of the revenue.** The 467 VIP customers (8.0% of customers) generate 55.8% of revenue. VIP and Champions together (30.0% of customers) generate 81.2%.
- **Half of the customers bring very little.** "At risk" and "Lost" customers are 50.7% of the base but only 14.6% of revenue. The 1,335 "At risk" customers spent £2.06M in the past and are the best target for a win-back campaign.
- **Sales can be forecast at a useful level.** A tuned Random Forest predicts daily net revenue with an average error of £9,963 on days with sales, 24.6% better than the "same day last week" baseline (£13,214) and 42.0% better than "yesterday" (£17,187).
- **Weekly totals are more reliable than single days.** The error of a 7-day total is 15.8% of an average week, and the forecast for 9-15 December 2011 is £289,634.
- **Data quality matters.** Two huge orders (80,995 and 74,215 units) were cancelled 12 and 16 minutes after being placed. Counting them would have made one day look 5 times stronger than it was, so the model predicts net revenue (sales minus refunds).

## Customer segments

Customers were described by Recency, Frequency and Monetary value (RFM), log-transformed and standardised, then clustered with KMeans (k = 5).

| Segment | Customers | % of customers | % of revenue | Median recency (days) | Median orders | Median spend (£) | Suggested action |
|---|---|---|---|---|---|---|---|
| VIP | 467 | 8.0% | 55.8% | 9 | 23 | 9,763 | Personal service, loyalty programme |
| Champions | 1,286 | 22.0% | 25.4% | 30 | 8 | 2,771 | Cross-sell, referrals |
| At risk | 1,335 | 22.8% | 12.0% | 258 | 4 | 1,117 | Win-back campaign |
| Recent | 1,129 | 19.3% | 4.2% | 30 | 2 | 555 | Push for a second purchase |
| Lost | 1,635 | 27.9% | 2.6% | 418 | 1 | 240 | Low-cost reactivation only |

How k was chosen: elbow and silhouette (k = 2 to 10), stability over 10 random seeds (ARI between 0.89 and 0.97 for k = 3 to 5), comparison with Hierarchical Clustering (ARI 0.60 at k = 5 versus 0.37 at k = 4), and usefulness for the business. k = 5 splits the best customers into a distinct VIP group. A simple quantile-based RFM segmentation was built as a baseline for comparison.

![Dashboard: segments](reports/figures/dashboard_page2.png)

## Sales forecast

The target is **daily net revenue** (sales minus refunds). Features are known before the day starts: sales of the last 1, 2, 7 and 14 days, 7- and 14-day averages, day of week, month, weekend, year-end shutdown and a yearly cycle.

Evaluation uses a **chronological split** (first 579 days for training, last 145 days for testing: 17 July to 8 December 2011), never a random one. Results on days with sales:

| Model | MAE (£) | RMSE (£) |
|---|---|---|
| Random Forest (tuned) | 9,963 | 14,403 |
| Random Forest (default) | 10,228 | 14,626 |
| Gradient Boosting | 11,031 | 15,552 |
| Linear Regression | 11,092 | 15,228 |
| Baseline: same day last week | 13,214 | 18,119 |
| Baseline: yesterday | 17,187 | 22,661 |

- **Time-series cross-validation** (5 expanding folds) gives the same ranking: Random Forest has the lowest mean MAE (£9,846), followed by Gradient Boosting (£10,646), Linear Regression (£10,955), "last week" (£11,764) and "yesterday" (£14,118).
- **Tuning** (RandomizedSearchCV, 30 of 432 combinations, time-series folds, training data only) improved the error by 4.4% in cross-validation and 2.6% on the untouched test period.
- **Forecast horizon:** predicting 1 day ahead has an error of £9,820 and 7 days ahead £10,577 (recursive forecast), always below the baseline.
- **What drives sales:** day of week is the strongest signal across all days, and the recent 7- and 14-day averages are the strongest within days with sales (permutation importance on the test period).
- **Where the model is weak:** it under-predicts on average by £3,641 on days with sales, mostly on the very strongest days (all of its 10 largest errors are under-predictions, six of them on Thursdays).

![Actual vs predicted on the test period](reports/figures/test_actual_vs_predicted.png)

![Forecast for the next 7 days](reports/figures/forecast_next_7_days.png)

![Permutation importance by feature group](reports/figures/permutation_importance_groups.png)

## Data

**Online Retail II** from the UCI Machine Learning Repository: all transactions of a UK-based online retailer between December 2009 and December 2011 (1,067,371 rows, 8 columns). The dataset is not included in this repository because of its size; see "How to run".

Cleaning (every step is logged and checked automatically):

| Step | Rows removed | Rows left |
|---|---|---|
| Raw data | - | 1,067,371 |
| Duplicates | 34,335 | 1,033,036 |
| Cancellations (kept separately as refunds) | 19,104 | 1,013,932 |
| Quantity <= 0 | 3,393 | 1,010,539 |
| Price <= 0 | 2,626 | 1,007,913 |
| Non-product codes (postage, fees, manual entries) | 4,699 | 1,003,214 |

Rows without a Customer ID (about 23% of the raw data) are kept for sales totals and excluded from customer-level analysis.

## Dashboard

A three-page Power BI report (`powerbi/online_retail_dashboard.pbix`, also exported as `reports/dashboard.pdf`): an overview of KPIs, the customer segments, and the sales forecast with model evaluation. The tables behind it are generated by `main.py` into `powerbi/data/`.

![Dashboard: forecast](reports/figures/dashboard_page3.png)

## Project structure

```
online-retail-customer-analytics/
├── data/
│   ├── raw/                 # original dataset (not tracked)
│   └── processed/           # cleaned data (not tracked)
├── src/
│   ├── data.py              # loading, cleaning, validation
│   ├── features.py          # RFM features
│   ├── segmentation.py      # scaling, KMeans, profiling, segment names
│   ├── forecasting.py       # daily series, features, models, tuning, evaluation
│   └── powerbi_export.py    # tables for the dashboard
├── notebooks/
│   ├── 01_eda.ipynb         # exploration and data quality
│   ├── 02_segmentation.ipynb
│   └── 03_forecasting.ipynb
├── powerbi/                 # dashboard (.pbix) and its data tables
├── reports/                 # dashboard PDF and figures
├── main.py                  # runs the whole project
├── requirements.txt
└── README.md
```

The logic lives in `src/` and is called both by `main.py` and by the notebooks, which are used for exploration, charts and written interpretation.

## How to run

Requires Python 3.12.

```bash
git clone https://github.com/Dua-Gashi/online-retail-customer-analytics.git
cd online-retail-customer-analytics
python -m venv .venv
# Windows (PowerShell): .venv\Scripts\Activate.ps1
# Mac/Linux:            source .venv/bin/activate
pip install -r requirements.txt
```

Download **Online Retail II** from the UCI Machine Learning Repository and place `online_retail_II.xlsx` in `data/raw/`. Then run:

```bash
python main.py
```

It takes a few minutes (the first run converts the Excel file to CSV) and prints each step with its checks. Cleaned data goes to `data/processed/` and the dashboard tables to `powerbi/data/`.

## Limitations

- The data covers 2009-2011, so patterns may not describe today's customers.
- Customers without an ID (about 23% of rows) cannot be segmented.
- Only two years of data: the model has seen the year-end season twice, and the test period does not include the year-end shutdown.
- Forecasts are recursive, so error grows with the horizon, and they are not recommended beyond 7-14 days. The model tends to under-predict exceptional days and cannot know about promotions or unexpected closures.
- Refunds are counted on the day they are recorded, not on the day of the original sale.
- Segment names depend on the random seed and this dataset, and the Power BI text boxes are not updated automatically when the data changes.

## Author

**Dua Gashi**, Computer Engineering and Software student at the University of Prishtina.