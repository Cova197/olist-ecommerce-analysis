# Olist E-commerce Analysis: from SQL to a late-delivery prediction model

End-to-end analysis of **~100,000 real orders** from Olist, a Brazilian e-commerce marketplace (2016–2018), using **PostgreSQL, Python and machine learning**.

The project answers one business question per step, each finding leading to the next:
late deliveries → their impact on customer ratings → which sellers drive the problem → what loyal customers are worth → **can we predict a late delivery at the moment of purchase?**

📊 **[Read the reports online](https://cova197.github.io/olist-ecommerce-analysis/)** (HTML, written in French)

---

## Key findings

| # | Question | Finding |
|---|---|---|
| 1 | Are some product categories delivered late more often? | Overall late rate is **8.1%**. Bulky or fragile categories (furniture, audio) reach **up to 2×** that rate; light, standard products stay under 4%. |
| 2 | Do late deliveries hurt customer ratings? | Yes, strongly and progressively: average rating drops from **4.30** (early) to **1.73** (very late). **46.2%** of late orders get a 1-star review vs. **6.6%** of on-time orders, so a delay makes a 1-star review about **7× more likely** (Mann-Whitney, p < 0.001). |
| 3 | Is the problem spread out or concentrated in specific sellers? | Concentrated. Seller late rate and seller rating are clearly linked (**r ≈ −0.51**, 623 sellers). Among high-volume sellers, ratings range from **2.27/5** to **4.64/5**, which makes the problem actionable seller by seller. |
| 4 | Do repeat customers drive most of the revenue (80/20)? | No. Only **3.0%** of customers order more than once, and they bring **5.6%** of revenue. Their basket is actually *smaller* (R$146 vs R$161); their extra value comes from frequency only. |
| 5 | Can we predict a late delivery at purchase time? | **Random Forest, ROC-AUC 0.748.** With a tuned decision threshold, the model catches **42.5% of late orders while flagging only 14.3% of orders**, about 3× better than random monitoring. |

## What this project demonstrates

- **Relational data modeling in PostgreSQL**: 9-table schema with primary keys, foreign keys and indexes. Two real data-quality issues (non-unique `review_id`, products missing a category) were detected *before* fixing the schema.
- **Advanced SQL**: multi-table joins, `GROUP BY` / `HAVING`, subqueries, window functions (`RANK`, `ROW_NUMBER`, running totals), CTEs, `CASE WHEN` pivots, views, `EXPLAIN ANALYZE` (an index made one query **4.6× faster**).
- **Statistics**: choosing a non-parametric test (Mann-Whitney) for an ordinal 1–5 rating, separating correlation from causation, flagging small-sample results.
- **Machine learning without data leakage**:
  - only features known at purchase time;
  - each seller's past late rate computed on **strictly earlier orders** (SQL window function);
  - **chronological** train/test split, which simulates real deployment.
- **Honest model evaluation**:
  - the default 0.5 threshold catches only 0.9% of late orders on this imbalanced target (~8% positives), so the threshold was tuned;
  - a standard K-fold hyperparameter search *degraded* the model (it ignores time order), so it was documented and rejected.
- **Code quality**: reusable modules in `src/`, type hints, unit tests (pytest), linting with Ruff, credentials kept out of the code.

## Tech stack

PostgreSQL · SQL · Python (pandas, NumPy, SciPy, scikit-learn, SQLAlchemy) · Matplotlib / Seaborn · Jupyter · R Markdown (reports) · pytest · Ruff

## Repository structure

```
├── scripts/
│   ├── olist_schema.sql        # 9-table schema (keys, indexes)
│   └── olist_load_data.py      # creates the schema and loads the CSVs with COPY
├── notebooks/
│   ├── 04_sql_exploration.ipynb                 # SQL from basics to window functions and indexing
│   ├── 05_olist_business_analysis.ipynb         # late deliveries by category
│   ├── 06_olist_delay_vs_satisfaction.ipynb     # delay vs. rating, Mann-Whitney test
│   ├── 07_olist_seller_performance.ipynb        # seller-level analysis
│   ├── 08_olist_repeat_customer_value.ipynb     # repeat customers and revenue
│   └── 09_olist_late_delivery_prediction.ipynb  # predictive model
├── src/
│   ├── db.py         # SQLAlchemy engine, reads credentials from .env
│   └── modeling.py   # training, evaluation and tuning helpers
├── tests/            # unit tests for src/modeling.py
├── reports/          # R Markdown sources of the reports
└── docs/             # rendered HTML reports (GitHub Pages)
```

Notebooks are numbered from 04 because they come from a larger learning workspace; the order reflects the analysis sequence.

## How to reproduce

1. Download the [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) from Kaggle and put the 9 CSV files in `data/raw/olist_ecommerce/`.
2. Create a PostgreSQL database named `olist`, then copy `.env.example` to `.env` and fill in your connection settings.
3. Install the dependencies and load the data:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate        # on macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   python scripts/olist_load_data.py
   ```
4. Run the notebooks in order, from `04` to `09`.
5. Run the tests: `pytest`

## Limitations and next steps

- The predictive model only covers single-seller orders (98.7% of volume).
- Late-delivery rates differ between the training period (8.9%) and the test period (5.4%), so performance is not stable over time. Time-aware cross-validation (`TimeSeriesSplit`) is the right next step for tuning.
- Seller and category effects are not yet controlled for jointly.

## Data and license

The data comes from the [Olist public dataset on Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), released under CC BY-NC-SA 4.0. It is not included in this repository.

---

**Author:** Ny Tsiry David Razafindrazaka, Data Analyst · [GitHub](https://github.com/Cova197)
