# Mean-Variance Portfolio Optimization with Sector ETFs

## Project Overview

Mean-variance optimization promises the best possible trade-off between risk and return. But does that promise hold up on data the model has never seen?

For this project, our team was given a client portfolio made up of 11 sector ETFs. Using 96 months of returns, we first built the classic optimized portfolios on the full dataset. We then tested 12 different optimization strategies on a rolling, out-of-sample basis to see whether they would actually have beaten the client.

---

## Business Objective

Determine whether mean-variance optimization can improve a client's existing investment portfolio in practice, not just on paper.

### Key Business Questions

1. Can optimized portfolios beat the client's portfolio out of sample?
2. Does shrinking the expected return estimates toward CAPM help?
3. Does Ledoit-Wolf covariance shrinkage help?
4. What do long-only and 20% cap constraints cost and protect?
5. How does the client compare with 10,000 randomly generated portfolios?

---

## Dataset

`sector_etf_returns__96_mos_.xlsx` (included in `data/`)

* 96 months of returns, September 2018 to August 2026
* 11 SPDR sector ETFs (XLC, XLY, XLP, XLE, XLF, XLV, XLI, XLK, XLB, XLRE, XLU)
* Market return and risk-free rate

---

## Tools Used

* Python
* Excel
* Pandas
* NumPy
* SciPy
* Scikit-learn
* Matplotlib
* Google Colab

---

## Methodology

### 1. Full-Sample Analysis

Built the global minimum-variance portfolio, an efficient portfolio matching the client's return, the optimal risky portfolio, two capital allocation line portfolios, and the efficient frontier.

### 2. Estimating Inputs

Estimated expected returns two ways (historical averages, and averages shrunk 50% toward CAPM) and risk two ways (sample covariance and Ledoit-Wolf covariance).

### 3. Rolling Backtest

Each portfolio was built on 60 months of data and then held for the next 3 months. This was repeated 12 times, giving 36 months of out-of-sample returns.

### 4. 12 Strategies

Every combination of the two return estimates, the two risk estimates, and three constraint types (unrestricted, long-only, and a 20% cap per ETF).

### 5. Benchmarking

Compared every strategy against the client and against 10,000 randomly generated portfolios.

The model was built in both Excel and Python.

---

## Key Findings

### Finding 1: Some Optimized Portfolios Beat the Client

Eight of the 12 strategies had a higher out-of-sample Sharpe ratio than the client's 1.01. The best was the long-only portfolio using historical averages and sample covariance, with a Sharpe ratio of 1.27. All four 20%-cap portfolios also beat the client.

### Finding 2: Unrestricted Portfolios Struggled

Without constraints, the optimizer took extreme long and short positions. One unrestricted portfolio had an out-of-sample Sharpe ratio of just 0.01.

### Finding 3: Ledoit-Wolf Helped Where It Mattered

For the unrestricted portfolios, Ledoit-Wolf raised Sharpe ratios from 0.01 to 0.43 and from 0.38 to 0.79, and roughly halved leverage and turnover. It had almost no effect on the constrained portfolios, because the constraints were already preventing extreme positions.

### Finding 4: CAPM Shrinkage Made Estimates More Stable

Shrinking toward CAPM reduced how much each sector's expected return moved between windows, from 2.31 to 1.73 percentage points on average.

### Finding 5: The Client Beat Most Random Portfolios

The client's portfolio beat 62% of 10,000 random portfolios, but that does not make it optimal.

---

## Business Recommendations

1. Use optimization, but with sensible limits on how much goes into any one sector.
2. Prefer long-only or capped portfolios over unrestricted ones.
3. Use shrinkage when estimates are noisy.
4. Do not treat full-sample "optimal" weights as a guarantee of future performance.

---

## Limitations

The backtest covers 36 months, and picking the best of 12 strategies after seeing the results overstates how well it would do in the future. Transaction costs are not included.

---

## Project Structure

```text
mean-variance-portfolio-optimization/
│
├── README.md
│
├── data/
│   └── sector_etf_returns__96_mos_.xlsx
│
├── excel/
│   └── mean_variance_model.xlsx
│
├── notebooks/
│   ├── 01_part1_mean_variance_analysis.ipynb
│   ├── 02_part2_inputs_and_estimators.ipynb
│   └── 03_part2_optimizers_and_backtest.ipynb
│
├── src/
│   ├── common.py
│   └── inputs.py
│
└── report/
    └── mean_variance_report.pdf
```

Our team split the work into parallel "lanes". `common.py` holds the settings every lane shared, so each person could build and test their part independently.

---

## Running the Project

Place `common.py`, `inputs.py`, and the data workbook in the same folder as the notebooks (or the workbook in a `data/` subfolder). `common.load_data()` finds the workbook automatically. The notebooks were written for our shared Google Drive, so the Drive paths in their setup cells may need updating.

---

## Future Improvements

* Add transaction costs
* Test over a longer period
* Try other shrinkage targets for expected returns

---

## Authors

Group project completed for **FIN 394 Elements of Quantitative Finance**, MS Business Analytics & AI, McCombs School of Business.

* Lucia Vargas
* Ananya Ramachandran Kamalakannan
* Jennifer Xu

**My contribution:** I set up the project and built the Part 2 inputs: the return and risk estimates and the rolling backtest loop (`src/inputs.py` and notebook 02). I also presented the code walkthrough for this section.
