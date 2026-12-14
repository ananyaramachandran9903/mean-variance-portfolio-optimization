"""
FIN 394 Mean-Variance Project -- shared contract (common.py)

Everyone imports this file. Do NOT change anything here without posting in the
group chat first: every lane depends on these names, orders and conventions.

Conventions
-----------
* Returns are simple monthly decimals (0.0125 = 1.25%), from the "Returns" sheet only.
* Annualize: mean x 12, covariance x 12, standard deviation x sqrt(12).
* All weight vectors are numpy arrays of length 11 in TICKERS order and sum to 1.
* Months are referred to by 0-based row positions in load_data() (row 0 = Sep 2018,
  row 95 = Aug 2026). The brief's "month 61" is row 60.
"""
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Fixed settings
# ---------------------------------------------------------------------------
TICKERS = ["XLC", "XLY", "XLP", "XLE", "XLF", "XLV", "XLI", "XLK", "XLB", "XLRE", "XLU"]
MARKET_COL = "Market"
RF_COL = "Risk-Free"

DATA_FILE_NAME = "sector_etf_returns__96_mos_.xlsx"


def _find_data_file():
    """Look for the workbook in the usual places. Works as a .py file, in Jupyter and in Colab.

    __file__ only exists when Python runs a .py file; in a notebook cell it is undefined,
    so we fall back to the notebook's current folder.
    """
    here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    folders = [here, here / "data", here.parent / "data",
               Path.cwd(), Path.cwd() / "data", Path.cwd().parent / "data",
               Path("/content/drive/MyDrive/FIN394_Project/data"),  # team's shared Drive folder
               Path("/content"), Path("/content/data")]             # Colab Files-panel uploads
    for folder in folders:
        if (folder / DATA_FILE_NAME).exists():
            return folder / DATA_FILE_NAME
    return None


DATA_FILE = _find_data_file()
SHEET = "Returns"
N_MONTHS = 96
ANN = 12  # months per year

# Client portfolio (team default: seeded Dirichlet draw, long-only, sums to 1)
CLIENT_SEED = 394

# Part 2 design
EST_LEN = 60        # in-sample months per trial
SCORE_LEN = 3       # out-of-sample months per trial
N_TRIALS = 12       # covers months 61-96
LAMBDA_CAPM = 0.5   # weight on the CAPM prior when shrinking means
CAP = 0.20          # max weight for the capped long-only portfolios

# Simulated clients (seed fixed by the brief)
SIM_SEED = 42
N_SIM = 10_000

# The 12 recipes: mean estimate | covariance estimate | constraint
MEANS = ["raw", "capm"]
COVS = ["sample", "lw"]
CONSTRAINTS = ["unc", "long", "cap20"]
RECIPES = [f"{m}|{c}|{k}" for m in MEANS for c in COVS for k in CONSTRAINTS]


def parse_recipe(name):
    """'capm|lw|cap20' -> ('capm', 'lw', 'cap20')"""
    mean, cov, constraint = name.split("|")
    return mean, cov, constraint


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_data(path=None):
    """Return the 96-month Returns table: 11 ETFs + Market + Risk-Free, indexed by month end.

    path: optional full path to the workbook, e.g. load_data("/content/drive/MyDrive/FIN394_Project/data/...xlsx").
    Leave it out to use the auto-detected DATA_FILE.
    """
    path = path or DATA_FILE
    if path is None or not Path(path).exists():
        raise FileNotFoundError(
            f"Can't find {DATA_FILE_NAME}. Put it in the same folder as your notebook (or a 'data' "
            f"subfolder), upload it to Colab's Files panel, or pass the full path: load_data('/path/to/{DATA_FILE_NAME}')"
        )
    df = pd.read_excel(path, sheet_name=SHEET, index_col="Month End", parse_dates=True)
    cols = TICKERS + [MARKET_COL, RF_COL]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Columns missing from the {SHEET} sheet: {missing}")
    df = df[cols].astype(float)
    if len(df) != N_MONTHS or df.isna().any().any():
        raise ValueError(f"Expected {N_MONTHS} complete months, got {len(df)} rows / NaNs present")
    return df


# ---------------------------------------------------------------------------
# Client portfolio
# ---------------------------------------------------------------------------
def default_client_weights(seed=CLIENT_SEED):
    """The team's client: a long-only Dirichlet draw with a fixed seed."""
    return np.random.default_rng(seed).dirichlet(np.ones(len(TICKERS)))


CLIENT_W = default_client_weights()


# ---------------------------------------------------------------------------
# Rolling windows (Appendix A)
# ---------------------------------------------------------------------------
def windows():
    """List of the 12 trials. Positions are 0-based rows of load_data().

    Trial k (1..12): estimate on brief months 3(k-1)+1 .. 3(k-1)+60,
                     score on brief months 3(k-1)+61 .. 3(k-1)+63.
    """
    out = []
    for k in range(1, N_TRIALS + 1):
        start = 3 * (k - 1)
        est = np.arange(start, start + EST_LEN)
        score = np.arange(start + EST_LEN, start + EST_LEN + SCORE_LEN)
        assert est[-1] < score[0], "look-ahead: estimation window reaches a scored month"
        out.append({"trial": k, "est": est, "score": score})
    return out


SCORE_ROWS = np.arange(EST_LEN, N_MONTHS)  # rows 60..95 = brief months 61..96


# ---------------------------------------------------------------------------
# Portfolio math (Appendix B)
# ---------------------------------------------------------------------------
def annualize(R):
    """Monthly return table (rows = months, cols = TICKERS) -> annualized mu, Sigma (sample, n-1)."""
    R = R[TICKERS]
    return R.mean().to_numpy() * ANN, R.cov().to_numpy() * ANN


def rf_annual(rf_monthly):
    """12 x average monthly risk-free rate."""
    return float(np.mean(rf_monthly)) * ANN


def metrics(w, mu, Sigma, rf):
    """Annualized expected return, standard deviation and Sharpe ratio of weights w."""
    w = np.asarray(w, dtype=float)
    E = float(w @ mu)
    sd = float(np.sqrt(w @ Sigma @ w))
    return {"E": E, "sd": sd, "SR": (E - rf) / sd}


def orp_closed_form(mu, Sigma, rf):
    """Tangency portfolio: Sigma^-1 (mu - rf 1) / 1' Sigma^-1 (mu - rf 1)."""
    x = np.linalg.solve(Sigma, np.asarray(mu) - rf)
    if x.sum() <= 0:
        # Denominator <= 0: the formula lands on the inefficient half of the frontier.
        print("WARNING orp_closed_form: 1'Sigma^-1(mu - rf) <= 0, result is not a max-Sharpe portfolio")
    return x / x.sum()


def score(r, rf_score):
    """Score a stitched series of monthly portfolio returns (Appendix A formulas)."""
    r = np.asarray(r, dtype=float)
    E = float(r.mean() * ANN)
    sd = float(r.std(ddof=1) * np.sqrt(ANN))
    return {"E": E, "sd": sd, "SR": (E - rf_score) / sd, "cum": float(np.prod(1 + r) - 1)}


# ---------------------------------------------------------------------------
# Interfaces owned by lanes B and C -- STUBS until the real versions land
# ---------------------------------------------------------------------------
def estimate_inputs(R, rf, mkt, mean="raw", cov="sample"):
    """STUB (lane B replaces with inputs.estimate_inputs).

    R: window of monthly ETF returns; rf, mkt: matching monthly Risk-Free and Market.
    Returns annualized mu (11,), Sigma (11x11), rf (float), from that window only.
    The stub ignores mean/cov and always returns raw mean + sample covariance.
    """
    mu, Sigma = annualize(R)
    return mu, Sigma, rf_annual(rf)


def optimize(mu, Sigma, rf, constraint="unc"):
    """STUB (lane C replaces with optimizers.optimize).

    Returns max-Sharpe weights (11,) summing to 1 under 'unc', 'long' or 'cap20'.
    The stub ignores the constraint and always returns the closed-form ORP.
    """
    return orp_closed_form(mu, Sigma, rf)


# ---------------------------------------------------------------------------
# Self-check:  python common.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    df = load_data()
    print(f"Loaded {len(df)} months: {df.index[0]:%b %Y} to {df.index[-1]:%b %Y}")

    print("\nClient weights (seed 394) -- Person A types these into Excel:")
    for t, w in zip(TICKERS, CLIENT_W):
        print(f"  {t:5s} {w:.10f}")
    print(f"  sum   {CLIENT_W.sum():.10f}")

    mu, Sigma = annualize(df)
    rf = rf_annual(df[RF_COL])
    print(f"\nFull-sample rf = {rf:.6f}")
    print("Client metrics (full sample):", {k: round(v, 6) for k, v in metrics(CLIENT_W, mu, Sigma, rf).items()})

    print("\nTrials (brief month numbers):")
    for t in windows():
        e, s = t["est"] + 1, t["score"] + 1
        print(f"  {t['trial']:2d}: estimate {e[0]:2d}-{e[-1]:2d} ({df.index[t['est'][0]]:%b %Y}-{df.index[t['est'][-1]]:%b %Y}), "
              f"score {s[0]}-{s[-1]} ({df.index[t['score'][0]]:%b %Y}-{df.index[t['score'][-1]]:%b %Y})")
    covered = np.concatenate([t["score"] for t in windows()])
    assert np.array_equal(covered, SCORE_ROWS), "scored months must tile 61-96 exactly once"
    print("Scored months tile 61-96 exactly once: OK")

    # Stub pipeline: every recipe x every trial runs end to end
    rf_score = rf_annual(df[RF_COL].iloc[SCORE_ROWS])
    series = {}
    for name in RECIPES:
        m, c, k = parse_recipe(name)
        pieces = []
        for t in windows():
            W = df.iloc[t["est"]]
            mu_k, S_k, rf_k = estimate_inputs(W[TICKERS], W[RF_COL], W[MARKET_COL], mean=m, cov=c)
            w = optimize(mu_k, S_k, rf_k, constraint=k)
            pieces.append(df[TICKERS].iloc[t["score"]].to_numpy() @ w)
        series[name] = np.concatenate(pieces)
    series["client"] = df[TICKERS].iloc[SCORE_ROWS].to_numpy() @ CLIENT_W
    print(f"\nStub pipeline ran: {len(RECIPES)} recipes x {N_TRIALS} trials, 36 scored months each. "
          f"Scoring rf = {rf_score:.6f}")
    print("Client out-of-sample:", {k: round(v, 6) for k, v in score(series["client"], rf_score).items()})
    print("(Recipe numbers are placeholders until lanes B and C replace the stubs.)")
