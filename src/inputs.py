"""
FIN 394 Mean-Variance Project -- Lane B (inputs.py)

estimate_inputs : ONE estimation window -> annualized mu, Sigma, rf (Appendix B)
run_backtest    : 12 recipes x 12 rolling trials, stitched into 36 scored months (Appendix A)
save_backtest / load_backtest : write / read the results CSVs exactly
Depends only on common.py (plus numpy, pandas, scikit-learn).
"""
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

import common as C


def _match_window(x, index, name):
    """Turn rf or mkt into a Series on R's months; refuse anything that doesn't line up."""
    if isinstance(x, (pd.Series, pd.DataFrame)):
        x = x.squeeze("columns") if isinstance(x, pd.DataFrame) else x
        if not x.index.equals(index):
            raise ValueError(f"{name} covers different months than R: slice R, rf and mkt with the same rows")
        return x.astype(float)
    x = np.asarray(x, dtype=float).ravel()
    if len(x) != len(index):
        raise ValueError(f"{name} has {len(x)} months but R has {len(index)}: pass the same window")
    return pd.Series(x, index=index)


def estimate_inputs(R, rf, mkt, mean="raw", cov="sample"):
    """One estimation window -> annualized mu (11,), Sigma (11, 11), rf (float).

    R    : DataFrame of monthly ETF returns for the window (must contain the C.TICKERS columns)
    rf   : matching monthly Risk-Free returns (same months as R)
    mkt  : matching monthly Market returns (same months as R)
    mean : "raw"  -> 12 * mean(r_i)
           "capm" -> 12 * [(1 - lam) * mean(r_i) + lam * (mean(rf) + beta_i * mean(rm - rf))], lam = C.LAMBDA_CAPM,
                     beta_i = Cov(r_i - rf, rm - rf) / Var(rm - rf) on monthly excess returns
    cov  : "sample" -> 12 * sample covariance (n - 1), same as C.annualize
           "lw"     -> 12 * sklearn LedoitWolf covariance (1/n, shrunk toward m*I), annualized after shrinking
    Uses only the months passed in.
    """
    if mean not in C.MEANS:
        raise ValueError(f"mean must be one of {C.MEANS}, got {mean!r}")
    if cov not in C.COVS:
        raise ValueError(f"cov must be one of {C.COVS}, got {cov!r}")
    if not isinstance(R, pd.DataFrame):
        R = pd.DataFrame(np.asarray(R, dtype=float), columns=C.TICKERS)
    missing = [t for t in C.TICKERS if t not in R.columns]
    if missing:
        raise ValueError(f"R is missing ETF columns: {missing}")

    X = R[C.TICKERS].astype(float)                 # ETF returns in the agreed order
    rf_s = _match_window(rf, X.index, "rf")
    mkt_s = _match_window(mkt, X.index, "mkt")
    if len(X) < 2 or X.isna().any().any() or rf_s.isna().any() or mkt_s.isna().any():
        raise ValueError("Window needs at least 2 complete months with no missing values")

    # Expected returns (monthly first, x 12 at the end)
    if mean == "raw":
        mu = 12 * X.mean()
    else:
        ex_i = X.sub(rf_s, axis=0)                 # ETF excess returns
        ex_m = mkt_s - rf_s                        # market excess return
        if ex_m.var() <= 0:
            raise ValueError("Market excess return has zero variance in this window")
        beta = ex_i.apply(lambda col: col.cov(ex_m)) / ex_m.var()   # same ddof (1) top and bottom
        mu_capm_m = rf_s.mean() + beta * ex_m.mean()
        mu = 12 * ((1 - C.LAMBDA_CAPM) * X.mean() + C.LAMBDA_CAPM * mu_capm_m)

    # Covariance (regular returns, not excess)
    if cov == "sample":
        Sigma = 12 * X.cov()
    else:
        Sigma = 12 * LedoitWolf().fit(X.to_numpy()).covariance_

    # ONE return for every combo. It must line up with "if mean" / "if cov" (4 spaces), not sit inside a branch.
    return np.asarray(mu, dtype=float), np.asarray(Sigma, dtype=float), C.rf_annual(rf_s)


# ---------------------------------------------------------------------------
# Rolling backtest (Appendix A): estimate -> optimize -> hold 3 months -> stitch
# ---------------------------------------------------------------------------
def run_backtest(df, optimize=C.optimize, recipes=C.RECIPES):
    """Run every recipe through the 12 trials and stitch the 36 scored months.

    df       : the full 96-month table from C.load_data()
    optimize : optimize(mu, Sigma, rf, constraint=...) -> 11 weights summing to 1.
               Defaults to the stub in common.py; pass Person C's optimizer to rerun with real weights.
    recipes  : recipe names like "capm|lw|cap20" (default: all 12 in C.RECIPES)

    Returns
      returns : DataFrame, 36 rows (scored month ends, Sep 2023-Aug 2026) x (recipes + "client")
      weights : DataFrame, one row per recipe x trial: recipe, mean, cov, constraint, trial,
                window dates, then the 11 weights in C.TICKERS order
    """
    R_all = df[C.TICKERS]
    pieces = {name: [] for name in recipes}
    wrows = []
    for t in C.windows():
        W = df.iloc[t["est"]]                          # the 60 estimation months ONLY
        R_score = R_all.iloc[t["score"]]               # the 3 months this trial is scored on
        if W.index.max() >= R_score.index.min():
            raise RuntimeError(f"trial {t['trial']}: estimation window reaches a scored month")
        inputs_cache = {}                              # the 3 constraints of a mean|cov pair share inputs
        for name in recipes:
            m, c, k = C.parse_recipe(name)
            if (m, c) not in inputs_cache:
                inputs_cache[(m, c)] = estimate_inputs(W[C.TICKERS], W[C.RF_COL], W[C.MARKET_COL], mean=m, cov=c)
            mu, Sigma, rf = inputs_cache[(m, c)]
            w = np.asarray(optimize(mu, Sigma, rf, constraint=k), dtype=float).ravel()
            if w.shape != (len(C.TICKERS),) or not np.isfinite(w).all() or not np.isclose(w.sum(), 1.0, atol=1e-8):
                raise ValueError(f"{name}, trial {t['trial']}: optimizer must return 11 finite weights summing to 1 "
                                 f"(got shape {w.shape}, sum {w.sum():.6f})")
            # weights held fixed for the 3 scored months: r_p,t = w' r_t
            pieces[name].append(pd.Series(R_score.to_numpy() @ w, index=R_score.index))
            wrows.append({"recipe": name, "mean": m, "cov": c, "constraint": k, "trial": t["trial"],
                          "est_start": W.index[0], "est_end": W.index[-1],
                          "score_start": R_score.index[0], "score_end": R_score.index[-1],
                          **dict(zip(C.TICKERS, w))})

    returns = pd.DataFrame({name: pd.concat(pieces[name]) for name in recipes})   # stitched in trial order
    client_R = R_all.iloc[C.SCORE_ROWS]
    returns["client"] = pd.Series(client_R.to_numpy() @ C.CLIENT_W, index=client_R.index)
    returns.index.name = "Month End"
    return returns, pd.DataFrame(wrows)


def save_backtest(returns, weights, out_dir="/content/drive/MyDrive/FIN394_Project/results", tag="stub"):
    """Write backtest_returns_<tag>.csv and backtest_weights_<tag>.csv; returns the two paths."""
    from pathlib import Path
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rp, wp = out / f"backtest_returns_{tag}.csv", out / f"backtest_weights_{tag}.csv"
    returns.to_csv(rp)
    weights.to_csv(wp, index=False)
    return rp, wp


def load_backtest(out_dir="/content/drive/MyDrive/FIN394_Project/results", tag="stub"):
    """Read the two CSVs back exactly as saved (dates parsed, floats bit-for-bit)."""
    from pathlib import Path
    out = Path(out_dir)
    returns = pd.read_csv(out / f"backtest_returns_{tag}.csv", index_col="Month End",
                          parse_dates=True, float_precision="round_trip")
    weights = pd.read_csv(out / f"backtest_weights_{tag}.csv", float_precision="round_trip",
                          parse_dates=["est_start", "est_end", "score_start", "score_end"])
    return returns, weights
