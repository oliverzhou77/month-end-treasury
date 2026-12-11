"""Shared pieces: data loading, zero-coupon holding returns, month-end labels, statistics."""
import io
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).parent
DATA = ROOT / "data"
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

K = 3                                   # month-end window: last K trading days
PERIODS = {"in": (None, "2018-12-31"),  # the paper's sample ends in 2018
           "out": ("2019-01-01", None)}
MATS = [2, 5, 10, 20, 30]


def labels(idx, trim=True):
    """Trading days from start (dfs) and to end (dfe) of each month.
    With trim, the first and last months are dropped because they may be incomplete."""
    m = idx.to_period("M")
    s = pd.Series(idx, index=idx)
    lab = pd.DataFrame({"month": m,
                        "dfs": s.groupby(m).cumcount().values,
                        "dfe": s.groupby(m).cumcount(ascending=False).values}, index=idx)
    return lab[(m != m[0]) & (m != m[-1])] if trim else lab


def load_gsw():
    lines = (DATA / "feds200628.csv").read_text(errors="ignore").splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("Date"))
    df = pd.read_csv(io.StringIO("\n".join(lines[start:])), na_values=["NA"],
                     index_col="Date", parse_dates=True).sort_index()
    p = df[["BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2"]].astype(float)
    p["BETA3"] = p["BETA3"].fillna(0.0)     # early years are Nelson-Siegel
    p["TAU2"] = p["TAU2"].fillna(1.0)
    return p.dropna()


def svensson(p, m):
    """Continuously compounded zero yield (decimal). m is a scalar or one value per row."""
    m = np.asarray(m, dtype=float) * np.ones(len(p))
    x1, x2 = m / p["TAU1"].values, m / p["TAU2"].values
    f1 = (1 - np.exp(-x1)) / x1
    y = (p["BETA0"].values + p["BETA1"].values * f1
         + p["BETA2"].values * (f1 - np.exp(-x1))
         + p["BETA3"].values * ((1 - np.exp(-x2)) / x2 - np.exp(-x2)))
    return pd.Series(y / 100, index=p.index)


def holding_returns(yield_at, dates, rf_maturity):
    """One-day excess return on an n-year zero bought at yesterday's close.
    yield_at(m, lag) gives the yield at maturity m from the curve `lag` days back.
        log r = n*y[t-1](n) - (n-dt)*y[t](n-dt) - rf[t-1]*dt,   dt in calendar years
    """
    dt = pd.Series(dates, index=dates).diff().dt.days / 365.25
    rf = yield_at(rf_maturity, 1)
    out = {f"{n}y": np.expm1(n * yield_at(n, 1) - (n - dt) * yield_at(n - dt.fillna(0), 0) - rf * dt)
           for n in MATS}
    return pd.DataFrame(out).iloc[1:]


def gsw_returns(start="1990-01-01"):
    p = load_gsw().loc[pd.Timestamp(start) - pd.Timedelta(days=10):]
    return holding_returns(lambda m, lag: svensson(p.shift(lag), m), p.index, 1 / 12).loc[start:]


def gsw_short_rate():
    """Financing proxy: 1-month point of the GSW curve, floored at zero."""
    return svensson(load_gsw(), 1 / 12).clip(lower=0)


def eom_reg(y, eom):
    """y = a + b*eom with Newey-West (5 lags). Returns b and its t-stat, y as given."""
    y = y.dropna()
    fit = sm.OLS(y, sm.add_constant(eom.loc[y.index])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    return fit.params.iloc[1], fit.tvalues.iloc[1]


def sharpe(r):
    return r.mean() / r.std() * np.sqrt(252)


def per_trade(r, lab, k=K):
    """Sum of daily returns over each month's window: one number per monthly trade."""
    w = lab["dfe"] < k
    return r[w].groupby(lab.loc[w, "month"]).sum()


def tstat(x):
    return x.mean() / x.std() * np.sqrt(len(x))


def save(df, name):
    df.round(3).to_csv(OUT / name)
    print(f"\n--- {name}\n{df.round(2).to_string()}")
