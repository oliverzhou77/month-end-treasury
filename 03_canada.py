"""Government of Canada zeros (Bank of Canada curve) against the US. The sample starts in 1997
because the BoC long end is unreliable before then. Writes canada_*.csv."""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from common import DATA, K, PERIODS, eom_reg, gsw_returns, holding_returns, labels, per_trade, save, sharpe, tstat

START = "1997-01-01"


def load_boc():
    # one row per day, 120 columns: zero yields at 0.25y ... 30y, decimals, "na" for gaps
    df = pd.read_csv(DATA / "boc_yield_curves.csv", index_col=0, parse_dates=True, na_values=["na"], skipinitialspace=True)
    df = df.iloc[:, :120].dropna(how="any")
    df.columns = [0.25 * (i + 1) for i in range(120)]
    return df.sort_index()


def interp(curve, m):
    grid = curve.columns.values.astype(float)
    m = np.asarray(m, dtype=float) * np.ones(len(curve))
    out = [np.interp(mi, grid, row) if not (np.isnan(mi) or np.isnan(row).any()) else np.nan
           for mi, row in zip(m, curve.values)]
    return pd.Series(out, index=curve.index)


curve = load_boc().loc[pd.Timestamp(START) - pd.Timedelta(days=10):]
ca = holding_returns(lambda m, lag: interp(curve.shift(lag), m), curve.index, 0.25).loc[START:].dropna()
lab_ca = labels(ca.index)
ca = ca.loc[lab_ca.index]
us = gsw_returns().loc[ca.index[0]:ca.index[-1]]     # same full months as Canada
lab_us = labels(us.index, trim=False)
dur = pd.Series({c: int(c[:-1]) for c in ca})
print(f"Canada sample {ca.index[0].date()} to {ca.index[-1].date()}, {lab_ca['month'].nunique()} months")

# 1. Month-end yield move, each market on its own calendar
rows = []
for name, r, lb in [("Canada", ca, lab_ca), ("US", us, lab_us)]:
    e = (lb["dfe"] < K).astype(float)
    for per, (a, b) in PERIODS.items():
        for c in r:
            coef, t = eom_reg(r[c].loc[a:b] / dur[c] * 1e4, e)
            rows.append({"market": name, "period": per, "maturity": c, "yield_bp_per_day": coef, "t": t})
save(pd.DataFrame(rows).pivot(index="maturity", columns=["market", "period"], values=["yield_bp_per_day", "t"]).reindex(ca.columns), "canada_vs_us.csv")

# 2. Same-day comparison on dates both markets trade, US month-end calendar
both = us.index.intersection(ca.index)
lab = labels(both, trim=False)
eom = (lab["dfe"] < K).astype(float)
rows = []
for c in ["10y", "30y"]:
    u, k = us.loc[both, c] / dur[c] * 1e4, ca.loc[both, c] / dur[c] * 1e4
    for per, (a, b) in PERIODS.items():
        off = eom.loc[a:b] == 0
        beta = sm.OLS(k.loc[a:b][off], sm.add_constant(u.loc[a:b][off])).fit().params.iloc[1]
        coef, t = eom_reg((k - beta * u).loc[a:b], eom)
        rows.append({"maturity": c, "period": per, "beta_to_us": beta, "corr": u.loc[a:b].corr(k.loc[a:b]),
                     "canada_residual_bp_per_day": coef, "t": t})
save(pd.DataFrame(rows).set_index(["maturity", "period"]), "canada_residual.csv")

spread = (us.loc[both, "10y"] - ca.loc[both, "10y"]) * eom          # long US 10y, short Canada 10y, window only
steep = (ca["5y"] / 5 - ca["30y"] / 30) * 1e4
tr = per_trade(steep.loc["2019":], lab_ca.loc["2019":])
save(pd.DataFrame({"value": {"US-Canada 10y spread trade, Sharpe (full sample)": sharpe(spread),
                             "Canada 5s30s steepener 2019-26, avg bp per trade": tr.mean(),
                             "Canada 5s30s steepener 2019-26, t": tstat(tr),
                             "Canada 5s30s steepener 2019-26, trades": len(tr)}}), "canada_trades.csv")
