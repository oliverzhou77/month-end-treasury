"""Breaks every headline number in the memo into its inputs, and runs the side checks quoted in
the defense guide. Nothing here changes a result: it re-derives each one a second way.
For each instrument and period it writes the window average, the average on other days, their
difference (the regression coefficient), its standard error, and the return and volatility
behind each Sharpe ratio. Writes output/audit/*.csv. Needs the same data as scripts 01 to 05."""
import contextlib
import importlib
import io

import numpy as np
import pandas as pd
import statsmodels.api as sm

from common import DATA, K, OUT, PERIODS, gsw_returns, gsw_short_rate, labels, load_gsw, per_trade, sharpe, svensson, tstat

AUDIT = OUT / "audit"
AUDIT.mkdir(exist_ok=True)
ANN = np.sqrt(252)


def write(df, name):
    df.round(6).to_csv(AUDIT / name)
    return df


def reg(y, eom, lags=5):
    """Window dummy regression. Returns coefficient, standard error, t-stat, R-squared."""
    y = y.dropna()
    fit = sm.OLS(y, sm.add_constant(eom.loc[y.index].astype(float))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return fit.params.iloc[1], fit.bse.iloc[1], fit.tvalues.iloc[1], fit.rsquared


def max_dd(r):
    eq = (1 + r).cumprod()
    return (eq / eq.cummax() - 1).min() * 100


def decompose(r, lab, cost, dur=None):
    """All inputs behind one row of a results table.
    r: daily excess return (decimal), lab: calendar labels, cost: round-trip cost per day series
    (decimal, charged on the exit day), dur: duration series or scalar for the yield move."""
    bp = r * 1e4
    w = lab["dfe"] < K
    exit_day = lab["dfe"] == 0
    beta, se, t, r2 = reg(bp, w)
    gross = r * w
    net = gross - exit_day * cost
    tr = per_trade(r, lab) * 1e4
    years = len(r) / 252
    out = {
        "days": len(r), "months": lab["month"].nunique(), "share_of_days_in_window": w.mean(),
        "window_mean_bp": bp[w].mean(), "other_mean_bp": bp[~w].mean(), "beta_bp": beta, "se_bp": se, "t": t, "r2": r2,
        "window_std_bp": bp[w].std(), "other_std_bp": bp[~w].std(),
        "day0_mean_bp": bp[lab["dfe"] == 0].mean(), "day1_mean_bp": bp[lab["dfe"] == 1].mean(), "day2_mean_bp": bp[lab["dfe"] == 2].mean(),
        "avg_trade_bp": tr.mean(), "median_trade_bp": tr.median(), "trade_std_bp": tr.std(), "trade_t": tstat(tr),
        "hit_rate": (tr > 0).mean(), "worst_trade_bp": tr.min(), "worst_month": str(tr.idxmin()), "best_trade_bp": tr.max(), "best_month": str(tr.idxmax()),
        "cost_bp": (cost * 1e4)[exit_day].mean() if hasattr(cost, "__len__") else cost * 1e4,
        "gross_ann_ret_pct": gross.mean() * 252 * 100, "gross_ann_vol_pct": gross.std() * ANN * 100, "gross_sharpe": sharpe(gross),
        "net_ann_ret_pct": net.mean() * 252 * 100, "net_ann_vol_pct": net.std() * ANN * 100, "net_sharpe": sharpe(net),
        "sharpe_se": np.sqrt((1 + 0.5 * sharpe(net) ** 2) / years), "years": years,
        "strategy_max_dd_pct": max_dd(net), "gross_max_dd_pct": max_dd(gross),
        "bh_ann_ret_pct": r.mean() * 252 * 100, "bh_ann_vol_pct": r.std() * ANN * 100, "bh_sharpe": sharpe(r), "bh_max_dd_pct": max_dd(r),
        "share_of_total_return_in_window": bp[w].sum() / bp.sum(),
    }
    out["net_trade_bp"] = out["avg_trade_bp"] - out["cost_bp"]
    if dur is not None:
        y = bp / dur
        yb, yse, yt, _ = reg(y, w)
        out.update({"duration": float(np.mean(dur)) if hasattr(dur, "__len__") else float(dur),
                    "yield_beta_bp": yb, "yield_se_bp": yse, "yield_t": yt, "breakeven_cost_bp_yield": per_trade(y / 1e4, lab).mean() * 1e4})
    return out


# ---------------------------------------------------------------- fitted curve
ret = gsw_returns()
lab = labels(ret.index)
ret = ret.loc[lab.index]
rows = []
for c in ret:
    n = int(c[:-1])
    for per, (a, b) in PERIODS.items():
        d = decompose(ret[c].loc[a:b], lab.loc[a:b], 0.25 / 1e4 * n, n)
        rows.append({"maturity": c, "period": per, **d})
gsw = write(pd.DataFrame(rows).set_index(["maturity", "period"]), "audit_gsw.csv")

# ---------------------------------------------------------------- ETFs
px = pd.read_csv(DATA / "etf_prices.csv", index_col=0, parse_dates=True)[["SHY", "IEF", "TLT"]]
eret = px.pct_change().dropna()
gap = pd.Series(eret.index, index=eret.index).diff().dt.days.fillna(1) / 365.25
ex = eret.sub(gsw_short_rate().shift(1).reindex(eret.index).ffill() * gap, axis=0)
elab = labels(ex.index)
ex = ex.loc[elab.index]
rows, etf_trades = [], {}
for tk in ex:
    for per, (a, b) in PERIODS.items():
        d = decompose(ex[tk].loc[a:b], elab.loc[a:b], (0.01 / px[tk].reindex(ex.index)).loc[a:b])
        d2 = decompose(ex[tk].loc[a:b], elab.loc[a:b], (0.02 / px[tk].reindex(ex.index)).loc[a:b])
        d["net_sharpe_2c"] = d2["net_sharpe"]
        d["price_on_exit_days"] = px[tk].reindex(ex.index).loc[a:b][elab.loc[a:b, "dfe"] == 0].mean()
        rows.append({"etf": tk, "period": per, **d})
        etf_trades[tk, per] = per_trade(ex[tk].loc[a:b], elab.loc[a:b]) * 1e4
etf = write(pd.DataFrame(rows).set_index(["etf", "period"]), "audit_etf.csv")

# ---------------------------------------------------------------- futures by contract
with contextlib.redirect_stdout(io.StringIO()):
    fut_mod = importlib.import_module("05_futures_by_contract")
rows, fut_trades, fut_year = [], {}, {}
for root, (mat, tick) in fut_mod.CONTRACTS.items():
    r_all, lab_all, cost_all, dur_all = fut_mod.legs[root]
    first = (dur_all.first_valid_index() + pd.offsets.MonthBegin(1)).strftime("%Y-%m-%d")
    for per, (a, b) in PERIODS.items():
        a = max(a or first, first)
        r, lb, cost, dur = r_all.loc[a:b], lab_all.loc[a:b], cost_all.loc[a:b], dur_all.loc[a:b]
        d = decompose(r, lb, cost, dur)
        d["from"] = r.index[0].strftime("%Y-%m")
        d["tick_32nds"] = tick * 32
        rows.append({"contract": root, "period": per, **d})
        fut_trades[root, per] = per_trade(r, lb) * 1e4
    t = fut_trades[root, "out"]
    fut_year[root] = t.groupby(t.index.year).mean()
fut = write(pd.DataFrame(rows).set_index(["contract", "period"]), "audit_futures.csv")
write(pd.DataFrame(fut_year), "side_futures_avg_trade_by_year.csv")
write(pd.DataFrame({k[0]: v for k, v in fut_trades.items() if k[1] == "out"}).corr(), "side_futures_trade_correlation.csv")

# futures trade against the matching fitted-curve trade, since 2019
gl = labels(gsw_returns("2018-06-01").index)
gr = gsw_returns("2018-06-01").loc[gl.index]
rows = {}
for root, (mat, _) in fut_mod.CONTRACTS.items():
    g_tr = per_trade(gr[mat].loc["2019":], gl.loc["2019":]) * 1e4
    rows[root] = {"gsw_maturity": mat, "corr_with_gsw_trade": fut_trades[root, "out"].corr(g_tr.reindex(fut_trades[root, "out"].index))}
write(pd.DataFrame(rows).T, "side_futures_vs_gsw.csv")

# net Sharpe by window length, since 2019
rows = {}
for root in ["FV", "TY"]:
    r, lb, cost, _ = fut_mod.legs[root]
    r, lb, cost = r.loc["2019":], lb.loc["2019":], cost.loc["2019":]
    rows[root] = {k: sharpe(r * (lb["dfe"] < k) - (lb["dfe"] == 0) * cost) for k in range(1, 6)}
write(pd.DataFrame(rows).T, "side_futures_sharpe_by_window.csv")

# roll timing: net Sharpe since 2019 for a roll n trading days before first notice (0 = hold into notice day)
rows = {}
for n in (0, 1, 2, 3, 5, 10):
    rows[n] = {}
    for root in fut_mod.CONTRACTS:
        r, lb, cost, _ = fut_mod.contract(root, n)
        r, lb, cost = r.loc["2019":], lb.loc["2019":], cost.loc["2019":]
        rows[n][root] = sharpe(r * (lb["dfe"] < K) - (lb["dfe"] == 0) * cost)
write(pd.DataFrame(rows).T.rename_axis("roll_days_before_notice"), "side_futures_roll_timing.csv")

# volume share of the next contract around the roll, and how often the Yahoo front series matches
daily, info = fut_mod.daily, fut_mod.info
yh = pd.read_csv(DATA / "futures_prices.csv", index_col=0, parse_dates=True)
rows = {}
for root, ysym in [("TU", "ZT=F"), ("FV", "ZF=F"), ("TY", "ZN=F"), ("WN", "UB=F")]:
    s = daily[(daily["root"] == root) & (daily["date"] >= "2018-12-01")]
    vol = s.pivot(index="date", columns="ticker", values="volume")
    chain = info[info["root"] == root].sort_values("first_notice").reset_index(drop=True)
    win, roll = [], []
    for k in range(len(chain) - 1):
        fnd, a, b = chain["first_notice"][k], chain["ticker"][k], chain["ticker"][k + 1]
        if fnd < pd.Timestamp("2019-01-01") or fnd > vol.index[-1] or a not in vol or b not in vol:
            continue
        days = vol.index[vol.index <= fnd]
        w3 = vol.loc[days[-3:], [a, b]].sum()
        win.append(w3[b] / w3.sum())
        roll.append(vol.at[days[-6], b] / (vol.at[days[-6], a] + vol.at[days[-6], b]))
    r, lb, _, _ = fut_mod.legs[root]
    held_px = fut_mod.held_series(root)[1].loc["2019":"2026-11-30"]
    match = ((held_px - yh[ysym].reindex(held_px.index)).abs() < 0.02).mean()
    rows[root] = {"next_contract_volume_share_in_notice_windows": np.nanmean(win), "min_share": np.nanmin(win),
                  "share_on_roll_day": np.nanmean(roll), "n_rolls": len(win), "yahoo_matches_held_contract": match}
write(pd.DataFrame(rows).T, "side_futures_roll_volume.csv")

# tick size read off settlement prices: share of settles on each price grid, by era
rows = []
for root in ["TU", "FV", "TY", "WN"]:
    p = daily[daily["root"] == root].set_index("date")["px_last"].sort_index()
    for era, (a, b) in {"1990-1999": ("1990", "1999"), "2000-2008": ("2000", "2008"), "2009-2018": ("2009", "2018"), "2019-2026": ("2019", "2026")}.items():
        q = p.loc[a:b]
        if len(q):
            rows.append({"contract": root, "era": era, **{f"on_1/{den}_grid": float((np.abs(q * den - np.round(q * den)) < 1e-6).mean()) for den in (32, 64, 128, 256)}})
write(pd.DataFrame(rows).set_index(["contract", "era"]), "side_tick_grid.csv")

# ---------------------------------------------------------------- Canada
with contextlib.redirect_stdout(io.StringIO()):
    ca_mod = importlib.import_module("03_canada")
rows = []
for name, r, lb in [("Canada", ca_mod.ca, ca_mod.lab_ca), ("US", ca_mod.us, ca_mod.lab_us)]:
    for c in r:
        n = int(c[:-1])
        for per, (a, b) in PERIODS.items():
            d = decompose(r[c].loc[a:b], lb.loc[a:b], 0.0, n)
            rows.append({"market": name, "maturity": c, "period": per, "months": d["months"],
                         "window_mean_yield_bp": d["window_mean_bp"] / n, "other_mean_yield_bp": d["other_mean_bp"] / n,
                         "yield_beta_bp": d["yield_beta_bp"], "yield_se_bp": d["yield_se_bp"], "t": d["yield_t"], "gross_sharpe": d["gross_sharpe"]})
can = write(pd.DataFrame(rows).set_index(["market", "maturity", "period"]), "audit_canada.csv")
sp = ca_mod.spread
write(pd.DataFrame({"value": {"spread_ann_ret_pct": sp.mean() * 252 * 100, "spread_ann_vol_pct": sp.std() * ANN * 100, "spread_sharpe": sharpe(sp)}}), "audit_canada_spread.csv")

# ---------------------------------------------------------------- side checks on the fitted curve
bp = ret * 1e4
blocks = {"1990-1994": ("1990", "1994"), "1995-1999": ("1995", "1999"), "2000-2004": ("2000", "2004"), "2005-2009": ("2005", "2009"),
          "2010-2014": ("2010", "2014"), "2015-2018": ("2015", "2018"), "2019-2022": ("2019", "2022"), "2023-2026": ("2023", "2026")}
rows = []
for name, (a, b) in blocks.items():
    for c in ["2y", "5y", "10y", "30y"]:
        beta, se, t, _ = reg(bp[c].loc[a:b] / int(c[:-1]), lab.loc[a:b, "dfe"] < K)
        rows.append({"block": name, "maturity": c, "yield_beta_bp": beta, "t": t})
write(pd.DataFrame(rows).pivot(index="block", columns="maturity", values=["yield_beta_bp", "t"]), "side_gsw_by_block.csv")

rows = []
for c in ["2y", "5y", "10y", "30y"]:
    for per, (a, b) in PERIODS.items():
        x, lb = bp[c].loc[a:b], lab.loc[a:b]
        for k in range(0, 8):
            rows.append({"maturity": c, "period": per, "day": f"{k} before month end", "mean_bp": x[lb["dfe"] == k].mean(), "t": tstat(x[lb["dfe"] == k])})
        for k in range(0, 5):
            rows.append({"maturity": c, "period": per, "day": f"{k + 1} of next month", "mean_bp": x[lb["dfs"] == k].mean(), "t": tstat(x[lb["dfs"] == k])})
write(pd.DataFrame(rows).set_index(["maturity", "period", "day"]), "side_gsw_by_day.csv")

rows = []
w = (lab["dfe"] < K).astype(float)
post = pd.Series((ret.index >= "2019-01-01").astype(float), index=ret.index)
for c in ["2y", "5y", "10y", "30y"]:
    X = sm.add_constant(pd.DataFrame({"eom": w, "post": post, "eom_post": w * post}))
    f = sm.OLS(bp[c] / int(c[:-1]), X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    rows.append({"maturity": c, "change_after_2018_yield_bp": f.params["eom_post"], "se": f.bse["eom_post"], "t": f.tvalues["eom_post"]})
write(pd.DataFrame(rows).set_index("maturity"), "side_gsw_change_after_2018.csv")

rows = []
for c in ["2y", "10y"]:
    for per, (a, b) in PERIODS.items():
        y, e = bp[c].loc[a:b], lab.loc[a:b, "dfe"] < K
        row = {"maturity": c, "period": per, "ols_t": sm.OLS(y, sm.add_constant(e.astype(float))).fit().tvalues.iloc[1]}
        row.update({f"hac_{L}_lags_t": reg(y, e, L)[2] for L in (0, 5, 10, 21)})
        rows.append(row)
write(pd.DataFrame(rows).set_index(["maturity", "period"]), "side_gsw_lag_sensitivity.csv")

tr10 = per_trade(ret["10y"], lab) * 1e4
by_year = pd.DataFrame({"sum_bp": tr10.groupby(tr10.index.year).sum(), "wins": (tr10 > 0).groupby(tr10.index.year).sum(), "trades": tr10.groupby(tr10.index.year).size()})
write(by_year, "side_gsw_10y_by_year.csv")
rows = []
for per, (a, b) in PERIODS.items():
    t = tr10.loc[a:b]
    q = t.index.month.isin([3, 6, 9, 12])
    rows.append({"period": per, "quarter_end_avg_bp": t[q].mean(), "quarter_ends": int(q.sum()), "other_avg_bp": t[~q].mean(), "others": int((~q).sum())})
write(pd.DataFrame(rows).set_index("period"), "side_gsw_quarter_end.csv")

# 10y trade sorted by the change in the 2y yield over the 63 trading days before entry
y2 = svensson(load_gsw(), 2.0) * 1e4
chg = (y2 - y2.shift(63)).reindex(lab.index)
entry = lab[lab["dfe"] == K]
sig = pd.Series(chg.loc[entry.index].values, index=entry["month"].values)
d = pd.DataFrame({"trade": tr10, "sig": sig.reindex(tr10.index)}).dropna()
rows = []
for name, dd in [("1990-2026", d), ("2019-2026", d.loc["2019":])]:
    q = pd.qcut(dd["sig"], 3, labels=["2y yield falling", "little change", "2y yield rising"])
    for g, x in dd.groupby(q, observed=True):
        rows.append({"sample": name, "prior_3_months": g, "avg_trade_bp": x["trade"].mean(), "t": tstat(x["trade"]), "months": len(x),
                     "from_bp": x["sig"].min(), "to_bp": x["sig"].max()})
write(pd.DataFrame(rows).set_index(["sample", "prior_3_months"]), "side_gsw_10y_by_rate_trend.csv")

# zero yields on a few dates, and the check of the Svensson code against the Fed's own fitted yields
p = load_gsw()
dates = ["2018-12-31", "2022-12-30", "2025-12-31", "2026-06-30", "2026-07-31", "2026-11-30"]
write(pd.DataFrame({d: {m: float(svensson(p.loc[:d].iloc[-1:], m).iloc[0]) * 100 for m in (2, 5, 10, 30)} for d in dates}).T, "side_zero_yields.csv")
lines = (DATA / "feds200628.csv").read_text(errors="ignore").splitlines()
start = next(i for i, ln in enumerate(lines) if ln.startswith("Date"))
fed = pd.read_csv(io.StringIO("\n".join(lines[start:])), na_values=["NA"], index_col="Date", parse_dates=True).sort_index().loc["1990":]
diffs = {m: (svensson(p.loc[fed.index.intersection(p.index)], m) * 100 - fed.loc[fed.index.intersection(p.index), f"SVENY{m:02d}"]).abs() for m in (1, 2, 5, 10, 20, 30)}
dd = pd.DataFrame(diffs).dropna()
write(pd.DataFrame({"value": {"days_compared": len(dd), "maturities": dd.shape[1], "max_abs_diff_pct_points": dd.max().max()}}), "side_svensson_check.csv")
print("audit files written to", AUDIT)
