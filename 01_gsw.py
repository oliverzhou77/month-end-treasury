"""GSW zero curve: tie-out to Hartley & Schwarz (2019), out-of-sample test, costs,
curve trades and robustness. Writes gsw_*.csv and fig_dv01_by_maturity.png to output/."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

from common import K, OUT, PERIODS, eom_reg, gsw_returns, labels, per_trade, save, sharpe, tstat

ret = gsw_returns()
lab = labels(ret.index)
ret = ret.loc[lab.index]
dur = pd.Series({c: int(c[:-1]) for c in ret})      # a zero's duration is its maturity
yld = ret / dur * 1e4                               # return as a yield move, bp
eom = (lab["dfe"] < K).astype(float).rename("eom")
last = (lab["dfe"] == 0).astype(float)
print(f"GSW sample {lab.index[0].date()} to {lab.index[-1].date()}, {lab['month'].nunique()} months")

# 1. Tie-out: plain average excess return on the last trading day, paper's sample
a, b = PERIODS["in"]
x = ret.loc[a:b][lab.loc[a:b, "dfe"] == 0] * 1e4
tie = pd.DataFrame({"mean_bp": x.mean(), "t": x.apply(tstat), "paper_bp": pd.Series({"2y": 3, "5y": 9, "10y": 14})})
save(tie, "gsw_tieout.csv")

# 2. Extra return in the window (regression), by period
periods = dict(PERIODS, **{"2025": ("2025-01-01", "2025-12-31"), "2026": ("2026-01-01", None)})
rows = []
for per, (a, b) in periods.items():
    for c in ret:
        coef, t = eom_reg(ret[c].loc[a:b] * 1e4, eom)
        rows.append({"period": per, "maturity": c, "price_bp_per_day": coef, "t": t,
                     "yield_bp_per_day": coef / dur[c], "months": lab.loc[a:b, "month"].nunique()})
save(pd.DataFrame(rows).set_index(["period", "maturity"]), "gsw_eom_by_period.csv")

# 3. Costs: round-trip cost in bp of yield, charged on the exit day
rows = []
for c in ret:
    for per, (a, b) in PERIODS.items():
        row = {"maturity": c, "period": per}
        for cost in [0, 0.25, 0.5, 1.0]:
            net = ret[c] * eom - last * cost / 1e4 * dur[c]
            row[f"net_sharpe_{cost}bp"] = sharpe(net.loc[a:b])
        row["breakeven_bp_yield"] = per_trade(yld[c].loc[a:b], lab.loc[a:b]).mean()
        rows.append(row)
save(pd.DataFrame(rows).set_index(["maturity", "period"]), "gsw_costs.csv")

# 4. 10y: window-only versus buy-and-hold
rows = []
for per, (a, b) in PERIODS.items():
    for name, r in [("last 3 days", (ret["10y"] * eom).loc[a:b]), ("buy and hold", ret["10y"].loc[a:b])]:
        eq = (1 + r).cumprod()
        rows.append({"period": per, "strategy": name, "sharpe": sharpe(r), "max_dd_%": (eq / eq.cummax() - 1).min() * 100})
save(pd.DataFrame(rows).set_index(["period", "strategy"]), "gsw_backtest_10y.csv")

# 5. DV01-neutral curve trades, one unit of DV01 per leg, 0.25bp cost per leg
rows = []
for short_leg, long_leg in [("2y", "10y"), ("5y", "30y")]:
    s = yld[short_leg] - yld[long_leg]
    for per, (a, b) in PERIODS.items():
        coef, t = eom_reg(s.loc[a:b], eom)
        tr = per_trade(s.loc[a:b], lab.loc[a:b])
        net = (s * eom - last * 0.5).loc[a:b]
        rows.append({"trade": f"{short_leg}-{long_leg} steepener", "period": per, "coef_bp_per_day": coef, "t": t,
                     "trades": len(tr), "avg_trade_bp": tr.mean(), "median_trade_bp": tr.median(),
                     "hit_%": (tr > 0).mean() * 100, "t_avg_trade": tstat(tr), "net_sharpe": sharpe(net)})
save(pd.DataFrame(rows).set_index(["trade", "period"]), "gsw_curve_trades.csv")

# 6. Refunding months (Feb, May, Aug, Nov): is the window effect larger?
ref = lab["month"].dt.month.isin([2, 5, 8, 11]).astype(float)
rows = []
for per, (a, b) in PERIODS.items():
    for c in ["2y", "5y", "10y", "30y"]:
        X = sm.add_constant(pd.DataFrame({"eom": eom, "eom_x_ref": eom * ref, "ref": ref}).loc[a:b])
        fit = sm.OLS(yld[c].loc[a:b], X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        rows.append({"period": per, "maturity": c, "extra_in_refunding_bp": fit.params["eom_x_ref"], "t": fit.tvalues["eom_x_ref"]})
save(pd.DataFrame(rows).set_index(["period", "maturity"]), "gsw_refunding.csv")

# 7. Robustness
rob = pd.DataFrame({f"t_k={k}": {c: eom_reg(ret[c] * 1e4, (lab["dfe"] < k).astype(float))[1] for c in ret} for k in range(1, 6)})
wins = ret.clip(ret.quantile(0.01), ret.quantile(0.99), axis=1)
rob["coef_bp"] = [eom_reg(ret[c] * 1e4, eom)[0] for c in ret]
rob["coef_bp_winsorized"] = [eom_reg(wins[c] * 1e4, eom)[0] for c in ret]


def placebo_p(r, lb, draws=1000, seed=0):
    """Share of random mid-month K-day windows whose mean return beats the real month-end."""
    rng = np.random.default_rng(seed)
    real = r[lb["dfe"] < K].mean().values
    blocks = [r.loc[g.index].values for _, g in lb[(lb["dfs"] >= 2) & (lb["dfe"] >= K + 2)].groupby("month") if len(g) >= K]
    sims = np.empty((draws, r.shape[1]))
    for i in range(draws):
        picks = [blk[(j := rng.integers(0, len(blk) - K + 1)):j + K] for blk in blocks]
        sims[i] = np.concatenate(picks).mean(axis=0)
    return pd.Series((sims >= real).mean(axis=0), index=r.columns)


for per, (a, b) in PERIODS.items():
    rob[f"placebo_p_{per}"] = placebo_p(ret.loc[a:b], lab.loc[a:b])
save(rob, "gsw_robustness.csv")

# Figure: month-end yield move by maturity, paper sample versus after
fig, ax = plt.subplots(figsize=(8, 4.2))
for j, (per, label, color) in enumerate([("in", "1990-2018 (paper sample)", "#2a6f97"), ("out", "2019-2026 (out of sample)", "#d1495b")]):
    a, b = PERIODS[per]
    fits = [sm.OLS(yld[c].loc[a:b], sm.add_constant(eom.loc[a:b])).fit(cov_type="HAC", cov_kwds={"maxlags": 5}) for c in ret]
    ax.bar(np.arange(5) + (j - 0.5) * 0.38, [f.params["eom"] for f in fits], 0.38,
           yerr=[1.96 * f.bse["eom"] for f in fits], capsize=3, color=color, label=label)
ax.set_xticks(np.arange(5))
ax.set_xticklabels(ret.columns)
ax.axhline(0, color="black", lw=0.8)
ax.set_ylabel("Extra yield decline, bp per day\n(last 3 trading days)")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "fig_dv01_by_maturity.png", dpi=150)
