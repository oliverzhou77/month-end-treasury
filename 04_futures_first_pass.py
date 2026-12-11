"""First pass on Treasury futures (Yahoo front-contract series). Not relied on in the memo.

Yahoo's series are not back-adjusted. Compared with GSW, TU and FV switch contract on the first
trading day of Jan/Apr/Jul/Oct, so their Mar/Jun/Sep/Dec windows hold the expiring contract and
are skipped. Windows in Feb/May/Aug/Nov end on first notice day; the "strict" column drops them
too. Costs are one tick per round trip. Writes futures_first_pass.csv and futures_5s30s.csv."""
import numpy as np
import pandas as pd

from common import DATA, K, PERIODS, gsw_returns, labels, per_trade, save, sharpe, tstat

CONTRACTS = {  # yahoo ticker: (name, matching GSW maturity, tick in price points, skips delivery months)
    "ZT=F": ("TU", "2y", 1 / 256, True),
    "ZF=F": ("FV", "5y", 1 / 128, True),
    "ZN=F": ("TY", "10y", 1 / 64, False),
    "ZB=F": ("US", "20y", 1 / 32, False),
    "UB=F": ("UB", "30y", 1 / 32, False),
}
px = pd.read_csv(DATA / "futures_prices.csv", index_col=0, parse_dates=True)
gsw = gsw_returns("2000-01-01")


def contract(tk):
    name, mat, tick, skip = CONTRACTS[tk]
    p = px[tk].dropna()
    r = p.pct_change().dropna()
    r = r[r.abs() < 0.05]                       # drop bad prints
    lab = labels(r.index)
    r = r.loc[lab.index]
    cost = tick / p.reindex(r.index)
    if name == "TU":                            # TU's tick was twice as large before Jan 2019
        cost = cost.where(cost.index >= "2019-01-14", 2 * cost)
    # duration: rolling one-year beta to the matching GSW zero's yield move, known the day before
    g = (gsw[mat] / int(mat[:-1])).reindex(r.index)
    dur = (r.rolling(250, min_periods=120).cov(g) / g.rolling(250, min_periods=120).var()).shift(1)
    return name, r, lab, cost, dur, skip


rows, legs = [], {}
for tk in CONTRACTS:
    name, r, lab, cost, dur, skip = contract(tk)
    legs[name] = (r, cost, dur)
    month = lab["month"].dt.month
    base = ~month.isin([3, 6, 9, 12]) if skip else pd.Series(True, index=lab.index)
    strict = base & ~month.isin([2, 5, 8, 11])
    for per, (a, b) in PERIODS.items():
        row = {"contract": name, "period": per}
        for label, keep in [("base", base), ("strict", strict)]:
            w = (lab["dfe"] < K) & keep
            net = (r * w - ((lab["dfe"] == 0) & keep) * cost).loc[a:b]
            row[f"net_sharpe_{label}"] = sharpe(net)
            row[f"months_traded_{label}"] = lab.loc[a:b][w.loc[a:b]]["month"].nunique()
        rows.append(row)
save(pd.DataFrame(rows).set_index(["contract", "period"]), "futures_first_pass.csv")

# 5s30s steepener, FV against UB, one unit of DV01 per leg, FV's tradable months
(fv, c_fv, d_fv), (ub, c_ub, d_ub) = legs["FV"], legs["UB"]
s = (fv / d_fv - ub / d_ub).dropna() * 1e4
lab = labels(s.index)
s = s.loc[lab.index]
keep = ~lab["month"].dt.month.isin([3, 6, 9, 12])
cost = ((c_fv / d_fv + c_ub / d_ub) * 1e4).reindex(s.index)
rows = []
for per, (a, b) in PERIODS.items():
    tr = per_trade(s[keep].loc[a:b], lab[keep].loc[a:b])
    net = (s * ((lab["dfe"] < K) & keep) - ((lab["dfe"] == 0) & keep) * cost).loc[a:b]
    rows.append({"period": per, "from": s.loc[a:b].index[0].date(), "trades": len(tr), "avg_trade_bp": tr.mean(),
                 "t": tstat(tr), "cost_spread_bp": cost.loc[a:b][keep.loc[a:b] & (lab.loc[a:b, "dfe"] == 0)].mean(),
                 "net_sharpe": sharpe(net)})
save(pd.DataFrame(rows).set_index("period"), "futures_5s30s.csv")
