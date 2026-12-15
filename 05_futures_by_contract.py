"""Month-end effect on Treasury futures, contract by contract (Bloomberg).
TY and FV run from 1990, TU from 1991 and WN from 2010.

Each contract is held until ROLL_DAYS trading days before its first notice day, then the next one.
A day's return always comes from one contract's own two closes, so no return spans a roll.
Futures returns are already excess returns. Costs are one tick per round trip, at the tick size
of the time.
Needs data/bloomberg/ (not in the repo, see README). Writes futures_by_contract.csv,
futures_by_contract_roll_check.csv and futures_by_contract_curve.csv."""
import numpy as np
import pandas as pd

from common import DATA, K, PERIODS, eom_reg, gsw_returns, labels, per_trade, save, sharpe, tstat

ROLL_DAYS = 5
CONTRACTS = {  # root: (matching GSW maturity, tick in price points)
    "TU": ("2y", 1 / 256),
    "FV": ("5y", 1 / 128),
    "TY": ("10y", 1 / 64),
    "WN": ("30y", 1 / 32),
}

# Dates when a contract's tick was cut in half. TU is from the CME notice. FV and TY are read off
# the settlement prices, which move to a finer grid on these dates.
TICK_HALVED = {"TU": "2019-01-14", "FV": "2008-03-03", "TY": "1999-07-01"}

daily = pd.read_csv(DATA / "bloomberg" / "futures_contracts_daily.csv", parse_dates=["date"])
info = pd.read_csv(DATA / "bloomberg" / "futures_contracts_info.csv", parse_dates=["first_notice", "last_trade"])
gsw = gsw_returns("1989-06-01")


def held_series(root, roll_days=ROLL_DAYS):
    """Daily return and price of the contract held on each day."""
    px = daily[daily["root"] == root].pivot(index="date", columns="ticker", values="px_last")
    ret = px.pct_change(fill_method=None)       # each column is one contract's own return
    days = px.index
    chain = info[info["root"] == root].sort_values("first_notice")
    held = pd.Series(index=days, dtype=object)
    prev = None
    for tk, fnd in zip(chain["ticker"], chain["first_notice"]):
        # last day in this contract: roll_days trading days before first notice.
        # A contract whose first notice day is after the data ends is held to the end.
        pos = days.searchsorted(fnd)
        last = days[max(pos - roll_days, 0)] if pos < len(days) else days[-1]
        held[(days <= last) if prev is None else ((days > prev) & (days <= last))] = tk
        prev = last
    held = held.dropna()
    r = pd.Series([ret.at[d, tk] for d, tk in held.items()], index=held.index).dropna()
    p = pd.Series([px.at[d, tk] for d, tk in held.items()], index=held.index)
    return r, p.reindex(r.index)


def contract(root, roll_days=ROLL_DAYS):
    mat, tick = CONTRACTS[root]
    r, p = held_series(root, roll_days)
    lab = labels(r.index)
    r, p = r.loc[lab.index], p.loc[lab.index]
    # duration: rolling one-year beta to the matching GSW zero's yield move, known the day before
    g = (gsw[mat] / int(mat[:-1])).reindex(r.index)
    dur = (r.rolling(250, min_periods=100).cov(g) / g.rolling(250, min_periods=100).var()).shift(1)
    cost = tick / p
    if root in TICK_HALVED:                     # the tick was twice as large before this date
        cost = cost.where(cost.index >= TICK_HALVED[root], 2 * cost)
    return r, lab, cost, dur


rows, legs = [], {}
for root in CONTRACTS:
    legs[root] = r_all, lab_all, cost_all, dur_all = contract(root)
    for per, (a, b) in PERIODS.items():
        # start at the first full month that has a duration estimate
        first = (dur_all.first_valid_index() + pd.offsets.MonthBegin(1)).strftime("%Y-%m-%d")
        a = max(a or first, first)
        r, lab, cost, dur = r_all.loc[a:b], lab_all.loc[a:b], cost_all.loc[a:b], dur_all.loc[a:b]
        w = lab["dfe"] < K
        eom = w.astype(float)
        coef, t = eom_reg(r * 1e4, eom)
        coef_y, t_y = eom_reg(r / dur * 1e4, eom)
        tr = per_trade(r, lab) * 1e4
        net = r * w - (lab["dfe"] == 0) * cost
        # same trade without the months whose window ends on first notice day
        quiet = ~lab["month"].dt.month.isin([2, 5, 8, 11])
        net_q = r * (w & quiet) - ((lab["dfe"] == 0) & quiet) * cost
        rows.append({"contract": root, "period": per, "from": r.index[0].strftime("%Y-%m"), "months": len(tr), "price_bp_day": coef, "t": t,
                     "yield_bp_day": coef_y, "t_yield": t_y, "avg_trade_bp": tr.mean(), "hit_rate": (tr > 0).mean(),
                     "cost_bp": cost[lab["dfe"] == 0].mean() * 1e4, "gross_sharpe": sharpe(r * w),
                     "net_sharpe": sharpe(net), "net_sharpe_ex_notice_months": sharpe(net_q),
                     "avg_trade_notice_months": tr[~quiet.groupby(lab["month"]).first().reindex(tr.index)].mean(),
                     "avg_trade_other_months": tr[quiet.groupby(lab["month"]).first().reindex(tr.index)].mean(),
                     "buy_hold_sharpe": sharpe(r)})
save(pd.DataFrame(rows).set_index(["contract", "period"]), "futures_by_contract.csv")

# roll timing check: net Sharpe since 2019 if the roll is earlier or later. Any roll three or more
# days before first notice puts the window in the same contract, so only a later roll can differ.
START, END = PERIODS["out"]
rows = []
for n in (1, 3, 5, 10):
    row = {"roll_days_before_notice": n}
    for root in CONTRACTS:
        r, lab, cost, _ = contract(root, n)
        r, lab, cost = r.loc[START:END], lab.loc[START:END], cost.loc[START:END]
        row[root] = sharpe(r * (lab["dfe"] < K) - (lab["dfe"] == 0) * cost)
    rows.append(row)
save(pd.DataFrame(rows).set_index("roll_days_before_notice"), "futures_by_contract_roll_check.csv")

# DV01-neutral curve trades since 2019: long the short leg, short the long leg, one unit of DV01 each
rows = []
for name, a, b in [("2s10s (TU-TY)", "TU", "TY"), ("5s30s (FV-WN)", "FV", "WN")]:
    (ra, _, ca, da), (rb, _, cb, db) = legs[a], legs[b]
    s = ((ra / da - rb / db) * 1e4).dropna()
    lab = labels(s.index, trim=False).loc[START:END]
    s = s.loc[lab.index]
    cost = ((ca / da + cb / db) * 1e4).reindex(s.index)
    tr = per_trade(s, lab)
    net = s * (lab["dfe"] < K) - (lab["dfe"] == 0) * cost
    rows.append({"trade": name, "trades": len(tr), "avg_trade_bp": tr.mean(), "t": tstat(tr), "hit_rate": (tr > 0).mean(),
                 "cost_bp": cost[lab["dfe"] == 0].mean(), "net_sharpe": sharpe(net)})
save(pd.DataFrame(rows).set_index("trade"), "futures_by_contract_curve.csv")
