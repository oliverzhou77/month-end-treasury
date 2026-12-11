"""Tradable check on Treasury ETFs. Returns are net of financing, each trade pays a
round-trip cost in cents per share, days out of the market count as zero. Writes etf_results.csv and etf_trade_correlation.csv."""
import pandas as pd

from common import DATA, K, PERIODS, eom_reg, gsw_short_rate, labels, per_trade, save, sharpe

px = pd.read_csv(DATA / "etf_prices.csv", index_col=0, parse_dates=True)[["SHY", "IEF", "TLT"]]
ret = px.pct_change().dropna()

# financing: yesterday's short rate over the calendar gap
gap = pd.Series(ret.index, index=ret.index).diff().dt.days.fillna(1) / 365.25
ex = ret.sub(gsw_short_rate().shift(1).reindex(ret.index).ffill() * gap, axis=0)

lab = labels(ex.index)
ex = ex.loc[lab.index]
eom = (lab["dfe"] < K).astype(float).rename("eom")
last = (lab["dfe"] == 0).astype(float)
print(f"ETF sample {lab.index[0].date()} to {lab.index[-1].date()}, {lab['month'].nunique()} months")

rows, trades = [], {}
for tk in ex:
    for per, (a, b) in PERIODS.items():
        coef, t = eom_reg(ex[tk].loc[a:b] * 1e4, eom)
        row = {"etf": tk, "period": per, "months": lab.loc[a:b, "month"].nunique(),
               "extra_bp_per_day": coef, "t": t, "buy_hold_sharpe": sharpe(ex[tk].loc[a:b])}
        for cents in [0, 1, 2]:
            # cost over the adjusted price, which overstates it in early years
            net = (ex[tk] * eom - last * cents / 100 / px[tk].reindex(ex.index)).loc[a:b]
            row[f"net_sharpe_{cents}c"] = sharpe(net)
            if cents == 1:
                trades[tk, per] = per_trade(net, lab.loc[a:b])
                row["net_per_trade_bp"] = trades[tk, per].mean() * 1e4
                row["net_return_%_per_year"] = net.mean() * 252 * 100
        rows.append(row)
save(pd.DataFrame(rows).set_index(["etf", "period"]), "etf_results.csv")

# the three ETFs earn the same effect: correlation of their monthly trades, out of sample
save(pd.DataFrame({tk: trades[tk, "out"] for tk in ex}).corr(), "etf_trade_correlation.csv")
