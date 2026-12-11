"""Refresh the data in data/. Optional: the files shipped there reproduce the memo exactly,
and newer downloads will move the sample end and the numbers with it.

The Bank of Canada curve has no direct link. Download it by hand from
https://www.bankofcanada.ca/rates/interest-rates/bond-yield-curves/ ("Retrieve all data")
and save it as data/boc_yield_curves.csv."""
import requests
import yfinance as yf

from common import DATA

gsw = requests.get("https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv",
                   headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
gsw.raise_for_status()
(DATA / "feds200628.csv").write_text(gsw.text)

# dividend-adjusted closes for the ETFs, plain closes for the futures
yf.download(["SHY", "IEF", "TLT"], start="2003-01-01", auto_adjust=True)["Close"].to_csv(DATA / "etf_prices.csv")
yf.download(["ZT=F", "ZF=F", "ZN=F", "ZB=F", "UB=F"], start="2000-01-01", auto_adjust=False)["Close"].to_csv(DATA / "futures_prices.csv")
