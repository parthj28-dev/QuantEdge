"""Company fundamentals: download, tidy and value a real company (v3.1).

What it does
------------
1. `fetch_fundamentals("TCS.NS")` downloads the annual income statement, balance sheet, cash-flow
   statement, dividends, share count and price that the company reported (via Yahoo Finance).
2. `estimate_values(...)` runs the models in `valuation` on those numbers and returns one fair-value
   estimate per method, each with a plain-language reason when it does not suit the company.

Rules
-----
* Nothing is invented. A line the source does not have stays NaN and is listed in `missing`; any
  method that needs it is reported as not usable.
* Some companies report in a different currency from their share price (Infosys reports in US dollars
  and trades in rupees). Statements are converted at the latest exchange rate, and the note says so.
  If the currencies are unknown the download is refused, because the values could be ~80x wrong.
* Banks, insurers and lenders have no meaningful free cash flow or EV/EBITDA (debt is their raw
  material), so those methods are switched off for them.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from .data import parse_tickers
from .exceptions import DataError, EstimationError
from .valuation import DCFResult, dcf_value, equity_from_firm_value, fcff, multistage_ddm, relative_valuation

NAN = math.nan
FINANCIAL_SECTOR = "Financial Services"
MIN_PAYOUT_FOR_DDM = 0.25      # below this, dividends say little about what a share is worth
MAX_DEFAULT_GROWTH = 0.15      # a starting growth rate above this is not sustained by large companies
_MINOR_UNITS = {"GBp": "GBP", "GBX": "GBP", "ZAc": "ZAR", "ILA": "ILS"}   # prices quoted in 1/100

# our name -> (statement, accepted Yahoo line names in order of preference, sign)
_LINES: dict[str, tuple[str, tuple[str, ...], int]] = {
    "revenue": ("income", ("Total Revenue", "Operating Revenue"), 1),
    "ebitda": ("income", ("EBITDA", "Normalized EBITDA"), 1),
    "ebit": ("income", ("EBIT", "Operating Income"), 1),
    "interest": ("income", ("Interest Expense", "Interest Expense Non Operating"), 1),
    "pretax_income": ("income", ("Pretax Income",), 1),
    "tax": ("income", ("Tax Provision",), 1),
    "net_income": ("income", ("Net Income Common Stockholders", "Net Income"), 1),
    "depreciation": ("cashflow", ("Depreciation And Amortization", "Depreciation Amortization Depletion",
                                  "Depreciation"), 1),
    "capex": ("cashflow", ("Capital Expenditure", "Purchase Of PPE"), -1),
    "increase_nwc": ("cashflow", ("Change In Working Capital",), -1),
    "equity": ("balance", ("Common Stock Equity", "Stockholders Equity"), 1),
    "total_debt": ("balance", ("Total Debt",), 1),
    "cash": ("balance", ("Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents"), 1),
    "minority_interest": ("balance", ("Minority Interest",), 1),
}

#: totals the valuation uses, with the wording shown to users
LABELS = {
    "revenue": "Sales (revenue)",
    "ebitda": "EBITDA (profit before interest, tax and depreciation)",
    "ebit": "EBIT (profit before interest and tax)",
    "interest": "Interest paid",
    "net_income": "Net profit for shareholders",
    "depreciation": "Depreciation",
    "capex": "Capital expenditure",
    "increase_nwc": "Extra working capital",
    "equity": "Shareholders' equity (book value)",
    "total_debt": "Total debt",
    "cash": "Cash and short-term investments",
}


@dataclass(frozen=True)
class RawFundamentals:
    """What a downloader returns: statements shaped like yfinance (lines x period-end dates)."""

    info: Mapping[str, object]
    income: pd.DataFrame
    balance: pd.DataFrame
    cashflow: pd.DataFrame
    dividends: pd.Series
    price: float | None
    fx: Callable[[str, str], float]      # (from, to) -> units of `to` per 1 `from`


FundamentalsDownloader = Callable[[str], RawFundamentals]


@dataclass(frozen=True)
class Fundamentals:
    """A company's reported numbers, in the currency its shares trade in."""

    ticker: str
    name: str
    sector: str
    currency: str
    price: float
    shares: float
    dividend_per_share: float            # paid over the last 12 months (0 if none)
    annual: pd.DataFrame                 # one row per financial year (oldest first), columns = _LINES + derived
    missing: tuple[str, ...] = ()
    notes: tuple[str, ...] = field(default=())

    @property
    def latest(self) -> pd.Series:
        return self.annual.iloc[-1]

    @property
    def year_end(self) -> pd.Timestamp:
        return self.annual.index[-1]

    @property
    def is_financial(self) -> bool:
        return self.sector == FINANCIAL_SECTOR

    @property
    def eps(self) -> float:
        return float(self.latest["net_income"]) / self.shares

    @property
    def book_value_per_share(self) -> float:
        return float(self.latest["equity"]) / self.shares

    @property
    def roe(self) -> float:
        return _ratio(self.latest["net_income"], self.latest["equity"])

    @property
    def payout(self) -> float:
        """Dividends of the last 12 months / latest annual EPS (NaN when there is a loss)."""
        return _ratio(self.dividend_per_share, self.eps)

    @property
    def market_cap(self) -> float:
        return self.price * self.shares

    @property
    def claims_before_shareholders(self) -> float:
        """Net debt plus minority interest: what comes off firm value before ordinary shareholders."""
        minority = self.latest["minority_interest"]
        return float(self.latest["total_debt"] - self.latest["cash"] + (0.0 if pd.isna(minority) else minority))

    @property
    def sales_growth(self) -> float:
        """Compound annual growth of revenue over the years available."""
        sales = self.annual["revenue"].dropna()
        sales = sales[sales > 0]
        if len(sales) < 2:
            return NAN
        years = (sales.index[-1] - sales.index[0]).days / 365.25
        return float((sales.iloc[-1] / sales.iloc[0]) ** (1 / years) - 1)

    def multiples(self) -> dict[str, float]:
        """Price multiples at today's price; NaN where the metric is missing or not positive."""
        out = {"P/E": _ratio(self.price, self.eps), "P/B": _ratio(self.price, self.book_value_per_share),
               "EV/EBITDA": NAN}
        if not self.is_financial:
            out["EV/EBITDA"] = _ratio(self.market_cap + self.claims_before_shareholders, self.latest["ebitda"])
        return out


def _ratio(numerator: float, denominator: float) -> float:
    n, d = float(numerator), float(denominator)
    return n / d if math.isfinite(n) and math.isfinite(d) and d > 0 else NAN


# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #
def yfinance_fundamentals(ticker: str) -> RawFundamentals:
    """Default downloader (imported lazily, so tests never need the network)."""
    import yfinance as yf

    stock = yf.Ticker(ticker)

    def last_close(symbol: str) -> float:
        closes = yf.Ticker(symbol).history(period="5d", auto_adjust=False)["Close"].dropna()
        if closes.empty:
            raise DataError(f"No recent price for {symbol}.")
        return float(closes.iloc[-1])

    income = stock.income_stmt
    try:
        info = dict(stock.info or {})
    except Exception:       # Yahoo often refuses the profile page to cloud servers; the rest still works
        info = {}
    price = info.get("currentPrice") or info.get("regularMarketPrice") or last_close(ticker)
    if not (info.get("currency") and info.get("financialCurrency") and info.get("sector")):
        fill = _profile_without_info(stock, ticker)
        info = {**fill, **{k: v for k, v in info.items() if v}}
    return RawFundamentals(
        info=info, income=income, balance=stock.balance_sheet, cashflow=stock.cashflow,
        dividends=stock.dividends, price=float(price), fx=lambda a, b: last_close(f"{a}{b}=X"),
    )


def _profile_without_info(stock, ticker: str) -> dict[str, object]:
    """Currency, name and sector from the endpoints that carry the accounts, the prices and the search box.
    Whatever cannot be read is left out, and `build_fundamentals` decides whether that is acceptable."""
    from yfinance.data import YfData

    out: dict[str, object] = {}
    try:
        out["financialCurrency"] = statement_currency(YfData().get_raw_json(
            f"https://query2.finance.yahoo.com/ws/fundamentals-timeseries/v1/finance/timeseries/{ticker}",
            params={"symbol": ticker, "type": "annualNetIncome,annualCommonStockEquity", "period1": 1483142400,
                    "period2": int(pd.Timestamp.now("UTC").timestamp())}))
    except Exception:
        pass
    try:
        out["currency"] = stock.history_metadata.get("currency")
    except Exception:
        pass
    try:
        match = next(q for q in yfinance_search(ticker) if q.get("symbol") == ticker)
        out.update(longName=match.get("longname") or match.get("shortname"), sector=match.get("sector"))
    except Exception:
        pass
    return {k: v for k, v in out.items() if v}


def statement_currency(payload: Mapping) -> str | None:
    """Currency code attached to the newest figure in Yahoo's accounts feed (None if absent)."""
    newest = ("", None)
    for series in payload["timeseries"]["result"]:
        for key, points in series.items():
            if key.startswith("annual"):
                for point in points:
                    if point and point.get("currencyCode"):
                        newest = max(newest, (point["asOfDate"], point["currencyCode"]))
    return newest[1]


def yfinance_search(text: str) -> list[dict]:
    import yfinance as yf

    return yf.Search(text, max_results=10, news_count=0).quotes


def find_symbol(text: str, *, known: Mapping[str, str] | None = None,
                search: Callable[[str], list[dict]] | None = None) -> str:
    """Turn a company name or symbol into one Yahoo symbol, preferring NSE, then BSE listings.

    `known` maps symbols to names and is checked first; a symbol with a dot (TCS.NS) is used as typed.
    """
    wanted = text.strip()
    if not wanted:
        raise DataError("Type a company name or symbol.")
    for symbol, name in (known or {}).items():
        if wanted.upper() in (symbol, symbol.split(".")[0]) or wanted.lower() == name.lower():
            return symbol
    starts = [symbol for symbol, name in (known or {}).items() if name.lower().startswith(wanted.lower())]
    if len(starts) == 1 and len(wanted) >= 4:
        return starts[0]
    if "." in wanted and " " not in wanted:
        return parse_tickers(wanted)[0]
    try:
        quotes = (search or yfinance_search)(wanted)
    except Exception as exc:
        raise DataError(f"Could not search for {wanted!r}: {exc}. Try the exact symbol, e.g. TCS.NS.") from exc
    shares = [str(q["symbol"]).upper() for q in quotes if q.get("quoteType") == "EQUITY" and q.get("symbol")]
    for ending in (".NS", ".BO", ""):
        for symbol in shares:
            if symbol.endswith(ending):
                return symbol
    raise DataError(f"No listed company found for {wanted!r}. Try the exact symbol, e.g. TCS.NS.")


def fetch_fundamentals(ticker: str, *, downloader: FundamentalsDownloader | None = None) -> Fundamentals:
    """Download one company's reported numbers and tidy them. Raises DataError if they are unusable."""
    symbol = parse_tickers(ticker)[0]
    try:
        raw = (downloader or yfinance_fundamentals)(symbol)
    except DataError:
        raise
    except Exception as exc:  # network errors, rate limits, library errors...
        raise DataError(f"Could not download company data for {symbol}: {exc}") from exc
    return build_fundamentals(symbol, raw)


def _currencies(symbol: str, info: Mapping[str, object]) -> tuple[str, str]:
    trading, reporting = info.get("currency"), info.get("financialCurrency")
    if not trading or not reporting:
        raise DataError(f"{symbol}: the source did not say which currency the accounts are in, so the numbers "
                        "cannot be compared with the share price. Try again in a minute.")
    return str(trading), str(reporting)


def build_fundamentals(symbol: str, raw: RawFundamentals) -> Fundamentals:
    """Turn a raw download into `Fundamentals` (pure: no network except the injected `raw.fx`)."""
    if raw.income is None or raw.income.empty or raw.balance is None or raw.balance.empty:
        raise DataError(f"No annual accounts found for {symbol}. Check the symbol (NSE shares end in .NS, "
                        "BSE in .BO); indices and funds have no accounts.")
    if raw.price is None or not math.isfinite(raw.price) or raw.price <= 0:
        raise DataError(f"No current share price found for {symbol}.")
    trading, reporting = _currencies(symbol, raw.info)
    notes: list[str] = []

    rate = 1.0
    if trading != reporting:
        major = _MINOR_UNITS.get(trading, trading)
        try:
            rate = 1.0 if major == reporting else float(raw.fx(reporting, major))
        except Exception as exc:
            raise DataError(f"{symbol} reports in {reporting} but trades in {trading}, and the exchange rate "
                            f"could not be downloaded: {exc}") from exc
        if not math.isfinite(rate) or rate <= 0:
            raise DataError(f"Invalid {reporting}/{major} exchange rate: {rate}.")
        if major != reporting:
            notes.append(f"The accounts are in {reporting}; converted to {major} at today's rate of {rate:,.2f}.")
        rate *= 100 if trading in _MINOR_UNITS else 1

    statements = {"income": raw.income, "balance": raw.balance,
                  "cashflow": raw.cashflow if raw.cashflow is not None else pd.DataFrame()}
    columns = {}
    for name, (which, candidates, sign) in _LINES.items():
        columns[name] = _line(statements[which], candidates) * sign * rate
    annual = pd.DataFrame(columns).sort_index()
    annual = annual[annual[["revenue", "net_income"]].notna().any(axis=1) & annual["equity"].notna()]
    if annual.empty or pd.isna(annual["net_income"].iloc[-1]):
        raise DataError(f"{symbol}: the latest annual accounts have no net profit or no balance sheet.")
    annual["tax_rate"] = (annual["tax"] / annual["pretax_income"]).where(annual["pretax_income"] > 0)
    annual.loc[~annual["tax_rate"].between(0, 0.99), "tax_rate"] = np.nan
    annual["fcff"] = [_row_fcff(row) for _, row in annual.iterrows()]

    shares = raw.info.get("sharesOutstanding") or raw.info.get("impliedSharesOutstanding")
    if not shares:
        reported = _line(raw.balance, ("Ordinary Shares Number", "Share Issued")).sort_index().dropna()
        if reported.empty:
            raise DataError(f"{symbol}: the number of shares is not available.")
        shares = reported.iloc[-1]
        notes.append("Share count is from the last balance sheet, so very recent share issues or buybacks are not included.")

    sector = str(raw.info.get("sector") or "")
    if not sector:
        notes.append("Industry unknown: if this is a bank or lender, ignore the cash-flow method.")
    needed = ["revenue", "net_income", "equity"]
    if sector != FINANCIAL_SECTOR:
        needed += ["ebitda", "ebit", "depreciation", "capex", "increase_nwc", "total_debt", "cash"]
    missing = tuple(n for n in needed if pd.isna(annual[n].iloc[-1]))
    return Fundamentals(
        ticker=symbol, name=str(raw.info.get("longName") or raw.info.get("shortName") or symbol), sector=sector,
        currency=trading, price=float(raw.price), shares=float(shares),
        dividend_per_share=_last_year_dividends(raw.dividends), annual=annual, missing=missing, notes=tuple(notes),
    )


def _line(statement: pd.DataFrame, candidates: Sequence[str]) -> pd.Series:
    """First available line, topped up year by year from the alternatives."""
    out = pd.Series(np.nan, index=pd.DatetimeIndex(statement.columns), dtype=float)
    for name in candidates:
        if name in statement.index:
            row = statement.loc[name]
            values = pd.to_numeric(pd.Series(np.asarray(row), index=out.index), errors="coerce").astype(float)
            out = out.where(out.notna(), values)
    return out


def _row_fcff(row: pd.Series) -> float:
    parts = [row["ebit"], row["tax_rate"], row["depreciation"], row["capex"], row["increase_nwc"]]
    return NAN if any(pd.isna(p) for p in parts) else fcff(*(float(p) for p in parts))


def _last_year_dividends(dividends: pd.Series | None) -> float:
    if dividends is None or len(dividends) == 0:
        return 0.0
    now = pd.Timestamp.now(tz=dividends.index.tz)
    return float(dividends[dividends.index > now - pd.Timedelta(days=365)].sum())


def with_corrections(company: Fundamentals, totals: Mapping[str, float], *, shares: float | None = None,
                     dividend_per_share: float | None = None) -> Fundamentals:
    """Copy of `company` with latest-year totals typed in by the user (NaN = still unknown)."""
    unknown = set(totals) - set(LABELS)
    if unknown:
        raise EstimationError(f"Unknown figure(s): {', '.join(sorted(unknown))}.")
    if shares is not None and not (math.isfinite(shares) and shares > 0):
        raise EstimationError("The number of shares must be positive.")
    if dividend_per_share is not None and not (math.isfinite(dividend_per_share) and dividend_per_share >= 0):
        raise EstimationError("The dividend per share cannot be negative.")
    annual = company.annual.copy()
    last = annual.index[-1]
    for name, value in totals.items():
        annual.loc[last, name] = float(value)
    annual.loc[last, "fcff"] = _row_fcff(annual.loc[last])
    return replace(company, annual=annual, shares=shares or company.shares,
                   missing=tuple(m for m in company.missing if pd.isna(annual.loc[last, m])),
                   dividend_per_share=company.dividend_per_share if dividend_per_share is None else dividend_per_share)


# --------------------------------------------------------------------------- #
# Starting assumptions
# --------------------------------------------------------------------------- #
def suggested_growth(company: Fundamentals) -> float:
    """Past sales growth, kept between 0 and 15 %. NaN if there is no sales history."""
    g = company.sales_growth
    return NAN if not math.isfinite(g) else min(max(g, 0.0), MAX_DEFAULT_GROWTH)


def wacc(company: Fundamentals, cost_of_equity: float) -> tuple[float, str]:
    """Weighted average cost of capital at market weights, and how it was obtained."""
    row = company.latest
    debt = float(row["total_debt"])
    if not math.isfinite(debt) or debt <= 0:
        return cost_of_equity, "The company has no reported debt, so this equals the required return."
    kd = _ratio(row["interest"], debt)
    if not math.isfinite(kd) or pd.isna(row["tax_rate"]):
        return cost_of_equity, "Interest or tax is not reported, so the required return is used."
    if kd > cost_of_equity:      # e.g. debt repaid during the year inflates interest / closing debt
        kd = cost_of_equity
    share = debt / (debt + company.market_cap)
    rate = (1 - share) * cost_of_equity + share * kd * (1 - float(row["tax_rate"]))
    return rate, (f"{1 - share:.0%} equity at {cost_of_equity:.1%} and {share:.0%} debt at {kd:.1%} before tax.")


# --------------------------------------------------------------------------- #
# Fair-value estimates
# --------------------------------------------------------------------------- #
CASH_FLOW, DIVIDENDS = "Future cash flows", "Future dividends"


@dataclass(frozen=True)
class Estimate:
    """One method's fair value per share. `used` is False when the method does not suit the company."""

    method: str
    value: float
    used: bool
    reason: str
    detail: DCFResult | None = None


def cash_flow_estimate(company: Fundamentals, *, growth: float, years: int, long_run_growth: float,
                       cost_of_equity: float, average_years: int = 3) -> Estimate:
    """FCFF model: average recent free cash flow, grown, discounted at WACC, less net debt, per share."""
    if company.is_financial:
        return Estimate(CASH_FLOW, NAN, False, "Not suited to banks and lenders: borrowing is part of their business.")
    history = company.annual["fcff"].dropna().tail(average_years)
    claims = company.claims_before_shareholders
    if history.empty or not math.isfinite(claims):
        return Estimate(CASH_FLOW, NAN, False, "Some cash-flow or debt figures are not reported.")
    base = float(history.mean())
    if base <= 0:
        return Estimate(CASH_FLOW, NAN, False, f"Free cash flow averaged below zero over {len(history)} year(s) "
                                               "(usually heavy investment), so there is nothing to project.")
    rate, _ = wacc(company, cost_of_equity)
    flows = [base * (1 + growth) ** t for t in range(1, years + 1)]
    res = dcf_value(flows, long_run_growth, rate)
    value = equity_from_firm_value(res.value, claims, company.shares)
    if value <= 0:
        return Estimate(CASH_FLOW, NAN, False, "Debt is larger than the value of the projected cash flows.", res)
    return Estimate(CASH_FLOW, value, True, f"Starts from average free cash flow of the last {len(history)} year(s).", res)


def dividend_estimate(company: Fundamentals, *, growth: float, years: int, long_run_growth: float,
                      cost_of_equity: float) -> Estimate:
    """Two-stage dividend discount model on the last 12 months' dividends."""
    if company.dividend_per_share <= 0:
        return Estimate(DIVIDENDS, NAN, False, "No dividend was paid in the last 12 months.")
    res = multistage_ddm(company.dividend_per_share, [growth] * years, long_run_growth, cost_of_equity)
    payout = company.payout
    if not math.isfinite(payout) or payout < MIN_PAYOUT_FOR_DDM:
        paid = f"only {payout:.0%} of profit is paid out" if math.isfinite(payout) else "the company made a loss"
        return Estimate(DIVIDENDS, res.value, False, f"Not counted: {paid}, so dividends understate the value.", res)
    return Estimate(DIVIDENDS, res.value, True, f"{payout:.0%} of profit is paid out as dividends.", res)


def peer_estimates(company: Fundamentals, peers: Sequence[Fundamentals]) -> list[Estimate]:
    """Company metric x the median multiple of its peers: P/E and P/B, plus EV/EBITDA for non-financials."""
    out = []
    for multiple in ("P/E", "P/B") if company.is_financial else ("P/E", "P/B", "EV/EBITDA"):
        method = f"Peers' {multiple}"
        values = [m for m in (p.multiples()[multiple] for p in peers) if math.isfinite(m) and m > 0]
        if not values:
            out.append(Estimate(method, NAN, False, "Add similar companies to use this method."
                                if not peers else "None of the chosen peers has this ratio."))
            continue
        median = float(np.median(values))
        metrics = {"eps": company.eps, "book_value_per_share": company.book_value_per_share,
                   "ebitda": float(company.latest["ebitda"]), "net_debt": company.claims_before_shareholders,
                   "shares": company.shares}
        try:
            price = float(relative_valuation(metrics, {multiple: median}).loc[multiple, "implied_price"])
        except EstimationError:
            price = NAN
        ok = math.isfinite(price) and price > 0
        hint = " Fits banks and asset-heavy firms best." if multiple == "P/B" and not company.is_financial else ""
        out.append(Estimate(method, price if ok else NAN, ok,
                            f"Median of {len(values)} peer(s) is {median:.1f}x.{hint}" if ok
                            else "The company's own profit, equity or debt figure is missing or negative."))
    return out


def estimate_values(company: Fundamentals, peers: Sequence[Fundamentals] = (), *, growth: float, years: int,
                    long_run_growth: float, cost_of_equity: float) -> list[Estimate]:
    """Every method on one company. A method whose inputs are impossible is reported, not raised."""
    common = dict(growth=growth, years=years, long_run_growth=long_run_growth, cost_of_equity=cost_of_equity)
    out = []
    for name, method in ((CASH_FLOW, cash_flow_estimate), (DIVIDENDS, dividend_estimate)):
        try:
            out.append(method(company, **common))
        except EstimationError as exc:
            out.append(Estimate(name, NAN, False, str(exc)))
    return out + peer_estimates(company, peers)


def implied_growth(company: Fundamentals, *, years: int, long_run_growth: float, cost_of_equity: float,
                   low: float = -0.5, high: float = 1.0) -> float:
    """Growth over the explicit years at which the cash-flow method equals today's price (NaN if none)."""
    def gap(g: float) -> float:
        est = cash_flow_estimate(company, growth=g, years=years, long_run_growth=long_run_growth,
                                 cost_of_equity=cost_of_equity)
        if est.detail is None:
            return NAN
        return equity_from_firm_value(est.detail.value, company.claims_before_shareholders, company.shares) - company.price

    try:
        a, b = gap(low), gap(high)
        if not (math.isfinite(a) and math.isfinite(b)) or a > 0 or b < 0:
            return NAN
        for _ in range(60):
            mid = (low + high) / 2
            if gap(mid) < 0:
                low = mid
            else:
                high = mid
    except EstimationError:
        return NAN
    return (low + high) / 2


def verdict(values: Sequence[float], price: float) -> str:
    """'cheap' if the price is below every estimate, 'expensive' if above every one, else 'mixed'."""
    if not values:
        return "unknown"
    if price < min(values):
        return "cheap"
    return "expensive" if price > max(values) else "mixed"
