"""Company fundamentals: tidy-up rules and fair-value estimates on hand-made accounts (no network)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from quantedge import fundamentals as fund
from quantedge.exceptions import DataError, EstimationError
from quantedge.valuation import multistage_ddm

YEARS = pd.to_datetime(["2026-03-31", "2025-03-31", "2024-03-31"])     # newest first, as Yahoo returns them
SETTINGS = dict(growth=0.08, years=5, long_run_growth=0.04, cost_of_equity=0.12)


def raw_company(*, currency="INR", reporting="INR", sector="Technology", price=100.0, scale=1.0, dividend=4.0,
                drop=(), **changes) -> fund.RawFundamentals:
    income = {"Total Revenue": [1210, 1100, 1000], "EBITDA": [300, 270, 250], "EBIT": [250, 225, 210],
              "Interest Expense": [10, 10, 10], "Pretax Income": [240, 215, 200], "Tax Provision": [60, 53.75, 50],
              "Net Income Common Stockholders": [180, 161.25, 150]}
    balance = {"Common Stock Equity": [900, 800, 700], "Total Debt": [100, 100, 100],
               "Cash Cash Equivalents And Short Term Investments": [40, 30, 20], "Minority Interest": [5, 5, 5],
               "Ordinary Shares Number": [20, 20, 20]}
    cash = {"Depreciation And Amortization": [50, 45, 40], "Capital Expenditure": [-70, -60, -50],
            "Change In Working Capital": [-10, -5, -5]}
    for table in (income, balance, cash):
        for name in list(table):
            if name in changes:
                table[name] = changes[name]
            if name in drop:
                del table[name]
            elif name != "Ordinary Shares Number":
                table[name] = [v * scale for v in table[name]]

    def frame(d):
        return pd.DataFrame(d, index=YEARS).T

    recent = pd.Timestamp.now(tz="Asia/Kolkata").normalize()
    dividends = pd.Series([50.0, dividend / 2, dividend / 2],
                          index=[recent - pd.Timedelta(days=d) for d in (500, 200, 20)])
    return fund.RawFundamentals(
        info={"currency": currency, "financialCurrency": reporting, "sector": sector, "longName": "Test Ltd",
              "sharesOutstanding": 20},
        income=frame(income), balance=frame(balance), cashflow=frame(cash), dividends=dividends, price=price,
        fx=lambda a, b: 90.0)


def build(**kwargs) -> fund.Fundamentals:
    return fund.build_fundamentals("TEST.NS", raw_company(**kwargs))


def test_reported_numbers_and_ratios():
    c = build()
    assert c.eps == pytest.approx(9) and c.book_value_per_share == pytest.approx(45)
    assert c.roe == pytest.approx(0.2)
    assert c.dividend_per_share == pytest.approx(4)               # the 500-day-old dividend is left out
    assert c.payout == pytest.approx(4 / 9)
    assert c.claims_before_shareholders == pytest.approx(100 - 40 + 5)
    assert c.sales_growth == pytest.approx(0.10, abs=1e-3)
    assert list(c.annual.index) == sorted(YEARS)
    m = c.multiples()
    assert m["P/E"] == pytest.approx(100 / 9) and m["EV/EBITDA"] == pytest.approx((2000 + 65) / 300)
    assert c.missing == ()


def test_free_cash_flow_signs():
    # 250 x (1 - 25%) + 50 - 70 - 10
    assert build().latest["fcff"] == pytest.approx(157.5)


def test_accounts_in_dollars_match_the_same_company_in_rupees():
    rupees, dollars = build(), build(reporting="USD", scale=1 / 90)
    assert dollars.eps == pytest.approx(rupees.eps)
    assert "USD" in dollars.notes[0]
    for a, b in zip(fund.estimate_values(rupees, **SETTINGS), fund.estimate_values(dollars, **SETTINGS)):
        assert a.used == b.used
        assert a.value == pytest.approx(b.value, nan_ok=True)


def test_pence_quoted_share():
    c = build(currency="GBp", reporting="GBP", scale=0.01)
    assert c.eps == pytest.approx(9)


def test_unknown_currency_is_refused():
    raw = raw_company()
    raw.info.pop("financialCurrency")
    with pytest.raises(DataError, match="currency"):
        fund.build_fundamentals("TEST.NS", raw)


def test_failed_exchange_rate_is_refused():
    raw = raw_company(reporting="USD")
    broken = fund.RawFundamentals(**{**raw.__dict__, "fx": lambda a, b: 1 / 0})
    with pytest.raises(DataError, match="exchange rate"):
        fund.build_fundamentals("TEST.NS", broken)


def test_cash_flow_estimate_by_hand():
    c = build()
    est = fund.cash_flow_estimate(c, **SETTINGS)
    rate, _ = fund.wacc(c, 0.12)
    assert rate == pytest.approx(2000 / 2100 * 0.12 + 100 / 2100 * 0.10 * 0.75)
    base = c.annual["fcff"].mean()
    flows = [base * 1.08 ** t for t in range(1, 6)]
    firm = sum(f / (1 + rate) ** t for t, f in enumerate(flows, 1))
    firm += flows[-1] * 1.04 / (rate - 0.04) / (1 + rate) ** 5
    assert est.used and est.value == pytest.approx((firm - 65) / 20)


def test_dividend_estimate_uses_the_ddm_and_skips_low_payers():
    est = fund.dividend_estimate(build(), **SETTINGS)
    assert est.used and est.value == pytest.approx(multistage_ddm(4, [0.08] * 5, 0.04, 0.12).value)
    low = fund.dividend_estimate(build(dividend=0.5), **SETTINGS)
    assert not low.used and math.isfinite(low.value) and "dividends understate" in low.reason
    assert not fund.dividend_estimate(build(dividend=0), **SETTINGS).used


def test_peer_estimates_use_the_median():
    peers = [build(price=p) for p in (90, 180, 900)]          # P/E 10, 20, 100
    pe, pb, ev = fund.peer_estimates(build(), peers)
    assert pe.value == pytest.approx(20 * 9)
    assert pb.value == pytest.approx(180 / 45 * 45)
    assert ev.value == pytest.approx(180)                     # identical companies => the median peer's price
    assert not fund.peer_estimates(build(), [])[0].used


def test_banks_skip_cash_flow_and_use_book_value():
    bank = build(sector="Financial Services", drop=("EBITDA", "EBIT", "Capital Expenditure"))
    assert bank.missing == ()
    estimates = {e.method: e for e in fund.estimate_values(bank, [bank], **SETTINGS)}
    assert not estimates[fund.CASH_FLOW].used and "banks" in estimates[fund.CASH_FLOW].reason
    assert estimates["Peers' P/B"].value == pytest.approx(100) and "Peers' EV/EBITDA" not in estimates


def test_missing_line_is_reported_never_zero_and_can_be_typed_in():
    c = build(drop=("Capital Expenditure",))
    assert c.missing == ("capex",) and math.isnan(c.latest["fcff"])
    assert not fund.cash_flow_estimate(c, **SETTINGS).used
    fixed = fund.with_corrections(c, {"capex": 70})
    assert fixed.missing == () and fixed.latest["fcff"] == pytest.approx(157.5)
    assert math.isnan(c.latest["capex"])                      # the original is untouched


def test_loss_and_negative_cash_flow_give_reasons_not_numbers():
    c = build(**{"Net Income Common Stockholders": [-20, 10, 10], "Capital Expenditure": [-900, -900, -900]})
    estimates = fund.estimate_values(c, [build()], **SETTINGS)
    by = {e.method: e for e in estimates}
    assert not by[fund.CASH_FLOW].used and "below zero" in by[fund.CASH_FLOW].reason
    assert not by["Peers' P/E"].used and not by[fund.DIVIDENDS].used
    assert math.isnan(c.multiples()["P/E"]) and math.isnan(c.payout)


def test_impossible_growth_is_reported_per_method():
    estimates = fund.estimate_values(build(), [build()], growth=0.05, years=5, long_run_growth=0.12, cost_of_equity=0.12)
    assert [e.used for e in estimates] == [False, False, True, True, True]
    assert "must exceed" in estimates[1].reason


def test_implied_growth_round_trip():
    c = build()
    value = fund.cash_flow_estimate(c, **SETTINGS).value
    # WACC depends on market value, so solve at the fair price and check the price is recovered
    at_price = build(price=value)
    g = fund.implied_growth(at_price, years=5, long_run_growth=0.04, cost_of_equity=0.12)
    again = fund.cash_flow_estimate(at_price, **{**SETTINGS, "growth": g}).value
    assert again == pytest.approx(value, rel=1e-6)


def test_suggested_growth_is_bounded():
    assert fund.suggested_growth(build(**{"Total Revenue": [4000, 2000, 1000]})) == 0.15
    assert fund.suggested_growth(build(**{"Total Revenue": [500, 800, 1000]})) == 0.0


@pytest.mark.parametrize("values,price,expected", [([10, 20], 5, "cheap"), ([10, 20], 25, "expensive"),
                                                   ([10, 20], 15, "mixed"), ([], 15, "unknown")])
def test_verdict(values, price, expected):
    assert fund.verdict(values, price) == expected


def test_bad_downloads_raise_data_errors():
    raw = raw_company()
    empty = fund.RawFundamentals(**{**raw.__dict__, "income": pd.DataFrame()})
    with pytest.raises(DataError, match="No annual accounts"):
        fund.fetch_fundamentals("^NSEI", downloader=lambda t: empty)
    with pytest.raises(DataError, match="No current share price"):
        fund.build_fundamentals("X", fund.RawFundamentals(**{**raw.__dict__, "price": None}))

    def offline(ticker):
        raise ConnectionError("offline")
    with pytest.raises(DataError, match="offline"):
        fund.fetch_fundamentals("TCS.NS", downloader=offline)


def test_corrections_are_validated():
    with pytest.raises(EstimationError):
        fund.with_corrections(build(), {}, shares=0)
    with pytest.raises(EstimationError):
        fund.with_corrections(build(), {"nonsense": 1})
    assert np.isclose(fund.with_corrections(build(), {}, dividend_per_share=9).payout, 1)


def test_find_symbol_prefers_indian_listings():
    quotes = [{"symbol": "TTST", "quoteType": "EQUITY"}, {"symbol": "TATASTEEL.BO", "quoteType": "EQUITY"},
              {"symbol": "0P00.NS", "quoteType": "MUTUALFUND"}, {"symbol": "TATASTEEL.NS", "quoteType": "EQUITY"}]
    assert fund.find_symbol("tata steel", search=lambda t: quotes) == "TATASTEEL.NS"
    assert fund.find_symbol("tcs.bo") == "TCS.BO"
    assert fund.find_symbol("itc", known={"ITC.NS": "ITC"}) == "ITC.NS"
    with pytest.raises(DataError, match="No listed company"):
        fund.find_symbol("zzz", search=lambda t: [])


def test_statement_currency_from_the_accounts_feed():
    point = {"asOfDate": "2026-03-31", "currencyCode": "USD", "reportedValue": {"raw": 1}}
    feed = {"timeseries": {"result": [{"meta": {}, "timestamp": [1], "annualNetIncome": [point]}, {"meta": {}}]}}
    assert fund.statement_currency(feed) == "USD"
    assert fund.statement_currency({"timeseries": {"result": [{"meta": {}}]}}) is None


def test_operating_revenue_and_normalized_ebitda_are_accepted():
    raw = raw_company()
    renamed = raw.income.rename(index={"Total Revenue": "Operating Revenue", "EBITDA": "Normalized EBITDA"})
    c = fund.build_fundamentals("T.NS", fund.RawFundamentals(**{**raw.__dict__, "income": renamed}))
    assert c.missing == () and c.latest["revenue"] == 1210 and c.latest["ebitda"] == 300
