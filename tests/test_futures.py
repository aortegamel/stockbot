"""Futures catalog, ticker channel, and watchlist fan-out contracts."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app import futures
from app.futures import _validate
from app.research import kernel_worker as kw
from app.research import tool_runner
from app.research.models import validate_ticker

_PRODUCT = {
    "name": "Micro S&P",
    "sector": "Equity index",
    "yahoo": "MES=F",
    "tv": "CME_MINI:MES1!",
    "multiplier": 5.0,
    "tick": 0.25,
}
_CONTRACT = {"symbol": "CME_MINI:MESZ2026", "product": "MES", "month": "Dec 2026", "max": 1.0}


@pytest.mark.parametrize(
    "catalog",
    [
        None,
        [],
        {},
        {"products": {}, "contracts": [_CONTRACT]},
        {"products": {"MES": _PRODUCT}, "contracts": []},
        {"products": {"": _PRODUCT}, "contracts": [_CONTRACT]},
        {"products": {"MES": 1}, "contracts": [_CONTRACT]},
        {"products": {"MES": {**_PRODUCT, "name": " "}}, "contracts": [_CONTRACT]},
        {"products": {"MES": {**_PRODUCT, "sector": ""}}, "contracts": [_CONTRACT]},
        {"products": {"MES": {**_PRODUCT, "yahoo": "BAD"}}, "contracts": [_CONTRACT]},
        {"products": {"MES": {**_PRODUCT, "tv": "BAD"}}, "contracts": [_CONTRACT]},
        {"products": {"MES": {**_PRODUCT, "multiplier": 0}}, "contracts": [_CONTRACT]},
        {"products": {"MES": {**_PRODUCT, "tick": -1}}, "contracts": [_CONTRACT]},
        {"products": {"MES": _PRODUCT}, "contracts": [1]},
        {"products": {"MES": _PRODUCT}, "contracts": [{**_CONTRACT, "symbol": "bad"}]},
        {"products": {"MES": _PRODUCT}, "contracts": [_CONTRACT, _CONTRACT]},
        {"products": {"MES": _PRODUCT}, "contracts": [{**_CONTRACT, "product": "NOPE"}]},
        {"products": {"MES": _PRODUCT}, "contracts": [{**_CONTRACT, "month": ""}]},
        {"products": {"MES": _PRODUCT}, "contracts": [{**_CONTRACT, "max": 0}]},
    ],
)
def test_catalog_validation_rejects_bad_shapes(catalog: object) -> None:
    with pytest.raises(ValueError, match="futures catalog"):
        _validate(catalog)


def test_catalog_validation_accepts_the_shipped_file() -> None:
    validated = _validate({"products": {"MES": _PRODUCT}, "contracts": [_CONTRACT]})
    assert validated["contracts"][0]["symbol"] == "CME_MINI:MESZ2026"


def test_catalog_covers_the_competition_instruments() -> None:
    assert len(futures.contract_symbols()) == 108
    assert futures.default_contract() == "CME_MINI:MESZ2026"
    assert futures.futures_yahoo("CME_MINI:MESZ2026") == "MES=F"
    assert futures.futures_yahoo("MES=F") == "MES=F"
    assert futures.is_futures_ticker("CME:XAMD0Z2026")
    assert futures.is_futures_ticker("XAMD0=F")
    assert futures.is_futures_ticker("^TNX") is False
    assert futures.is_futures_ticker("NVDA") is False


@pytest.mark.parametrize(
    "contract, limit",
    [
        ("CME_MINI:MESZ2026", 1.0),
        ("CME_MINI:MNQZ2026", 1.0),
        ("NYMEX:MCLF2027", 2.0),
        ("CME:METX2026", 70.0),
        ("CME:XNVDAZ2026", 8.0),
        ("CBOT_MINI:MZCH2027", 7.0),
    ],
)
def test_catalog_keeps_the_rules_position_limits(contract: str, limit: float) -> None:
    row = next(row for row in futures.catalog()["contracts"] if row["symbol"] == contract)
    assert row["max"] == limit


def test_first_contract_for_a_proxy_is_the_front_month() -> None:
    assert futures.first_contract_for_yahoo("MES=F") == "CME_MINI:MESZ2026"
    assert futures.first_contract_for_yahoo("ES=F") == "CME_MINI:NESZ2026"
    assert futures.first_contract_for_yahoo("NOPE=F") is None


def test_ticker_channel_accepts_futures_and_keeps_equity_rules() -> None:
    assert validate_ticker(" mes=f ") == "MES=F"
    assert validate_ticker("cme_mini:mesz2026") == "CME_MINI:MESZ2026"
    assert validate_ticker("6e=f") == "6E=F"
    assert validate_ticker("nvda") == "NVDA"
    for bad in ("BRK/B", "^TNX", "ABCDEFGHIJK", "MES=", "CME_MINI:", "A B"):
        with pytest.raises(ValueError):
            validate_ticker(bad)


@given(st.text(alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-=:_! /", max_size=30))
@settings(max_examples=100, derandomize=True)
def test_validate_ticker_is_idempotent(text: str) -> None:
    try:
        first = validate_ticker(text)
    except ValueError:
        return
    if first is not None:
        assert validate_ticker(first) == first


def test_watchlist_fan_out_skips_futures(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, str]] = []

    async def invoke(tool: str, args: Mapping[str, object], *_: object) -> tuple[dict[str, object], object]:
        seen.append((tool, str(args.get("identifier") or args.get("ticker") or "")))
        return {}, None

    monkeypatch.setattr(tool_runner, "_invoke_tool", invoke)
    rows = asyncio.run(kw._watchlist_fetch(["NVDA", "MES=F", "CME_MINI:MESZ2026"], 5.0))
    assert len(rows) == len(kw._WATCHLIST_SOURCES)
    assert all(row["symbol"] == "NVDA" for row in rows)
    assert all(symbol == "NVDA" for _, symbol in seen)
