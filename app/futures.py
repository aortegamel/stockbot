"""Futures catalog: the CME Group competition contracts and their data proxies.

The catalog is static data in ``futures_catalog.json``. It maps each exact
TradingView contract symbol to a product. Each product names its Yahoo
front-month proxy and its continuous TradingView symbol. The module never
fetches data; providers and the UI read the catalog for symbol routing.

Contract symbols use the TradingView form ``EXCHANGE:SYMBOL``. Yahoo proxies
use the continuous form ``ROOT=F``. A ticker can be either form.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import TypedDict

_CATALOG_PATH = Path(__file__).with_name("futures_catalog.json")
_CONTRACT_RE = re.compile(r"^[A-Z][A-Z_]{0,15}:[A-Z0-9!]{1,20}$")
_YAHOO_RE = re.compile(r"^[A-Z0-9][A-Z0-9.\-]{0,15}=F$")


class FuturesProduct(TypedDict):
    name: str
    sector: str
    yahoo: str | None
    tv: str | None
    multiplier: float | None
    tick: float | None


class FuturesContract(TypedDict):
    symbol: str
    product: str
    month: str
    max: float


class FuturesCatalog(TypedDict):
    products: dict[str, FuturesProduct]
    contracts: list[FuturesContract]


def _bad(where: str, detail: str) -> ValueError:
    return ValueError(f"futures catalog {where}: {detail}")


def _positive_float(value: object, where: str) -> float | None:
    """A positive finite number, or None when absent; raises on any other shape."""
    if value is None:
        return None
    if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
        raise _bad(where, "must be a positive number or null")
    return float(value)


def _validate_product(key: object, raw: object) -> FuturesProduct:
    """Validate one product row and return its normalized mapping."""
    if not isinstance(key, str) or not key:
        raise _bad("products", "keys must be non-empty strings")
    if not isinstance(raw, dict):
        raise _bad(f"products.{key}", "must be an object")
    name, sector = raw.get("name"), raw.get("sector")
    if not isinstance(name, str) or not name.strip():
        raise _bad(f"products.{key}.name", "must be a non-empty string")
    if not isinstance(sector, str) or not sector.strip():
        raise _bad(f"products.{key}.sector", "must be a non-empty string")
    yahoo, tv = raw.get("yahoo"), raw.get("tv")
    if yahoo is not None and (not isinstance(yahoo, str) or not _YAHOO_RE.fullmatch(yahoo)):
        raise _bad(f"products.{key}.yahoo", "must be a continuous Yahoo futures symbol or null")
    if tv is not None and (not isinstance(tv, str) or not _CONTRACT_RE.fullmatch(tv)):
        raise _bad(f"products.{key}.tv", "must be a TradingView symbol or null")
    return {
        "name": name,
        "sector": sector,
        "yahoo": yahoo,
        "tv": tv,
        "multiplier": _positive_float(raw.get("multiplier"), f"products.{key}.multiplier"),
        "tick": _positive_float(raw.get("tick"), f"products.{key}.tick"),
    }


def _validate_contract(index: int, raw: object, products: dict[object, object], seen: set[str]) -> FuturesContract:
    """Validate one contract row and its product link."""
    if not isinstance(raw, dict):
        raise _bad(f"contracts[{index}]", "must be an object")
    symbol = raw.get("symbol")
    if not isinstance(symbol, str) or not _CONTRACT_RE.fullmatch(symbol):
        raise _bad(f"contracts[{index}].symbol", "must be an EXCHANGE:SYMBOL string")
    if symbol in seen:
        raise _bad(f"contracts[{index}].symbol", f"duplicate {symbol}")
    seen.add(symbol)
    product = raw.get("product")
    if not isinstance(product, str) or product not in products:
        raise _bad(f"contracts[{index}].product", f"unknown product {product!r}")
    month = raw.get("month")
    if not isinstance(month, str) or not month.strip():
        raise _bad(f"contracts[{index}].month", "must be a non-empty string")
    max_pos = _positive_float(raw.get("max"), f"contracts[{index}].max")
    if max_pos is None:
        raise _bad(f"contracts[{index}].max", "must be a positive number")
    return {"symbol": symbol, "product": product, "month": month, "max": max_pos}


def _validate(catalog: object) -> FuturesCatalog:
    if not isinstance(catalog, dict):
        raise _bad("<root>", "must be an object")
    products = catalog.get("products")
    contracts = catalog.get("contracts")
    if not isinstance(products, dict) or not products:
        raise _bad("products", "must be a non-empty object")
    if not isinstance(contracts, list) or not contracts:
        raise _bad("contracts", "must be a non-empty list")
    products_out = {str(key): _validate_product(key, raw) for key, raw in products.items()}
    seen: set[str] = set()
    contracts_out = [_validate_contract(i, raw, products, seen) for i, raw in enumerate(contracts)]
    return {"products": products_out, "contracts": contracts_out}


@lru_cache(maxsize=1)
def catalog() -> FuturesCatalog:
    """Parsed and validated catalog. A malformed file fails at first use."""
    raw: object = json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))
    return _validate(raw)


@lru_cache(maxsize=1)
def _products() -> dict[str, FuturesProduct]:
    return catalog()["products"]


@lru_cache(maxsize=1)
def _contracts() -> list[FuturesContract]:
    return catalog()["contracts"]


@lru_cache(maxsize=1)
def _contract_by_symbol() -> dict[str, FuturesContract]:
    return {row["symbol"]: row for row in _contracts()}


@lru_cache(maxsize=1)
def _product_by_yahoo() -> dict[str, str]:
    out: dict[str, str] = {}
    for key, product in _products().items():
        yahoo = product["yahoo"]
        if yahoo is not None:
            out[yahoo] = key
    return out


def contract_symbols() -> frozenset[str]:
    """Every exact contract symbol accepted by the futures widget."""
    return frozenset(_contract_by_symbol())


def default_contract() -> str:
    """First catalog contract is the default panel contract."""
    return _contracts()[0]["symbol"]


def is_futures_ticker(symbol: str) -> bool:
    """True for a known exact contract or a known Yahoo continuous proxy."""
    text = symbol.strip().upper()
    return text in _contract_by_symbol() or text in _product_by_yahoo()


def futures_yahoo(symbol: str) -> str | None:
    """Yahoo continuous proxy for an exact contract, itself for a known proxy."""
    text = symbol.strip().upper()
    row = _contract_by_symbol().get(text)
    if row is not None:
        return _products()[row["product"]]["yahoo"]
    return text if text in _product_by_yahoo() else None


def first_contract_for_yahoo(symbol: str) -> str | None:
    """First catalog contract whose product uses this Yahoo proxy."""
    text = symbol.strip().upper()
    product = _product_by_yahoo().get(text)
    if product is None:
        return None
    for row in _contracts():
        if row["product"] == product:
            return row["symbol"]
    return None
