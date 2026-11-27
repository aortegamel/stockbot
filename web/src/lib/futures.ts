import rawCatalog from "../../../app/futures_catalog.json";
import type { Candle } from "./market-data";

// Static CME Group competition catalog. Values are validated by app/futures.py;
// the web build reads the same file so contract, proxy, and chart symbols agree.
export type FuturesProduct = {
  name: string;
  sector: string;
  yahoo: string | null;
  tv: string | null;
  multiplier: number | null;
  tick: number | null;
};
export type FuturesContract = { symbol: string; product: string; month: string; max: number };

type Catalog = { products: Record<string, FuturesProduct>; contracts: FuturesContract[] };

const catalog: Catalog = rawCatalog;
export const FUTURES_CONTRACTS: readonly FuturesContract[] = catalog.contracts;
const PRODUCTS = catalog.products;
const BY_SYMBOL = new Map(FUTURES_CONTRACTS.map((row) => [row.symbol, row]));
const BY_YAHOO = new Map<string, string>();
for (const [key, product] of Object.entries(PRODUCTS)) {
  if (product.yahoo !== null) BY_YAHOO.set(product.yahoo, key);
}
const SECTOR_ORDER = ["Equity index", "Metals", "Energy", "Crypto", "FX", "Rates", "Agriculture", "Single stock"];
// Every CME Group exchange prefix is a futures market. This catches continuous
// symbols such as CME_MINI:ES1! that are not exact catalog contracts.
const CME_EXCHANGES: Record<string, true> = {
  CME: true,
  CME_MINI: true,
  CBOT: true,
  CBOT_MINI: true,
  COMEX: true,
  COMEX_MINI: true,
  NYMEX: true,
  NYMEX_MINI: true,
};
export const FUTURES_SECTORS: readonly string[] = SECTOR_ORDER.filter((sector) =>
  FUTURES_CONTRACTS.some((row) => productOf(row).sector === sector),
);

export function productOf(contract: FuturesContract): FuturesProduct {
  return PRODUCTS[contract.product] ?? {
    name: contract.product,
    sector: "Other",
    yahoo: null,
    tv: contract.symbol,
    multiplier: null,
    tick: null,
  };
}

export function contractOf(symbol: string): FuturesContract | undefined {
  return BY_SYMBOL.get(symbol.trim().toUpperCase());
}

export function defaultContract(): string {
  return FUTURES_CONTRACTS[0]?.symbol ?? "";
}

export function contractsBySector(sector: string): FuturesContract[] {
  return FUTURES_CONTRACTS.filter((row) => productOf(row).sector === sector);
}

export function isFuturesTicker(symbol: string): boolean {
  const text = symbol.trim().toUpperCase();
  if (BY_SYMBOL.has(text) || BY_YAHOO.has(text)) return true;
  const colon = text.indexOf(":");
  return colon > 0 && CME_EXCHANGES[text.slice(0, colon)] === true;
}

// A Yahoo proxy maps to the product's continuous TradingView symbol. An exact
// contract maps to itself. Every other ticker is returned unchanged.
export function tradingViewSymbol(symbol: string): string {
  const text = symbol.trim().toUpperCase();
  const contract = BY_SYMBOL.get(text);
  if (contract) return contract.symbol;
  const productKey = BY_YAHOO.get(text);
  if (productKey) return PRODUCTS[productKey]?.tv ?? text;
  return text;
}

export function futuresYahoo(symbol: string): string | null {
  const text = symbol.trim().toUpperCase();
  const contract = BY_SYMBOL.get(text);
  if (contract) return productOf(contract).yahoo;
  return BY_YAHOO.has(text) ? text : null;
}

export function contractForTicker(symbol: string): FuturesContract | undefined {
  const text = symbol.trim().toUpperCase();
  const exact = BY_SYMBOL.get(text);
  if (exact) return exact;
  const productKey = BY_YAHOO.get(text);
  return productKey ? FUTURES_CONTRACTS.find((row) => row.product === productKey) : undefined;
}

// True range average over the last `period` bars; null until enough bars exist.
export function atr(candles: Candle[], period: number): number | null {
  if (period < 1 || candles.length <= period) return null;
  const ranges: number[] = [];
  for (let i = 1; i < candles.length; i++) {
    const bar = candles[i];
    const prior = candles[i - 1];
    ranges.push(Math.max(bar.high - bar.low, Math.abs(bar.high - prior.close), Math.abs(bar.low - prior.close)));
  }
  const tail = ranges.slice(-period);
  return tail.reduce((sum, value) => sum + value, 0) / tail.length;
}

export type FuturesStats = {
  last: number | null;
  dayPct: number | null;
  priorHigh: number | null;
  priorLow: number | null;
  atrDay: number | null;
  atr5m: number | null;
  asOf: string | null;
};

export type FuturesSeries = { daily: Candle[]; fiveMin: Candle[]; error?: string };

// Daily bars: last completed session is the second-to-last row, because Yahoo
// includes the current partial session as the last row when the market is open.
export function futuresStats(daily: Candle[], fiveMin: Candle[]): FuturesStats {
  const last = daily.at(-1);
  const prior = daily.at(-2);
  return {
    last: last?.close ?? null,
    dayPct: last && prior && prior.close !== 0 ? ((last.close - prior.close) / prior.close) * 100 : null,
    priorHigh: prior?.high ?? null,
    priorLow: prior?.low ?? null,
    atrDay: atr(daily, 14),
    atr5m: atr(fiveMin, 14),
    asOf: last ? new Date(last.t * 1000).toISOString() : null,
  };
}

export function dollars(points: number | null, multiplier: number | null): number | null {
  return points === null || multiplier === null ? null : points * multiplier;
}
