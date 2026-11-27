import { describe, expect, test } from "bun:test";

import {
  atr,
  contractForTicker,
  dollars,
  FUTURES_CONTRACTS,
  futuresStats,
  futuresYahoo,
  isFuturesTicker,
  tradingViewSymbol,
} from "./futures";

const bar = (t: number, open: number, high: number, low: number, close: number) => ({ t, open, high, low, close, vol: 1 });

describe("futures catalog", () => {
  test("holds every competition contract with a data proxy", () => {
    expect(FUTURES_CONTRACTS).toHaveLength(108);
    expect(FUTURES_CONTRACTS[0]?.symbol).toBe("CME_MINI:MESZ2026");
    for (const row of FUTURES_CONTRACTS) {
      expect(row.symbol).toMatch(/^[A-Z][A-Z_]*:[A-Z0-9!]+$/);
      expect(row.max).toBeGreaterThan(0);
    }
  });

  test("separates exact contracts, Yahoo proxies, and equities", () => {
    expect(isFuturesTicker("MES=F")).toBe(true);
    expect(isFuturesTicker("CME_MINI:MESZ2026")).toBe(true);
    expect(isFuturesTicker("CME:XAMD0Z2026")).toBe(true);
    expect(isFuturesTicker("CME_MINI:ES1!")).toBe(true);
    expect(isFuturesTicker("NASDAQ:NVDA")).toBe(false);
    expect(isFuturesTicker("NVDA")).toBe(false);
    expect(futuresYahoo("CME_MINI:MESZ2026")).toBe("MES=F");
    expect(futuresYahoo("MES=F")).toBe("MES=F");
    expect(futuresYahoo("NVDA")).toBeNull();
  });

  test("maps a Yahoo proxy to the product chart and an exact contract to itself", () => {
    expect(tradingViewSymbol("MES=F")).toBe("CME_MINI:MES1!");
    expect(tradingViewSymbol("CME_MINI:MESZ2026")).toBe("CME_MINI:MESZ2026");
    expect(tradingViewSymbol("NVDA")).toBe("NVDA");
    expect(contractForTicker("MES=F")?.symbol).toBe("CME_MINI:MESZ2026");
    expect(contractForTicker("CME:XAMD0Z2026")?.month).toBe("Dec 2026");
    expect(contractForTicker("NVDA")).toBeUndefined();
  });
});

describe("futures stats", () => {
  test("averages true ranges over the requested window", () => {
    const candles = [bar(1, 9, 10, 8, 9), bar(2, 9, 12, 9, 11), bar(3, 11, 13, 11, 12)];
    expect(atr(candles, 2)).toBe(2.5);
    expect(atr(candles, 3)).toBeNull();
    expect(atr([], 14)).toBeNull();
  });

  test("uses the second-to-last daily bar as the prior session", () => {
    const daily = [bar(1, 9, 10, 8, 9), bar(2, 11, 13, 10, 12), bar(3, 12, 14, 11, 13)];
    const stats = futuresStats(daily, []);
    expect(stats.last).toBe(13);
    expect(stats.dayPct).toBeCloseTo((13 - 12) / 12 * 100, 10);
    expect(stats.priorHigh).toBe(13);
    expect(stats.priorLow).toBe(10);
    expect(stats.asOf).toBe(new Date(3 * 1000).toISOString());
    expect(futuresStats([], []).last).toBeNull();
  });

  test("converts points to dollars only when the multiplier is known", () => {
    expect(dollars(4, 5)).toBe(20);
    expect(dollars(null, 5)).toBeNull();
    expect(dollars(4, null)).toBeNull();
  });
});
