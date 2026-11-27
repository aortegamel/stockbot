import { fetchCandles } from "../lib/market-data";
import type { FuturesSeries } from "../lib/futures";
import {
  contractOf,
  contractsBySector,
  defaultContract,
  dollars,
  FUTURES_SECTORS,
  futuresStats,
  productOf,
} from "../lib/futures";
import { useLoad, type Load } from "./home-panels";
import TradingChart, { chartSettings, EMBED_INTERVAL, INTERVALS } from "./trading-chart";

const num = (value: number | null | undefined, digits = 2) =>
  value === null || value === undefined ? "—" : value.toLocaleString("en-US", { maximumFractionDigits: digits });

export function FuturesControls({ params, onChange }: {
  params?: Record<string, unknown>;
  onChange: (next: Record<string, unknown>) => void;
}) {
  const selected = typeof params?.contract === "string" && contractOf(params.contract) ? params.contract : defaultContract();
  return (
    <>
      <select
        aria-label="Futures contract"
        value={selected}
        onChange={(event) => onChange({ ...(params ?? {}), contract: event.target.value })}
        className="ws-tool"
        style={{ maxWidth: 240 }}
      >
        {FUTURES_SECTORS.map((sector) => (
          <optgroup key={sector} label={sector}>
            {contractsBySector(sector).map((row) => (
              <option key={row.symbol} value={row.symbol}>{productOf(row).name} · {row.month}</option>
            ))}
          </optgroup>
        ))}
      </select>
      <select
        aria-label="Futures interval"
        value={chartSettings(params).interval}
        onChange={(event) => onChange({ ...(params ?? {}), interval: event.target.value })}
        className="ws-tool"
      >
        {INTERVALS.map((interval) => <option key={interval} value={interval}>{interval}</option>)}
      </select>
    </>
  );
}

function StatsLine({ load, multiplier }: { load: Load<FuturesSeries>; multiplier: number | null }) {
  if (load.error) {
    return (
      <p role="alert" style={{ margin: 0, fontSize: "var(--fs-label)", color: "var(--down)" }}>
        Delayed data unavailable. <button type="button" className="pill" onClick={load.retry}>Retry</button>
      </p>
    );
  }
  if (!load.data) {
    return <span className="feed-muted" role="status" aria-label="Loading futures data" aria-busy="true">Loading delayed data…</span>;
  }
  if (load.data.error) {
    return <span className="feed-muted" style={{ fontSize: "var(--fs-label)" }}>Delayed data unavailable: {load.data.error}</span>;
  }
  const stats = futuresStats(load.data.daily, load.data.fiveMin);
  const dayPct = stats.dayPct !== null && Math.abs(stats.dayPct) < 0.005 ? 0 : stats.dayPct;
  const atr5mUsd = dollars(stats.atr5m, multiplier);
  const atrDayUsd = dollars(stats.atrDay, multiplier);
  return (
    <>
      <span><span className="feed-muted">Last </span><b className="num">{num(stats.last)}</b></span>
      <span className={`num ${dayPct === null ? "" : dayPct >= 0 ? "up" : "down"}`}>
        {dayPct === null ? "—" : `${dayPct > 0 ? "+" : ""}${dayPct.toFixed(2)}%`}
      </span>
      <span><span className="feed-muted">Prior H/L </span><span className="num">{num(stats.priorHigh)} / {num(stats.priorLow)}</span></span>
      <span>
        <span className="feed-muted">ATR 5m </span>
        <span className="num">{num(stats.atr5m)}{atr5mUsd === null ? "" : ` ($${atr5mUsd.toLocaleString("en-US", { maximumFractionDigits: 0 })})`}</span>
      </span>
      <span>
        <span className="feed-muted">ATR day </span>
        <span className="num">{num(stats.atrDay)}{atrDayUsd === null ? "" : ` ($${atrDayUsd.toLocaleString("en-US", { maximumFractionDigits: 0 })})`}</span>
      </span>
    </>
  );
}

export function FuturesPanel({ contract, params }: { contract: string; params?: Record<string, unknown> }) {
  const row = contractOf(contract) ?? contractOf(defaultContract());
  if (!row) return <p className="feed-muted">No futures catalog is available.</p>;
  const product = productOf(row);
  const proxy = product.yahoo;
  const load = useLoad(`${row.symbol}:${proxy ?? "none"}`, async (signal): Promise<FuturesSeries> => {
    if (!proxy) return { daily: [], fiveMin: [] };
    const [daily, fiveMin] = await Promise.all([
      fetchCandles(proxy, "1mo", "1d", signal, true),
      fetchCandles(proxy, "5d", "5m", signal, true).catch(() => undefined),
    ]);
    return { daily: daily.candles ?? [], fiveMin: fiveMin?.candles ?? [], error: daily.error ?? fiveMin?.error };
  });
  const interval = chartSettings(params).interval;
  const openUrl = `https://www.tradingview.com/chart/?symbol=${encodeURIComponent(row.symbol)}&interval=${EMBED_INTERVAL[interval]}`;
  return (
    <div style={{ display: "flex", flexDirection: "column", height: "100%", minHeight: 0 }}>
      <div style={{ display: "flex", alignItems: "baseline", gap: 10, flexWrap: "wrap", padding: "2px 8px 6px", fontSize: "var(--fs-label)" }}>
        <b>{product.name} · {row.month}</b>
        <StatsLine load={load} multiplier={product.multiplier} />
        <a className="pill" href={openUrl} target="_blank" rel="noreferrer">Open in TradingView</a>
      </div>
      <div style={{ fontSize: "var(--fs-label)", color: "var(--muted)", padding: "0 8px 6px" }}>
        {row.symbol} · max {row.max} · {product.multiplier === null ? "multiplier unavailable" : `$${product.multiplier.toLocaleString("en-US")}/pt`} ·
        {" "}Yahoo {proxy ?? "unavailable"} · delayed ~10 min · proxy series
      </div>
      <div style={{ flex: 1, minHeight: 0 }}>
        <TradingChart sym={row.symbol} params={params} />
      </div>
    </div>
  );
}
