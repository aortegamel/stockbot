import { dom } from "../test-dom";
import { afterEach, describe, expect, test } from "bun:test";
import { act } from "react";
import type { ReactNode } from "react";
import type { Root } from "react-dom/client";
import { FuturesControls, FuturesPanel } from "./futures";

// React DOM reads browser globals at import time; the test must install those globals first.
const { createRoot } = await import("react-dom/client");
const realFetch = globalThis.fetch;
let mounted: Root | null = null;
const root = () => dom.window.document.getElementById("root")!;
const text = () => root().textContent ?? "";

afterEach(async () => {
  await act(async () => mounted?.unmount());
  mounted = null;
  globalThis.fetch = realFetch;
});

async function render(node: ReactNode) {
  mounted ??= createRoot(root());
  await act(async () => mounted!.render(node));
  for (let i = 0; i < 16; i++) await act(async () => { await Promise.resolve(); });
}
function find<T extends Element>(selector: string): T {
  const el = root().querySelector<T>(selector);
  if (!el) throw new Error(`missing ${selector}`);
  return el;
}
async function change(select: HTMLSelectElement, value: string) {
  await act(async () => {
    select.value = value;
    select.dispatchEvent(new dom.window.Event("change", { bubbles: true }));
  });
}

const daily = Array.from({ length: 20 }, (_, i) => ({
  t: 1_700_000_000 + i * 86_400, open: 100 + i, high: 101 + i, low: 99 + i, close: 100 + i, vol: 10,
}));
const fiveMin = Array.from({ length: 20 }, (_, i) => ({
  t: 1_700_000_000 + i * 300, open: 100, high: 101, low: 99, close: 100 + i / 100, vol: 1,
}));

function serve() {
  const urls: string[] = [];
  globalThis.fetch = (async (input: RequestInfo | URL) => {
    const url = String(input);
    urls.push(url);
    if (!url.includes("/api/candles")) throw new Error(`unexpected ${url}`);
    return Response.json({ candles: url.includes("interval=1d") ? daily : fiveMin });
  }) as typeof fetch;
  return urls;
}

describe("FuturesPanel", () => {
  test("renders the contract notice, delayed stats, limit, and open link", async () => {
    const urls = serve();
    await render(<FuturesPanel contract="CME_MINI:MESZ2026" params={{ contract: "CME_MINI:MESZ2026", interval: "15m" }} />);
    expect(urls.every((url) => url.includes("refresh=1"))).toBe(true);
    expect(root().querySelector("iframe")).toBeNull();
    expect(text()).toContain("CME futures");
    expect(text()).toContain("Micro E-mini S&P 500 · Dec 2026");
    expect(text()).toContain("Last");
    expect(text()).toContain("119");
    expect(text()).toContain("MES=F");
    expect(text()).toContain("max 1");
    const open = find<HTMLAnchorElement>('a[href*="tradingview.com/chart"]');
    expect(open.href).toContain("symbol=CME_MINI%3AMESZ2026");
    expect(open.href).toContain("interval=15");
  });

  test("falls back to the first catalog contract for a missing selection", async () => {
    serve();
    await render(<FuturesPanel contract="" />);
    expect(root().querySelector("iframe")).toBeNull();
    expect(text()).toContain("Micro E-mini S&P 500 · Dec 2026");
    expect(find<HTMLAnchorElement>('a[href*="tradingview.com/chart"]').href).toContain("symbol=CME_MINI%3AMESZ2026");
  });
});

describe("FuturesControls", () => {
  test("changes contract and interval while preserving the other setting", async () => {
    const changes: Record<string, unknown>[] = [];
    await render(
      <FuturesControls
        params={{ contract: "CME_MINI:MESZ2026", interval: "5m" }}
        onChange={(next) => changes.push(next)}
      />,
    );
    await change(find<HTMLSelectElement>('select[aria-label="Futures contract"]'), "CME_MINI:MNQZ2026");
    expect(changes.at(-1)).toEqual({ contract: "CME_MINI:MNQZ2026", interval: "5m" });
    await change(find<HTMLSelectElement>('select[aria-label="Futures interval"]'), "1h");
    expect(changes.at(-1)).toEqual({ contract: "CME_MINI:MESZ2026", interval: "1h" });
  });
});
