import catalog from "../../app/futures_catalog.json";

type Product = {
  name: string;
  sector: string;
  yahoo: string | null;
  tv: string | null;
  multiplier: number | null;
  tick: number | null;
};
type Contract = { symbol: string; product: string; month: string; max: number };
type Catalog = { products: Record<string, Product>; contracts: Contract[] };

const parsed: Catalog = catalog;
const BY_SYMBOL = new Map(parsed.contracts.map((row) => [row.symbol, row]));
const BY_YAHOO = new Map<string, string>();
for (const [key, product] of Object.entries(parsed.products)) {
  if (product.yahoo !== null) BY_YAHOO.set(product.yahoo, key);
}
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

function isCmeSymbol(text: string): boolean {
  const colon = text.indexOf(":");
  return colon > 0 && CME_EXCHANGES[text.slice(0, colon)] === true;
}

// A futures ticker gets its own context. The equity prompt must not invite
// SEC, FINRA, analyst, or fundamentals calls that cannot apply to futures.
export function futuresContext(symbol: string): string | null {
  const text = symbol.trim().toUpperCase();
  const contract = BY_SYMBOL.get(text);
  const productKey = contract?.product ?? BY_YAHOO.get(text);
  const product = productKey ? parsed.products[productKey] : undefined;
  if (!contract && !product && !isCmeSymbol(text)) return null;
  const label = product ? `${product.name}${contract ? ` (${contract.month})` : ""}` : "CME futures contract";
  return `\n\nCURRENT FUTURES CONTEXT\nThe current chart symbol is ${text}, ${label}. Do not use SEC filings, FINRA data, analyst estimates, or company fundamentals for this symbol. The Futures panel in the workspace shows the delayed price, prior session high/low, and ATR. Open TradingView for the real-time chart. For news, search by the product name, not the code alone. Never cite a different ticker such as MESO.`;
}
