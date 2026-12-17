// Hourly Solana bars strategy (bars-replay/v1), long-only, deterministic.
//
// Idea: start close to buy-and-hold so an early rally is not missed, then
// rotate into the strongest assets and step aside when the universe's
// median trend turns negative (the prize gate is beating buy-and-hold,
// so cash in a falling market is a position, not an absence of one).
//
//   - First tradable batch: buy every priced symbol at 12% of equity
//     (84% invested, 16% cash buffer).
//   - From bar 16, every 8 bars: score each symbol by its 16-bar
//     log-return divided by realised volatility over the same window
//     (a t-statistic-like momentum score). Hold the top 3 with a
//     positive score at up to 25% of equity each, but only while the
//     median score across the universe is positive; otherwise go to
//     cash entirely.
//   - Sells are sent first; buys follow on the next batch once the
//     proceeds are in cash (unless cash already covers them).
//   - Adjustments smaller than 0.5% of equity are skipped to save fees.
//   - A late safeguard makes one small trade if fewer than 12 orders
//     have been sent by bar 60, keeping the minimum-trades guardrail
//     comfortably met even in a flat market.
//
// No network, clock, or randomness: identical input, identical orders.

import { runBars, type BarsState, type OrderInput } from './vendor/makefun-bars.ts';

const LOOKBACK = 16;
const REBALANCE_EVERY = 8;
const TOP_N = 3;
const INITIAL_WEIGHT_BPS = 1200; // 12% per symbol on the first batch
const MAX_WEIGHT_BPS = 2500; // harness cap is also 2500; buys re-check weightRoom
const MIN_ADJUST_BPS = 50; // ignore target changes under 0.5% of equity
const MAX_SLIPPAGE_BPS = 10_000;

/** Latest close per symbol for every batch seen, oldest first. */
const closes = new Map<string, number[]>();
/** Target values (quote units) for buys deferred to the next batch. */
let pendingBuys: Map<string, bigint> | null = null;
let started = false;
let ordersSent = 0;
let safeguardDone = false;

function recordCloses(state: BarsState): void {
  for (const { symbol } of state.hello.symbols) {
    let list = closes.get(symbol);
    if (list === undefined) {
      list = [];
      closes.set(symbol, list);
    }
    const c = state.close(symbol);
    list.push(c === null ? Number.NaN : Number(c));
    // score() only reads the last LOOKBACK + 1 closes; keep memory bounded
    // on long replays without changing the window it sees.
    if (list.length > LOOKBACK + 1) list.splice(0, list.length - LOOKBACK - 1);
  }
}

/** Volatility-adjusted momentum over the last LOOKBACK bars, or null. */
function score(symbol: string): number | null {
  const list = closes.get(symbol);
  if (list === undefined || list.length < LOOKBACK + 1) return null;
  const window = list.slice(list.length - LOOKBACK - 1);
  if (window.some((x) => !Number.isFinite(x) || x <= 0)) return null;
  let mean = 0;
  const rets: number[] = [];
  for (let i = 1; i < window.length; i++) {
    const r = Math.log(window[i]! / window[i - 1]!);
    rets.push(r);
    mean += r;
  }
  mean /= rets.length;
  let variance = 0;
  for (const r of rets) variance += (r - mean) * (r - mean);
  const sd = Math.sqrt(variance / rets.length);
  if (sd === 0) return null;
  return Math.log(window[window.length - 1]! / window[0]!) / (sd * Math.sqrt(LOOKBACK));
}

function positionValue(state: BarsState, symbol: string): bigint {
  const p = state.positions.get(symbol);
  return p === undefined ? 0n : state.value(symbol, p.qty);
}

/** Buy orders moving each pending target toward its value, cash permitting. */
function buyOrders(state: BarsState, targets: Map<string, bigint>): OrderInput[] {
  const minNotional = BigInt(state.hello.fees.min_notional_quote_units);
  const minAdjust = (state.equity * BigInt(MIN_ADJUST_BPS)) / 10_000n;
  let cash = state.cash;
  const orders: OrderInput[] = [];
  for (const [symbol, target] of targets) {
    if (state.close(symbol) === null) continue;
    let want = target - positionValue(state, symbol);
    const room = state.weightRoom(symbol);
    if (want > room) want = room;
    if (want > cash) want = cash;
    if (want < minNotional || want < minAdjust) continue;
    cash -= want;
    orders.push({ side: 'buy', symbol, notional_quote_units: want, max_slippage_bps: MAX_SLIPPAGE_BPS });
  }
  return orders;
}

await runBars({
  onBatch(state, batch) {
    recordCloses(state);
    if (state.warmingUp) return [];
    const age = batch.seq - state.warmupBars;
    const symbols = state.hello.symbols.map((s) => s.symbol);

    // Deferred buys from the previous rebalance: sell proceeds are in.
    if (pendingBuys !== null) {
      const targets = pendingBuys;
      pendingBuys = null;
      const orders = buyOrders(state, targets);
      ordersSent += orders.length;
      return orders;
    }

    if (!started) {
      started = true;
      const priced = symbols.filter((s) => state.close(s) !== null);
      const slice = (state.equity * BigInt(INITIAL_WEIGHT_BPS)) / 10_000n;
      const targets = new Map(priced.map((s) => [s, slice]));
      const orders = buyOrders(state, targets);
      ordersSent += orders.length;
      return orders;
    }

    // Minimum-trades safeguard for a flat, signal-free window.
    if (!safeguardDone && age >= 60 && ordersSent < 12) {
      safeguardDone = true;
      const held = symbols.find((s) => state.positions.has(s));
      if (held !== undefined) {
        const p = state.positions.get(held)!;
        ordersSent += 1;
        return [{ side: 'sell', symbol: held, qty: p.qty / 10n + 1n, max_slippage_bps: MAX_SLIPPAGE_BPS }];
      }
      const priced = symbols.find((s) => state.close(s) !== null);
      if (priced !== undefined) {
        const targets = new Map([[priced, state.equity / 100n]]);
        const orders = buyOrders(state, targets);
        ordersSent += orders.length;
        return orders;
      }
      return [];
    }

    if (age < LOOKBACK || (age - LOOKBACK) % REBALANCE_EVERY !== 0) return [];

    const scored = symbols
      .map((symbol) => ({ symbol, value: score(symbol) }))
      .filter((x): x is { symbol: string; value: number } => x.value !== null)
      .sort((a, b) => b.value - a.value || (a.symbol < b.symbol ? -1 : 1));
    if (scored.length === 0) return [];

    const sortedValues = scored.map((x) => x.value).sort((a, b) => a - b);
    const median = sortedValues[Math.floor(sortedValues.length / 2)]!;
    const chosen = median > 0 ? scored.slice(0, TOP_N).filter((x) => x.value > 0).map((x) => x.symbol) : [];

    const weightBps = chosen.length === 0 ? 0 : Math.min(MAX_WEIGHT_BPS, Math.floor(10_000 / chosen.length));
    const chosenSet = new Set(chosen);
    const targets = new Map<string, bigint>(
      symbols.map((s) => [s, chosenSet.has(s) ? (state.equity * BigInt(weightBps)) / 10_000n : 0n]),
    );

    const minAdjust = (state.equity * BigInt(MIN_ADJUST_BPS)) / 10_000n;
    const sells: OrderInput[] = [];
    for (const symbol of symbols) {
      const p = state.positions.get(symbol);
      if (p === undefined) continue;
      const current = positionValue(state, symbol);
      const excess = current - (targets.get(symbol) ?? 0n);
      if (excess < minAdjust || current === 0n) continue;
      // Sell the excess fraction of the position, in basis points of qty.
      const sellBps = excess >= current ? 10_000n : (excess * 10_000n) / current;
      const qty = sellBps >= 10_000n ? p.qty : (p.qty * sellBps) / 10_000n;
      if (qty > 0n) sells.push({ side: 'sell', symbol, qty, max_slippage_bps: MAX_SLIPPAGE_BPS });
    }

    const buyTargets = new Map([...targets].filter(([, v]) => v > 0n));
    if (sells.length === 0) {
      const orders = buyOrders(state, buyTargets);
      ordersSent += orders.length;
      return orders;
    }
    pendingBuys = buyTargets;
    ordersSent += sells.length;
    return sells;
  },
});
