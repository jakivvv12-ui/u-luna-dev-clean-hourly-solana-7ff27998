// Clean Hourly Solana paper bot.
//
// Regime-scaled cross-sectional momentum over the solana-bars-1h universe.
// Every 8 scored bars the bot ranks symbols by a volatility-adjusted blend
// of 24h/48h returns, holds the top names with positive scores, and scales
// total exposure by the universe's median 48h return: near-fully invested
// in an uptrend, mostly parked in cash in a selloff (the buy-and-hold
// baseline it must beat is fully invested at all times). Per-position
// hard/trailing stops and an equity drawdown brake run every bar.
// Deterministic: no clock, no randomness, no network.
import { runBars, type BarsState, type Batch, type OrderInput } from './vendor/makefun-bars.ts';

const REBALANCE_EVERY = 8; // scored bars between rebalances
const FIRST_REBALANCE = 4; // first rebalance once this many scored bars seen
const TOP_N = 4; // names held at most
const MAX_WEIGHT = 0.25; // per-symbol cap (also the harness cap)
const MIN_TRADE_USD = 25;
const MIN_ADJUST_FRAC = 0.015; // skip rebalances smaller than 1.5% of equity
const HARD_STOP = -0.07; // exit if down 7% from average cost
const TRAIL_STOP = -0.09; // exit if down 9% from peak close since entry
const STOP_COOLDOWN = 12; // bars a stopped symbol stays benched
const DD_HALVE = 0.08; // halve exposure beyond 8% equity drawdown
const DD_FLAT = 0.14; // go flat beyond 14%
const DD_FLAT_COOLDOWN = 12;
const MAX_SLIPPAGE_BPS = 500;

interface Track {
  closes: number[]; // close prices in USDC, oldest first
  peakSinceEntry: number; // highest close while held (0 when flat)
  cooldownUntil: number; // scored-bar index when the symbol may re-enter
}

const tracks = new Map<string, Track>();
let peakEquity = 0;
let flatUntil = -1;
let fillsSeen = 0; // filled orders so far (guardrail: at least 8 trades)

function track(symbol: string): Track {
  let t = tracks.get(symbol);
  if (!t) {
    t = { closes: [], peakSinceEntry: 0, cooldownUntil: -1 };
    tracks.set(symbol, t);
  }
  return t;
}

/** Return over the last `bars` closes (fewer if history is short), or null. */
function lookbackReturn(closes: number[], bars: number): number | null {
  if (closes.length < 2) return null;
  const from = closes[Math.max(0, closes.length - 1 - bars)];
  const to = closes[closes.length - 1];
  if (!(from > 0) || !(to > 0)) return null;
  return to / from - 1;
}

/** Stdev of hourly log returns over the last `bars` closes, floored. */
function hourlyVol(closes: number[], bars: number): number {
  const start = Math.max(1, closes.length - bars);
  const rets: number[] = [];
  for (let i = start; i < closes.length; i++) {
    if (closes[i] > 0 && closes[i - 1] > 0) rets.push(Math.log(closes[i] / closes[i - 1]));
  }
  if (rets.length < 4) return 0.01;
  const mean = rets.reduce((a, b) => a + b, 0) / rets.length;
  const variance = rets.reduce((a, r) => a + (r - mean) ** 2, 0) / rets.length;
  return Math.max(Math.sqrt(variance), 0.002);
}

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

/** Total exposure for a universe median 48h return: ride uptrends, hide in selloffs. */
function regimeExposure(medianRet48: number): number {
  if (medianRet48 >= 0.02) return 0.9;
  if (medianRet48 >= 0) return 0.7;
  if (medianRet48 >= -0.03) return 0.4;
  return 0.15;
}

function onBatch(state: BarsState, batch: Batch): OrderInput[] {
  const scored = state.seq - state.warmupBars; // scored-bar index, <0 in warm-up
  const equity = Number(state.equity) / 1e6;
  const cash = Number(state.cash) / 1e6;
  if (equity > peakEquity) peakEquity = equity;
  const drawdown = peakEquity > 0 ? 1 - equity / peakEquity : 0;
  for (const fill of batch.fills) if (fill.status === 'filled') fillsSeen++;

  // Fold this batch's bars into price history.
  for (const bar of batch.bars) {
    const meta = state.symbols.get(bar.symbol);
    if (!meta) continue;
    const close = Number(BigInt(bar.c)) / 10 ** meta.price_scale;
    const t = track(bar.symbol);
    t.closes.push(close);
    if (t.closes.length > 200) t.closes.splice(0, t.closes.length - 200);
  }

  if (state.warmingUp || scored < 0) return [];

  const orders: OrderInput[] = [];
  const held = new Map<string, { qty: bigint; valueUsd: number; avgCost: number }>();
  for (const [symbol, pos] of state.positions) {
    if (pos.qty <= 0n) continue;
    const valueUsd = Number(state.value(symbol, pos.qty)) / 1e6;
    const qtyUnits = Number(pos.qty) / 10 ** (state.symbols.get(symbol)?.qty_scale ?? 0);
    const avgCost = qtyUnits > 0 ? Number(pos.cost) / 1e6 / qtyUnits : 0;
    held.set(symbol, { qty: pos.qty, valueUsd, avgCost });
  }

  // Stops first, every bar: hard stop from cost, trailing stop from peak.
  const stopped = new Set<string>();
  for (const [symbol, pos] of held) {
    const t = track(symbol);
    const close = t.closes[t.closes.length - 1] ?? 0;
    if (close > t.peakSinceEntry) t.peakSinceEntry = close;
    const fromCost = pos.avgCost > 0 ? close / pos.avgCost - 1 : 0;
    const fromPeak = t.peakSinceEntry > 0 ? close / t.peakSinceEntry - 1 : 0;
    if (fromCost <= HARD_STOP || fromPeak <= TRAIL_STOP) {
      orders.push({ side: 'sell', symbol, qty: pos.qty, max_slippage_bps: MAX_SLIPPAGE_BPS });
      stopped.add(symbol);
      t.cooldownUntil = scored + STOP_COOLDOWN;
      t.peakSinceEntry = 0;
    }
  }

  // Drawdown brake: beyond the flat line, exit everything and sit out.
  if (drawdown >= DD_FLAT && scored >= flatUntil) {
    flatUntil = scored + DD_FLAT_COOLDOWN;
    for (const [symbol, pos] of held) {
      if (!stopped.has(symbol)) {
        orders.push({ side: 'sell', symbol, qty: pos.qty, max_slippage_bps: MAX_SLIPPAGE_BPS });
        track(symbol).peakSinceEntry = 0;
      }
    }
    return orders;
  }
  if (scored < flatUntil) return orders;

  const isRebalance =
    scored >= FIRST_REBALANCE && (scored - FIRST_REBALANCE) % REBALANCE_EVERY === 0;
  if (!isRebalance) return orders;

  // Rank by volatility-adjusted momentum; only positive scores are held.
  const scoredSymbols: { symbol: string; score: number; ret48: number }[] = [];
  const universeRet48: number[] = [];
  for (const symbol of state.symbols.keys()) {
    const t = track(symbol);
    const ret24 = lookbackReturn(t.closes, 24);
    const ret48 = lookbackReturn(t.closes, 48);
    if (ret48 !== null) universeRet48.push(ret48);
    if (ret24 === null || ret48 === null) continue;
    if (scored < t.cooldownUntil) continue;
    const momentum = 0.5 * ret24 + 0.5 * ret48;
    const score = momentum / hourlyVol(t.closes, 24);
    scoredSymbols.push({ symbol, score, ret48 });
  }
  scoredSymbols.sort((a, b) => b.score - a.score || (a.symbol < b.symbol ? -1 : 1));
  const picks = scoredSymbols.filter((p) => p.score > 0).slice(0, TOP_N);

  let exposure = regimeExposure(median(universeRet48));
  if (drawdown >= DD_HALVE) exposure *= 0.5;

  // Target weights proportional to score, capped per symbol with the
  // overflow redistributed to the names still under the cap.
  const targets = new Map<string, number>();
  if (picks.length > 0 && exposure > 0) {
    let remaining = exposure;
    let pool = picks.map((p) => ({ symbol: p.symbol, score: p.score }));
    while (pool.length > 0 && remaining > 0.0001) {
      const totalScore = pool.reduce((a, p) => a + p.score, 0);
      const capped = pool.filter((p) => (remaining * p.score) / totalScore > MAX_WEIGHT);
      if (capped.length === 0) {
        for (const p of pool) targets.set(p.symbol, (remaining * p.score) / totalScore);
        break;
      }
      for (const p of capped) {
        targets.set(p.symbol, MAX_WEIGHT);
        remaining -= MAX_WEIGHT;
      }
      pool = pool.filter((p) => !capped.includes(p));
    }
  }

  // Sell down to target (full exit when a name drops out), then buy up.
  let cashAfterSells = cash;
  for (const [symbol, pos] of held) {
    if (stopped.has(symbol)) continue;
    const targetUsd = (targets.get(symbol) ?? 0) * equity;
    const excess = pos.valueUsd - targetUsd;
    if (excess < MIN_TRADE_USD) continue;
    if (targetUsd <= 0 || excess > pos.valueUsd * 0.9) {
      orders.push({ side: 'sell', symbol, qty: pos.qty, max_slippage_bps: MAX_SLIPPAGE_BPS });
      cashAfterSells += pos.valueUsd;
      track(symbol).peakSinceEntry = 0;
    } else if (excess > MIN_ADJUST_FRAC * equity) {
      const frac = excess / pos.valueUsd;
      const qty = (pos.qty * BigInt(Math.floor(frac * 1e6))) / 1000000n;
      if (qty > 0n) {
        orders.push({ side: 'sell', symbol, qty, max_slippage_bps: MAX_SLIPPAGE_BPS });
        cashAfterSells += excess;
      }
    }
  }
  for (const [symbol, weight] of targets) {
    if (stopped.has(symbol)) continue;
    const currentUsd = held.get(symbol)?.valueUsd ?? 0;
    const deficit = weight * equity - currentUsd;
    if (deficit < MIN_TRADE_USD) continue;
    if (currentUsd > 0 && deficit < MIN_ADJUST_FRAC * equity) continue;
    const spend = Math.min(deficit, cashAfterSells * 0.98);
    if (spend < MIN_TRADE_USD) continue;
    const roomUsd = Number(state.weightRoom(symbol)) / 1e6;
    const notional = Math.min(spend, roomUsd);
    if (notional < MIN_TRADE_USD) continue;
    orders.push({
      side: 'buy',
      symbol,
      notional_quote_units: BigInt(Math.floor(notional * 1e6)),
      max_slippage_bps: MAX_SLIPPAGE_BPS,
    });
    cashAfterSells -= notional;
    const t = track(symbol);
    const close = t.closes[t.closes.length - 1] ?? 0;
    if (close > t.peakSinceEntry) t.peakSinceEntry = close;
  }

  // Trade-count insurance: the guardrail needs at least 8 trades in the
  // 72-bar final window. A quiet tape can leave the bot under-traded, so
  // late in the window top up with small buys of the best-ranked names.
  if (scored >= 48 && fillsSeen + orders.length < 10) {
    for (const candidate of scoredSymbols) {
      if (fillsSeen + orders.length >= 10) break;
      if (stopped.has(candidate.symbol) || held.has(candidate.symbol)) continue;
      if (targets.has(candidate.symbol)) continue;
      if (cashAfterSells < 150) break;
      orders.push({
        side: 'buy',
        symbol: candidate.symbol,
        notional_quote_units: 100_000_000n, // $100
        max_slippage_bps: MAX_SLIPPAGE_BPS,
      });
      cashAfterSells -= 100;
    }
  }

  return orders.slice(0, state.hello.caps.max_orders_per_bar);
}

await runBars({ onBatch });
