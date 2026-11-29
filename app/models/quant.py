"""Quant edges — scan over the live /dev/shm hotspine trade stream.

Turn the live /dev/shm/btquant_hotspine trade stream into per-group
quantitative edge signals the dashboard / DataTable pipeline can consume.

Every per-group signal is reported as a STATISTICALLY-VALID z-score, not a
heuristic weight:
  - trade-count imbalance: binomial z-score under the window-wide pooled
    buy-trade share as the base rate (the base rate is always reported)
  - window momentum: z-score against its sampling variance (n · rvol²)
  - VWAP deviation: deviation in units of the window's per-trade log-return volatility
Every z-score uses documented assumptions (independent per-trade returns,
binomial flow) — live markets have serial correlation, so z's are approximate.

Fully honest: nothing here is a proven P&L edge. It is a ranked heuristic with
statistical confidence. Cross-exchange spreads are reported only when at least
two exchanges are actually present in the window; otherwise reported as
unavailable with the reason.

Inputs:
  - Window: last `n` trades the doorkeeper keeps (max 2000)
  - group: (exchange, symbol)
"""

import os
import math
from statistics import pstdev
import urllib.request
import json

from .. import registry as R
from ..registry import model

DEFAULT_DOORBELL = os.environ.get("VFP_SHM_DOORBELL", "http://host.docker.internal:8093")


def _base():
    return os.environ.get("VFP_SHM_DOORBELL", DEFAULT_DOORBELL).rstrip("/")


def _fetch_json(path, timeout=30.0):
    base = _base()
    url = "{}{}".format(base, path)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8", "replace"))
    except Exception as e:  # noqa: BLE001
        raise R.Refused(
            "the SHM doorbell is unreachable at {} — is shm_doorbell.py running? ({})".format(base, e),
            status=503)


def _fetch_trades(n, base_url=None):
    base = (base_url or _base()).rstrip("/")
    n = min(max(1, int(n or 100)), 2000)
    url = "{}/v1/trades?n={}".format(base, n)
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            return json.loads(r.read().decode("utf-8", "replace"))
    except Exception as e:  # noqa: BLE001
        raise R.Refused(
            "the SHM doorbell is unreachable at {} — is shm_doorbell.py running? ({})".format(base, e),
            status=503)


def _fetch_stats():
    url = "{}/v1/stats".format(_base().rstrip("/"))
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            return json.loads(r.read().decode("utf-8", "replace"))
    except Exception:
        return {}


def _z_count(obs, n, p):
    """Two-sided binomial z-score (normal approx) for `observed` buy trades under null p."""
    if n <= 0 or p <= 0 or p >= 1:
        return 0.0
    p = min(max(p, 0.02), 0.98)
    var = n * p * (1.0 - p)
    if var <= 0:
        return 0.0
    return (obs - n * p) / math.sqrt(var)


def _label(z_max):
    if z_max >= 4.0:
        return "significant"
    if z_max >= 3.0:
        return "strong"
    if z_max >= 2.0:
        return "marginal"
    return "noise"


def _group_stats(g, p0):
    """Per-group stats. p0 = window-wide pooled buy-trade share (the base rate anchor)."""
    n = len(g)
    first, last = g[0], g[-1]
    span_s = max(0.0, (last['ts_local'] - g[0]['ts_local']) / 1e6)
    rate = round(len(g) / span_s, 2) if span_s > 0 else 0.0
    notional = sum(t['price'] * t['size'] for t in g)
    buy_vol = sum(t['price'] * t['size'] for t in g if t['side'] == 0)
    sell_vol = sum(t['size'] * t['price'] for t in g if t['side'] == 1)
    buy_trades = sum(1 for t in g if t['side'] == 0)
    sell_trades = sum(1 for t in g if t['side'] == 1)
    lr = []
    for a, b in zip(g, g[1:]):
        if a['price'] > 0 and b['price'] > 0:
            lr.append(math.log(b['price'] / a['price']))
    rvol = round(pstdev(lr), 8) if len(lr) > 1 else 0.0
    momentum = math.log(last['price'] / first['price']) if first['price'] > 0 and last['price'] > 0 else 0.0
    total_size = sum(t['size'] for t in g)
    vwap = (sum(t['price'] * t['size'] for t in g) / total_size) if total_size > 0 else None
    dev_vwap = (last['price'] / vwap - 1.0) if vwap is not None else None
    notional_share = buy_vol / notional if notional > 0 else 0.0
    trade_imbalance = (buy_trades - sell_trades) / (buy_trades + sell_trades) if (buy_trades + sell_trades) > 0 else 0.0

    # --- statistical z-scores ------------------------------------------------
    # Trade-count imbalance: binomial z-score under the pooled base rate.
    z_imbalance = _z_count(buy_trades, n, p0)

    # Window momentum: momentum = sum of per-trade log returns; sampling sd of the
    # sum = rvol * sqrt(n_lr). Z-score = momentum / (rvol * sqrt(n_lr)).
    n_lr = len(lr)
    if rvol > 0 and n_lr > 1:
        z_momentum = momentum / (rvol * math.sqrt(n_lr))
    else:
        z_momentum = 0.0

    # VWAP deviation in units of the WINDOW's sampling sd (same denominator as
    # the momentum z-score): the endpoint's deviation from the VWAP, in units of
    # the sd of the window's log-drift — NOT the single-trade stdev, which is
    # the wrong scale and inflates the z by sqrt(n_lr).
    momentum_sd = (rvol * math.sqrt(n_lr)) if (rvol > 0 and n_lr > 1) else 0.0
    dev_vwap_z = (dev_vwap / momentum_sd) if (momentum_sd > 0 and dev_vwap is not None) else 0.0

    # Composite: the strongest statistical signal, capped at the 4σ full-edge point
    z_max = max(abs(z_imbalance), abs(z_momentum), abs(dev_vwap_z))
    confidence = min(1.0, n / 25.0)          # sparse windows score lower
    score = 100.0 * min(1.0, z_max / 4.0) * confidence

    return {
        "count": n,
        "span_seconds": round(span_s, 2),
        "rate": round(len(g) / span_s, 2) if span_s > 0 else 0.0,
        "first_price": round(g[0]['price'], 4),
        "last_price": round(g[-1]['price'], 4),
        "momentum": round(momentum, 6),
        "log_return": round(momentum, 6),
        "rvol": round(rvol, 8),
        "vwap": round(vwap, 4) if vwap is not None else None,
        "dev_vwap": round(dev_vwap, 6) if dev_vwap is not None else None,
        "imbalance_vol": round((buy_vol - sell_vol) / notional, 6) if notional > 0 else 0.0,
        "trade_imbalance": round(trade_imbalance, 6),
        "buy_vol_share": round(buy_vol / notional, 6) if notional > 0 else 0.0,
        "sell_vol_share": round(sell_vol / notional, 6) if notional > 0 else 0.0,
        "notional": round(notional, 2),
        "buy_vol": round(buy_vol, 2),
        "sell_vol": round(sell_vol, 2),
        "buy_trades": buy_trades,
        "sell_trades": sell_trades,
        "buy_trade_share": round(buy_trades / n, 4) if n > 0 else 0.0,
        # --- statistical z-scores -------------------------------------------
        "z_imbalance": round(z_imbalance, 3),
        "z_momentum": round(z_momentum, 3),
        "dev_vwap_z": round(dev_vwap_z, 3),
        "z_score": round(z_max, 3),
        "edge_score": round(score, 2),
        "edge_confidence": round(confidence, 3),
        "edge_label": _label(z_max),
        "base_buy_trade_share": round(p0, 4),
        "note": "sparse window" if n < 5 else "ok",
    }


def _spreads_block(trades):
    by_sym = {}
    for t in trades:
        sym = t['symbol']
        ex = t['exchange']
        ex_map = by_sym.setdefault(sym, {})
        existing = ex_map.get(ex)
        if existing is None or t['ts_local'] > existing['ts_local']:
            ex_map[ex] = {'price': t['price'], 'ts_local': t['ts_local']}

    spreads = []
    for symbol, ex_map in by_sym.items():
        if len(ex_map) < 2:
            continue
        price_map = {ex: p['price'] for ex, p in ex_map.items()}
        price_vals = list(price_map.values())
        spread = max(price_vals) - min(price_vals)
        mid = (max(price_vals) + min(price_vals)) / 2
        spread_rel = spread / mid if mid > 0 else 0.0
        spread_bp = round(spread_rel * 10000.0, 2)
        spread_edge = round(100.0 * min(1.0, abs(spread_rel) / 0.003), 1)
        spreads.append({
            "symbol": symbol,
            "exchanges": {ex: round(price, 4) for ex, price in price_map.items()},
            "spread_abs": round(spread, 6 if abs(spread) < 1.0 else 4),
            "spread_rel": round(spread_rel, 6),
            "spread_bp": spread_bp,
            "edge_score": spread_edge,
            "note": "cross-exchange spread (reported only when ≥2 exchanges present)",
        })
    return spreads


@model("data.shm.edges",
       "Edges — per-group momentum / imbalance / vol scan",
       "data",
       "Quant edges scan of the live /dev/shm hotspine trade stream — per-group momentum/imbalance/VWAP signals ranked by binomial/variance-valid z-scores. NOT a proven alpha; heuristic rank only, honest limits.",
       device="cpu", local_only=True, output="json",
       fields=[
           {"k": "n", "type": "int", "label": "Trades in window", "default": 500, "min": 10, "max": 2000},
           {"k": "symbol", "type": "string", "label": "Symbol (optional, e.g. BTCUSDT)", "default": "", "min": 0, "max": 64},
           {"k": "min_trades", "type": "int", "label": "Min trades per group", "default": 5, "min": 1, "max": 50},
       ],
       example={"n": 500, "symbol": "", "min_trades": 5})
def edges(n=500, base_url=None, symbol=None, min_trades=5):
    trades = _fetch_trades(n, base_url)
    if symbol is not None and str(symbol).strip() != "":
        want = symbol.strip().upper()
        trades = [t for t in trades if t['symbol'].upper() == want]

    if not trades:
        raise R.Refused(
            "no trades in the recent window for symbol filter {}".format(symbol), status=400)

    # window-wide pooled buy-trade share — the base rate anchor for every z-score
    total_trades = len(trades)
    window_buy_trades = sum(1 for t in trades if t['side'] == 0)
    p0 = window_buy_trades / total_trades if total_trades > 0 else 0.5

    by_group = {}
    for t in trades:
        by_group.setdefault((t['exchange'], t['symbol']), []).append(t)

    groups = []
    for (ex, sym), g in by_group.items():
        if len(g) < min_trades:
            continue
        st = _group_stats(g, p0)
        st['exchange'] = ex
        st['symbol'] = sym
        groups.append(st)
    groups.sort(key=lambda g: -g['edge_score'])

    spread_block = _spreads_block(trades)

    # spread availability — honest reporting
    exchanges = sorted(set(t['exchange'] for t in trades))
    symbols = sorted(set(t['symbol'] for t in trades))
    spreads_note = (
        "cross-exchange spreads unavailable — only 1 exchange present in the window ({})".format(exchanges[0])
        if len(exchanges) < 2 else "cross-exchange spreads present"
    )

    total_notional = sum(t['size'] * t['price'] for t in trades)
    window_buy_vol = sum(t['size'] * t['price'] for t in trades if t['side'] == 0)
    window_sell_vol = sum(t['size'] * t['price'] for t in trades if t['side'] == 1)
    span = (trades[-1]['ts_local'] - trades[0]['ts_local']) / 1e6 if len(trades) > 1 else 0.0

    stats = _fetch_stats()
    lost_in_ring = stats.get("lost_in_ring", 0)
    lost_skipped = stats.get("lost_skipped", 0)
    rate_doorbell = stats.get("rate")

    return {
        "window": "last {} trades".format(len(trades)),
        "trades_in_window": len(trades),
        "span_seconds": round(span, 1),
        "rate": round(len(trades) / span, 2) if span > 0 else 0.0,
        "doorbell_rate": rate_doorbell,
        "exchanges": exchanges,
        "symbols": symbols,
        "window_notional": round(total_notional, 2),
        "window_buy_vol": round(window_buy_vol, 2),
        "window_sell_vol": round(window_sell_vol, 2),
        "window_buy_vol_share": round(window_buy_vol / total_notional, 4) if total_notional > 0 else 0.0,
        "base_buy_trade_share": round(p0, 4),
        "spreads_note": spreads_note,
        "spreads": spread_block,
        "lost_in_ring": lost_in_ring,
        "lost_skipped": lost_skipped,
        "edges": groups,
        "limits": [
            "No orderbook depth in /dev/shm/btquant_hotspine (market_depth not enabled in collector config).",
            "No fills / market calibration — trade prints only.",
            "z-scores assume independent per-trade returns and binomial flow; live markets have serial correlation — z's are approximate, not exact.",
            "Cross-exchange spreads reported only when ≥2 exchanges are present in the window",
            "no realized calibration or market calibration available from this stream",
        ],
    }
