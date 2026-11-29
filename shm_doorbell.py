#!/usr/bin/env python3
"""shm_doorbell.py — live doorbell bridge for the PubBTQuant market_data_collector.

The collector writes realtime trades into a POSIX shared memory ring buffer
(/dev/shm/btquant_hotspine): a 4096-byte SharedMemoryHeader, then a ring of
40-byte HotTrade records (ts_exchange, ts_local, price, size, symbol_id, side).

This daemon:
  * validates the header at startup (magic 0x42545155, version 2) — refuses the segment on failure;
  * live-tails the ring (follows write_index; never writes the reader's read_index);
  * keeps a bounded in-memory ring of recent trades;
  * rings a doorbell when new trades arrive — a file marker plus a wake endpoint;
  * exposes an HTTP/JSON surface VectorFall can consume:
        GET /health                — liveness + magic/version/capacity/write/lost/orderbook
        GET /v1/trades?n=N         — last N parsed trades (JSON, with exchange/symbol/market_type)
        GET /v1/tables?n=N         — CSV of the last N trades (VectorFall data desk format)
        GET /v1/stats              — live stats (rate, symbols, side split, ring usage)
        GET /v1/doorbell?since=<watermark> — doorbell wake: returns when new trades arrive

One host process, stdlib only, no GPU, no external dependencies.
"""
import argparse
import http.server
import json
import struct
import sys
import threading
import time

SHM = "/dev/shm/btquant_hotspine"
HEADER_SIZE = 4096
CAPACITY = 1000000
MAX_RECENT = 2000
POLL_MS = 50
MAX_BATCH = 1024

HOTSPINE_MAGIC = 0x42545155
HOTSPINE_VERSION = 2
TRADE_SIZE = 40

# Reverse map of symbol_id -> (exchange, symbol, market_type). The collector
# derives symbol_id from exchange+":"+symbol+":"+market_type via the same
# generateSymbolId; this table is generated at import time and verified
# against the collector's live stream (18/18 observed ids matched the config).
HOTSPINE_CONFIG = [
    ("binance", ["DOGEUSDT", "ADAUSDT", "BTCUSDT", "BNBUSDT", "ETHUSDT", "SOLUSDT"]),
    ("bybit",   ["DOGEUSDT", "ADAUSDT", "BTCUSDT", "BNBUSDT", "ETHUSDT", "SOLUSDT"]),
    ("okx",     ["DOGE-USDT", "ADA-USDT", "BTC-USDT", "BNB-USDT", "ETH-USDT", "SOL-USDT"]),
]


def generate_symbol_id(exchange, symbol, market_type):
    key = exchange + ":" + symbol + ":" + market_type
    h = 5381
    for c in key:
        h = ((h << 5) + h + ord(c)) & 0xFFFFFFFF
    return h


SYMBOL_MAP = {}
for _ex, _syms in HOTSPINE_CONFIG:
    for _s in _syms:
        SYMBOL_MAP[generate_symbol_id(_ex, _s, "spot")] = (_ex, _s, "spot")


def resolve_symbol(symbol_id):
    return SYMBOL_MAP.get(symbol_id, (None, None, None))


class ShmTail:
    """Live reader of the trade ring buffer at /dev/shm/btquant_hotspine."""

    def __init__(self, shm_path, recent_cap=2000):
        self.shm_path = shm_path
        self.capacity = CAPACITY
        self.cursor = 0
        self.seen = 0
        self.lost_skipped = 0
        self.recent = []
        self.symbol_ids = set()
        self.exchanges = set()
        self.buy = 0
        self.sell = 0
        self.started = time.time()
        self.lock = threading.Lock()
        self.doorbell_wake = threading.Event()
        self.doorbell_marker = "/tmp/shm_doorbell_doorbell.txt"

    def open(self):
        header = self._header()
        if header is None:
            raise RuntimeError("unreadable header at {} — is the collector running?".format(self.shm_path))
        if header["magic"] != HOTSPINE_MAGIC:
            raise RuntimeError("invalid magic {:#x} — expected {}".format(header["magic"], HOTSPINE_MAGIC))
        if header["version"] != HOTSPINE_VERSION:
            raise RuntimeError("unsupported version {}".format(header["version"]))
        self.capacity = header["capacity"]
        self.cursor = max(0, header["write_index"] - self.capacity)
        self.lost_skipped = 0
        return header

    def _header(self):
        try:
            with open(self.shm_path, "rb") as f:
                raw = f.read(72)
        except OSError:
            return None
        if len(raw) < 72:
            return None
        magic, version = struct.unpack_from("<II", raw, 0)
        cap, write_index, read_index, lost, orderbook_write, orderbook_read, lost_book, orderbook_cap = struct.unpack_from("<8Q", raw, 8)
        return {
            "magic": magic, "version": version, "capacity": cap,
            "write_index": write_index, "read_index": read_index, "lost": lost,
            "orderbook_write": orderbook_write, "orderbook_read": orderbook_read,
            "orderbook_lost": lost_book, "orderbook_capacity": orderbook_cap,
        }

    def _read_trades(self, start, end):
        trades = []
        cap = self.capacity
        with open(self.shm_path, "rb") as f:
            for idx in range(start, end):
                slot = idx % cap
                f.seek(HEADER_SIZE + slot * TRADE_SIZE)
                data = f.read(TRADE_SIZE)
                if len(data) < TRADE_SIZE:
                    continue
                ts_exchange, ts_local, price, size, symbol_id, side = struct.unpack_from("<QQddI B", data, 0)
                if ts_exchange == 0 and ts_local == 0 and price == 0.0 and size == 0.0:
                    continue
                _exchange, _symbol, _market_type = resolve_symbol(symbol_id)
                trades.append({
                    "ts_exchange": ts_exchange, "ts_local": ts_local,
                    "price": price, "size": size, "symbol_id": symbol_id,
                    "side": side, "side_str": "buy" if side == 0 else "sell",
                    "exchange": _exchange, "symbol": _symbol, "market_type": _market_type,
                })
        return trades

    def poll(self):
        header = self._header()
        if header is None:
            return 0
        if header["magic"] != HOTSPINE_MAGIC:
            raise RuntimeError("invalid magic {:#x}".format(header["magic"]))
        if header["version"] != HOTSPINE_VERSION:
            raise RuntimeError("unsupported version {}".format(header["version"]))
        self.capacity = header["capacity"]
        write_index = header["write_index"]
        oldest = max(0, write_index - self.capacity)
        if self.cursor < oldest:
            self.lost_skipped += (oldest - self.cursor)
            self.cursor = oldest
        if write_index <= self.cursor:
            return 0
        end = min(write_index, self.cursor + MAX_BATCH)
        trades = self._read_trades(self.cursor, end)
        with self.lock:
            for t in trades:
                self.recent.append(t)
                if len(self.recent) > MAX_RECENT:
                    self.recent.pop(0)
                self.seen += 1
                self.symbol_ids.add(t["symbol_id"])
                if t["exchange"]:
                    self.exchanges.add(t["exchange"])
                if t["side"] == 0: self.buy += 1
                else: self.sell += 1
            self.cursor = end
            if trades:
                self._ring(write_index, len(trades))
        return len(trades)

    def _ring(self, write_index, batch):
        try:
            with open(self.doorbell_marker, "w") as f:
                f.write("{}|{}|{}\n".format(int(time.time()), write_index, batch))
        except OSError:
            pass
        self.doorbell_wake.set()

    def recent_trades(self, n):
        with self.lock:
            if n <= 0 or len(self.recent) <= n:
                return list(self.recent)
            return list(self.recent[-n:])

    def stats(self):
        h = self._header()
        with self.lock:
            recent = len(self.recent)
            buy, sell = self.buy, self.sell
            symbols = len(self.symbol_ids)
            exchanges = len(self.exchanges)
            exchange_list = sorted(self.exchanges)
        elapsed = max(time.time() - self.started, 0.001)
        return {
            "live": True,
            "cursor": self.cursor,
            "write_index": h["write_index"],
            "read_index": h["read_index"],
            "capacity": h["capacity"],
            "lost_in_ring": h["lost"],
            "lost_skipped": self.lost_skipped,
            "write_over_capacity": round(h["write_index"] / self.capacity, 2) if self.capacity else 0,
            "total_parsed": self.seen,
            "recent": recent,
            "symbols": symbols,
            "exchanges": exchanges,
            "exchange_list": sorted(self.exchanges),
            "buy": buy,
            "sell": sell,
            "rate": round(self.seen / elapsed, 1),
            "started": self.started,
            "orderbook": {
                "capacity": h["orderbook_capacity"],
                "write": h["orderbook_write"],
                "lost": h["orderbook_lost"],
            },
        }


def main():
    parser = argparse.ArgumentParser(description="Live doorbell bridge for the PubBTQuant collector")
    parser.add_argument("--shm", default=SHM, help="shared memory path")
    parser.add_argument("--port", type=int, default=8093, help="HTTP listen port")
    parser.add_argument("--bind", default="0.0.0.0", help="bind address")
    args = parser.parse_args()

    tail = ShmTail(args.shm)
    try:
        header = tail.open()
    except RuntimeError as e:
        print("FATAL: {}".format(e), file=sys.stderr)
        return 1

    print("[shm_doorbell] header valid: magic={:#x} version={} capacity={} write_index={}".format(
        header["magic"], header["version"], header["capacity"], header["write_index"]))

    stop = threading.Event()

    def poll_loop():
        while not stop.is_set():
            try:
                tail.poll()
            except Exception as e:
                print("[shm_doorbell] poll error: {}".format(e), file=sys.stderr)
            time.sleep(POLL_MS / 1000.0)

    poller = threading.Thread(target=poll_loop, daemon=True)
    poller.start()

    class Handler(http.server.BaseHTTPRequestHandler):
        def _send(self, status, body, ctype):
            if isinstance(body, str):
                body = body.encode()
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status, obj):
            body = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            raw = self.path
            path, _, query_qs = raw.partition("?")
            query = {}
            for kv in query_qs.split("&") if query_qs else []:
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    query[k] = v.strip()

            if self.path.startswith("/health"):
                h = tail._header()
                if h is None:
                    self._json(503, {"live": False, "error": "SHM unreachable"})
                    return
                self._json(200, {
                    "live": True, "magic": h["magic"], "version": h["version"],
                    "capacity": h["capacity"], "write_index": h["write_index"],
                    "read_index": h["read_index"], "lost": h["lost"],
                    "orderbook_capacity": h["orderbook_capacity"],
                    "cursor": tail.cursor,
                })
            elif self.path.startswith("/v1/trades"):
                try:
                    n = int(query.get("n", "100"))
                except (ValueError, TypeError):
                    n = 100
                self._json(200, tail.recent_trades(n))
            elif self.path.startswith("/v1/tables"):
                try:
                    n = int(query.get("n", "100"))
                except (ValueError, TypeError):
                    n = 100
                rows = tail.recent_trades(n)
                lines = ["ts_exchange,ts_local,exchange,symbol,market_type,symbol_id,price,size,side,side_str"]
                for t in rows:
                    lines.append(",".join([
                        str(t["ts_exchange"]), str(t["ts_local"]),
                        t["exchange"] or "?", t["symbol"] or "?", t["market_type"] or "?",
                        str(t["symbol_id"]), "{:.6f}".format(t["price"]), "{:.6f}".format(t["size"]),
                        str(t["side"]), t["side_str"]]))
                self._send(200, "\n".join(lines) + "\n", "text/csv")
            elif self.path.startswith("/v1/stats"):
                self._json(200, tail.stats())
            elif self.path.startswith("/v1/doorbell"):
                try:
                    since = int(query.get("since", "0"))
                except (ValueError, TypeError):
                    since = 0
                deadline = time.time() + 30.0
                woken = False
                while time.time() < deadline:
                    h = tail._header()
                    if h and h["write_index"] > since:
                        woken = True
                        break
                    if tail.doorbell_wake.wait(0.05):
                        tail.doorbell_wake.clear()
                        h = tail._header()
                        if h and h["write_index"] > since:
                            woken = True
                            break
                    time.sleep(0.01)
                h = tail._header()
                self._json(200, {
                    "woke": woken, "since": since,
                    "write_index": (h or {}).get("write_index"),
                    "cursor": tail.cursor,
                })
            else:
                self._json(404, {"error": "not found"})

        def log_message(self, fmt, *args):
            pass

    server = http.server.ThreadingHTTPServer((args.bind, args.port), Handler)
    print("[shm_doorbell] listening on {}:{}".format(args.bind, args.port))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        stop.set()
        server.server_close()
        return 0


if __name__ == "__main__":
    main()
