#!/usr/bin/env python3
"""edge_watch — continuous alerting daemon over the VectorFall data.shm.edges scan.

Polls the VectorFall data.shm.edges model (the live /dev/shm hotspine trade
stream) every EDGE_WATCH_POLL_S seconds and turns the scan into alerts:
  - edge alerts: edge_label {strong, significant} (z_score >= threshold)
    deduped per (exchange, symbol) with a cooldown.
  - data-plane alert: collector data loss (lost_in_ring grows by >= 100).

Stdlib only, no dependencies. Alerts are bounded; state persists to a JSON
file and is queryable over HTTP (stdlib http.server, ThreadingHTTPServer):
  GET /health    — live + uptime + last poll timing
  GET /v1/alerts — bounded recent alert log, newest first
  GET /v1/watch  — last scan summary + current watch state
  GET /v1/edges  — last raw data.shm.edges snapshot
  GET /v1/stats  — aggregated counts

Config (env):
  EDGE_WATCH_PORT        (default 8094)
  EDGE_WATCH_BASE        (default http://127.0.0.1:8092)
  EDGE_WATCH_POLL_S      (default 5.0)
  EDGE_WATCH_N           (default 500 — window trades)
  EDGE_WATCH_THRESHOLD   (default 3.0 — z_score)
  EDGE_WATCH_COOLDOWN_S  (default 120)
  EDGE_WATCH_ALERT_MAX   (default 200)
  EDGE_WATCH_STATE_FILE  (default ~/.local/share/edge_watch/state.json)
"""

import json
import os
import time
import threading
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import URLError

PORT = int(os.environ.get("EDGE_WATCH_PORT", "8094"))
BASE = os.environ.get("EDGE_WATCH_BASE", "http://127.0.0.1:8092").rstrip("/")
INTERVAL = float(os.environ.get("EDGE_WATCH_POLL_S", "5.0"))
EDGES_N = int(os.environ.get("EDGE_WATCH_N", "500"))
THRESHOLD = float(os.environ.get("EDGE_WATCH_THRESHOLD", "3.0"))
COOLDOWN = float(os.environ.get("EDGE_WATCH_COOLDOWN", "120"))
ALERT_MAX = int(os.environ.get("EDGE_WATCH_ALERT_MAX", "200"))
STATE_FILE = os.environ.get("EDGE_WATCH_STATE_FILE",
                            os.path.expanduser("~/.local/share/edge_watch/state.json"))
START = time.time()

# --- module state (guarded by _lock) ────────---------------------------------
_lock = threading.Lock()
ALERTS = deque(maxlen=ALERT_MAX)
ALERTS_TOTAL = [0]
LAST_EDGES = [None]
LAST_POLL_TS = [None]
LAST_OK = [None]
LAST_ERR = [None]
LAST_ALERT = [None]
LOST_BASELINE = [None]
LAST_ALERT_TIMES = {}              # (exchange, symbol, type) -> ts

log_line = lambda msg: print("[edge_watch] {}".format(msg), flush=True)


def fetch_edges():
    url = "{}/v1/models/data.shm.edges".format(BASE)
    body = json.dumps({"n": EDGES_N}).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def persist():
    try:
        d = os.path.dirname(STATE_FILE)
        if d and not os.path.exists(d):
            os.makedirs(d, exist_ok=True)
        with open(STATE_FILE, "w") as f:
            json.dump({
                "uptime_s": time.time() - START,
                "alerts_total": ALERTS_TOTAL[0],
                "alerts": list(ALERTS),
                "last_poll_ts": LAST_POLL_TS[0],
                "last_poll_ok": bool(LAST_OK[0]),
                "last_error": LAST_ERR[0],
                "last_alert": LAST_ALERT[0],
                "lost_in_ring_baseline": LOST_BASELINE[0],
                "updated": time.time(),
            }, f)
    except Exception as e:  # noqa: BLE001
        print("[edge_watch] persist failed: {}".format(e), flush=True)


def _persist():
    persist()


def push_alert(payload):
    key = (payload.get("exchange"), payload.get("symbol"), payload.get("type"))
    ts = time.time()
    last = LAST_ALERT_TIMES.get(key)
    if last is not None and (ts - last) < COOLDOWN:
        return False
    LAST_ALERT_TIMES[key] = ts
    a = {"ts": ts, "ts_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
         "type": payload.get("type"), "exchange": payload.get("exchange"),
         "symbol": payload.get("symbol"),
         **{k: v for k, v in payload.items() if k not in ("type", "exchange", "symbol")}}
    with _lock:
        ALERTS.append(a)
        ALERTS_TOTAL[0] += 1
        LAST_ALERT[0] = a
        _persist()
    return True


def handle_scan(edges, ok, err_msg):
    with _lock:
        LAST_POLL_TS[0] = time.time()
        LAST_OK[0] = bool(ok)
        LAST_ERR[0] = err_msg
        if ok and isinstance(edges, dict):
            LAST_EDGES[0] = edges

    if not ok or not isinstance(edges, dict):
        return

    # per-group edge alerts
    for g in edges.get("edges", []):
        label = g.get("edge_label", "noise")
        z = float(g.get("z_score") or 0.0)
        if label in ("strong", "significant") and z >= THRESHOLD:
            push_alert({
                "type": "edge",
                "exchange": g.get("exchange"),
                "symbol": g.get("symbol"),
                "edge_label": label,
                "z_score": z,
                "edge_score": g.get("edge_score"),
                "edge_confidence": g.get("edge_confidence"),
                "momentum": g.get("momentum"),
                "buy_trades": g.get("buy_trades"),
                "sell_trades": g.get("sell_trades"),
                "note": g.get("note"),
            })

    # data-plane alert: lost_in_ring growth
    lost = edges.get("lost_in_ring")
    if lost is not None:
        if LOST_BASELINE[0] is None:
            LOST_BASELINE[0] = lost
        delta = lost - LOST_BASELINE[0]
        if delta >= 100:
            push_alert({
                "type": "data_loss",
                "exchange": "*",
                "symbol": "*",
                "lost_in_ring_delta": delta,
                "lost_in_ring": lost,
            })
        LOST_BASELINE[0] = lost


def now_local():
    return time.time()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # quiet
        return

    def _send_json(self, status, obj):
        body = json.dumps(obj, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?", 1)[0].rstrip("/")
        if path == "/health":
            with _lock:
                return self._json(200, {
                    "live": True,
                    "uptime_s": time.time() - START,
                    "last_poll_ts": LAST_POLL_TS[0],
                    "last_poll_ok": bool(LAST_OK[0]),
                    "last_error": LAST_ERR[0],
                    "alerts_total": ALERTS_TOTAL[0],
                    "alerts_recent": len(ALERTS),
                    "lost_in_ring_baseline": LOST_BASELINE[0],
                })
        if path == "/v1/alerts":
            with _lock:
                return self._json(200, {
                    "alerts": list(ALERTS)[::-1],
                    "alerts_total": ALERTS_TOTAL[0],
                })
        if path == "/v1/watch":
            with _lock:
                edges = LAST_EDGES[0]
                payload = {
                    "uptime_s": time.time() - START,
                    "interval_s": INTERVAL,
                    "threshold": THRESHOLD,
                    "cooldown_s": COOLDOWN,
                    "last_poll_ts": LAST_POLL_TS[0],
                    "last_poll_ok": bool(LAST_OK[0]),
                    "last_error": LAST_ERR[0],
                    "alerts_total": ALERTS_TOTAL[0],
                    "alerts": len(ALERTS),
                    "last_alert": LAST_ALERT[0],
                    "last_edges": edges,
                    "lost_in_ring": edges.get("lost_in_ring") if isinstance(edges, dict) else None,
                    "exchanges": edges.get("exchanges") if isinstance(edges, dict) else None,
                    "symbols": edges.get("symbols") if isinstance(edges, dict) else None,
                }
            return self._json(200, payload)
        if path == "/v1/edges":
            with _lock:
                if not LAST_EDGES[0]:
                    return self._send_json(503, {"error": "no edges scan yet"})
                return self._send_json(200, LAST_EDGES[0])
        if path == "/v1/stats":
            with _lock:
                return self._send_json(200, {
                    "uptime_s": time.time() - START,
                    "alerts_total": ALERTS_TOTAL[0],
                    "alerts_shown": len(ALERTS),
                    "lost_in_ring_baseline": LOST_BASELINE[0],
                    "last_poll_ts": LAST_POLL_TS[0],
                    "last_poll_ok": bool(LAST_OK[0]),
                    "last_error": LAST_ERR[0],
                })
        self._send_json(404, {"error": "not_found", "path": path})

    def _json(self, status, obj):
        return self._send_json(status, obj)


def run_http_server():
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    log_line("HTTP surface on 127.0.0.1:{} (/health /v1/alerts /v1/watch /v1/edges /v1/stats)".format(PORT))
    server.serve_forever()


def main_loop():
    log_line("starting (base={}, port={}, interval={}s, threshold={}, N={})".format(
        BASE, PORT, INTERVAL, THRESHOLD, EDGES_N))
    while True:
        t0 = time.time()
        edges = None
        ok = False
        err_msg = None
        try:
            payload = fetch_edges()
            inner = payload.get("result") if isinstance(payload, dict) else None
            if isinstance(inner, dict):
                edges = inner
                ok = True
            elif isinstance(payload, dict) and "edges" in payload:
                edges = payload
                ok = True
            else:
                err_msg = "unexpected response shape: {}".format(
                    json.dumps(payload)[:200])
        except URLError as e:
            err_msg = "fetch failed: {}".format(e)
        except Exception as e:
            err_msg = "{}: {}".format(type(e).__name__, e)

        handle_scan(edges, ok, err_msg)
        time.sleep(max(0.0, INTERVAL - (time.time() - t0)))


def main():
    http_thread = threading.Thread(target=run_http_server, daemon=True)
    http_thread.start()
    log_line("starting edge_watch on 127.0.0.1:{} polling {} every {}s (threshold={}, cooldown={}s, max_alerts={})".format(
        PORT, BASE, INTERVAL, THRESHOLD, COOLDOWN, ALERT_MAX))
    main_loop()


if __name__ == "__main__":
    main()
