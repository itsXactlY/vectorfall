"""Data Desk models: the live collector stream — the SHM doorbell bridge.

`shm_doorbell.py` (host daemon on port 8093) tails /dev/shm/btquant_hotspine and serves:
  GET /health              — liveness + magic/version/capacity/write/cursor
  GET /v1/trades?n=N       — last N parsed trades (JSON)
  GET /v1/tables?n=N       — CSV of the last N trades (Data-Desk format)
  GET /v1/stats            — live stats (rate, symbols, side split, ring usage)
  GET /v1/doorbell?since=<watermark> — doorbell wake: woken=true once new trades land

VectorFall's Data Desk cannot open /dev/shm directly (container context), so these models
proxy the doorbell — the doorbell is the host-side doorkeeper between the SHM and the
containerized VectorFall app. Everything here is read-only and local-only.

The doorbell URL is overridable via the VFP_SHM_DOORBELL env var (host gateway default).
"""
import json
import os
import urllib.request

from .. import registry as R
from ..registry import model, Blob

DEFAULT_DOORBELL = os.environ.get("VFP_SHM_DOORBELL", "http://host.docker.internal:8093")


def _base():
    return os.environ.get("VFP_SHM_DOORBELL", DEFAULT_DOORBELL).rstrip("/")


def _get_json(path, timeout=30.0):
    url = "{}{}".format(_base(), path)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8", "replace"))
    except Exception as e:  # noqa: BLE001
        raise R.Refused(
            "the SHM doorbell is unreachable at {} — is shm_doorbell.py running? ({})".format(_base(), e),
            status=503)


def _get_text(path, timeout=30.0):
    url = "{}{}".format(_base(), path)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.read().decode("utf-8", "replace")
    except Exception as e:  # noqa: BLE001
        raise R.Refused("the doorbell endpoint {} failed: {}".format(path, e), status=503)


@model("data.shm.wake", "Wake the SHM doorbell", "data",
       "Doorbell wake: returns as soon as new trades land past the given write watermark (or after 30s).",
       device="cpu", local_only=True,
       fields=[{"k": "since", "type": "int", "label": "Write watermark (0 = wake immediately)", "default": 0, "min": 0, "max": 100000000}],
       example={"since": 0})
def wake(since):
    url = "{}/v1/doorbell?since={}".format(_base(), int(since or 0))
    try:
        with urllib.request.urlopen(url, timeout=31) as r:
            return json.loads(r.read().decode("utf-8", "replace"))
    except Exception as e:  # noqa: BLE001
        raise R.Refused("the doorbell could not wake: {}".format(e), status=503)


@model("data.shm.health", "Collector state", "data",
       "Live state of the collector: magic/version, capacity, write_index, cursor, lost events.",
       device="cpu", local_only=True)
def health():
    return _get_json("/health")


@model("data.shm.stats", "Collector stats", "data",
       "Collector stats: total trades, per-symbol counts, buy/sell, rate, ring usage.",
       device="cpu", local_only=True)
def stats():
    return _get_json("/v1/stats")


@model("data.shm.trades", "Recent trades", "data",
       "The last N trades (parsed live from /dev/shm via the doorbell).",
       device="cpu", output="json",
       fields=[{"k": "n", "type": "int", "label": "Trades", "default": 100, "min": 1, "max": 1000}])
def trades(n):
    return _get_json("/v1/trades?n={}".format(max(1, min(int(n or 100), 1000))))


@model("data.shm.tables", "Recent trade table", "data",
       "The last N trades as CSV — supply it to the other Data Desk models (summary, rows, pca…).",
       device="cpu", output="text/csv",
       fields=[{"k": "n", "type": "int", "label": "Trades", "default": 500, "min": 1, "max": 2000}])
def tables(n):
    body = _get_text("/v1/tables?n={}".format(max(1, min(int(n or 100), 2000))))
    return Blob(body.encode("utf-8"), "text/csv", "shm-trades.csv")


@model("data.shm.symbols", "Symbols seen", "data",
       "Symbols and exchanges seen by the collector, with buy/sell split, rate and ring usage.",
       device="cpu", local_only=True)
def symbols():
    d = _get_json("/v1/stats")
    return {
        "exchanges": d.get("exchange_list", []),
        "exchange_count": d.get("exchanges", 0),
        "symbol_ids": d.get("symbols", 0),
        "total_parsed": d.get("total_parsed", 0),
        "buy": d.get("buy", 0),
        "sell": d.get("sell", 0),
        "rate": d.get("rate"),
        "lost_in_ring": d.get("lost_in_ring", 0),
        "lost_skipped": d.get("lost_skipped", 0),
        "write_over_capacity": d.get("write_over_capacity"),
        "recent": d.get("recent"),
        "orderbook": d.get("orderbook", {}),
    }
