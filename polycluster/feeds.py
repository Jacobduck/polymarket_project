"""Fetch Polymarket fills from the Goldsky Feeds API.

The free Goldsky orderbook subgraph used by :mod:`polycluster.events` is
deprecated (it answers ``429 ENDPOINT_DEPRECATED``). Goldsky's paid Feeds
API at ``edge.goldsky.com/data/polymarket/activity`` serves the same
fills, both maker and taker side, for the full market history.

Billing is per returned row (1 credit per row, about $10 per 1M rows), so
:func:`fetch_token_trades` appends every page to disk together with its
cursor: an interrupted fetch resumes where it stopped and rows already
paid for are never requested again.

API notes (verified Nov 2026):

* Auth is an ``x-api-key`` header. The key is read from the
  ``GOLDSKY_API_KEY`` env var or a git-ignored ``.env`` at the repo root.
* Rows come newest-first; ``sort`` values like ``asc`` are rejected, so
  history is walked backwards with ``next_cursor``.
* Each fill appears twice: one row with ``address`` = maker and one with
  ``address`` = taker, sharing ``transaction_hash``.
* The starter plan 429s on bursts (~8 rapid requests), so requests are
  paced and 429 / 5xx responses are retried with backoff.
* Unbounded queries on high-volume tokens fail with ``502
  UPSTREAM_CLICKHOUSE`` even at ``limit=100``; bounded
  ``start_time`` / ``end_time`` windows of a few days work, so
  :func:`fetch_token_trades` can walk history in time windows.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import requests

from polycluster.markets import Market, get_market_by_slug

FEEDS_BASE = "https://edge.goldsky.com/data"
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FEEDS_DIR = REPO_ROOT / "cache" / "feeds"

#: Seconds between requests; the starter plan 429s on bursts.
MIN_INTERVAL = 1.0
#: USD per billed row ($10 per 1M rows).
USD_PER_ROW = 10 / 1_000_000


def load_api_key() -> str:
    """Return the Goldsky key from ``GOLDSKY_API_KEY`` or the repo ``.env``."""
    key = os.environ.get("GOLDSKY_API_KEY")
    env_file = REPO_ROOT / ".env"
    if not key and env_file.exists():
        for line in env_file.read_text().splitlines():
            if line.strip().startswith("GOLDSKY_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        raise RuntimeError("GOLDSKY_API_KEY not set (export it or put it in .env)")
    return key


class FeedsClient:
    """Paced, retrying client for ``/polymarket/activity``.

    Attributes:
        n_requests: Requests sent (including retried ones).
        n_rows: Rows returned, i.e. rows billed.
    """

    def __init__(self, api_key: str | None = None, *, min_interval: float = MIN_INTERVAL):
        self.session = requests.Session()
        self.session.headers["x-api-key"] = api_key or load_api_key()
        self.min_interval = min_interval
        self._last = 0.0
        self.n_requests = 0
        self.n_rows = 0

    def activity(self, *, max_attempts: int = 8, **params) -> dict:
        """GET one page; returns the raw ``{data, next_cursor, limit}`` body."""
        for attempt in range(max_attempts):
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            resp = self.session.get(
                f"{FEEDS_BASE}/polymarket/activity", params=params, timeout=120
            )
            self.n_requests += 1
            if resp.status_code == 429:
                time.sleep(min(15 * 2**attempt, 300))
                continue
            if resp.status_code in (502, 503, 504):
                # e.g. 502 UPSTREAM_CLICKHOUSE: transient and not billed.
                time.sleep(5 * (attempt + 1))
                continue
            if resp.status_code != 200:
                raise requests.HTTPError(
                    f"{resp.status_code}: {resp.text[:300]}", response=resp
                )
            body = resp.json()
            self.n_rows += len(body.get("data") or [])
            return body
        raise RuntimeError(f"giving up after {max_attempts} attempts: {params}")


def fetch_token_trades(
    client: FeedsClient,
    token_id: str,
    out_path: Path,
    *,
    page_size: int = 1000,
    start_ts: int | None = None,
    end_ts: int | None = None,
    window: int | None = None,
    verbose: bool = False,
) -> int:
    """Fetch every TRADE row for ``token_id`` into ``out_path`` (JSON lines).

    Without ``window``, one unbounded query is paged to the start of
    history. With ``window`` (seconds), ``[start_ts, end_ts]`` is walked
    backwards in windows of that length, each paged with its own cursor;
    this is needed for high-volume tokens. Adjacent windows share their
    boundary second, so a few rows may be stored twice (readers dedupe by
    ``id``).

    Resumable: progress is tracked in ``<out_path>.state.json``. A finished
    token is skipped without any request.

    Returns:
        The number of rows in ``out_path`` after the fetch.
    """
    out_path = Path(out_path)
    state_path = out_path.with_suffix(out_path.suffix + ".state.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if state_path.exists():
        state = json.loads(state_path.read_text())
    else:
        state = {"cursor": None, "rows": 0, "done": False}
        if window:
            if start_ts is None or end_ts is None:
                raise ValueError("window requires start_ts and end_ts")
            state.update(window_end=end_ts, start_ts=start_ts, window=window)
    if state["done"]:
        return state["rows"]

    with out_path.open("a") as fh:
        while True:
            params = {"token_id": token_id, "event_type": "TRADE", "limit": page_size}
            if "window_end" in state:
                lo = max(state["start_ts"], state["window_end"] - state["window"])
                params.update(start_time=lo, end_time=state["window_end"])
            else:
                if start_ts is not None:
                    params["start_time"] = start_ts
                if end_ts is not None:
                    params["end_time"] = end_ts
            if state["cursor"]:
                params["cursor"] = state["cursor"]
            body = client.activity(**params)
            rows = body.get("data") or []
            for row in rows:
                fh.write(json.dumps(row) + "\n")
            fh.flush()
            state["rows"] += len(rows)
            state["cursor"] = body.get("next_cursor")
            if not (rows and state["cursor"]):  # query / window exhausted
                if "window_end" in state and lo > state["start_ts"]:
                    state["window_end"], state["cursor"] = lo, None
                else:
                    state["done"] = True
            state_path.write_text(json.dumps(state))
            if verbose:
                oldest = rows[-1]["block_timestamp"] if rows else "-"
                print(
                    f"[feeds] {out_path.stem}: +{len(rows)} rows "
                    f"(total {state['rows']}, oldest {oldest})",
                    flush=True,
                )
            if state["done"]:
                return state["rows"]


def fetch_market_trades(
    market: Market | str,
    *,
    client: FeedsClient | None = None,
    out_dir: Path | str = DEFAULT_FEEDS_DIR,
    page_size: int = 1000,
    window: int | None = None,
    verbose: bool = False,
) -> dict[str, Path]:
    """Fetch all TRADE rows for every outcome token of ``market``.

    Rows are stored raw under ``<out_dir>/<slug>/<outcome>.jsonl``. With
    ``window`` (seconds), only ``[market.start_ts, market.end_ts]`` is
    fetched, in windows of that length (see :func:`fetch_token_trades`).

    Returns:
        Mapping of outcome label (lowercased) to its JSONL path.
    """
    if isinstance(market, str):
        market = get_market_by_slug(market)
    client = client or FeedsClient()
    bounds = {"start_ts": market.start_ts, "end_ts": market.end_ts} if window else {}
    paths = {}
    for outcome, token_id in zip(market.outcomes, market.token_ids):
        path = Path(out_dir) / market.slug / f"{outcome.lower()}.jsonl"
        fetch_token_trades(
            client, token_id, path,
            page_size=page_size, window=window, verbose=verbose, **bounds,
        )
        paths[outcome.lower()] = path
    return paths


def read_jsonl(path: Path | str) -> list[dict]:
    """Load a JSONL file written by :func:`fetch_token_trades`."""
    with Path(path).open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


#: Exchange contracts; the subgraph reports them as ``taker`` on the
#: OrderFilled event of a match's taker order.
CTF_EXCHANGE = "0x4bfb41d5b3570defd03c39a9a4d8de6bd8b8982e"
NEG_RISK_CTF_EXCHANGE = "0xc5d563a36ae78145c45a50134d48a1215220f80a"


def _raw(x: float) -> str:
    """USDC / share amount -> 1e6-unit integer string, as in the subgraph."""
    return str(int(round(float(x) * 1_000_000)))


def feeds_row_to_orderfilled(row: dict, exchange: str = CTF_EXCHANGE) -> dict:
    """Convert one Feeds TRADE row to a subgraph-style OrderFilled event.

    Each Feeds row is one on-chain ``OrderFilled`` log. Maker rows carry
    the match's taker in ``counterparty_address``; the taker order's own
    log has the exchange contract as ``taker``, so taker rows get
    ``exchange``. The row's ``side`` is the ``address`` wallet's side: a
    BUY gives USDC (asset ``"0"``) for shares, a SELL the reverse.

    The result also carries the ``query_side`` / ``queried_token_id``
    tags that :mod:`polycluster.events` adds.
    """
    token = str(row["token_id"])
    usdc, shares = _raw(row["amount_usdc"]), _raw(row["amount_shares"])
    if row["side"] == "BUY":
        maker_asset, taker_asset, maker_amt, taker_amt = "0", token, usdc, shares
        query_side = "taker"
    else:
        maker_asset, taker_asset, maker_amt, taker_amt = token, "0", shares, usdc
        query_side = "maker"
    order_id = row.get("order_id") or ""
    return {
        "id": row["id"],
        "timestamp": str(row["block_timestamp"]),
        "transactionHash": row["transaction_hash"],
        "orderHash": order_id if order_id.startswith("0x") else f"0x{order_id}",
        "maker": row["address"].lower(),
        "taker": (row.get("counterparty_address") or exchange).lower(),
        "makerAssetId": maker_asset,
        "takerAssetId": taker_asset,
        "makerAmountFilled": maker_amt,
        "takerAmountFilled": taker_amt,
        "fee": _raw(row.get("fee") or 0),
        "query_side": query_side,
        "queried_token_id": token,
    }


def load_market_orderfilled_events(
    market: Market | str,
    *,
    feeds_dir: Path | str = DEFAULT_FEEDS_DIR,
    start_ts: int | None = None,
    end_ts: int | None = None,
) -> list[dict]:
    """Read a market's fetched Feeds rows as subgraph-style OrderFilled events.

    Drop-in replacement for
    :func:`polycluster.events.get_market_orderfilled_events`: events are
    limited to ``[market.start_ts, market.end_ts]`` by default and sorted
    by ``(timestamp, id)``. Reads from disk only; run
    :func:`fetch_market_trades` first.
    """
    if isinstance(market, str):
        market = get_market_by_slug(market)
    start_ts = market.start_ts if start_ts is None else start_ts
    end_ts = market.end_ts if end_ts is None else end_ts
    exchange = NEG_RISK_CTF_EXCHANGE if market.raw.get("negRisk") else CTF_EXCHANGE

    events, seen = [], set()
    for outcome in market.outcomes:
        path = Path(feeds_dir) / market.slug / f"{outcome.lower()}.jsonl"
        state_path = path.with_suffix(path.suffix + ".state.json")
        if not state_path.exists() or not json.loads(state_path.read_text())["done"]:
            raise FileNotFoundError(f"incomplete Feeds fetch: {path}")
        for row in read_jsonl(path):
            ts = int(row["block_timestamp"])
            if row["id"] in seen or not start_ts <= ts <= end_ts:
                continue
            seen.add(row["id"])
            events.append(feeds_row_to_orderfilled(row, exchange))
    events.sort(key=lambda e: (int(e["timestamp"]), e["id"]))
    return events
