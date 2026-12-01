"""Fetch every labeled market's TRADE rows from the Goldsky Feeds API.

Markets are the union of slugs in the label JSONs. Rows land in
cache/feeds/<slug>/<outcome>.jsonl (see polycluster.feeds); the fetch is
resumable, so re-running only pays for what is still missing. New fetches
cover only each market's [start, close] window, in WINDOW-sized chunks.

Markets are processed smallest-volume first, a few at a time, and no new
market is started once the rows on disk would cost more than BUDGET_USD.

Usage:
    python scripts/fetch_feeds_markets.py
"""

import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from polycluster.feeds import (  # noqa: E402
    DEFAULT_FEEDS_DIR, USD_PER_ROW, FeedsClient, fetch_market_trades, load_api_key,
)
from polycluster.markets import get_market_by_slug  # noqa: E402

LABEL_FILES = ["positive_pairs", "known_insider_pairs", "known_noninsider_pairs"]
BUDGET_USD = 40.0
WORKERS = 3
#: Time-window size for new fetches; unbounded queries on big tokens 502.
WINDOW = 3 * 86400

lock = threading.Lock()


def rows_on_disk() -> int:
    return sum(
        json.loads(p.read_text())["rows"] for p in DEFAULT_FEEDS_DIR.glob("*/*.state.json")
    )


def main() -> None:
    slugs = sorted({
        p["market_slug"]
        for f in LABEL_FILES
        for p in json.loads((ROOT / "cache" / f"{f}.json").read_text())
    })
    markets = []
    for slug in slugs:
        try:
            m = get_market_by_slug(slug)
        except requests.HTTPError as e:
            print(f"skip {slug}: gamma {e.response.status_code}", flush=True)
            continue
        markets.append(m)
    markets.sort(key=lambda m: float(m.raw.get("volumeNum") or 0))
    print(f"{len(markets)} markets to fetch", flush=True)

    key = load_api_key()
    t0 = time.time()

    def run(m):
        with lock:
            spent = rows_on_disk() * USD_PER_ROW
        if spent > BUDGET_USD:
            return m.slug, "skipped (budget)", 0
        client = FeedsClient(key)
        fetch_market_trades(m, client=client, window=WINDOW)
        return m.slug, "done", client.n_rows

    with ThreadPoolExecutor(WORKERS) as pool:
        futures = {pool.submit(run, m): m.slug for m in markets}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                slug, status, billed = fut.result()
            except Exception as e:  # keep the other markets going; re-run to retry
                slug, status, billed = futures[fut], f"FAILED: {e}", 0
            total = rows_on_disk()
            print(
                f"[{i}/{len(markets)}] {slug}: {status}, +{billed} billed rows | "
                f"on disk {total:,} rows ≈ ${total * USD_PER_ROW:.2f} | "
                f"{(time.time() - t0) / 60:.1f} min",
                flush=True,
            )


if __name__ == "__main__":
    main()
