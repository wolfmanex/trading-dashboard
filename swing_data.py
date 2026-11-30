"""Download ~3 years of daily bars for a wide small-cap universe, for the swing backtest (swing_backtest.py).

Run in GitHub Actions (.github/workflows/swing-backtest.yml), where Yahoo and Nasdaq answer. The data
is stored compactly (prices in cents, delta-encoded, xz-compressed) so it can also be printed into the
job log and rebuilt elsewhere with `python swing_data.py decode LOG OUT`.

The universe is deliberately wider than the live scan's ($300M-$2B today): every US stock now worth
$100M-$10B, so stocks that were small caps in the past and have since grown or shrunk are included.
The backtest then rebuilds a point-in-time small-cap universe day by day from estimated past market
caps. Stocks that were delisted (bankrupt, acquired) are still missing: a survivorship bias.
"""
import argparse
import base64
import io
import lzma
import re
import sys

import numpy as np
import pandas as pd

WIDE_MIN_CAP = 100_000_000
WIDE_MAX_CAP = 10_000_000_000
WIDE_MIN_PRICE = 1.0
WIDE_MIN_VOLUME = 100_000
WIDE_LIMIT = 1500
BENCHMARKS = ["IWM", "SPY"]
MARKER = "SWINGDATA"
LINE_CHARS = 60_000


def wide_universe() -> dict:
    """{ticker: market cap today} for the widest small/mid-cap band, most traded first."""
    from smallcap_screener import fetch_nasdaq_screener, parse_nasdaq_rows

    rows = parse_nasdaq_rows(
        fetch_nasdaq_screener(), limit=WIDE_LIMIT, min_market_cap=WIDE_MIN_CAP, max_market_cap=WIDE_MAX_CAP,
        min_price=WIDE_MIN_PRICE, min_volume=WIDE_MIN_VOLUME,
    )
    return {ticker: info["market_cap"] for ticker, info in rows.items()}


def download(tickers: list, period: str = "3y", chunk: int = 200) -> dict:
    import yfinance as yf

    frames = {}
    for start in range(0, len(tickers), chunk):
        batch_tickers = tickers[start:start + chunk]
        batch = yf.download(batch_tickers, period=period, interval="1d", group_by="ticker",
                            auto_adjust=False, progress=False, threads=True)
        for ticker in batch_tickers:
            try:
                frame = batch[ticker][["Open", "High", "Low", "Close", "Volume"]].dropna()
            except KeyError:
                continue
            if len(frame) > 0:
                frames[ticker] = frame
        print(f"downloaded {min(start + chunk, len(tickers))}/{len(tickers)}", file=sys.stderr)
    return frames


def encode(frames: dict, caps: dict) -> bytes:
    """Pack {ticker: OHLCV frame} on a common date index into xz-compressed npz bytes."""
    dates = sorted(set().union(*(frame.index for frame in frames.values())))
    index = pd.DatetimeIndex(dates)
    tickers = sorted(frames)
    prices = np.zeros((len(tickers), len(index), 4), dtype=np.int64)
    volume = np.zeros((len(tickers), len(index)), dtype=np.int64)
    for row, ticker in enumerate(tickers):
        frame = frames[ticker].reindex(index)
        prices[row] = np.nan_to_num(np.round(frame[["Open", "High", "Low", "Close"]].to_numpy() * 100)).astype(np.int64)
        volume[row] = np.nan_to_num(np.round(frame["Volume"].to_numpy() / 100)).astype(np.int64)
    # Deltas along time compress far better than raw prices; zeros mark missing bars.
    deltas = np.diff(prices, axis=1, prepend=0).astype(np.int32)
    buffer = io.BytesIO()
    np.savez(buffer, tickers=np.array(tickers, dtype="U12"), dates=np.array(index.strftime("%Y-%m-%d"), dtype="U10"),
             caps=np.array([caps.get(ticker) or 0 for ticker in tickers], dtype=np.float64),
             deltas=deltas, volume=volume.astype(np.int32))
    return lzma.compress(buffer.getvalue(), preset=9)


def decode(blob: bytes) -> tuple:
    """Return ({ticker: OHLCV frame}, {ticker: market cap today}) from encode()'s bytes."""
    data = np.load(io.BytesIO(lzma.decompress(blob)), allow_pickle=False)
    index = pd.DatetimeIndex(pd.to_datetime(data["dates"]))
    prices = np.cumsum(data["deltas"].astype(np.int64), axis=1) / 100.0
    frames, caps = {}, {}
    for row, ticker in enumerate(data["tickers"]):
        frame = pd.DataFrame(prices[row], index=index, columns=["Open", "High", "Low", "Close"])
        frame["Volume"] = data["volume"][row].astype(np.float64) * 100
        frame = frame[frame["Close"] > 0]
        if not frame.empty:
            frames[str(ticker)] = frame
            caps[str(ticker)] = float(data["caps"][row])
    return frames, caps


def blob_from_log(text: str) -> bytes:
    """Rebuild the data from a job log that printed it with print_blob()."""
    pieces = {}
    for match in re.finditer(rf"{MARKER} (\d+) ([A-Za-z0-9+/=]+)", text):
        pieces[int(match.group(1))] = match.group(2)
    return base64.b64decode("".join(pieces[i] for i in sorted(pieces)))


def print_blob(blob: bytes) -> None:
    text = base64.b64encode(blob).decode()
    for i, start in enumerate(range(0, len(text), LINE_CHARS)):
        print(f"{MARKER} {i} {text[start:start + LINE_CHARS]}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    get = sub.add_parser("download")
    get.add_argument("--out", required=True)
    get.add_argument("--period", default="3y")
    get.add_argument("--print", action="store_true", help="also print the data into the log")
    dec = sub.add_parser("decode")
    dec.add_argument("log")
    dec.add_argument("out")
    args = parser.parse_args(argv)

    if args.command == "download":
        caps = wide_universe()
        print(f"universe: {len(caps)} stocks", file=sys.stderr)
        frames = download(list(caps) + BENCHMARKS, args.period)
        blob = encode(frames, caps)
        with open(args.out, "wb") as handle:
            handle.write(blob)
        print(f"{len(frames)} tickers, {len(blob) / 1e6:.1f} MB", file=sys.stderr)
        if args.print:
            print_blob(blob)
    else:
        with open(args.log, encoding="utf-8", errors="replace") as handle:
            blob = blob_from_log(handle.read())
        with open(args.out, "wb") as handle:
            handle.write(blob)
        frames, _ = decode(blob)
        print(f"{len(frames)} tickers decoded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
