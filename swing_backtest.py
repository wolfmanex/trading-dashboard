"""Backtest the small-cap breakout (swing) scanner and rule variants over ~2 years of daily bars.

The live scan runs before the open, ranks every qualifying base-breakout setup in the small-cap
universe by Breakout Score, logs the top 25 and sends the top 10 to Telegram; a trade is a buy-stop at
the pivot within 10 days, exited at the stop, the measured-move target or after 40 days. This replays
that day by day, point in time:

- Universe: swing_data.py downloads every US stock now worth $100M-$10B. Each day the backtest
  estimates each stock's market cap then (today's cap scaled by the price change) and keeps the ones
  at $300M-$2B, price >= $2 and 3-month average volume >= 300k shares, then the 500 most traded by
  dollar volume, like the live Nasdaq-screener universe. Delisted stocks are missing (survivorship
  bias: it flatters the result), and share-count changes are ignored.
- Setups come from breakout_engine.analyze_breakout_setup on the bars up to the day before the
  scan; RS percentile is ranked against the day's universe; score and filters are the live ones.
- One position per ticker: a ticker with a live signal (waiting for its trigger, or in a trade) is not
  signalled again, like the live signal log.
- A 0.25% round-trip cost (spread and slippage) is charged on every trade, in R.

Not modelled: the AI grade, earnings dates, and position limits (every signal is taken).
"""
import argparse
import os
import pickle
import sys
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from breakout_backtest import _candidate_days
from breakout_engine import MAX_PIVOT_DISTANCE, analyze_breakout_setup, score_setup

ENTRY_WINDOW = 10
LOOKBACK = 260
MIN_CAP, MAX_CAP = 300_000_000, 2_000_000_000
MIN_PRICE = 2.0
MIN_AVG_SHARES = 300_000
UNIVERSE_SIZE = 500
MIN_DOLLAR_VOLUME = 5_000_000
COST_PCT = 0.0025


@dataclass(frozen=True)
class Variant:
    name: str
    top_n: int = 10                 # rank cut-off in the day's list (0 = every qualifying setup)
    min_rr: float = 3.0
    max_to_pivot: float = MAX_PIVOT_DISTANCE
    iwm: str = "any"                # any, above50, uptrend, not_down
    stage2: bool = False            # SMA50 above SMA200
    max_depth: float = 1.0
    min_atr: float = 0.0
    min_score: float = 0.0
    entry: str = "stop"             # stop = buy-stop at the pivot; close = close above the pivot on volume
    entry_rvol: float = 1.5
    target: str = "measured"        # measured, 2R, 3R, none
    trail: str = ""                 # "", be1r (stop to breakeven after +1R close), sma10, sma20 (close below)
    max_hold: int = 40
    cost: float = COST_PCT


# --------------------------------------------------------------------------- data preparation

def universe_mask(frames: dict, caps: dict, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Boolean frame (dates x tickers): in the point-in-time small-cap universe at that day's close."""
    close = pd.DataFrame({t: f["Close"] for t, f in frames.items()}).reindex(index)
    volume = pd.DataFrame({t: f["Volume"] for t, f in frames.items()}).reindex(index)
    last_close = close.ffill().iloc[-1]
    cap_now = pd.Series(caps).reindex(close.columns)
    est_cap = close * (cap_now / last_close)
    avg_shares = volume.rolling(63, min_periods=40).mean()
    dollar_volume = (close * volume).rolling(20, min_periods=15).mean()
    eligible = (est_cap >= MIN_CAP) & (est_cap <= MAX_CAP) & (close >= MIN_PRICE) & (avg_shares >= MIN_AVG_SHARES)
    ranked = dollar_volume.where(eligible).rank(axis=1, ascending=False)
    return ranked <= UNIVERSE_SIZE


def build_setups(frames: dict, caps: dict, benchmarks: dict, start_bar: int = LOOKBACK) -> pd.DataFrame:
    """Every (day, ticker) where a universe stock had a setup passing the loosest variant's filters."""
    iwm = benchmarks["IWM"]["Close"]
    index = iwm.index
    members = universe_mask(frames, caps, index)
    close_all = pd.DataFrame({t: f["Close"] for t, f in frames.items()}).reindex(index)
    rs = (close_all / close_all.shift(63) - 1).sub(iwm / iwm.shift(63) - 1, axis=0)
    rs_pct = rs.where(members).rank(axis=1, pct=True)
    first_day = index[start_bar]

    rows = []
    for n, (ticker, df) in enumerate(frames.items()):
        if ticker in benchmarks:
            continue
        df = df.loc[df.index.isin(index)]
        if len(df) <= 130:
            continue
        sma50, sma200 = df["Close"].rolling(50).mean(), df["Close"].rolling(200).mean()
        in_universe = members[ticker].reindex(df.index).fillna(False).to_numpy()
        for t in _candidate_days(df, 1.95, MIN_DOLLAR_VOLUME * 0.9):
            day = df.index[t]
            if day < first_day or t >= len(df) - 1 or not in_universe[t]:
                continue
            setup = analyze_breakout_setup(df.iloc[max(0, t + 1 - LOOKBACK):t + 1], iwm)
            if not setup or setup["avg_dollar_volume"] < MIN_DOLLAR_VOLUME or not setup["above_sma_50"]:
                continue
            if not -0.02 <= setup["distance_to_pivot"] <= MAX_PIVOT_DISTANCE or setup["reward_risk"] < 2.0:
                continue
            if setup["atr_pct"] < 0.015:
                continue
            pct = rs_pct.at[day, ticker]
            rows.append({
                "date": day, "ticker": ticker, "bar": t,
                "score": score_setup(setup, float(pct) if pd.notna(pct) else 0.5),
                "stage2": bool(sma50.iloc[t] > sma200.iloc[t]) if pd.notna(sma200.iloc[t]) else False,
                **{k: setup[k] for k in ("pivot", "stop", "target", "reward_risk", "distance_to_pivot",
                                          "base_depth", "atr_pct", "rvol", "base_bars", "relative_strength")},
            })
        if n % 100 == 0:
            print(f"setups: {n}/{len(frames)} tickers, {len(rows)} rows", file=sys.stderr)
    setups = pd.DataFrame(rows)
    regime = iwm_regimes(iwm)
    setups["iwm_above50"] = setups["date"].map(regime["above50"])
    setups["iwm_label"] = setups["date"].map(regime["label"])
    return setups


def iwm_regimes(close: pd.Series) -> pd.DataFrame:
    """classify_regime's label for every day, vectorized."""
    sma50, sma200 = close.rolling(50).mean(), close.rolling(200).mean()
    rising = sma50 > sma50.shift(10)
    label = np.where((close > sma50) & (sma50 > sma200) & rising, "Uptrend",
                     np.where((close < sma50) & (sma50 < sma200) & ~rising, "Downtrend", "Mixed"))
    return pd.DataFrame({"above50": close > sma50, "label": label}, index=close.index)


# --------------------------------------------------------------------------- simulation

def simulate(arrays: dict, t: int, pivot: float, stop: float, target_mm: float, v: Variant) -> dict:
    """Play one signal (setup measured on bar t, scan before bar t+1) forward. Always returns the bar the
    signal stops blocking the ticker ("free"), plus the trade when one was taken."""
    o, h, l, c, vol, sma10, sma20, avgvol = (arrays[k] for k in ("o", "h", "l", "c", "v", "sma10", "sma20", "avgvol"))
    last = len(c) - 1
    entry_i = None
    window_end = min(t + ENTRY_WINDOW, last)
    for i in range(t + 1, window_end + 1):
        if o[i] <= stop or (l[i] <= stop and h[i] < pivot):
            return {"free": i}
        if v.entry == "stop" and h[i] >= pivot:
            entry_i, entry = i, max(o[i], pivot)
            break
        if v.entry == "close" and c[i] > pivot and c[i] <= pivot * 1.05 and avgvol[i - 1] > 0 \
                and vol[i] >= v.entry_rvol * avgvol[i - 1]:
            entry_i, entry = i, c[i]
            break
        if v.entry == "close" and l[i] <= stop:
            return {"free": i}
    if entry_i is None or entry <= stop:
        return {"free": window_end}

    risk = entry - stop
    if v.target == "measured":
        target = target_mm
    elif v.target == "none":
        target = np.inf
    else:
        target = entry + float(v.target[:-1]) * risk
    current_stop = stop
    start = entry_i if v.entry == "stop" else entry_i + 1
    exit_i, exit_price, outcome = None, None, None
    for i in range(start, min(entry_i + v.max_hold, last) + 1):
        same_bar = i == entry_i
        if l[i] <= current_stop:
            exit_price = current_stop if same_bar else min(o[i], current_stop)
            exit_i, outcome = i, "Stop" if current_stop == stop else "Trail"
            break
        if h[i] >= target:
            exit_price = max(entry if same_bar else o[i], target)
            exit_i, outcome = i, "Target"
            break
        if v.trail == "be1r" and c[i] >= entry + risk:
            current_stop = max(current_stop, entry)
        if v.trail in ("sma10", "sma20") and not same_bar:
            line = sma10[i] if v.trail == "sma10" else sma20[i]
            if c[i] < line:
                exit_i, exit_price, outcome = i, c[i], "Trail"
                break
    if exit_i is None:
        exit_i = min(entry_i + v.max_hold, last)
        exit_price = c[exit_i]
        outcome = "Time exit" if exit_i == entry_i + v.max_hold else "Open"
    r = (exit_price - entry) / (entry - stop) - v.cost * entry / (entry - stop)
    return {"free": exit_i, "entry_i": entry_i, "exit_i": exit_i, "entry": entry, "stop": stop,
            "exit": exit_price, "outcome": outcome, "R": r, "ret": exit_price / entry - 1 - v.cost}


def select(setups: pd.DataFrame, v: Variant) -> pd.DataFrame:
    """The day's ranked list under the variant's filters, cut to its top N."""
    s = setups[(setups["reward_risk"] >= v.min_rr) & (setups["distance_to_pivot"] <= v.max_to_pivot)
               & (setups["base_depth"] <= v.max_depth) & (setups["atr_pct"] >= v.min_atr)
               & (setups["score"] >= v.min_score)]
    if v.stage2:
        s = s[s["stage2"]]
    if v.iwm == "above50":
        s = s[s["iwm_above50"] == True]  # noqa: E712
    elif v.iwm == "uptrend":
        s = s[s["iwm_label"] == "Uptrend"]
    elif v.iwm == "not_down":
        s = s[s["iwm_label"] != "Downtrend"]
    s = s.sort_values(["date", "score", "reward_risk"], ascending=[True, False, False]).copy()
    s["rank"] = s.groupby("date").cumcount() + 1
    return s[s["rank"] <= v.top_n] if v.top_n else s


def run_variant(setups: pd.DataFrame, arrays: dict, v: Variant) -> pd.DataFrame:
    """Signals in date order; a ticker with a live signal or open trade is skipped, like the live log."""
    trades = []
    for ticker, group in select(setups, v).groupby("ticker"):
        a = arrays[ticker]
        free_after = -1
        for row in group.itertuples():
            if row.bar <= free_after:
                continue
            result = simulate(a, row.bar, row.pivot, row.stop, row.target, v)
            free_after = result["free"]
            if "entry_i" in result:
                trades.append({
                    "ticker": ticker, "signal_date": row.date, "entry_date": a["dates"][result["entry_i"]],
                    "exit_date": a["dates"][result["exit_i"]], "rank": row.rank, "score": row.score,
                    "rr": row.reward_risk, "iwm_label": row.iwm_label, "iwm_above50": row.iwm_above50,
                    "hold": result["exit_i"] - result["entry_i"],
                    **{k: result[k] for k in ("entry", "stop", "exit", "outcome", "R", "ret")},
                })
    return pd.DataFrame(trades)


def ticker_arrays(frames: dict) -> dict:
    arrays = {}
    for ticker, df in frames.items():
        c = df["Close"]
        arrays[ticker] = {
            "o": df["Open"].to_numpy(float), "h": df["High"].to_numpy(float), "l": df["Low"].to_numpy(float),
            "c": c.to_numpy(float), "v": df["Volume"].to_numpy(float),
            "sma10": c.rolling(10).mean().to_numpy(float), "sma20": c.rolling(20).mean().to_numpy(float),
            "avgvol": df["Volume"].rolling(50).mean().to_numpy(float), "dates": df.index,
        }
    return arrays


# --------------------------------------------------------------------------- reporting

def summarize(trades: pd.DataFrame) -> dict:
    closed = trades[trades["outcome"] != "Open"] if not trades.empty else trades
    if closed.empty:
        return {"trades": 0}
    r = closed["R"]
    wins, losses = r[r > 0].sum(), -r[r < 0].sum()
    equity = r.cumsum()
    return {
        "trades": len(closed),
        "win%": round(100 * (r > 0).mean(), 1),
        "avg R": round(r.mean(), 3),
        "total R": round(r.sum(), 1),
        "t": round(r.mean() / (r.std(ddof=1) / np.sqrt(len(r))), 2) if len(r) > 2 and r.std() > 0 else None,
        "PF": round(wins / losses, 2) if losses > 0 else None,
        "avg ret%": round(100 * closed["ret"].mean(), 2),
        "max DD R": round(float((equity.cummax() - equity).max()), 1),
        "hold d": round(closed["hold"].mean(), 1),
        "target%": round(100 * (closed["outcome"] == "Target").mean(), 0),
        "stop%": round(100 * (closed["outcome"] == "Stop").mean(), 0),
    }


def by_period(trades: pd.DataFrame) -> dict:
    """Average R per half-year of entry, to see whether a result holds up over time."""
    closed = trades[trades["outcome"] != "Open"]
    if closed.empty:
        return {}
    half = pd.to_datetime(closed["entry_date"]).dt.year.astype(str) + "H" + \
        ((pd.to_datetime(closed["entry_date"]).dt.month > 6) + 1).astype(str)
    return {k: f"{g['R'].mean():+.2f} ({len(g)})" for k, g in closed.groupby(half)}


def table(rows: list) -> str:
    frame = pd.DataFrame(rows).fillna("")
    head = "| " + " | ".join(frame.columns) + " |"
    sep = "|" + "|".join("---" for _ in frame.columns) + "|"
    body = ["| " + " | ".join(str(x) for x in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([head, sep, *body])


BASE = Variant("Live rules (top 10)")
VARIANTS = [
    BASE,
    replace(BASE, name="Top 3", top_n=3),
    replace(BASE, name="Top 5", top_n=5),
    replace(BASE, name="Top 25 (all logged)", top_n=25),
    replace(BASE, name="Every qualifier", top_n=0),
    replace(BASE, name="IWM above 50-day", iwm="above50"),
    replace(BASE, name="IWM uptrend only", iwm="uptrend"),
    replace(BASE, name="IWM not in downtrend", iwm="not_down"),
    replace(BASE, name="R:R >= 2", min_rr=2.0),
    replace(BASE, name="R:R >= 4", min_rr=4.0),
    replace(BASE, name="Within 3% of pivot", max_to_pivot=0.03),
    replace(BASE, name="SMA50 > SMA200", stage2=True),
    replace(BASE, name="Base depth <= 20%", max_depth=0.20),
    replace(BASE, name="ATR >= 3%", min_atr=0.03),
    replace(BASE, name="Close-confirmed entry (RVOL 1.5)", entry="close"),
    replace(BASE, name="Target 2R", target="2R"),
    replace(BASE, name="Target 3R", target="3R"),
    replace(BASE, name="Breakeven stop after +1R", trail="be1r"),
    replace(BASE, name="No target, exit close < 10-day avg", target="none", trail="sma10"),
    replace(BASE, name="No target, exit close < 20-day avg", target="none", trail="sma20"),
    replace(BASE, name="Max hold 20 days", max_hold=20),
    replace(BASE, name="Max hold 60 days", max_hold=60),
    replace(BASE, name="R:R >= 2 and ATR >= 3%", min_rr=2.0, min_atr=0.03),
    replace(BASE, name="R:R >= 2, exit close < 20-day avg", min_rr=2.0, target="none", trail="sma20"),
    replace(BASE, name="R:R >= 2, max hold 20 days", min_rr=2.0, max_hold=20),
]


def control_return(trades: pd.DataFrame, close: pd.DataFrame, members: pd.DataFrame) -> float | None:
    """Survivorship check: the median universe stock's return over each trade's own days, averaged.

    The universe is today's survivors, so simply holding a typical member already makes money; a rule
    only has an edge if its trades beat this, not merely zero."""
    closed = trades[trades["outcome"] != "Open"]
    if closed.empty:
        return None
    position = {day: i for i, day in enumerate(close.index)}
    prices, in_universe = close.to_numpy(), members.to_numpy()
    out = []
    for entry, exit_ in zip(closed["entry_date"], closed["exit_date"]):
        i, j = position[entry], position[exit_]
        held = in_universe[i - 1]
        out.append(np.nanmedian(prices[j, held] / prices[i - 1, held] - 1))
    return round(100 * float(np.mean(out)), 2)


def report(setups: pd.DataFrame, arrays: dict, variants: list, close: pd.DataFrame = None,
           members: pd.DataFrame = None) -> tuple:
    rows, all_trades = [], {}
    for v in variants:
        trades = run_variant(setups, arrays, v)
        all_trades[v.name] = trades
        summary = summarize(trades) if not trades.empty else {"trades": 0}
        if close is not None and not trades.empty:
            summary["control ret%"] = control_return(trades, close, members)
        rows.append({"Variant": v.name, **summary, **(by_period(trades) if not trades.empty else {})})
        print(f"{v.name}: {summary}", file=sys.stderr)
    return rows, all_trades


def breakdown(trades: pd.DataFrame, column: str, bins=None, labels=None) -> list:
    closed = trades[trades["outcome"] != "Open"].copy()
    key = pd.cut(closed[column], bins=bins, labels=labels) if bins is not None else closed[column]
    return [{column: str(k), **summarize(g)} for k, g in closed.groupby(key, observed=True)]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", required=True, help="swing_data.py output")
    parser.add_argument("--out", default="swing-results")
    parser.add_argument("--setups-cache", default="")
    args = parser.parse_args(argv)

    from swing_data import decode
    with open(args.data, "rb") as handle:
        frames, caps = decode(handle.read())
    benchmarks = {t: frames.pop(t) for t in ("IWM", "SPY") if t in frames}
    iwm_index = benchmarks["IWM"].index
    frames = {t: f for t, f in frames.items() if caps.get(t)}

    if args.setups_cache and os.path.exists(args.setups_cache):
        setups = pd.read_pickle(args.setups_cache)
    else:
        setups = build_setups(frames, caps, benchmarks)
        if args.setups_cache:
            setups.to_pickle(args.setups_cache)
    arrays = ticker_arrays({t: f.loc[f.index.isin(iwm_index)] for t, f in frames.items()})

    os.makedirs(args.out, exist_ok=True)
    close = pd.DataFrame({t: f["Close"] for t, f in frames.items()}).reindex(iwm_index)
    members = universe_mask(frames, caps, iwm_index)
    rows, all_trades = report(setups, arrays, VARIANTS, close, members)
    base = all_trades[BASE.name]
    iwm = benchmarks["IWM"]["Close"]
    start = iwm_index[LOOKBACK]
    lines = [
        "# Small-cap swing backtest",
        "",
        f"Signals {start:%Y-%m-%d} to {iwm_index[-1]:%Y-%m-%d}, {len(frames)} stocks downloaded, "
        f"{setups['ticker'].nunique()} had a setup. IWM {iwm.loc[start]:.2f} -> {iwm.iloc[-1]:.2f} "
        f"({iwm.iloc[-1] / iwm.loc[start] - 1:+.1%}). Costs {COST_PCT:.2%} round trip.",
        "",
        "## Variants",
        "",
        "R is after costs. 'avg ret%' is the trades' average return; 'control ret%' is what the median stock in",
        "the universe returned over the same days (the survivorship check): a rule with an edge beats it.",
        "",
        table(rows),
        "",
        "## Live rules by rank in the day's list",
        "",
        table(breakdown(all_trades["Top 25 (all logged)"], "rank", [0, 3, 5, 10, 25], ["1-3", "4-5", "6-10", "11-25"])),
        "",
        "## Live rules by Breakout Score",
        "",
        table(breakdown(base, "score", [0, 50, 60, 70, 80, 100])),
        "",
        "## Live rules by IWM trend",
        "",
        table(breakdown(base, "iwm_label")),
        "",
        "## Live rules by reward/risk",
        "",
        table(breakdown(base, "rr", [0, 4, 6, 10, 100])),
    ]
    with open(os.path.join(args.out, "report.md"), "w") as handle:
        handle.write("\n".join(lines) + "\n")
    pd.concat({k: t for k, t in all_trades.items() if not t.empty}, names=["variant"]).to_csv(
        os.path.join(args.out, "trades.csv"))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
