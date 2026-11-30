"""Backtest large-cap day-trade breakout variants on the last ~60 days of 5-minute bars.

Live alerts teach us ~15 trades a day; this replays every stock in the large-cap universe on every
day Yahoo still has 5-minute bars for (about 60 days), so a rule change can be judged on thousands of
trades in minutes. Run it in GitHub Actions (.github/workflows/daytrade-backtest.yml), where Yahoo
answers; it writes a Markdown report and a CSV of every variant's trades.

Each variant is one entry rule (which level, how the entry is taken), one set of filters and one exit
rule. Everything is decided from bars that had closed by then (point in time):

- Trigger: the high of the first 5, 15 or 30 minutes (OR5/OR15/OR30), the pre-market high (PMH) or the
  prior day's high (PDH), live from the end of the range (from the open for PMH and PDH).
- Entry mode: "poll" checks only at the quarter hours like the live alert loop and buys the close
  there; "close" buys the close of the first 5-minute bar through the trigger; "stop" is a buy-stop
  order resting at the trigger, filled at the trigger (or the bar's open if it gaps over it), with the
  filters checked on the bar before.
- Filters: RVOL (volume so far vs the prior days through the same minute), above VWAP, average daily
  range (ATR) %, dollar volume, how far through the trigger, SPY not down 0.5% and above its VWAP.
- Stop and target as in the live engine (entry-based, structural stop bounded by 0.5-1 ATR, 2R), or
  variants; exits at the stop/target, otherwise per the exit rule: "flat" at the close, or "hold" =
  overnight only while in profit, at most 5 days (the live rule).

Not modelled: earnings dates (the live rule exits before them), the AI grade and the track-record
score adjustment, and today's universe is used for the whole period (a mild survivorship bias).
A 0.05% round-trip cost is charged on every trade.
"""
import argparse
import itertools
import os
import sys
from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd

from daytrade_engine import split_sessions

SLOTS = 78                     # 5-minute bars from 9:30 to 16:00
OPEN_MINUTE = 9 * 60 + 30
LAST_ENTRY_MINUTE = 15 * 60 + 30
COST_PCT = 0.0005              # round trip, as a fraction of the entry price
MIN_PRIOR_DAYS = 3


@dataclass(frozen=True)
class Variant:
    trigger: str = "OR30"          # OR5, OR15, OR30, PMH, PDH
    mode: str = "poll"             # poll, close, stop
    min_rvol: float = 2.0
    min_atr_pct: float = 1.5
    max_ext_pct: float = 1.0       # how far through the trigger an entry may be
    spy_filter: bool = True
    first_entry_minute: int = 0    # minutes after the open before entries are allowed (on top of the range)
    stop: str = "live"             # live, atr0.5, atr1
    target_r: float = 2.0          # 0 = no target
    exit: str = "hold"             # hold, flat

    @property
    def name(self) -> str:
        parts = [self.trigger, self.mode, f"rvol{self.min_rvol:g}", f"atr{self.min_atr_pct:g}", f"ext{self.max_ext_pct:g}",
                 "spy" if self.spy_filter else "nospy", f"stop-{self.stop}",
                 f"{self.target_r:g}R" if self.target_r else "noTarget", self.exit]
        if self.first_entry_minute:
            parts.append(f"from+{self.first_entry_minute}m")
        return " ".join(parts)


LIVE_OLD = Variant(trigger="OR30", mode="poll", min_rvol=1.5, min_atr_pct=0, max_ext_pct=1.5, spy_filter=False, exit="flat")
LIVE_27NOV = Variant()
# Live since 30 Nov 2026: prior-day-high breakouts in 2.5%+ ATR stocks, no entries before 10:30.
LIVE_NOW = Variant(trigger="PDH", mode="poll", min_atr_pct=2.5, first_entry_minute=60)


# ---------------------------------------------------------------------------------------------------
# Per-day arrays


def slot_count(bar_minutes: int) -> int:
    return -(-390 // bar_minutes)   # 78 five-minute bars, 7 hourly bars (the last one 30 minutes)


def _slot_array(frame: pd.DataFrame, column: str, bar_minutes: int = 5) -> np.ndarray:
    """One column of the regular session by bar slot (NaN where a bar is missing)."""
    slots_total = slot_count(bar_minutes)
    out = np.full(slots_total, np.nan)
    if frame.empty:
        return out
    minutes = np.array([ts.hour * 60 + ts.minute for ts in frame.index])
    slots = (minutes - OPEN_MINUTE) // bar_minutes
    keep = (slots >= 0) & (slots < slots_total)
    out[slots[keep]] = frame[column].to_numpy(dtype=float)[keep]
    return out


def prepare_days(bars: pd.DataFrame, bar_minutes: int = 5) -> list:
    """Per-day dicts of 78-slot arrays (open, high, low, close, volume, cumulative volume, VWAP) plus the
    pre-market high/low, oldest first."""
    days = []
    for day, parts in split_sessions(bars).items():
        regular = parts["regular"]
        slots_total = slot_count(bar_minutes)
        if len(regular) < slots_total * 0.8:
            continue   # half days and gaps in the data
        o, h, l, c = (_slot_array(regular, col, bar_minutes) for col in ("Open", "High", "Low", "Close"))
        v = np.nan_to_num(_slot_array(regular, "Volume", bar_minutes))
        c = pd.Series(c).ffill().to_numpy()
        h = np.where(np.isnan(h), c, h)
        l = np.where(np.isnan(l), c, l)
        o = np.where(np.isnan(o), c, o)
        typical = (h + l + c) / 3
        cum_v = np.cumsum(v)
        vwap = np.divide(np.cumsum(typical * v), cum_v, out=np.full(slots_total, np.nan), where=cum_v > 0)
        pm = parts["premarket"]
        days.append({
            "date": day.isoformat(), "bar": bar_minutes, "open": o, "high": h, "low": l, "close": c, "cum_volume": cum_v, "vwap": vwap,
            "pm_high": float(pm["High"].max()) if not pm.empty else None,
            "pm_low": float(pm["Low"].min()) if not pm.empty else None,
            "day_high": float(np.nanmax(h)), "day_low": float(np.nanmin(l)), "day_close": float(c[-1]),
            "dollar_volume": float(np.nansum(c * v)),
        })
    return days


def spy_context(days: list) -> dict:
    """{date: (change % from the prior close per slot, above-VWAP per slot)} for the benchmark."""
    context = {}
    for previous, day in zip(days, days[1:]):
        change = (day["close"] / previous["day_close"] - 1) * 100
        context[day["date"]] = (change, day["close"] > day["vwap"])
    return context


# ---------------------------------------------------------------------------------------------------
# Simulation


def _stop_level(variant: Variant, entry: float, atr: float, structural: list) -> float:
    if variant.stop == "atr0.5":
        risk = 0.5 * atr
    elif variant.stop == "atr1":
        risk = 1.0 * atr
    else:   # live: the tightest structural level leaving 0.5 ATR, never more than 1 ATR; 0.5-3% of the entry
        min_risk = max(0.5 * atr, entry * 0.005)
        max_risk = max(min(max(1.0 * atr, min_risk), entry * 0.03), min_risk)
        valid = [level for level in structural if level is not None and np.isfinite(level) and level <= entry - min_risk]
        stop = max(max(valid) if valid else entry - min_risk, entry - max_risk)
        return stop
    risk = min(max(risk, entry * 0.005), entry * 0.03)
    return entry - risk


def _play_out(days: list, start_day: int, start_slot: int, entry: float, stop: float, target: float,
              exit_rule: str, max_hold_days: int = 5) -> tuple:
    """(outcome, exit price, trading days held) from slot start_slot of day start_day onward.

    Stop or target within the day (the stop first when one bar reaches both; a bar opening through a
    level fills at its open). At each close: "flat" exits there; "hold" exits when not in profit
    (Bell) or after max_hold_days (Time) and otherwise carries the trade to the next day.
    """
    price = entry
    for offset in range(0, max_hold_days + 1):
        index = start_day + offset
        if index >= len(days):
            return "Open", price, offset - 1   # ran out of data; marked at the last close
        day = days[index]
        for slot in range(start_slot if offset == 0 else 0, len(day["close"])):
            bar_open, high, low = day["open"][slot], day["high"][slot], day["low"][slot]
            if low <= stop:
                return "Stop", min(stop, bar_open), offset
            if target and high >= target:
                return "Target", max(target, bar_open), offset
            price = day["close"][slot]
        if exit_rule == "flat":
            return "Close", price, offset
        if offset == max_hold_days:
            return "Time", price, offset
        if price <= entry:
            return "Bell", price, offset
    return "Time", price, max_hold_days


def simulate_ticker(ticker: str, days: list, variant: Variant, spy: dict, min_dollar_volume: float = 100e6) -> list:
    """Every trade the variant takes on one stock (at most one per day)."""
    trades = []
    if not days:
        return trades
    bar = days[0]["bar"]
    range_minutes = int(variant.trigger[2:]) if variant.trigger.startswith("OR") else 0
    if range_minutes % bar:
        return trades   # the range doesn't fit these bars (e.g. OR15 on hourly bars)
    range_slots = range_minutes // bar
    for index in range(MIN_PRIOR_DAYS, len(days)):
        day, prior = days[index], days[max(0, index - 5):index]
        if np.mean([p["dollar_volume"] for p in prior]) < min_dollar_volume:
            continue
        closes = [p["day_close"] for p in days[max(0, index - 6):index]]
        ranges = [max(p["day_high"], pc) - min(p["day_low"], pc) for p, pc in zip(prior, closes)]
        atr = float(np.mean(ranges[-5:]))
        if day["close"][0] <= 0 or atr / day["close"][0] * 100 < variant.min_atr_pct:
            continue
        baseline = np.mean([p["cum_volume"] for p in prior], axis=0)
        rvol = np.divide(day["cum_volume"], baseline, out=np.zeros(len(baseline)), where=baseline > 0)

        if variant.trigger.startswith("OR"):
            trigger = float(np.max(day["high"][:range_slots]))
            structural_low = float(np.min(day["low"][:range_slots]))
        elif variant.trigger == "PMH":
            if day["pm_high"] is None:
                continue
            trigger, structural_low = day["pm_high"], day["pm_low"]
        else:
            trigger, structural_low = prior[-1]["day_high"], None
        first_slot = max(range_slots, -(-variant.first_entry_minute // bar))
        last_slot = (LAST_ENTRY_MINUTE - OPEN_MINUTE) // bar
        spy_change, spy_above = spy.get(day["date"], (None, None))

        for slot in range(first_slot, last_slot):
            # The bar whose close decides (poll/close) or the bar before the fill (stop).
            decide = slot if variant.mode in ("poll", "close") else slot - 1
            if decide < 0:
                continue
            if variant.mode == "poll" and bar == 5 and (slot + 1) % 3 != 0:
                continue   # quarter hours: the bars ending at :15, :30, :45 and :00
            if variant.mode == "poll" and (slot + 1) * bar < 30:
                continue   # the live loop starts alerting at 10:00
            close = day["close"][decide]
            if variant.mode == "stop":
                if close > trigger:
                    break   # already through before the order could rest; no chase
                if day["high"][slot] < trigger:
                    continue
                entry = max(trigger, day["open"][slot])
            else:
                if close <= trigger:
                    continue
                entry = close
            if entry > trigger * (1 + variant.max_ext_pct / 100):
                break   # through too far: this stock is skipped today
            if rvol[decide] < variant.min_rvol or not close > day["vwap"][decide]:
                continue
            if variant.spy_filter and spy_change is not None:
                if spy_change[decide] <= -0.5 or not spy_above[decide]:
                    continue
            stop = _stop_level(variant, entry, atr, [structural_low, day["vwap"][decide]])
            risk = entry - stop
            if risk <= 0:
                break
            target = entry + variant.target_r * risk if variant.target_r else None
            # The fill bar's low may come before or after the fill. On 5-minute bars count it as stopped
            # (conservative); on hourly bars only if the bar also closed under the stop.
            fill_bar_stopped = day["low"][slot] <= stop if bar == 5 else day["close"][slot] <= stop
            if variant.mode == "stop" and fill_bar_stopped:
                outcome, exit_price, held = "Stop", stop, 0
            else:
                outcome, exit_price, held = _play_out(days, index, slot + 1, entry, stop, target, variant.exit)
            r = (exit_price - entry) / risk - COST_PCT * entry / risk
            trades.append({
                "Variant": variant.name, "Ticker": ticker, "Date": day["date"],
                "Time": f"{(OPEN_MINUTE + (slot + 1) * bar) // 60:02d}:{(OPEN_MINUTE + (slot + 1) * bar) % 60:02d}",
                "Entry": round(entry, 2), "Stop": round(stop, 2), "Risk %": round(risk / entry * 100, 2),
                "Outcome": outcome, "Days": held, "R": round(r, 3),
            })
            break
    return trades


def summarize(trades: pd.DataFrame, dates: list) -> dict:
    if trades.empty:
        return {"Trades": 0}
    r = trades["R"]
    half = dates[len(dates) // 2] if dates else None
    first, second = r[trades["Date"] < half], r[trades["Date"] >= half]
    capped = trades.sort_values(["Date", "Time"]).groupby("Date").head(6)["R"]
    quarters = np.array_split(np.array(dates), 4) if len(dates) >= 4 else []
    by_quarter = " / ".join(
        f"{r[(trades['Date'] >= q[0]) & (trades['Date'] <= q[-1])].mean():+.2f}" for q in quarters if len(q)
    )
    wins, losses = r[r > 0].sum(), -r[r < 0].sum()
    equity = r.groupby(trades["Date"]).sum().sort_index().cumsum()
    return {
        "Trades": int(len(r)),
        "Per Day": round(len(r) / max(len(set(trades["Date"])), 1), 1),
        "Win %": round(float((r > 0).mean() * 100), 1),
        "Avg R": round(float(r.mean()), 3),
        "Total R": round(float(r.sum()), 1),
        "Profit Factor": round(float(wins / losses), 2) if losses > 0 else None,
        "t": round(float(r.mean() / r.std(ddof=1) * np.sqrt(len(r))), 2) if len(r) > 2 and r.std() > 0 else None,
        "1st Half R": round(float(first.mean()), 3) if len(first) else None,
        "2nd Half R": round(float(second.mean()), 3) if len(second) else None,
        "First 6/Day R": round(float(capped.mean()), 3),
        "R by Quarter": by_quarter,
        "Max DD R": round(float((equity - equity.cummax()).min()), 1),
        "Target %": round(float((trades["Outcome"] == "Target").mean() * 100), 1),
        "Stop %": round(float((trades["Outcome"] == "Stop").mean() * 100), 1),
    }


def entry_variants(bar_minutes: int = 5) -> list:
    """Stage 1: every trigger with every entry mode, the rest as live."""
    if bar_minutes == 60:
        # Hourly bars: no pre-market and no sub-hour ranges; entries from the open, 10:30 or 11:30.
        return [replace(LIVE_27NOV, trigger=t, mode=m, first_entry_minute=f)
                for t, m, f in itertools.product(["OR60", "PDH"], ["stop", "close"], [0, 60, 120])
                if not (t == "OR60" and f == 60)]
    return [replace(LIVE_27NOV, trigger=t, mode=m) for t, m in itertools.product(["OR5", "OR15", "OR30", "PMH", "PDH"], ["poll", "close", "stop"])]


def refinement_variants(base: Variant) -> list:
    """Stage 2: one change at a time from a promising entry rule."""
    out = []
    for value in (1.0, 1.5, 3.0, 0.0):
        out.append(replace(base, target_r=value))
    out.append(replace(base, exit="flat"))
    for value in (1.0, 1.5, 3.0):
        out.append(replace(base, min_rvol=value))
    out.append(replace(base, spy_filter=False))
    for value in (0.0, 2.5):
        out.append(replace(base, min_atr_pct=value))
    for value in (0.25, 0.5):
        out.append(replace(base, max_ext_pct=value))
    for value in ("atr0.5", "atr1"):
        out.append(replace(base, stop=value))
    out.append(replace(base, first_entry_minute=max(base.first_entry_minute + 60, 60)))
    return out


def run(day_sets: dict, spy: dict, variants: list) -> tuple:
    trades = []
    for variant in variants:
        for ticker, days in day_sets.items():
            trades.extend(simulate_ticker(ticker, days, variant, spy))
    frame = pd.DataFrame(trades)
    all_dates = sorted({day["date"] for days in day_sets.values() for day in days})
    rows = []
    for variant in variants:
        subset = frame[frame["Variant"] == variant.name] if not frame.empty else frame
        rows.append({"Variant": variant.name, **summarize(subset, all_dates), **{f"_{k}": v for k, v in asdict(variant).items()}})
    return pd.DataFrame(rows), frame


# ---------------------------------------------------------------------------------------------------
# Data and report


def download(tickers: list, bar_minutes: int = 5, chunk: int = 40) -> dict:
    """5-minute bars with pre-market for the last 60 days, or hourly regular-session bars for ~2 years."""
    import yfinance as yf
    from smallcap_screener import _ticker_frame
    frames = {}
    for start in range(0, len(tickers), chunk):
        part = tickers[start:start + chunk]
        if bar_minutes == 60:
            first = (pd.Timestamp.today() - pd.Timedelta(days=725)).strftime("%Y-%m-%d")
            batch = yf.download(tickers=part, start=first, interval="60m", prepost=False, group_by="ticker",
                                auto_adjust=False, progress=False, threads=True)
        else:
            batch = yf.download(tickers=part, period="60d", interval="5m", prepost=True, group_by="ticker",
                                auto_adjust=False, progress=False, threads=True)
        for ticker in part:
            frame = _ticker_frame(batch, ticker)
            if not frame.empty:
                frames[ticker] = frame
    return frames


def report(stage1: pd.DataFrame, stage2: pd.DataFrame, baselines: pd.DataFrame, info: dict) -> str:
    columns = ["Variant", "Trades", "Per Day", "Win %", "Avg R", "Total R", "Profit Factor", "t", "1st Half R",
               "2nd Half R", "R by Quarter", "First 6/Day R", "Max DD R", "Target %", "Stop %"]

    def table(frame):
        frame = frame[[c for c in columns if c in frame]].copy()
        try:
            return frame.to_markdown(index=False)
        except ImportError:
            return "```\n" + frame.to_string(index=False) + "\n```"

    lines = [
        "# Large-cap day-trade backtest", "",
        f"{info.get('bars', 5)}-minute bars. {info['tickers']} stocks, {info['days']} trading days ({info['first']} to {info['last']}), universe from "
        f"{info['source']}. R after a 0.05% round-trip cost. 't' is mean R / standard error: below about 2 the "
        "result could be luck. A rule worth trusting is positive in both halves of the period.", "",
        "## Live rules (to 26 Nov, 27-29 Nov, since 30 Nov)" if info.get("bars", 5) == 5 else
        "## Closest to the live rules (27-29 Nov as a 60-minute range on hourly bars, and since 30 Nov)", "", table(baselines), "",
        "## Stage 1: entry timing (other rules as live)", "", table(stage1.sort_values("Avg R", ascending=False)), "",
        "## Stage 2: one change at a time from the best entries", "", table(stage2.sort_values("Avg R", ascending=False)), "",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="backtest-results")
    parser.add_argument("--limit", type=int, default=150)
    parser.add_argument("--bars", type=int, choices=[5, 60], default=5, help="5-minute (60 days) or hourly (2 years)")
    args = parser.parse_args(argv)
    from largecap_scanner import BENCHMARK, load_universe

    source, universe, _ = load_universe()
    tickers = sorted(universe)[: args.limit]
    frames = download(tickers + [BENCHMARK], args.bars)
    spy_days = prepare_days(frames.pop(BENCHMARK, pd.DataFrame()), args.bars)
    spy = spy_context(spy_days)
    day_sets = {ticker: prepare_days(frame, args.bars) for ticker, frame in frames.items()}
    day_sets = {ticker: days for ticker, days in day_sets.items() if len(days) > MIN_PRIOR_DAYS}
    dates = sorted({d["date"] for days in day_sets.values() for d in days})
    print(f"{len(day_sets)} stocks with data, {len(dates)} days")

    live = [LIVE_OLD, LIVE_27NOV, LIVE_NOW] if args.bars == 5 else [
        replace(LIVE_27NOV, trigger="OR60", mode="close"), replace(LIVE_NOW, mode="close")]
    baselines, base_trades = run(day_sets, spy, live)
    stage1, trades1 = run(day_sets, spy, entry_variants(args.bars))
    ranked = stage1[stage1["Trades"] >= 100].sort_values("Avg R", ascending=False)
    best = [Variant(**{k[1:]: row[k] for k in row.index if k.startswith("_")}) for _, row in ranked.head(3).iterrows()]
    stage2, trades2 = run(day_sets, spy, [v for base in best for v in refinement_variants(base)])

    os.makedirs(args.out, exist_ok=True)
    info = {"tickers": len(day_sets), "days": len(dates), "first": dates[0] if dates else "", "last": dates[-1] if dates else "",
            "source": source, "bars": args.bars}
    with open(os.path.join(args.out, "daytrade_backtest.md"), "w", encoding="utf-8") as handle:
        handle.write(report(stage1, stage2, baselines, info))
    pd.concat([baselines, stage1, stage2]).to_csv(os.path.join(args.out, "variants.csv"), index=False)
    pd.concat([base_trades, trades1, trades2]).to_csv(os.path.join(args.out, "trades.csv.gz"), index=False)
    print(open(os.path.join(args.out, "daytrade_backtest.md"), encoding="utf-8").read())
    summary_path = os.getenv("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as summary:
            summary.write(report(stage1, stage2, baselines, info))
    return 0


if __name__ == "__main__":
    sys.exit(main())
