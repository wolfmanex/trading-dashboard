"""Large-cap 20-day-high breakouts, held for days: Telegram alerts and a paper track record.

The two-year backtest (daytrade_backtest.py, stage 3; report 2 Dec 2026) found one large-cap rule that
beat random entries in the same stocks: buy the break of the prior 20-day high on at least 2x relative
volume, stop 1.5 ATR under the entry, target 3R, out after 10 trading days at the latest. It made about
+0.21R a trade against +0.04R for random entries, positive in every quarter, but after about 90 tested
variants it could still be luck. So it runs as a separate paper list next to the day-trade alerts, with
its own track record, until a few months of live signals say whether the edge is real.

Run every 15 minutes in the session by session_loop.sh, between FIRST_ALERT and LAST_ALERT New York
time. Each run scans the large-cap universe (5-minute bars for today, daily bars for the 20-day high)
and alerts stocks that have just broken through their 20-day high: at most TOP_N per run, not again
while an earlier alert on the ticker is still open. Every evening the recap (daily_check.py) plays the
open alerts forward and writes their outcome back. There is no bell exit and no earnings exit, exactly
as tested.
"""
import argparse
import io
import os
import sys
from datetime import datetime, time
from html import escape
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from daytrade_engine import OPEN_TRADE, TIME_EXIT, evaluate_daytrade, split_sessions
from market_calendar import is_trading_day
from signal_log import GITHUB_REPO, LOG_BRANCH, fetch_branch_file
from smallcap_screener import _ticker_frame


EASTERN = ZoneInfo("America/New_York")
FIRST_ALERT = time(10, 30)   # the backtest's first entry was the close of the first hourly bar
LAST_ALERT = time(15, 30)
TOP_N = 5
LOOKBACK_DAYS = 20
MIN_RVOL = 2.0               # the 1.5x version had no edge over random entries
MAX_EXTENSION = 0.015        # at most 1.5% above the 20-day high
MIN_DOLLAR_VOLUME = 100_000_000
STOP_ATR = 1.5
MIN_RISK_PCT, MAX_RISK_PCT = 0.005, 0.10
TARGET_R = 3.0
MAX_HOLD_DAYS = 10
CLOSED = ("Target", "Stop", TIME_EXIT)
MAX_OPEN_LISTED = 12

COLUMNS = [
    "Date", "Time", "Ticker", "Price", "Trigger", "Stop", "Target", "RVOL", "ATR %", "Risk %", "Extension %",
    "SPY %", "Outcome", "Exit", "R", "Exit Date", "Days Held",
]
BREAKOUT_FILE = "breakout20_alerts.csv"
BREAKOUT_LOG_URL = f"https://raw.githubusercontent.com/{GITHUB_REPO}/{LOG_BRANCH}/{BREAKOUT_FILE}"


def in_alert_window(now: datetime) -> bool:
    return is_trading_day(now.date()) and FIRST_ALERT <= now.time() < LAST_ALERT


def read_alerts(path) -> pd.DataFrame:
    try:
        alerts = pd.read_csv(path, dtype={"Ticker": str, "Date": str, "Time": str, "Outcome": str, "Exit Date": str})
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame(columns=COLUMNS)
    return alerts.reindex(columns=COLUMNS)


def fetch_published_alerts(url: str = BREAKOUT_LOG_URL, timeout: int = 15, token: str = None) -> pd.DataFrame:
    """The alerts the market session publishes on the signal-log branch; a 404 (none sent yet) is empty."""
    text = fetch_branch_file(url, BREAKOUT_FILE, token=token, timeout=timeout)
    return pd.DataFrame(columns=COLUMNS) if text is None else read_alerts(io.StringIO(text))


def is_closed(alerts: pd.DataFrame) -> pd.Series:
    return alerts["Outcome"].isin(CLOSED)


def open_tickers(alerts: pd.DataFrame) -> set:
    if alerts.empty:
        return set()
    return set(alerts.loc[alerts["Outcome"] == OPEN_TRADE, "Ticker"].astype(str))


# ---------------------------------------------------------------------------------------------------
# The setup


def twenty_day_high(daily: pd.DataFrame, today: str, lookback: int = LOOKBACK_DAYS) -> float | None:
    """The highest high of the `lookback` sessions before `today` (today's own daily bar is left out)."""
    if daily is None or daily.empty or "High" not in daily:
        return None
    highs = pd.to_numeric(daily["High"], errors="coerce").dropna()
    dates = np.array([pd.Timestamp(ts).strftime("%Y-%m-%d") for ts in highs.index])
    before = highs[dates < today]
    if len(before) < lookback:
        return None
    return float(before.iloc[-lookback:].max())


def analyze_breakout(bars: pd.DataFrame, daily: pd.DataFrame, benchmark_change: float = None) -> dict | None:
    """Today's 5-minute bars (with prior days for volume and ATR) against the prior 20-day high.

    Returns the setup when the price is through the high by at most MAX_EXTENSION, above VWAP, on
    MIN_RVOL, in a liquid stock; otherwise None.
    """
    from daytrade_engine import PHASE_SESSION, analyze_daytrade_setup
    setup = analyze_daytrade_setup(bars, benchmark_change, trigger_mode="prior_high")
    if not setup or setup["phase"] != PHASE_SESSION or not setup.get("atr_pct"):
        return None
    today = list(split_sessions(bars))[-1].isoformat()
    level = twenty_day_high(daily, today)
    price = setup["price"]
    if level is None or not level < price <= level * (1 + MAX_EXTENSION):
        return None
    if setup["rvol"] < MIN_RVOL or not setup["above_vwap"] or setup["avg_dollar_volume"] < MIN_DOLLAR_VOLUME:
        return None
    atr = setup["atr_pct"] * price
    risk = min(max(STOP_ATR * atr, price * MIN_RISK_PCT), price * MAX_RISK_PCT)
    return {
        "Price": round(price, 2), "Trigger": round(level, 2), "Stop": round(price - risk, 2),
        "Target": round(price + TARGET_R * risk, 2), "RVOL": round(setup["rvol"], 2),
        "ATR %": round(setup["atr_pct"] * 100, 2), "Risk %": round(risk / price * 100, 2),
        "Extension %": round((price / level - 1) * 100, 2),
    }


def scan_breakouts() -> pd.DataFrame:
    """Every large-cap stock breaking its 20-day high right now, strongest volume first."""
    import yfinance as yf
    from largecap_scanner import BENCHMARK, download_intraday, load_universe
    from daytrade_engine import day_change_pct
    _, universe, _ = load_universe()
    tickers = sorted(universe)
    intraday = download_intraday(tickers + [BENCHMARK])
    daily = yf.download(tickers=tickers, period="3mo", interval="1d", group_by="ticker", auto_adjust=False,
                        progress=False, threads=True)
    benchmark_change = day_change_pct(_ticker_frame(intraday, BENCHMARK))
    rows = []
    for ticker in tickers:
        try:
            setup = analyze_breakout(_ticker_frame(intraday, ticker), _ticker_frame(daily, ticker), benchmark_change)
        except Exception as error:
            print(f"20-day breakout analysis failed for {ticker}: {error}")
            continue
        if setup:
            rows.append({"Ticker": ticker, **setup})
    result = pd.DataFrame(rows, columns=["Ticker", "Price", "Trigger", "Stop", "Target", "RVOL", "ATR %", "Risk %", "Extension %"])
    result = result.sort_values("RVOL", ascending=False).reset_index(drop=True)
    result.attrs.update({"analyzed": len(tickers),
                         "benchmark_change": round(benchmark_change, 2) if benchmark_change is not None else None})
    return result


# ---------------------------------------------------------------------------------------------------
# Alerts


def format_alerts(picks: list, now: datetime, benchmark_change=None) -> str:
    market = f" | SPY {benchmark_change:+.2f}%" if isinstance(benchmark_change, (int, float)) else ""
    lines = [f"<b>20-day breakout (paper swing)</b> {now.strftime('%H:%M')} New York{market}"]
    for pick in picks:
        lines.append(
            f"<b>{escape(str(pick['Ticker']))}</b> {pick['Price']:.2f} over its 20-day high {pick['Trigger']:.2f} "
            f"on {pick['RVOL']:.1f}x volume | stop {pick['Stop']:.2f} ({pick['Risk %']:.1f}%) "
            f"target {pick['Target']:.2f} ({TARGET_R:g}R)"
        )
    lines.append(
        f"Held until the stop or the target, at most {MAX_HOLD_DAYS} trading days, through earnings too. "
        "Paper trade: +0.21R a trade in the 2-year backtest, not yet proven live."
    )
    return "\n".join(lines)


def check_breakouts(sent_path: str, now: datetime, notify, scan=None) -> None:
    scan = scan or scan_breakouts
    sent = read_alerts(sent_path)
    today = now.date().isoformat()
    already = open_tickers(sent) | set(sent.loc[sent["Date"] == today, "Ticker"].astype(str))
    results = scan()
    fresh = results[~results["Ticker"].isin(already)] if not results.empty else results
    picks = fresh.head(TOP_N).to_dict("records")
    spy_change = results.attrs.get("benchmark_change")
    print(f"Scanned {results.attrs.get('analyzed', 'N/A')} large caps at {now:%H:%M}: {len(results)} through their "
          f"20-day high, {len(picks)} new to alert.")
    if picks and notify(format_alerts(picks, now, spy_change)):
        rows = pd.DataFrame([
            {**pick, "Date": today, "Time": now.strftime("%H:%M"), "Outcome": OPEN_TRADE, "SPY %": spy_change}
            for pick in picks
        ]).reindex(columns=COLUMNS)
        (rows if sent.empty else pd.concat([sent, rows], ignore_index=True)).to_csv(sent_path, index=False)


# ---------------------------------------------------------------------------------------------------
# Scoring and the recap


def _trading_days_between(start: str, end: str) -> int:
    days = pd.date_range(start, end, freq="D")
    return max(sum(1 for day in days if is_trading_day(day.date())) - 1, 0)


def score_alerts(alerts: pd.DataFrame, today: str, bars_by_ticker: dict) -> pd.DataFrame:
    """Play every open alert forward from its alert time through the regular-session bars up to `today`."""
    alerts = alerts.copy()
    for column in ("Outcome", "Exit Date"):
        alerts[column] = alerts[column].astype(object)
    for index, row in alerts[alerts["Outcome"] == OPEN_TRADE].iterrows():
        ticker = str(row["Ticker"])
        sessions = split_sessions(bars_by_ticker.get(ticker, pd.DataFrame()))
        frames = [parts["regular"] for parts in sessions.values() if not parts["regular"].empty]
        if not frames:
            continue
        regular = pd.concat(frames)
        dates = np.array([ts.date().isoformat() for ts in regular.index])
        minutes = np.array([ts.hour * 60 + ts.minute for ts in regular.index])
        alert_day = str(row["Date"])
        if alert_day not in set(dates):
            continue
        hour, minute = (int(part) for part in str(row["Time"]).split(":")[:2])
        after = ((dates == alert_day) & (minutes >= hour * 60 + minute)) | ((dates > alert_day) & (dates <= today))
        result = evaluate_daytrade(
            float(row["Price"]), float(row["Stop"]), float(row["Target"]), regular[after],
            max_hold_days=MAX_HOLD_DAYS, hold_only_if_up=False,
        )
        if result["Outcome"] == "Invalid":
            alerts.loc[index, "Outcome"] = "Invalid"
            continue
        last_day = result["Exit Date"] or alert_day
        alerts.loc[index, "Outcome"] = result["Outcome"]
        alerts.loc[index, "Exit"] = result["Exit"]
        alerts.loc[index, "R"] = result["R"]
        alerts.loc[index, "Exit Date"] = last_day if result["Outcome"] in CLOSED else None
        alerts.loc[index, "Days Held"] = _trading_days_between(alert_day, last_day)
    return alerts


def download_open_bars(alerts: pd.DataFrame, today: str) -> dict:
    """5-minute regular-session bars reaching back to the oldest open alert, {ticker: bars}."""
    import yfinance as yf
    pending = alerts[alerts["Outcome"] == OPEN_TRADE]
    if pending.empty:
        return {}
    tickers = sorted(set(pending["Ticker"].astype(str)))
    days = min(int((pd.Timestamp(today) - pd.to_datetime(pending["Date"]).min()).days) + 3, 60)
    batch = yf.download(tickers=tickers, period=f"{days}d", interval="5m", prepost=False, group_by="ticker",
                        auto_adjust=False, progress=False, threads=True)
    return {ticker: _ticker_frame(batch, ticker) for ticker in tickers}


def summarize(alerts: pd.DataFrame) -> dict:
    if alerts is None or alerts.empty:
        return {"signals": 0, "trades": 0, "open": 0, "open_r": 0.0}
    r = pd.to_numeric(alerts["R"], errors="coerce")
    closed = is_closed(alerts) & r.notna()
    still_open = alerts["Outcome"] == OPEN_TRADE
    summary = {
        "signals": int(len(alerts)), "trades": int(closed.sum()), "open": int(still_open.sum()),
        "open_r": round(float(r[still_open & r.notna()].sum()), 2),
    }
    if summary["trades"]:
        outcomes = alerts.loc[closed, "Outcome"]
        days = pd.to_numeric(alerts.loc[closed, "Days Held"], errors="coerce")
        summary.update({
            "win_rate_pct": round(float((r[closed] > 0).mean() * 100), 1),
            "average_r": round(float(r[closed].mean()), 2),
            "total_r": round(float(r[closed].sum()), 2),
            "target_pct": round(float((outcomes == "Target").mean() * 100), 1),
            "stop_pct": round(float((outcomes == "Stop").mean() * 100), 1),
            "time_pct": round(float((outcomes == TIME_EXIT).mean() * 100), 1),
            "average_days": round(float(days.mean()), 1) if days.notna().any() else None,
        })
    return summary


def _r_text(value) -> str:
    r = pd.to_numeric(value, errors="coerce")
    return f"{float(r):+.2f}R" if pd.notna(r) else "N/A"


def recap_lines(alerts: pd.DataFrame, day: str) -> list:
    """Evening-recap lines: today's new breakouts, trades closed today, and what is still open."""
    if alerts.empty:
        return ["No 20-day breakout alerts yet."]
    lines = []
    new = alerts[alerts["Date"] == day]
    if new.empty:
        lines.append("No new 20-day breakouts today.")
    for _, row in new.iterrows():
        if row["Outcome"] in CLOSED:
            result = f"{row['Outcome']} {float(row['Exit']):.2f}, {_r_text(row['R'])}"
        elif pd.notna(pd.to_numeric(row["R"], errors="coerce")):
            result = f"open, {float(row['Exit']):.2f} at the close ({_r_text(row['R'])})"
        else:
            result = "no bars to score"
        lines.append(f"<b>{escape(str(row['Ticker']))}</b> {row['Time']} at {float(row['Price']):.2f}: {escape(result)}")
    closed_earlier = alerts[(alerts["Date"] < day) & (alerts["Exit Date"] == day) & is_closed(alerts)]
    for _, row in closed_earlier.iterrows():
        lines.append(f"<b>{escape(str(row['Ticker']))}</b> from {row['Date']} closed: {row['Outcome']} "
                     f"{float(row['Exit']):.2f}, {_r_text(row['R'])}")
    still_open = alerts[(alerts["Date"] < day) & (alerts["Outcome"] == OPEN_TRADE)]
    if not still_open.empty:
        shown = still_open.sort_values(["Date", "Time"]).head(MAX_OPEN_LISTED)
        marks = ", ".join(f"{escape(str(row['Ticker']))} {_r_text(row['R'])}" for _, row in shown.iterrows())
        more = f" and {len(still_open) - len(shown)} more" if len(still_open) > len(shown) else ""
        lines.append(f"Still open from earlier days ({len(still_open)}): {marks}{more}")
    overall = summarize(alerts)
    if overall["trades"]:
        lines.append(f"All closed 20-day breakouts: {overall['trades']}, {overall['win_rate_pct']}% winners, "
                     f"{overall['average_r']:+.2f}R average; {overall['open']} open ({overall['open_r']:+.2f}R marked).")
    elif overall["open"]:
        lines.append(f"{overall['open']} open ({overall['open_r']:+.2f}R marked), none closed yet.")
    return lines


def recap(path: str, today: str) -> list:
    """Score the open alerts, save them, and return the recap lines."""
    alerts = read_alerts(path)
    if not alerts.empty:
        alerts = score_alerts(alerts, today, download_open_bars(alerts, today))
        alerts.to_csv(path, index=False)
    return recap_lines(alerts, today)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Alert on large-cap 20-day-high breakouts (paper swing trades).")
    parser.add_argument("--sent", required=True, help="CSV of breakout alerts already sent; appended to.")
    parser.add_argument("--force", action="store_true", help="Run outside the alert window (for testing).")
    args = parser.parse_args(argv)

    now = datetime.now(EASTERN)
    if not args.force and not in_alert_window(now):
        print(f"Outside the 20-day breakout window ({now:%a %H:%M} New York); nothing to do.")
        return 0
    token, chat_id = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")

    def notify(message: str) -> bool:
        print(message)
        if not (token and chat_id):
            print("TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set; alerts are in the log only.")
            return False
        from scheduled_scan import send_telegram
        send_telegram(token, chat_id, message)
        print("Sent to Telegram.")
        return True

    # Exit 0 even on failure so the session loop keeps going.
    try:
        check_breakouts(args.sent, now, notify)
    except Exception as error:
        print(f"20-day breakout check FAILED: {type(error).__name__}: {error}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
