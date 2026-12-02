"""Data for the Day Trading page: the day's large-cap day-trade triggers from the published alert log.

The live rules (daytrade_alerts.py) decide what triggers; this module only selects and annotates the
rows the market session already logged, so the page shows exactly what was sent to Telegram.
"""
import pandas as pd

from daytrade_alerts import LEGACY_CLOSE, is_closed
from daytrade_engine import OPEN_TRADE


def _sorted(rows: pd.DataFrame) -> pd.DataFrame:
    return rows.sort_values(["Date", "Time"], ascending=False, kind="stable").reset_index(drop=True)


def triggers_for_day(alerts: pd.DataFrame, today: str) -> tuple:
    """Today's triggers, newest first, and the day they're from.

    Before the first alert of the day (or on a weekend) this falls back to the most recent day with
    alerts, so the page isn't blank; the returned day tells the page which one it is showing.
    """
    if alerts is None or alerts.empty:
        return pd.DataFrame(columns=getattr(alerts, "columns", [])), None
    valid = alerts[(alerts["Outcome"] != "Invalid") & alerts["Date"].notna()]
    day = today if (valid["Date"] == today).any() else None
    if day is None:
        earlier = valid.loc[valid["Date"] <= today, "Date"]
        if earlier.empty:
            return valid.iloc[0:0], None
        day = earlier.max()
    return _sorted(valid[valid["Date"] == day]), day


def carried_open(alerts: pd.DataFrame, day: str) -> pd.DataFrame:
    """Trades alerted before `day` that haven't reached their stop or target yet."""
    if alerts is None or alerts.empty or day is None:
        return pd.DataFrame(columns=getattr(alerts, "columns", []))
    still_open = ~is_closed(alerts) & (alerts["Outcome"] != "Invalid") & (alerts["Date"] < day)
    return _sorted(alerts[still_open])


def add_live_columns(rows: pd.DataFrame, prices: dict) -> pd.DataFrame:
    """Last price and the open trades' R at that price, measured from the alert price like the recap does."""
    rows = rows.copy()
    rows["Now"] = rows["Ticker"].map(prices).astype(float)
    entry = pd.to_numeric(rows["Price"], errors="coerce")
    risk = entry - pd.to_numeric(rows["Stop"], errors="coerce")
    live_r = (rows["Now"] - entry) / risk.where(risk > 0)
    open_rows = rows["Outcome"].isin([OPEN_TRADE, LEGACY_CLOSE]) | rows["Outcome"].isna()
    rows["Live R"] = live_r.where(open_rows).round(2)
    return rows


def chart_levels(row: dict) -> dict:
    """The trigger, stop, target and alert price to draw on the dashboard chart for a clicked alert."""
    label = row.get("Trigger Level")
    levels = {
        "Ticker": row.get("Ticker"),
        "Trigger Level": label if isinstance(label, str) and label else "Trigger",
    }
    for column in ("Trigger", "Stop", "Target", "Price"):
        value = pd.to_numeric(row.get(column), errors="coerce")
        levels["Alert Price" if column == "Price" else column] = None if pd.isna(value) else float(value)
    return levels
