import pandas as pd

from daytrade_alerts import DAYTRADE_COLUMNS
from daytrade_page import add_live_columns, carried_open, chart_levels, triggers_for_day


def _alerts(rows):
    return pd.DataFrame(rows).reindex(columns=DAYTRADE_COLUMNS)


ALERTS = _alerts([
    {"Date": "2026-11-30", "Time": "11:00", "Ticker": "AMD", "Price": 100.0, "Stop": 98.0, "Trigger": 99.5,
     "Target": 104.0, "Outcome": "Stop", "R": -1.0},
    {"Date": "2026-11-30", "Time": "13:15", "Ticker": "NVDA", "Price": 50.0, "Stop": 49.0, "Trigger": 49.8,
     "Target": 52.0, "Outcome": "Open", "Trigger Level": "Prior High"},
    {"Date": "2026-12-01", "Time": "10:45", "Ticker": "TSLA", "Price": 200.0, "Stop": 196.0, "Trigger": 199.0,
     "Target": 208.0, "Outcome": "Open"},
    {"Date": "2026-12-01", "Time": "14:00", "Ticker": "META", "Price": 300.0, "Stop": 295.0, "Trigger": 298.0,
     "Target": 310.0, "Outcome": "Target", "R": 2.0},
    {"Date": "2026-12-01", "Time": "12:00", "Ticker": "BAD", "Outcome": "Invalid"},
])


def test_todays_triggers_newest_first():
    rows, day = triggers_for_day(ALERTS, "2026-12-01")
    assert day == "2026-12-01"
    assert list(rows["Ticker"]) == ["META", "TSLA"]   # Invalid rows left out


def test_falls_back_to_last_day_with_triggers():
    rows, day = triggers_for_day(ALERTS, "2026-12-02")
    assert day == "2026-12-01"
    assert set(rows["Ticker"]) == {"META", "TSLA"}


def test_no_alerts_at_all():
    rows, day = triggers_for_day(_alerts([]), "2026-12-02")
    assert rows.empty and day is None


def test_carried_open_only_earlier_open_trades():
    carried = carried_open(ALERTS, "2026-12-01")
    assert list(carried["Ticker"]) == ["NVDA"]


def test_live_r_from_alert_price_for_open_trades_only():
    rows, _ = triggers_for_day(ALERTS, "2026-12-01")
    live = add_live_columns(rows, {"TSLA": 204.0, "META": 305.0})
    by_ticker = live.set_index("Ticker")
    assert by_ticker.loc["TSLA", "Live R"] == 1.0
    assert pd.isna(by_ticker.loc["META", "Live R"])   # closed at target: the recap's R stands
    assert by_ticker.loc["META", "Now"] == 305.0


def test_chart_levels():
    levels = chart_levels(ALERTS.iloc[1].to_dict())
    assert levels == {"Ticker": "NVDA", "Trigger Level": "Prior High", "Trigger": 49.8, "Stop": 49.0,
                      "Target": 52.0, "Alert Price": 50.0}
    assert chart_levels(ALERTS.iloc[2].to_dict())["Trigger Level"] == "Trigger"
