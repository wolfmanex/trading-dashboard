"""The 20-day breakout paper list: the setup, the alerts, the evening scoring and the export."""
import io
import os
import tempfile
import unittest
from datetime import datetime
from unittest import mock
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import breakout20
from test_daytrade import breakout_day, day_bars
from track_record_export import build_track_record_workbook

EASTERN = ZoneInfo("America/New_York")


def daily(high: float, days: int = 25, last: str = "2026-10-30") -> pd.DataFrame:
    """Daily bars ending on `last` (today's partial bar included, with a much higher high)."""
    index = pd.bdate_range(end=last, periods=days)
    highs = np.full(days, high)
    highs[-1] = high + 50   # today's own bar must be ignored
    return pd.DataFrame({"Open": high - 1, "High": highs, "Low": high - 2, "Close": high - 1}, index=index)


def session(day: str, price: float, low_pad: float = 0.2, high_pad: float = 0.2) -> pd.DataFrame:
    return day_bars(day, "09:30", "16:00", price, 10_000, high_pad=high_pad, low_pad=low_pad)


def alert_row(**overrides) -> dict:
    row = {"Date": "2026-11-02", "Time": "10:45", "Ticker": "AAA", "Price": 100.0, "Trigger": 99.5, "Stop": 97.0,
           "Target": 109.0, "RVOL": 2.5, "ATR %": 2.0, "Risk %": 3.0, "Extension %": 0.5, "Outcome": "Open"}
    row.update(overrides)
    return row


class SetupTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(breakout20, "MIN_DOLLAR_VOLUME", 0)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_twenty_day_high_leaves_out_today(self):
        self.assertEqual(breakout20.twenty_day_high(daily(102.0), "2026-10-30"), 102.0)
        self.assertIsNone(breakout20.twenty_day_high(daily(102.0, days=15), "2026-10-30"))

    def test_breakout_through_the_twenty_day_high(self):
        setup = breakout20.analyze_breakout(breakout_day(), daily(102.0))   # price 102.3
        self.assertIsNotNone(setup)
        self.assertEqual(setup["Trigger"], 102.0)
        self.assertAlmostEqual(setup["Extension %"], 0.29, places=2)
        # Stop 1.5 ATR under the price (a 2.00 daily range on 102.3, so 2.93%), target 3R.
        self.assertAlmostEqual(setup["Risk %"], 1.5 * 2.0 / 102.3 * 100, places=1)
        self.assertAlmostEqual(setup["Target"] - setup["Price"], 3 * (setup["Price"] - setup["Stop"]), places=1)

    def test_no_setup_below_or_too_far_above_the_high(self):
        self.assertIsNone(breakout20.analyze_breakout(breakout_day(), daily(103.0)))
        self.assertIsNone(breakout20.analyze_breakout(breakout_day(), daily(100.0)))   # 2.3% through

    def test_needs_twice_normal_volume(self):
        with mock.patch.object(breakout20, "MIN_RVOL", 50.0):
            self.assertIsNone(breakout20.analyze_breakout(breakout_day(), daily(102.0)))


class AlertTests(unittest.TestCase):
    def test_alerts_new_breakouts_and_skips_open_tickers(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "breakouts.csv")
            pd.DataFrame([alert_row(Ticker="OLD", Date="2026-11-02")]).to_csv(path, index=False)
            results = pd.DataFrame([
                {"Ticker": "OLD", "Price": 50.0, "Trigger": 49.8, "Stop": 48.0, "Target": 56.0, "RVOL": 4.0,
                 "ATR %": 2.0, "Risk %": 4.0, "Extension %": 0.4},
                {"Ticker": "NEW", "Price": 20.0, "Trigger": 19.9, "Stop": 19.4, "Target": 21.8, "RVOL": 2.2,
                 "ATR %": 2.0, "Risk %": 3.0, "Extension %": 0.5},
            ])
            results.attrs["benchmark_change"] = 0.4
            sent = []
            now = datetime(2026, 11, 3, 11, 0, tzinfo=EASTERN)
            breakout20.check_breakouts(path, now, lambda message: sent.append(message) or True, scan=lambda: results)
            self.assertEqual(len(sent), 1)
            self.assertIn("<b>NEW</b> 20.00 over its 20-day high 19.90", sent[0])
            self.assertNotIn("OLD", sent[0])
            saved = breakout20.read_alerts(path)
            self.assertEqual(list(saved["Ticker"]), ["OLD", "NEW"])
            self.assertEqual(saved.iloc[-1]["Outcome"], "Open")
            self.assertEqual(saved.iloc[-1]["SPY %"], 0.4)
            # The same breakout isn't alerted twice.
            breakout20.check_breakouts(path, now, lambda message: sent.append(message) or True, scan=lambda: results)
            self.assertEqual(len(sent), 1)


class ScoringTests(unittest.TestCase):
    def test_losing_close_is_held_overnight_then_hits_target(self):
        bars = {"AAA": pd.concat([
            session("2026-11-02", 99.0),                       # closes under the entry: no bell exit here
            session("2026-11-03", 105.0),
            session("2026-11-04", 108.0, high_pad=1.5),        # 109.5 high reaches the 109 target
        ])}
        scored = breakout20.score_alerts(pd.DataFrame([alert_row()]).reindex(columns=breakout20.COLUMNS), "2026-11-04", bars)
        row = scored.iloc[0]
        self.assertEqual(row["Outcome"], "Target")
        self.assertEqual(row["Exit Date"], "2026-11-04")
        self.assertEqual(row["Days Held"], 2)
        self.assertAlmostEqual(row["R"], 3.0)

    def test_time_exit_after_ten_trading_days(self):
        days = pd.bdate_range("2026-11-02", periods=12)
        bars = {"AAA": pd.concat([session(day.strftime("%Y-%m-%d"), 101.0) for day in days])}
        scored = breakout20.score_alerts(pd.DataFrame([alert_row()]).reindex(columns=breakout20.COLUMNS), "2026-11-17", bars)
        row = scored.iloc[0]
        self.assertEqual(row["Outcome"], "Time")
        self.assertEqual(row["Days Held"], 10)
        self.assertAlmostEqual(row["R"], round(1.0 / 3.0, 2))

    def test_recap_and_summary(self):
        alerts = pd.DataFrame([
            alert_row(Ticker="WIN", Outcome="Target", Exit=109.0, R=3.0, **{"Exit Date": "2026-11-04", "Days Held": 2}),
            alert_row(Ticker="LOSS", Outcome="Stop", Exit=97.0, R=-1.0, **{"Exit Date": "2026-11-03", "Days Held": 1}),
            alert_row(Ticker="OPEN", Date="2026-11-04", Time="11:15", Exit=101.0, R=0.33),
        ]).reindex(columns=breakout20.COLUMNS)
        summary = breakout20.summarize(alerts)
        self.assertEqual((summary["trades"], summary["open"], summary["average_r"]), (2, 1, 1.0))
        lines = "\n".join(breakout20.recap_lines(alerts, "2026-11-04"))
        self.assertIn("<b>OPEN</b> 11:15 at 100.00: open, 101.00 at the close (+0.33R)", lines)
        self.assertIn("<b>WIN</b> from 2026-11-02 closed: Target 109.00, +3.00R", lines)
        self.assertIn("All closed 20-day breakouts: 2, 50.0% winners, +1.00R average", lines)

    def test_export_has_a_breakout_sheet_and_summary_row(self):
        alerts = pd.DataFrame([alert_row(Outcome="Target", Exit=109.0, R=3.0)]).reindex(columns=breakout20.COLUMNS)
        workbook = build_track_record_workbook(None, None, breakout_log=alerts)
        sheets = pd.read_excel(io.BytesIO(workbook), sheet_name=None)
        self.assertIn("20-Day Breakouts", sheets)
        self.assertEqual(sheets["Summary"].loc[0, "Scope"], "20-day breakouts (paper swing)")
        self.assertEqual(sheets["Summary"].loc[0, "Average R"], 3.0)


if __name__ == "__main__":
    unittest.main()
