"""The day-trade backtester on synthetic bars: entries are point in time and exits follow the rules."""
import unittest
from dataclasses import replace

import numpy as np
import pandas as pd

import daytrade_backtest as bt

EASTERN = "America/New_York"


def session(day: str, closes, volume=10_000.0, pad=0.3, premarket_high=None):
    index = pd.date_range(f"{day} 09:30", periods=len(closes), freq="5min", tz=EASTERN)
    closes = np.asarray(closes, dtype=float)
    opens = np.concatenate([[closes[0]], closes[:-1]])
    frame = pd.DataFrame({"Open": opens, "High": np.maximum(opens, closes) + pad, "Low": np.minimum(opens, closes) - pad,
                          "Close": closes, "Volume": volume}, index=index)
    if premarket_high is not None:
        pm = pd.DataFrame({"Open": closes[0], "High": premarket_high, "Low": closes[0] - 1, "Close": closes[0], "Volume": 500.0},
                          index=pd.date_range(f"{day} 08:00", periods=6, freq="5min", tz=EASTERN))
        frame = pd.concat([pm, frame])
    return frame


def quiet(day: str, price=100.0):
    # Daily range ~2-3% (pad 1), flat.
    return session(day, np.full(bt.SLOTS, price), volume=15_000.0, pad=1.0)


def breakout(day: str, then):
    """Opening range 99-101 in the first 30 minutes, a push through 101 on heavy volume, then `then`."""
    opening = [100, 100.4, 100.2, 100.5, 100.3, 100.4]
    push = [101.3, 101.6]
    rest = list(then) + [then[-1]] * (bt.SLOTS - 6 - 2 - len(then))
    frame = session(day, opening + push + rest, volume=40_000)
    return frame


def stock(days):
    return bt.prepare_days(pd.concat(days))


class BacktestTests(unittest.TestCase):
    prior = ["2026-11-16", "2026-11-17", "2026-11-18", "2026-11-19"]

    def run_variant(self, variant, last_day):
        days = stock([quiet(d) for d in self.prior] + last_day)
        return bt.simulate_ticker("AAA", days, variant, spy={})

    def test_close_entry_rides_to_target(self):
        trades = self.run_variant(replace(bt.LIVE_27NOV, mode="close"), [breakout("2026-11-20", np.linspace(101.8, 106, 20))])
        self.assertEqual(len(trades), 1)
        trade = trades[0]
        self.assertEqual(trade["Time"], "10:05")          # the first bar after the range closed through it
        self.assertAlmostEqual(trade["Entry"], 101.3)
        self.assertEqual(trade["Outcome"], "Target")
        self.assertAlmostEqual(trade["R"], 2.0 - bt.COST_PCT * 101.3 / (101.3 - trade["Stop"]), places=2)

    def test_poll_waits_for_the_quarter_hour(self):
        trades = self.run_variant(replace(bt.LIVE_27NOV, mode="poll"), [breakout("2026-11-20", np.linspace(101.8, 106, 20))])
        self.assertEqual(trades[0]["Time"], "10:15")
        self.assertGreater(trades[0]["Entry"], 101.3)

    def test_stop_order_fills_at_the_trigger(self):
        trades = self.run_variant(replace(bt.LIVE_27NOV, mode="stop"), [breakout("2026-11-20", np.linspace(101.8, 106, 20))])
        # The range high is 100.5 + 0.3 pad = 100.8; the 10:00 bar opens at 100.4 and trades through it.
        self.assertAlmostEqual(trades[0]["Entry"], 100.8)
        self.assertEqual(trades[0]["Time"], "10:05")

    def test_losing_trade_is_out_at_the_bell_and_flat_rule_too(self):
        fade = [101.4] * 10 + [101.0] * 10
        hold = self.run_variant(replace(bt.LIVE_27NOV, mode="close"), [breakout("2026-11-20", fade), quiet("2026-11-23", 90)])
        self.assertEqual(hold[0]["Outcome"], "Bell")
        self.assertEqual(hold[0]["Days"], 0)

    def test_winner_is_carried_and_a_gap_fills_at_the_open(self):
        drift = [101.5] * 20
        gap_day = session("2026-11-23", [96.0] * bt.SLOTS)
        trades = self.run_variant(replace(bt.LIVE_27NOV, mode="close"), [breakout("2026-11-20", drift), gap_day])
        self.assertEqual(trades[0]["Outcome"], "Stop")
        self.assertEqual(trades[0]["Days"], 1)
        self.assertLess(trades[0]["R"], -1.5)      # filled at the 96 open, well under the stop

    def test_filters_block_quiet_or_extended_setups(self):
        no_volume = breakout("2026-11-20", np.linspace(101.8, 106, 20))
        no_volume["Volume"] = 5_000.0
        self.assertEqual(self.run_variant(replace(bt.LIVE_27NOV, mode="close"), [no_volume]), [])
        self.assertEqual(self.run_variant(replace(bt.LIVE_27NOV, mode="close", max_ext_pct=0.25),
                                          [breakout("2026-11-20", np.linspace(101.8, 106, 20))]), [])

    def test_run_summarizes_each_variant(self):
        days = {"AAA": stock([quiet(d) for d in self.prior] + [breakout("2026-11-20", np.linspace(101.8, 106, 20))])}
        variants = [replace(bt.LIVE_27NOV, mode="close"), replace(bt.LIVE_27NOV, trigger="OR5", min_rvol=50)]
        summary, trades = bt.run(days, {}, variants)
        self.assertEqual(list(summary["Trades"]), [1, 0])
        self.assertEqual(len(trades), 1)
        self.assertIn("Large-cap day-trade backtest", bt.report(summary, summary, summary, {
            "tickers": 1, "days": 5, "first": "2026-11-16", "last": "2026-11-20", "source": "test"}))


if __name__ == "__main__":
    unittest.main()


class HourlyBacktestTests(unittest.TestCase):
    def hourly(self, day, closes, volume=200_000.0, pad=1.0):
        index = pd.DatetimeIndex([f"{day} {h}" for h in ["09:30", "10:30", "11:30", "12:30", "13:30", "14:30", "15:30"]]).tz_localize(EASTERN)
        closes = np.asarray(closes, dtype=float)
        opens = np.concatenate([[closes[0]], closes[:-1]])
        # Lows reach further than highs so the close sits above the bar's VWAP.
        return pd.DataFrame({"Open": opens, "High": np.maximum(opens, closes) + pad / 2, "Low": np.minimum(opens, closes) - pad * 1.5,
                             "Close": closes, "Volume": volume}, index=index)

    def test_sixty_minute_range_breakout_on_hourly_bars(self):
        prior = [self.hourly(d, [100] * 7) for d in ["2026-11-16", "2026-11-17", "2026-11-18", "2026-11-19"]]
        today = self.hourly("2026-11-20", [100, 101.5, 103, 105, 106, 106, 106], volume=600_000.0)
        days = bt.prepare_days(pd.concat(prior + [today]), bar_minutes=60)
        self.assertEqual(len(days[0]["close"]), 7)
        trades = bt.simulate_ticker("AAA", days, replace(bt.LIVE_27NOV, trigger="OR60", mode="stop"), spy={})
        self.assertEqual(len(trades), 1)
        self.assertAlmostEqual(trades[0]["Entry"], 100.5)     # the 9:30-10:30 high (100 + half the pad)
        self.assertEqual(trades[0]["Outcome"], "Target")
        # A 30-minute range can't be measured on hourly bars.
        self.assertEqual(bt.simulate_ticker("AAA", days, replace(bt.LIVE_27NOV, trigger="OR30", mode="stop"), spy={}), [])
