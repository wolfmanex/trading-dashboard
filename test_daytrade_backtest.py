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


class IdeaVariantTests(unittest.TestCase):
    prior = BacktestTests.prior

    def days(self, last_day, daily=None, earnings=frozenset()):
        days = stock([quiet(d) for d in self.prior] + last_day)
        features = daily or {}
        return bt.attach_daily(days, features, set(earnings))

    def test_gap_filter_needs_the_open_above_the_prior_close(self):
        base = replace(bt.LIVE_27NOV, mode="close")
        days = self.days([breakout("2026-11-20", np.linspace(101.8, 106, 20))])   # opens flat at 100
        self.assertEqual(len(bt.simulate_ticker("AAA", days, base, spy={})), 1)
        self.assertEqual(bt.simulate_ticker("AAA", days, replace(base, min_gap_pct=1.0), spy={}), [])

    def test_earnings_filter_only_trades_the_session_after_a_report(self):
        variant = replace(bt.LIVE_27NOV, mode="close", earnings=True)
        last = [breakout("2026-11-20", np.linspace(101.8, 106, 20))]
        self.assertEqual(bt.simulate_ticker("AAA", self.days(last), variant, spy={}), [])
        self.assertEqual(len(bt.simulate_ticker("AAA", self.days(last, earnings={"2026-11-20"}), variant, spy={})), 1)

    def test_earnings_sessions_map_after_close_reports_to_the_next_day(self):
        dates = ["2026-11-18", "2026-11-19", "2026-11-20", "2026-11-23"]
        reports = [pd.Timestamp("2026-11-19 07:00", tz=EASTERN), pd.Timestamp("2026-11-20 16:05", tz=EASTERN)]
        self.assertEqual(bt.earnings_sessions(reports, dates), {"2026-11-19", "2026-11-23"})

    def test_trend_filter_uses_the_prior_close_against_its_averages(self):
        variant = replace(bt.LIVE_27NOV, mode="close", trend="stock+spy")
        last = [breakout("2026-11-20", np.linspace(101.8, 106, 20))]
        up = {"2026-11-20": {"prev_close": 100.0, "sma20": 95.0, "sma50": 90.0, "high20": 101.0, "high252": 120.0}}
        down = {"2026-11-20": {**up["2026-11-20"], "sma50": 105.0}}
        self.assertEqual(len(bt.simulate_ticker("AAA", self.days(last, up), variant, spy={}, spy_trend={"2026-11-20": True})), 1)
        self.assertEqual(bt.simulate_ticker("AAA", self.days(last, up), variant, spy={}, spy_trend={"2026-11-20": False}), [])
        self.assertEqual(bt.simulate_ticker("AAA", self.days(last, down), variant, spy={}, spy_trend={"2026-11-20": True}), [])

    def test_daily_features_are_known_before_the_open(self):
        index = pd.date_range("2026-01-01", periods=60, freq="B")
        daily = pd.DataFrame({"Close": np.arange(60, dtype=float), "High": np.arange(60, dtype=float) + 1}, index=index)
        features = bt.daily_features(daily)
        last = features[index[-1].strftime("%Y-%m-%d")]
        self.assertEqual(last["prev_close"], 58.0)
        self.assertEqual(last["high20"], 59.0)            # yesterday's high, not today's
        self.assertAlmostEqual(last["sma50"], np.mean(np.arange(9, 59)))

    def test_twenty_day_breakout_swing_holds_a_loser_overnight_and_blocks_reentry(self):
        # Through the 20-day high of 101 at 10:05, then drifts just under the entry: a hold exit would
        # sell at the bell, a swing trade carries on to its stop on the next day.
        features = {d: {"prev_close": 100.0, "sma20": 99.0, "sma50": 98.0, "high20": 100.9, "high252": 130.0}
                    for d in ["2026-11-20", "2026-11-23"]}
        swing = replace(bt.LIVE_27NOV, trigger="D20", mode="close", exit="swing", stop="atr1.5", target_r=3.0,
                        max_hold=10, spy_filter=False)
        second = breakout("2026-11-23", [101.3] * 5 + [90.0] * 10)
        days = self.days([breakout("2026-11-20", [101.2] * 20), second], features)
        trades = bt.simulate_ticker("AAA", days, swing, spy={})
        self.assertEqual(len(trades), 1)                  # no new trade on the 23rd while the first is open
        self.assertEqual(trades[0]["Outcome"], "Stop")
        self.assertEqual(trades[0]["Days"], 1)
        bell = bt.simulate_ticker("AAA", days, replace(swing, exit="hold"), spy={})
        self.assertEqual(bell[0]["Outcome"], "Bell")

    def test_control_enters_the_same_stock_on_random_days(self):
        quiet_days = [quiet(d) for d in ["2026-11-09", "2026-11-10", "2026-11-11", "2026-11-12", "2026-11-13"] + self.prior]
        days = {"AAA": stock(quiet_days + [breakout("2026-11-20", np.linspace(101.8, 106, 20))])}
        variant = replace(bt.LIVE_27NOV, mode="close", exit="flat")
        summary, trades = bt.run(days, {}, [variant], control=True)
        self.assertEqual(len(trades), 1)
        control = summary.loc[0, "Control R"]
        self.assertTrue(np.isfinite(control))
        self.assertLess(control, summary.loc[0, "Avg R"])   # random days are flat; the breakout ran to target
        self.assertAlmostEqual(summary.loc[0, "Edge vs Control"], summary.loc[0, "Avg R"] - control, places=3)

    def test_idea_variants_have_unique_names(self):
        for bars in (5, 60):
            names = [v.name for v in bt.idea_variants(bars)]
            self.assertEqual(len(names), len(set(names)))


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


if __name__ == "__main__":
    unittest.main()
