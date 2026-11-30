import unittest
from datetime import datetime
from unittest import mock
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import daytrade_alerts
import largecap_scanner
import smallcap_screener
from daytrade_engine import (
    BREAKING_OUT, MAX_RISK_PCT, MIN_RISK_PCT, NEAR_TRIGGER, PHASE_PREMARKET, PHASE_SESSION, analyze_daytrade_setup,
    day_change_pct, evaluate_daytrade, qualifies_daytrade, rank_daytrade_candidates, score_daytrade, split_sessions,
)

EASTERN = ZoneInfo("America/New_York")


def day_bars(day: str, start: str, end: str, price: float, volume: float, high_pad: float = 0.2, low_pad: float = 0.2):
    index = pd.date_range(f"{day} {start}", f"{day} {end}", freq="5min", tz=EASTERN, inclusive="left")
    closes = np.full(len(index), price, dtype=float)
    return pd.DataFrame({
        "Open": closes, "High": closes + high_pad, "Low": closes - low_pad, "Close": closes,
        "Volume": np.full(len(index), volume, dtype=float),
    }, index=index)


def history(today_regular=None, today_premarket=None, prior_price=100.0, prior_volume=10_000.0, prior_pad=1.0):
    """Two prior days (100 +/- 1, so the prior high is 101 and the daily range 2%), then today's bars."""
    frames = []
    for day in ("2026-10-28", "2026-10-29"):
        frames.append(day_bars(day, "04:00", "09:30", prior_price, prior_volume / 10))
        frames.append(day_bars(day, "09:30", "16:00", prior_price, prior_volume, high_pad=prior_pad, low_pad=prior_pad))
    if today_premarket is not None:
        frames.append(today_premarket)
    if today_regular is not None:
        frames.append(today_regular)
    return pd.concat(frames)


def breakout_day(prior_pad=1.0):
    """Opening range (9:30-10:00) 101-102, then a push to 102.3 on heavy volume, above VWAP."""
    opening = day_bars("2026-10-30", "09:30", "10:00", 101.5, 40_000, high_pad=0.5, low_pad=0.5)
    push = day_bars("2026-10-30", "10:00", "10:30", 102.1, 30_000, high_pad=0.2, low_pad=0.1)
    push.iloc[-1, push.columns.get_loc("Close")] = 102.3
    push.iloc[-1, push.columns.get_loc("High")] = 102.4
    premarket = day_bars("2026-10-30", "08:00", "09:30", 101.0, 3_000, high_pad=0.3, low_pad=0.3)
    return history(pd.concat([opening, push]), premarket, prior_pad=prior_pad)


def make_setup(**overrides):
    setup = {
        "phase": PHASE_SESSION, "price": 102.3, "trigger": 102.0, "trigger_level": "OR high",
        "distance_to_trigger": -0.003, "status": BREAKING_OUT, "stop": 101.0, "target": 104.0, "risk_pct": 0.01,
        "rvol": 3.0, "vwap": 101.6, "above_vwap": True, "or_high": 102.0, "or_low": 101.0, "pm_high": 101.3,
        "prior_high": 100.2, "prior_low": 99.8, "prior_close": 100.0, "above_prior_high": True, "change_pct": 2.3,
        "relative_strength": 1.8, "avg_dollar_volume": 500_000_000,
    }
    setup.update(overrides)
    return setup


class DayTradeSetupTests(unittest.TestCase):
    """The opening-range rules (trigger_mode "opening_range"); the live prior-day-high rule is below."""

    @staticmethod
    def analyze(bars, *args, **kwargs):
        return analyze_daytrade_setup(bars, *args, **{"trigger_mode": "opening_range", **kwargs})

    def test_live_trigger_is_the_prior_day_high(self):
        setup = analyze_daytrade_setup(breakout_day(prior_pad=1.4))
        self.assertEqual(setup["trigger_level"], "Prior high")
        self.assertAlmostEqual(setup["trigger"], 101.4)
        self.assertEqual(setup["status"], BREAKING_OUT)
        self.assertAlmostEqual(setup["atr_pct"], 2.8 / 102.3)

    def test_sessions_split_premarket_and_regular_in_new_york_time(self):
        bars = breakout_day().tz_convert("UTC")
        sessions = split_sessions(bars)
        today = sessions[list(sessions)[-1]]
        self.assertEqual(len(today["premarket"]), 18)
        self.assertEqual(today["regular"].index[0].strftime("%H:%M"), "09:30")

    def test_opening_range_breakout_levels(self):
        setup = self.analyze(breakout_day(), benchmark_change=0.5)

        self.assertEqual(setup["phase"], PHASE_SESSION)
        self.assertEqual(setup["trigger_level"], "OR high")
        self.assertAlmostEqual(setup["trigger"], 102.0)
        self.assertAlmostEqual(setup["or_low"], 101.0)
        self.assertEqual(setup["status"], BREAKING_OUT)
        self.assertTrue(setup["above_vwap"])
        self.assertTrue(setup["above_prior_high"])
        self.assertAlmostEqual(setup["change_pct"], 2.3)
        self.assertAlmostEqual(setup["relative_strength"], 1.8)
        # Risk and target are measured from the entry (the price, already through the trigger). The
        # daily range is 2 (2%), so the stop sits 1-2 under the entry: VWAP (~101.9) is too close and
        # the opening-range low (101.0) is 1.3 under it.
        self.assertAlmostEqual(setup["entry"], 102.3)
        self.assertAlmostEqual(setup["atr_pct"], 2.0 / 102.3)
        self.assertAlmostEqual(setup["stop"], 101.0)
        self.assertAlmostEqual(setup["target"], 102.3 + 2 * 1.3)
        self.assertGreaterEqual(setup["risk_pct"], MIN_RISK_PCT - 1e-9)
        self.assertLessEqual(setup["risk_pct"], MAX_RISK_PCT + 1e-9)

    def test_opening_range_length_is_configurable(self):
        bars = breakout_day()
        self.assertAlmostEqual(self.analyze(bars)["trigger"], 102.0)   # 30-minute default
        # Before 10:00 a 30-minute range isn't complete; a 15-minute one is.
        early = bars[bars.index < pd.Timestamp("2026-10-30 09:50", tz=EASTERN)]
        self.assertEqual(self.analyze(early)["trigger_level"], "PM high")
        self.assertEqual(self.analyze(early, opening_range_minutes=15)["trigger_level"], "OR high")

    def test_relative_volume_compares_the_same_stretch_of_prior_sessions(self):
        setup = self.analyze(breakout_day())
        # Today: 6 bars x 40k + 6 bars x 30k = 420k by 10:25; prior days: 12 bars x 10k = 120k.
        self.assertAlmostEqual(setup["rvol"], 420_000 / 120_000, places=3)
        self.assertAlmostEqual(setup["avg_dollar_volume"], 100.0 * 10_000 * 78)

    def test_premarket_uses_premarket_high_as_trigger(self):
        premarket = day_bars("2026-10-30", "07:00", "09:00", 101.0, 5_000, high_pad=0.3, low_pad=0.3)
        setup = self.analyze(history(today_premarket=premarket))

        self.assertEqual(setup["phase"], PHASE_PREMARKET)
        self.assertEqual(setup["trigger_level"], "PM high")
        self.assertAlmostEqual(setup["trigger"], 101.3)
        self.assertEqual(setup["status"], NEAR_TRIGGER)
        self.assertIsNone(setup["vwap"])
        self.assertTrue(setup["above_vwap"])

    def test_stop_is_capped_at_one_daily_range(self):
        opening = day_bars("2026-10-30", "09:30", "10:00", 100.0, 40_000, high_pad=5.0, low_pad=5.0)
        later = day_bars("2026-10-30", "10:00", "10:15", 104.8, 40_000, high_pad=0.1, low_pad=0.1)
        setup = self.analyze(history(pd.concat([opening, later])))
        # Entry is the 105 trigger (not through it yet); the opening-range low is 10 under it, the
        # daily range is 2, so the stop is a full range under the entry.
        self.assertAlmostEqual(setup["stop"], 105.0 - 2.0)

    def test_quiet_stocks_do_not_qualify(self):
        self.assertFalse(qualifies_daytrade(make_setup(atr_pct=0.01), 1.5, 100e6))
        self.assertFalse(qualifies_daytrade(make_setup(atr_pct=0.02), 1.5, 100e6))
        self.assertTrue(qualifies_daytrade(make_setup(atr_pct=0.03), 1.5, 100e6))

    def test_needs_a_prior_session(self):
        today = day_bars("2026-10-30", "09:30", "10:30", 100.0, 10_000)
        self.assertIsNone(self.analyze(today))
        self.assertIsNone(self.analyze(pd.DataFrame()))
        self.assertIsNone(self.analyze(None))

    def test_day_change_for_benchmark(self):
        self.assertAlmostEqual(day_change_pct(breakout_day()), 2.3)
        self.assertIsNone(day_change_pct(pd.DataFrame()))


class DayTradeRankingTests(unittest.TestCase):
    def test_score_rewards_volume_and_closeness(self):
        strong = score_daytrade(make_setup())
        self.assertGreater(strong, score_daytrade(make_setup(rvol=1.2)))
        self.assertGreater(strong, score_daytrade(make_setup(distance_to_trigger=0.012, status=NEAR_TRIGGER)))
        self.assertLessEqual(score_daytrade(make_setup(), rs_percentile=1.0), 100)

    def test_qualification_filters(self):
        self.assertTrue(qualifies_daytrade(make_setup(), 1.5, 100e6))
        self.assertFalse(qualifies_daytrade(make_setup(rvol=1.2), 1.5, 100e6))
        self.assertFalse(qualifies_daytrade(make_setup(above_vwap=False), 1.5, 100e6))
        self.assertFalse(qualifies_daytrade(make_setup(distance_to_trigger=-0.02), 1.5, 100e6))   # extended
        self.assertFalse(qualifies_daytrade(make_setup(distance_to_trigger=0.03), 1.5, 100e6))    # too far below
        self.assertFalse(qualifies_daytrade(make_setup(avg_dollar_volume=50e6), 1.5, 100e6))
        self.assertFalse(qualifies_daytrade(None, 1.5, 100e6))

    def test_rank_orders_by_score_and_drops_unqualified(self):
        setups = {
            "AAA": make_setup(),
            "BBB": make_setup(rvol=2.2, relative_strength=-1.0),
            "CCC": make_setup(rvol=1.0),
            "DDD": None,
        }
        ranked = rank_daytrade_candidates(setups, metadata={"AAA": {"name": "Alpha", "market_cap": 50e9}})
        self.assertEqual(list(ranked["Ticker"]), ["AAA", "BBB"])
        self.assertEqual(ranked.loc[0, "Name"], "Alpha")
        self.assertEqual(ranked.loc[0, "Status"], BREAKING_OUT)
        self.assertTrue(rank_daytrade_candidates({"CCC": make_setup(rvol=1.0)}).empty)


class DayTradeOutcomeTests(unittest.TestCase):
    def bars(self, rows):
        index = pd.date_range("2026-10-30 10:00", periods=len(rows), freq="5min", tz=EASTERN)
        return pd.DataFrame(rows, columns=["High", "Low", "Close"], index=index)

    def test_target_first(self):
        result = evaluate_daytrade(100, 99, 102, self.bars([(100.5, 99.5, 100.2), (102.1, 100.1, 102.0)]))
        self.assertEqual(result, {"Outcome": "Target", "Exit": 102.0, "R": 2.0, "Exit Date": "2026-10-30"})

    def test_stop_wins_when_one_bar_spans_both(self):
        result = evaluate_daytrade(100, 99, 102, self.bars([(102.5, 98.5, 100.0)]))
        self.assertEqual(result["Outcome"], "Stop")
        self.assertEqual(result["R"], -1.0)

    def test_stays_open_until_stop_or_target(self):
        result = evaluate_daytrade(100, 99, 102, self.bars([(100.6, 99.6, 100.5)]))
        self.assertEqual(result, {"Outcome": "Open", "Exit": 100.5, "R": 0.5, "Exit Date": "2026-10-30"})

    def test_gap_through_the_stop_fills_at_the_open(self):
        index = pd.DatetimeIndex(["2026-10-30 15:55", "2026-11-02 09:30"]).tz_localize(EASTERN)
        bars = pd.DataFrame(
            [(100.2, 100.6, 99.8, 100.1), (98.0, 98.5, 97.5, 98.2)], columns=["Open", "High", "Low", "Close"], index=index,
        )
        result = evaluate_daytrade(100, 99, 102, bars)
        self.assertEqual(result, {"Outcome": "Stop", "Exit": 98.0, "R": -2.0, "Exit Date": "2026-11-02"})


class LargeCapUniverseTests(unittest.TestCase):
    def nasdaq_payload(self):
        return {"data": {"rows": [
            {"symbol": "MEGA", "name": "Mega", "marketCap": "2,000,000,000,000", "lastsale": "$400", "volume": "20,000,000"},
            {"symbol": "BIG", "name": "Big", "marketCap": "50,000,000,000", "lastsale": "$100", "volume": "5,000,000"},
            {"symbol": "SMALL", "name": "Small", "marketCap": "1,000,000,000", "lastsale": "$20", "volume": "9,000,000"},
            {"symbol": "CHEAP", "name": "Cheap", "marketCap": "20,000,000,000", "lastsale": "$5", "volume": "90,000,000"},
            {"symbol": "THIN", "name": "Thin", "marketCap": "20,000,000,000", "lastsale": "$50", "volume": "500,000"},
        ]}}

    def nasdaq_response(self):
        response = mock.Mock()
        response.json.return_value = self.nasdaq_payload()
        response.raise_for_status.return_value = None
        return response

    def setUp(self):
        largecap_scanner.get_largecap_universe.clear()

    def test_nasdaq_fallback_keeps_liquid_large_caps(self):
        with mock.patch("yfinance.screen", side_effect=Exception("401 Unauthorized")), \
                mock.patch("requests.get", return_value=self.nasdaq_response()):
            source, universe = largecap_scanner.get_largecap_universe()
        self.assertEqual(source, "Nasdaq screener")
        self.assertEqual(list(universe), ["MEGA", "BIG"])

    def test_small_cap_parsing_defaults_are_unchanged(self):
        self.assertEqual(list(smallcap_screener.parse_nasdaq_rows(self.nasdaq_payload())), ["SMALL"])

    def test_predefined_screen_applies_large_cap_bounds(self):
        quotes = {"quotes": [
            {"symbol": "BIG", "marketCap": 50e9, "regularMarketPrice": 100.0},
            {"symbol": "SMALL", "marketCap": 1e9, "regularMarketPrice": 20.0},
        ]}
        with mock.patch("yfinance.screen", side_effect=[Exception("401"), quotes]) as screen, \
                mock.patch("requests.get", side_effect=Exception("403")):
            source, universe = largecap_scanner.get_largecap_universe()
        self.assertEqual(source, "Yahoo most-active screen")
        self.assertEqual(list(universe), ["BIG"])
        self.assertEqual(screen.call_args.args, ("most_actives",))

    def test_scan_uses_fallback_list_and_spy(self):
        frames = {ticker: breakout_day(prior_pad=1.4) for ticker in ["AAPL", "SPY"]}
        batch = pd.concat(frames, axis=1)
        with mock.patch("yfinance.screen", side_effect=Exception("401")), \
                mock.patch("requests.get", side_effect=Exception("403")), \
                mock.patch("yfinance.download", return_value=batch) as download:
            result = largecap_scanner.scan_daytrade_setups(min_dollar_volume=1)
        self.assertEqual(result.attrs["universe_source"], "fallback list")
        self.assertEqual(result.attrs["analyzed"], 1)   # only AAPL of the fallback list has bars
        self.assertEqual(result.attrs["benchmark_change"], 2.3)
        self.assertEqual(list(result["Ticker"]), ["AAPL"])
        self.assertAlmostEqual(result.loc[0, "RS vs SPY"], 0.0)
        self.assertTrue(download.call_args.kwargs["prepost"])
        self.assertIn("SPY", download.call_args.kwargs["tickers"])

    def test_scan_raises_without_data(self):
        with mock.patch("yfinance.screen", side_effect=Exception("401")), \
                mock.patch("requests.get", side_effect=Exception("403")), \
                mock.patch("yfinance.download", return_value=pd.DataFrame()):
            with self.assertRaisesRegex(RuntimeError, "No intraday data"):
                largecap_scanner.scan_daytrade_setups()


class DayTradeAlertTests(unittest.TestCase):
    def results(self):
        ranked = rank_daytrade_candidates({
            "AAA": make_setup(),
            "BBB": make_setup(distance_to_trigger=0.005, status=NEAR_TRIGGER),
            "CCC": make_setup(rvol=1.6, change_pct=0.1, above_prior_high=False, relative_strength=-2),
        })
        ranked.attrs.update({"analyzed": 3, "benchmark_change": 0.4})
        return ranked

    def test_alert_window(self):
        self.assertFalse(daytrade_alerts.in_alert_window(datetime(2026, 10, 30, 10, 15, tzinfo=EASTERN)))  # opening chop
        self.assertTrue(daytrade_alerts.in_alert_window(datetime(2026, 10, 30, 10, 30, tzinfo=EASTERN)))
        self.assertFalse(daytrade_alerts.in_alert_window(datetime(2026, 10, 30, 15, 30, tzinfo=EASTERN)))
        self.assertFalse(daytrade_alerts.in_alert_window(datetime(2026, 10, 31, 11, 0, tzinfo=EASTERN)))  # Saturday

    def test_only_fresh_high_scoring_breakouts_are_picked(self):
        results = self.results()
        picked = [pick["Ticker"] for pick in daytrade_alerts.pick_alerts(results, already=set())]
        self.assertEqual(picked, ["AAA"])
        self.assertEqual(daytrade_alerts.pick_alerts(results, already={"AAA"}), [])

    def test_alerts_are_sent_once_and_saved(self):
        now = datetime(2026, 10, 30, 10, 15, tzinfo=EASTERN)
        sent = []
        import tempfile, os
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "daytrade_alerts.csv")
            for _ in range(2):
                daytrade_alerts.check_daytrades(path, now, lambda message: sent.append(message) or True, scan=self.results, earnings={})
            saved = daytrade_alerts.read_alerts(path)
        self.assertEqual(len(sent), 1)
        self.assertIn("<b>AAA</b>", sent[0])
        self.assertIn("SPY +0.40%", sent[0])
        self.assertEqual(list(saved["Ticker"]), ["AAA"])
        self.assertEqual(saved.loc[0, "Time"], "10:15")

    def test_recap_scores_the_days_alerts(self):
        alerts = pd.DataFrame([{
            "Date": "2026-10-30", "Time": "10:15", "Ticker": "AAA", "Price": 102.3, "Trigger": 102.0,
            "Stop": 101.0, "Target": 104.0, "RVOL": 3.0, "Day Score": 80,
        }]).reindex(columns=daytrade_alerts.DAYTRADE_COLUMNS)
        before = day_bars("2026-10-30", "09:30", "10:15", 101.5, 1000, high_pad=5)   # would hit target, but before the alert
        after = day_bars("2026-10-30", "10:15", "11:00", 102.5, 1000, high_pad=0.1, low_pad=0.1)
        after.iloc[3, after.columns.get_loc("High")] = 104.5
        intraday = pd.concat({"AAA": pd.concat([before, after])}, axis=1)

        scored = daytrade_alerts.score_alerts(alerts, "2026-10-30", intraday)

        self.assertEqual(scored.loc[0, "Outcome"], "Target")
        self.assertAlmostEqual(scored.loc[0, "R"], round((104.0 - 102.3) / 1.3, 2))
        self.assertEqual(scored.loc[0, "Exit Date"], "2026-10-30")
        self.assertEqual(scored.loc[0, "Days Held"], 0)
        lines = daytrade_alerts.recap_lines(scored, "2026-10-30")
        self.assertIn("Target", lines[0])
        self.assertTrue(any("1 trades" in line for line in lines))
        self.assertEqual(daytrade_alerts.recap_lines(scored, "2026-10-31")[0], "No new large-cap day-trade alerts today.")

    def carried_alert(self, **extra):
        return pd.DataFrame([{
            "Date": "2026-10-29", "Time": "10:15", "Ticker": "AAA", "Price": 102.3, "Trigger": 102.0,
            "Stop": 101.0, "Target": 104.9, "RVOL": 3.0, "Day Score": 80, **extra,
        }]).reindex(columns=daytrade_alerts.DAYTRADE_COLUMNS)

    def two_days(self, second_day_high):
        first = day_bars("2026-10-29", "10:15", "16:00", 102.5, 1000, high_pad=0.1, low_pad=0.1)
        first.iloc[-1, first.columns.get_loc("Close")] = 103.0
        second = day_bars("2026-10-30", "09:30", "16:00", 103.5, 1000, high_pad=0.1, low_pad=0.1)
        second.iloc[10, second.columns.get_loc("High")] = second_day_high
        return {"AAA": pd.concat([first, second])}

    def test_trades_carry_over_to_the_next_day_until_target(self):
        bars = self.two_days(second_day_high=105.0)
        # Evening of the alert day: still open, marked at the close, with the old rule's result kept.
        first_evening = daytrade_alerts.score_alerts(self.carried_alert(Outcome="Open"), "2026-10-29", bars)
        self.assertEqual(first_evening.loc[0, "Outcome"], "Open")
        self.assertEqual(first_evening.loc[0, "Exit"], 103.0)
        self.assertAlmostEqual(first_evening.loc[0, "Close R"], round(0.7 / 1.3, 2))
        self.assertIn("open, 103.00 at the close", daytrade_alerts.recap_lines(first_evening, "2026-10-29")[0])
        self.assertEqual(daytrade_alerts.open_tickers(first_evening), {"AAA"})
        # Next evening: the target is hit, a trading day later.
        second_evening = daytrade_alerts.score_alerts(first_evening, "2026-10-30", bars)
        self.assertEqual(second_evening.loc[0, "Outcome"], "Target")
        self.assertEqual(second_evening.loc[0, "Exit Date"], "2026-10-30")
        self.assertEqual(second_evening.loc[0, "Days Held"], 1)
        lines = daytrade_alerts.recap_lines(second_evening, "2026-10-30")
        self.assertTrue(any("from 2026-10-29: Target" in line for line in lines))
        summary = daytrade_alerts.summarize_daytrades(second_evening)
        self.assertEqual((summary["trades"], summary["open"], summary["target_pct"]), (1, 0, 100.0))

    def test_old_close_at_the_bell_results_are_reopened(self):
        legacy = self.carried_alert(Outcome="Close", Exit=103.0, R=0.54)
        self.assertEqual(daytrade_alerts.summarize_daytrades(legacy)["open"], 1)
        scored = daytrade_alerts.score_alerts(legacy, "2026-10-30", self.two_days(second_day_high=103.8))
        self.assertEqual(scored.loc[0, "Outcome"], "Open")
        self.assertEqual(scored.loc[0, "Close R"], 0.54)
        self.assertEqual(scored.loc[0, "Days Held"], 1)
        self.assertIn("Still open from earlier days (1, oldest first): AAA", "\n".join(daytrade_alerts.recap_lines(scored, "2026-10-30")))

    def test_open_trade_blocks_a_new_alert_on_the_ticker(self):
        import tempfile, os
        now = datetime(2026, 10, 30, 10, 15, tzinfo=EASTERN)
        sent = []
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "daytrade_alerts.csv")
            self.carried_alert(Outcome="Open").to_csv(path, index=False)
            daytrade_alerts.check_daytrades(path, now, lambda message: sent.append(message) or True, scan=self.results, earnings={})
        self.assertEqual(sent, [])

    def test_missing_alert_file_is_empty(self):
        self.assertTrue(daytrade_alerts.read_alerts("/nonexistent/daytrade_alerts.csv").empty)
        self.assertEqual(daytrade_alerts.summarize_daytrades(daytrade_alerts.read_alerts("/nonexistent.csv")), {"trades": 0, "open": 0})


class PrivateRepoFetchTests(unittest.TestCase):
    def response(self, status=200, text=""):
        response = mock.Mock(status_code=status, text=text)
        response.raise_for_status.return_value = None
        return response

    def test_token_reads_through_the_contents_api(self):
        import signal_log
        csv = "Date,Time,Ticker,Price\n2026-10-30,10:15,AAA,102.3\n"
        with mock.patch("requests.get", return_value=self.response(text=csv)) as get:
            alerts = daytrade_alerts.fetch_published_alerts(token="secret")
        url = get.call_args.args[0]
        self.assertEqual(url, f"https://api.github.com/repos/{signal_log.GITHUB_REPO}/contents/daytrade_alerts.csv")
        self.assertEqual(get.call_args.kwargs["params"], {"ref": "signal-log"})
        self.assertEqual(get.call_args.kwargs["headers"]["Authorization"], "Bearer secret")
        self.assertEqual(list(alerts["Ticker"]), ["AAA"])

    def test_without_token_uses_the_raw_url_and_404_is_empty(self):
        import signal_log
        with mock.patch("requests.get", return_value=self.response(status=404)) as get:
            log = signal_log.fetch_published_log()
        self.assertEqual(get.call_args.args[0], signal_log.LOG_URL)
        self.assertTrue(log.empty)
        self.assertEqual(list(log.columns), signal_log.LOG_COLUMNS)


if __name__ == "__main__":
    unittest.main()


class DayTradeRuleTests(unittest.TestCase):
    """Time stop, market filter, daily cap and AI grading (2026-11-26 review changes)."""

    def bars_over(self, days, price=100.5):
        index = pd.DatetimeIndex([f"{day} 10:00" for day in days]).tz_localize(EASTERN)
        return pd.DataFrame({"Open": price, "High": price + 0.2, "Low": price - 0.2, "Close": price}, index=index)

    def test_time_stop_after_five_trading_days(self):
        days = ["2026-11-02", "2026-11-03", "2026-11-04", "2026-11-05", "2026-11-06", "2026-11-09", "2026-11-10"]
        bars = self.bars_over(days)
        bars.iloc[-1, bars.columns.get_loc("High")] = 110   # would hit target on day 6, too late
        result = evaluate_daytrade(100, 99, 102, bars)
        self.assertEqual(result, {"Outcome": "Time", "Exit": 100.5, "R": 0.5, "Exit Date": "2026-11-09"})
        self.assertEqual(evaluate_daytrade(100, 99, 102, bars.iloc[:6])["Outcome"], "Time")   # out at the 5th close
        self.assertEqual(evaluate_daytrade(100, 99, 102, bars.iloc[:5])["Outcome"], "Open")

    def test_recap_closes_on_time_at_the_fifth_close(self):
        days = ["2026-11-02", "2026-11-03", "2026-11-04", "2026-11-05", "2026-11-06", "2026-11-09"]
        frames = [day_bars(day, "09:30", "16:00", 100.5, 1000, high_pad=0.1, low_pad=0.1) for day in days]
        alert = pd.DataFrame([{"Date": "2026-11-02", "Time": "10:00", "Ticker": "AAA", "Price": 100.0, "Stop": 99.0,
                               "Target": 102.0, "Outcome": "Open"}]).reindex(columns=daytrade_alerts.DAYTRADE_COLUMNS)
        scored = daytrade_alerts.score_alerts(alert, "2026-11-09", {"AAA": pd.concat(frames)})
        self.assertEqual(scored.loc[0, "Outcome"], "Time")
        self.assertEqual(scored.loc[0, "Days Held"], 5)
        self.assertEqual(scored.loc[0, "Exit Date"], "2026-11-09")
        self.assertEqual(daytrade_alerts.open_tickers(scored), set())

    def test_market_gate(self):
        self.assertEqual(daytrade_alerts.market_gate(0.2, 0.1), (daytrade_alerts.MIN_SCORE, ""))
        self.assertIsNone(daytrade_alerts.market_gate(-0.6, 0.1)[0])
        self.assertIsNone(daytrade_alerts.market_gate(0.0, -0.2)[0])   # SPY under its VWAP
        self.assertEqual(daytrade_alerts.market_gate(None, None)[0], daytrade_alerts.MIN_SCORE)

    def scan(self, spy_change=0.4, vwap_gap=0.2):
        ranked = rank_daytrade_candidates({ticker: make_setup() for ticker in ["AAA", "BBB", "CCC", "DDD"]})
        ranked.attrs.update({"analyzed": 4, "benchmark_change": spy_change, "benchmark_vwap_gap": vwap_gap})
        return lambda: ranked

    def run_check(self, existing=None, scan=None, grade=lambda picks, feedback, note: picks, earnings=None):
        import os, tempfile
        sent = []
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "daytrade_alerts.csv")
            if existing is not None:
                existing.to_csv(path, index=False)
            daytrade_alerts.check_daytrades(
                path, datetime(2026, 10, 30, 11, 0, tzinfo=EASTERN), lambda message: sent.append(message) or True,
                scan=scan or self.scan(), grade=grade, earnings=earnings or {},
            )
            return sent, daytrade_alerts.read_alerts(path)

    def test_weak_market_blocks_new_alerts(self):
        sent, saved = self.run_check(scan=self.scan(spy_change=-0.8))
        self.assertEqual((sent, len(saved)), ([], 0))

    def test_daily_cap(self):
        earlier = pd.DataFrame([
            {"Date": "2026-10-30", "Time": "10:00", "Ticker": f"T{i}", "Outcome": "Target", "R": 1.0}
            for i in range(daytrade_alerts.MAX_ALERTS_PER_DAY - 2)
        ]).reindex(columns=daytrade_alerts.DAYTRADE_COLUMNS)
        sent, saved = self.run_check(existing=earlier)
        self.assertEqual(len(saved), daytrade_alerts.MAX_ALERTS_PER_DAY)   # only 2 more today
        self.assertEqual(self.run_check(existing=saved)[0], [])

    def test_ai_grade_c_is_dropped_and_grades_are_logged(self):
        def grade(picks, feedback, note):
            self.assertIn("SPY +0.40%", note)
            return [{**pick, "AI Grade": "A", "AI Reason": "Clean"} for pick in picks if pick["Ticker"] != "AAA"]
        sent, saved = self.run_check(grade=grade)
        self.assertNotIn("AAA", list(saved["Ticker"]))
        self.assertEqual(set(saved["AI Grade"]), {"A"})
        self.assertIn("AI A: Clean", sent[0])

    def test_grade_picks_drops_c_and_survives_ai_failure(self):
        picks = [{"Ticker": "AAA"}, {"Ticker": "BBB"}]
        feedback = {"trades": 0, "table": pd.DataFrame()}
        with mock.patch("llm_engine.is_ai_configured", return_value=True), \
                mock.patch("llm_engine.generate_json", return_value={"reviews": [
                    {"ticker": "AAA", "grade": "C", "reason": "Weak record"}, {"ticker": "BBB", "grade": "B", "reason": "Ok"}]}):
            graded = daytrade_alerts.grade_picks(picks, feedback, "")
        self.assertEqual([(p["Ticker"], p["AI Grade"]) for p in graded], [("BBB", "B")])
        with mock.patch("llm_engine.is_ai_configured", return_value=True), \
                mock.patch("llm_engine.generate_json", side_effect=RuntimeError("quota")):
            self.assertEqual(daytrade_alerts.grade_picks(picks, feedback, ""), picks)


class SaferHoldingTests(unittest.TestCase):
    """Hold overnight only in profit, never into earnings, and replay old trades under the new rule."""

    def two_days(self, first_close, second_high=100.6):
        first = day_bars("2026-11-23", "10:00", "16:00", 100.3, 1000, high_pad=0.1, low_pad=0.1)
        first.iloc[-1, first.columns.get_loc("Close")] = first_close
        second = day_bars("2026-11-24", "09:30", "16:00", 100.3, 1000, high_pad=0.1, low_pad=0.1)
        second.iloc[5, second.columns.get_loc("High")] = second_high
        return pd.concat([first, second])

    def test_a_losing_trade_is_closed_at_the_bell(self):
        result = evaluate_daytrade(100.0, 99.0, 102.0, self.two_days(first_close=99.8, second_high=103))
        self.assertEqual(result, {"Outcome": "Bell", "Exit": 99.8, "R": -0.2, "Exit Date": "2026-11-23"})

    def test_a_winning_trade_is_held_overnight(self):
        result = evaluate_daytrade(100.0, 99.0, 102.0, self.two_days(first_close=100.5, second_high=103))
        self.assertEqual((result["Outcome"], result["Exit Date"]), ("Target", "2026-11-24"))

    def test_never_held_into_earnings(self):
        bars = self.two_days(first_close=100.5, second_high=103)
        result = evaluate_daytrade(100.0, 99.0, 102.0, bars, earnings_date="2026-11-24")
        self.assertEqual(result, {"Outcome": "Earnings", "Exit": 100.5, "R": 0.5, "Exit Date": "2026-11-23"})
        # Reporting later than the next session doesn't cut the trade short.
        self.assertEqual(evaluate_daytrade(100.0, 99.0, 102.0, bars, earnings_date="2026-11-30")["Outcome"], "Target")

    def test_unfinished_day_is_left_open(self):
        bars = self.two_days(first_close=99.8)
        self.assertEqual(evaluate_daytrade(100.0, 99.0, 102.0, bars.iloc[:5], last_day_complete=False)["Outcome"], "Open")

    def test_trades_closed_under_the_old_rule_are_replayed_once(self):
        old = pd.DataFrame([{
            "Date": "2026-11-23", "Time": "10:00", "Ticker": "AAA", "Price": 100.0, "Stop": 99.0, "Target": 102.0,
            "Outcome": "Stop", "Exit": 97.0, "R": -3.0, "Exit Date": "2026-11-24", "Close R": -0.2,
        }]).reindex(columns=daytrade_alerts.DAYTRADE_COLUMNS)
        self.assertTrue(daytrade_alerts.needs_replay(old, "2026-11-30").all())
        scored = daytrade_alerts.score_alerts(
            old, "2026-11-30", {"AAA": self.two_days(first_close=99.8)}, {"AAA": ["2026-11-02", "2026-12-03"]},
        )
        self.assertEqual((scored.loc[0, "Outcome"], scored.loc[0, "R"]), ("Bell", -0.2))
        self.assertEqual(scored.loc[0, "Earnings"], "2026-12-03")
        self.assertFalse(daytrade_alerts.needs_replay(scored, "2026-11-30").any())
        # Too old for 5-minute bars: left as it was.
        self.assertFalse(daytrade_alerts.needs_replay(old, "2027-02-01").any())

    def test_alert_names_the_earnings_date(self):
        import os, tempfile
        ranked = rank_daytrade_candidates({"AAA": make_setup()})
        ranked.attrs.update({"analyzed": 1, "benchmark_change": 0.4})
        sent = []
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "daytrade_alerts.csv")
            daytrade_alerts.check_daytrades(
                path, datetime(2026, 10, 30, 11, 0, tzinfo=EASTERN), lambda message: sent.append(message) or True,
                scan=lambda: ranked, grade=lambda picks, feedback, note: picks, earnings={"AAA": ["2026-11-03"]},
            )
            saved = daytrade_alerts.read_alerts(path)
        self.assertIn("reports 2026-11-03, out at the close before", sent[0])
        self.assertEqual(saved.loc[0, "Earnings"], "2026-11-03")
        self.assertEqual(saved.loc[0, "Exit Rule"], daytrade_alerts.EXIT_RULE)

    def test_earnings_by_symbol_keeps_every_date_and_skips_failed_days(self):
        from datetime import date
        from earnings_engine import nasdaq_earnings_by_symbol, next_report

        def fetch(day):
            if day == date(2026, 11, 25):
                raise RuntimeError("timeout")
            return {"data": {"rows": [{"symbol": "aaa"}]}}
        calendar = nasdaq_earnings_by_symbol(date(2026, 11, 23), date(2026, 11, 29), fetch=fetch)
        self.assertEqual(calendar["AAA"], ["2026-11-23", "2026-11-24", "2026-11-26", "2026-11-27"])
        self.assertEqual(next_report(calendar, "aaa", "2026-11-25"), "2026-11-26")
        self.assertIsNone(next_report(calendar, "BBB", "2026-11-25"))
