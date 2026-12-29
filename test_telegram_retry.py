"""Telegram sends retry network glitches, and a failed AI brief doesn't fail the morning scan."""
import unittest
from unittest import mock

import pandas as pd
import requests

import scheduled_scan


def _response(status):
    response = mock.Mock(status_code=status)
    response.raise_for_status.side_effect = (
        requests.HTTPError(f"{status}") if status >= 400 else None
    )
    return response


class TelegramRetryTest(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(scheduled_scan.time, "sleep")
        self.sleep = patcher.start()
        self.addCleanup(patcher.stop)

    def test_connection_reset_is_retried(self):
        with mock.patch.object(scheduled_scan.requests, "post",
                               side_effect=[requests.ConnectionError("reset"), _response(200)]) as post:
            scheduled_scan.send_telegram("t", "c", "hello")
        self.assertEqual(post.call_count, 2)

    def test_server_error_is_retried(self):
        with mock.patch.object(scheduled_scan.requests, "post",
                               side_effect=[_response(502), _response(429), _response(200)]) as post:
            scheduled_scan.send_telegram("t", "c", "hello")
        self.assertEqual(post.call_count, 3)

    def test_gives_up_after_three_attempts(self):
        with mock.patch.object(scheduled_scan.requests, "post",
                               side_effect=requests.ConnectionError("reset")) as post:
            with self.assertRaises(requests.ConnectionError):
                scheduled_scan.send_telegram("t", "c", "hello")
        self.assertEqual(post.call_count, scheduled_scan.TELEGRAM_ATTEMPTS)

    def test_client_error_is_not_retried(self):
        with mock.patch.object(scheduled_scan.requests, "post", return_value=_response(400)) as post:
            with self.assertRaises(requests.HTTPError):
                scheduled_scan.send_telegram("t", "c", "hello")
        self.assertEqual(post.call_count, 1)


class BriefFailureTest(unittest.TestCase):
    def test_failed_brief_does_not_fail_the_job(self):
        sent = []

        def fake_send(token, chat_id, html):
            sent.append(html)
            if html == "brief":
                raise requests.ConnectionError("reset")

        results = pd.DataFrame({"Ticker": ["AAA"]})
        with mock.patch.multiple(
            scheduled_scan,
            get_smallcap_regime=mock.Mock(return_value={}),
            scan_smallcap_breakouts=mock.Mock(return_value=results),
            get_upcoming_earnings=mock.Mock(side_effect=RuntimeError("no earnings")),
            get_market_conditions=mock.Mock(side_effect=RuntimeError("no market")),
            grade_top_setups=mock.Mock(return_value=("", [])),
            build_report=mock.Mock(return_value=("md", "list")),
            build_brief=mock.Mock(return_value="brief"),
            send_telegram=fake_send,
        ), mock.patch.dict("os.environ", {"TELEGRAM_BOT_TOKEN": "t", "TELEGRAM_CHAT_ID": "c"}, clear=False):
            self.assertEqual(scheduled_scan.main([]), 0)
        self.assertEqual(sent, ["list", "brief"])

    def test_failed_list_still_fails_the_job(self):
        results = pd.DataFrame({"Ticker": ["AAA"]})
        with mock.patch.multiple(
            scheduled_scan,
            get_smallcap_regime=mock.Mock(return_value={}),
            scan_smallcap_breakouts=mock.Mock(return_value=results),
            get_upcoming_earnings=mock.Mock(side_effect=RuntimeError("no earnings")),
            get_market_conditions=mock.Mock(side_effect=RuntimeError("no market")),
            grade_top_setups=mock.Mock(return_value=("", [])),
            build_report=mock.Mock(return_value=("md", "list")),
            build_brief=mock.Mock(return_value="brief"),
            send_telegram=mock.Mock(side_effect=requests.ConnectionError("reset")),
        ), mock.patch.dict("os.environ", {"TELEGRAM_BOT_TOKEN": "t", "TELEGRAM_CHAT_ID": "c"}, clear=False):
            with self.assertRaises(requests.ConnectionError):
                scheduled_scan.main([])


if __name__ == "__main__":
    unittest.main()
