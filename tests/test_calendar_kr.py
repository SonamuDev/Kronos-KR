"""Regression tests for the scheduled KRX calendar without model dependencies."""
from datetime import date
import unittest
import warnings

import pandas as pd

from kronos_kr.calendar_kr import is_krx_trading_day, next_krx_trading_days


def dates(anchor: str, count: int = 20) -> list[str]:
    # The publisher passes a pandas Timestamp from the latest OHLCV bar.
    return next_krx_trading_days(pd.Timestamp(anchor), count=count).dt.strftime("%Y-%m-%d").tolist()


class KRXCalendarTests(unittest.TestCase):
    def test_2027_scheduled_holidays(self) -> None:
        closures = [
            "2027-01-01", "2027-02-08", "2027-02-09", "2027-03-01",
            "2027-05-03", "2027-05-05", "2027-05-13", "2027-07-19",
            "2027-08-16", "2027-09-14", "2027-09-15", "2027-09-16",
            "2027-10-04", "2027-10-11", "2027-12-27", "2027-12-31",
        ]
        for day in closures:
            with self.subTest(day=day):
                self.assertFalse(is_krx_trading_day(date.fromisoformat(day)))

    def test_adjacent_sessions_remain_open(self) -> None:
        for day in ["2027-01-04", "2027-02-05", "2027-02-10",
                    "2027-05-04", "2027-05-14", "2027-06-07",
                    "2027-07-20", "2027-09-13", "2027-09-17"]:
            with self.subTest(day=day):
                self.assertTrue(is_krx_trading_day(date.fromisoformat(day)))
        self.assertFalse(is_krx_trading_day(date(2027, 2, 6)))
        self.assertFalse(is_krx_trading_day(date(2027, 2, 7)))

    def test_seollal_20_session_forecast_horizon(self) -> None:
        for anchor, end in [("2027-01-08", "2027-02-05"),
                            ("2027-01-11", "2027-02-10"),
                            ("2027-01-12", "2027-02-11")]:
            with self.subTest(anchor=anchor):
                future = dates(anchor)
                self.assertEqual(len(future), 20)
                self.assertEqual(future[-1], end)
                self.assertEqual(future, sorted(set(future)))
                self.assertNotIn("2027-02-08", future)
                self.assertNotIn("2027-02-09", future)
        self.assertEqual(dates("2027-02-05", 2), ["2027-02-10", "2027-02-11"])

    def test_previous_snapshot_anchor_is_unchanged(self) -> None:
        future = dates("2026-12-30")
        self.assertEqual(future[0], "2027-01-04")
        self.assertEqual(future[-1], "2027-01-29")
        self.assertEqual(len(future), 20)
        self.assertNotIn("2026-12-31", future)
        self.assertNotIn("2027-01-01", future)

    def test_chuseok_horizon(self) -> None:
        self.assertEqual(dates("2027-09-13", 3),
                         ["2027-09-17", "2027-09-20", "2027-09-21"])

    def test_future_year_is_explicitly_approximate(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            future = dates("2027-12-30", 3)
        self.assertEqual(future, ["2028-01-03", "2028-01-04", "2028-01-05"])
        self.assertEqual(len(caught), 1)
        self.assertIn("2028", str(caught[0].message))
        self.assertIs(caught[0].category, RuntimeWarning)
        self.assertTrue(is_krx_trading_day(date(2028, 2, 8)))

    def test_series_contract_and_invalid_count(self) -> None:
        future = next_krx_trading_days(date(2027, 2, 5), count=2)
        self.assertEqual(future.name, "datetime")
        self.assertEqual(future.tolist(), [pd.Timestamp("2027-02-10"), pd.Timestamp("2027-02-11")])
        with self.assertRaises(ValueError):
            next_krx_trading_days(date(2027, 1, 1), count=0)


if __name__ == "__main__":
    unittest.main()
