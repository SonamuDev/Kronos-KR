"""KRX (Korea Exchange) trading-day calendar helper."""

from __future__ import annotations

from datetime import date, timedelta
import pandas as pd

# Fixed solar holidays in South Korea (MM, DD) + KRX year-end market holiday (12-31)
FIXED_KRX_HOLIDAYS: set[tuple[int, int]] = {
    (1, 1),    # 신정
    (3, 1),    # 삼일절
    (5, 1),    # 근로자의 날 (KRX 휴장)
    (5, 5),    # 어린이날
    (6, 6),    # 현충일
    (8, 15),   # 광복절
    (10, 3),   # 개천절
    (10, 9),   # 한글날
    (12, 25),  # 성탄절
    (12, 31),  # 연말 KRX 휴장일
}

# Holidays eligible for Monday substitute holiday when falling on Saturday/Sunday
SUBSTITUTE_ELIGIBLE: set[tuple[int, int]] = {
    (3, 1),
    (5, 5),
    (8, 15),
    (10, 3),
    (10, 9),
    (12, 25),
}


def _year_holidays(year: int) -> set[date]:
    holidays: set[date] = set()
    for month, day in FIXED_KRX_HOLIDAYS:
        d = date(year, month, day)
        holidays.add(d)
        if (month, day) in SUBSTITUTE_ELIGIBLE:
            if d.weekday() == 5:  # Saturday -> following Monday
                holidays.add(d + timedelta(days=2))
            elif d.weekday() == 6:  # Sunday -> following Monday
                holidays.add(d + timedelta(days=1))
    return holidays


def is_krx_trading_day(d: date) -> bool:
    if d.weekday() >= 5:
        return False
    return d not in _year_holidays(d.year)


def next_krx_trading_days(last_timestamp: pd.Timestamp | date, count: int) -> pd.Series:
    """Return a Series of `count` future KRX trading timestamps after `last_timestamp`."""
    if count <= 0:
        raise ValueError("count must be positive")
    cur = pd.Timestamp(last_timestamp).date()
    results: list[pd.Timestamp] = []
    while len(results) < count:
        cur = cur + timedelta(days=1)
        if is_krx_trading_day(cur):
            results.append(pd.Timestamp(cur))
    return pd.Series(results, name="datetime")
