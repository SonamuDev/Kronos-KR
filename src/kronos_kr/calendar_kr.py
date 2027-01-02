"""KRX (Korea Exchange) trading-day calendar helper."""

from __future__ import annotations

from datetime import date, timedelta
import warnings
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

# Published 2027 public holidays (weekdays) plus the regular KRX year-end closure.
# KASA 2027 almanac, 2026-06-29:
# https://www.kasa.go.kr/prog/plcyBrf/brief/kor/sub01_01_04/view.do?plcyBrfNo=431
# KASI detailed 2027 dates:
# https://astro.kasi.re.kr/kor/life/post/calendarData?search_year=2027
# KRX standard closure rule (public holidays, Labour Day, year-end):
# https://regulation.krx.co.kr/contents/RGL/03/03010100/RGL03010100T1.jsp
# Keep dates year-specific so lunar holidays and substitute holidays do not leak
# into other years. Extraordinary closures announced later require an update.
SCHEDULED_KRX_CLOSURES: dict[int, frozenset[date]] = {
    2027: frozenset({
        date(2027, 1, 1),    # 신정
        date(2027, 2, 8),    # 설 연휴
        date(2027, 2, 9),    # 설 대체공휴일
        date(2027, 3, 1),    # 삼일절
        date(2027, 5, 3),    # 노동절 대체공휴일
        date(2027, 5, 5),    # 어린이날
        date(2027, 5, 13),   # 부처님오신날
        date(2027, 7, 19),   # 제헌절 대체공휴일
        date(2027, 8, 16),   # 광복절 대체공휴일
        date(2027, 9, 14),   # 추석 연휴
        date(2027, 9, 15),   # 추석
        date(2027, 9, 16),   # 추석 연휴
        date(2027, 10, 4),   # 개천절 대체공휴일
        date(2027, 10, 11),  # 한글날 대체공휴일
        date(2027, 12, 27),  # 성탄절 대체공휴일
        date(2027, 12, 31),  # KRX 연말 휴장 (정규 규칙)
    }),
}


def _year_holidays(year: int) -> set[date]:
    if year in SCHEDULED_KRX_CLOSURES:
        return set(SCHEDULED_KRX_CLOSURES[year])

    # Legacy approximation for years without a verified annual schedule.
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
    """Check scheduled closures; unlisted years use the legacy approximation."""
    if d.weekday() >= 5:
        return False
    return d not in _year_holidays(d.year)


def next_krx_trading_days(last_timestamp: pd.Timestamp | date, count: int) -> pd.Series:
    """Return future sessions; warn if the horizon extends beyond the verified year."""
    if count <= 0:
        raise ValueError("count must be positive")
    cur = pd.Timestamp(last_timestamp).date()
    results: list[pd.Timestamp] = []
    warned_years: set[int] = set()
    while len(results) < count:
        cur = cur + timedelta(days=1)
        if cur.year > max(SCHEDULED_KRX_CLOSURES) and cur.year not in warned_years:
            warnings.warn(
                f"KRX calendar for {cur.year} has no annual schedule; "
                "using approximate fixed holidays (lunar/extraordinary closures may be missing).",
                RuntimeWarning,
                stacklevel=2,
            )
            warned_years.add(cur.year)
        if is_krx_trading_day(cur):
            results.append(pd.Timestamp(cur))
    return pd.Series(results, name="datetime")
