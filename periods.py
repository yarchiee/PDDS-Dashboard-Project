"""
Study periods for every date of the NTHU 114 academic year (學年度行事曆), kept in git.

period = which part of the year a day belongs to:
  regular       normal teaching weeks
  midterm       midterm week
  final         final exam week
  winter_break  winter break
  summer_break  summer break
A week runs Sunday to Saturday, as in the calendar. To change a period, edit PERIODS below and commit.

The dashboard takes each day's period from here, not from the database's academic_calendar,
so everyone gets the same weeks after a git pull. Opening hours still come from the database.
"""
from datetime import date, timedelta

# (first day, last day, period)
PERIODS = [
    ("2025-08-01", "2025-08-31", "summer_break"),
    ("2025-09-01", "2025-10-18", "regular"),        # 114-1 classes start 9/1
    ("2025-10-19", "2025-10-25", "midterm"),        # week 8
    ("2025-10-26", "2025-12-13", "regular"),
    ("2025-12-14", "2025-12-20", "final"),          # week 16, final exams 12/15-12/19
    ("2025-12-21", "2025-12-21", "regular"),        # the Sunday before winter break
    ("2025-12-22", "2026-02-22", "winter_break"),
    ("2026-02-23", "2026-04-11", "regular"),        # 114-2 classes start 2/23
    ("2026-04-12", "2026-04-18", "midterm"),        # week 8
    ("2026-04-19", "2026-06-06", "regular"),
    ("2026-06-07", "2026-06-13", "final"),          # week 16, final exams 6/8-6/12
    ("2026-06-14", "2026-06-14", "regular"),        # the Sunday before summer break
    ("2026-06-15", "2026-07-31", "summer_break"),
]


def _each_day():
    out = {}
    for first, last, period in PERIODS:
        d, end = date.fromisoformat(first), date.fromisoformat(last)
        while d <= end:
            out[d.isoformat()] = period
            d += timedelta(days=1)
    return out


PERIOD_BY_DATE = _each_day()


def set_periods(df, col="period_type"):
    """Replace df[col] with this calendar's period for each df.date (dates not listed here keep theirs)."""
    df[col] = df["date"].map(PERIOD_BY_DATE).fillna(df[col]) if col in df else df["date"].map(PERIOD_BY_DATE)
    return df


def set_row_periods(rows):
    """Ivy's records [date, year, weekday, period, slots] with the period taken from this calendar."""
    return [[r[0], r[1], r[2], PERIOD_BY_DATE.get(r[0], r[3]), r[4]] for r in rows]
