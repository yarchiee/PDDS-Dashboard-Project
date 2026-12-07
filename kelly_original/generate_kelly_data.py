"""
Team 05 – Kelly: synthetic data for the no-show view only.

Creates kelly_rooms.db with one full year, 2025-08-01 to 2026-07-31 (academic year 114):
fall 114-1 (2025-09-08 to 2026-01-11), winter break, spring 114-2 (2026-02-23 to
2026-06-28), and the summer breaks before and after.
Only the tables and columns Kelly's view needs are included; names follow the
team schema, so the same code will work on the full team database later.

  Room             (room_id, room_name)
  AcademicCalendar (date, period_type)
  Booking          (booking_id, room_id, date, start_time, status)

Usage:  python3 generate_kelly_data.py
"""
import math
import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

SEED = 114
DB_PATH = Path(__file__).with_name("kelly_rooms.db")
random.seed(SEED)

# ---------------------------------------------------------------- calendar
# One full year, 2025-08-01 to 2026-07-31, with two 18-week semesters.
# In each semester: midterm period = weeks 7–9, final exam period = weeks 16–18
# (the three weeks before and including the exams). All other weeks are regular.
# Days between the semesters are winter break; days outside them are summer break.
YEAR_START, YEAR_END = date(2025, 8, 1), date(2026, 7, 31)
SEMESTER_STARTS = [date(2025, 9, 8), date(2026, 2, 23)]   # both Mondays
SEMESTER_WEEKS = 18
FALL_END = SEMESTER_STARTS[0] + timedelta(weeks=SEMESTER_WEEKS)
EXAM = ("midterm", "final")


def period_of(d: date) -> str:
    for start in SEMESTER_STARTS:
        if start <= d < start + timedelta(weeks=SEMESTER_WEEKS):
            week = (d - start).days // 7 + 1
            if 7 <= week <= 9:
                return "midterm"
            if 16 <= week <= 18:
                return "final"
            return "regular"
    if FALL_END <= d < SEMESTER_STARTS[1]:
        return "winter_break"
    return "summer_break"


def slots_of(period: str) -> range:
    # 1-hour slots, 08:00–22:00 (same as the team heatmap).
    return range(8, 22)


# ---------------------------------------------------------------- rooms
ROOMS = [(f"R30{i}", f"3F-{chr(64 + i)}") for i in range(1, 6)] + \
        [(f"R40{i}", f"4F-{chr(64 + i)}") for i in range(1, 6)]

# ---------------------------------------------------------------- behaviour model
PERIOD_DEMAND = {"regular": 0.75, "midterm": 0.95, "final": 1.0,
                 "winter_break": 0.35, "summer_break": 0.3}
WEEKDAY_DEMAND = [1.0, 1.0, 1.0, 1.0, 0.8, 0.55, 0.65]   # Mon..Sun
CANCEL_PROB = 0.08


def booking_prob(period: str, weekday: int, start_hour: int) -> float:
    """How busy the slot is: peaks mid-afternoon and in exam periods."""
    shape = 0.3 + 0.6 * math.exp(-((start_hour + 0.5 - 15) ** 2) / 12)
    return min(0.97, shape * PERIOD_DEMAND[period] * WEEKDAY_DEMAND[weekday])


def no_show_prob(period: str, busy: float, room_id: str) -> float:
    """No-shows rise in busy exam-period slots (people book rooms 'just in case')."""
    p = 0.06 + 0.05 * busy
    if period in EXAM:
        p += 0.18 * busy ** 2
    if room_id in ("R303", "R404"):
        p += 0.03
    return p


# ---------------------------------------------------------------- schema
DDL = """
DROP TABLE IF EXISTS Booking;
DROP TABLE IF EXISTS AcademicCalendar;
DROP TABLE IF EXISTS Room;

CREATE TABLE Room (
    room_id   TEXT PRIMARY KEY,
    room_name TEXT NOT NULL
);
CREATE TABLE AcademicCalendar (
    date        TEXT PRIMARY KEY,
    period_type TEXT NOT NULL CHECK (period_type IN
                ('regular','midterm','final','winter_break','summer_break'))
);
CREATE TABLE Booking (
    booking_id TEXT PRIMARY KEY,
    room_id    TEXT NOT NULL REFERENCES Room(room_id),
    date       TEXT NOT NULL REFERENCES AcademicCalendar(date),
    start_time TEXT NOT NULL,
    status     TEXT NOT NULL CHECK (status IN ('completed','no_show','cancelled'))
);
"""


def main() -> None:
    if DB_PATH.exists():
        DB_PATH.unlink()
    con = sqlite3.connect(DB_PATH)
    con.executescript(DDL)
    con.executemany("INSERT INTO Room VALUES (?,?)", ROOMS)

    calendar, bookings = [], []
    d = YEAR_START
    while d <= YEAR_END:
        period = period_of(d)
        calendar.append((d.isoformat(), period))
        for room_id, _ in ROOMS:
            for h in slots_of(period):
                busy = booking_prob(period, d.weekday(), h)
                if random.random() >= busy:
                    continue
                if random.random() < CANCEL_PROB:
                    status = "cancelled"
                elif random.random() < no_show_prob(period, busy, room_id):
                    status = "no_show"
                else:
                    status = "completed"
                bookings.append((f"B{len(bookings) + 1:06d}", room_id,
                                 d.isoformat(), f"{h:02d}:00", status))
        d += timedelta(days=1)


    con.executemany("INSERT INTO AcademicCalendar VALUES (?,?)", calendar)
    con.executemany("INSERT INTO Booking VALUES (?,?,?,?,?)", bookings)
    con.commit()
    con.close()
    print(f"Created {DB_PATH.name}: {len(calendar)} days, {len(bookings)} bookings")


if __name__ == "__main__":
    main()
