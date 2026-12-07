"""
Checks that team05.db follows the library's booking rules and our schema.
Run:  python validate_data.py        Each line prints PASS or FAIL.
"""
import sqlite3
from pathlib import Path

import pandas as pd

con = sqlite3.connect(Path(__file__).parent / "team05.db")
q = lambda sql: con.execute(sql).fetchall()


def check(name, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + name + (f"  ({detail})" if detail else ""))


MIN = "(CAST(substr({0},1,2) AS INT)*60 + CAST(substr({0},4,2) AS INT))"
S, E = MIN.format("b.start_time"), MIN.format("b.end_time")

# --- schema ---------------------------------------------------------------
check("foreign keys are all valid", q("PRAGMA foreign_key_check") == [])
check("14 rooms: 7 six-person + 7 eight-person",
      q("SELECT capacity, COUNT(*) FROM Room GROUP BY capacity") == [(6, 7), (8, 7)])
check("dates cover 2025-01-01 .. 2026-08-31",
      q("SELECT MIN(date), MAX(date), COUNT(*) FROM AcademicCalendar") == [("2025-01-01", "2026-08-31", 608)])

# --- one booking -> several students --------------------------------------
bad = q("""SELECT b.booking_id FROM Booking b JOIN Room r USING (room_id)
           JOIN BookingMember m USING (booking_id) GROUP BY b.booking_id
           HAVING COUNT(*) < 3 OR COUNT(*) > MAX(r.capacity)""")
check("every booking has 3..capacity registered members", not bad, f"{len(bad)} bad")
bad = q("""SELECT booking_id FROM Booking b WHERE NOT EXISTS
           (SELECT 1 FROM BookingMember m WHERE m.booking_id = b.booking_id AND m.user_id = b.booker_id)""")
check("the booker is one of the registered members", not bad, f"{len(bad)} bad")
bad = q("""SELECT m.booking_id FROM BookingMember m JOIN Booking b USING (booking_id)
           WHERE NOT EXISTS (SELECT 1 FROM StudyGroupMember g
                             WHERE g.group_id = b.group_id AND g.user_id = m.user_id)""")
check("registered members belong to the booking's study group", not bad, f"{len(bad)} bad")

# --- time rules -------------------------------------------------------------
bad = q(f"""SELECT booking_id FROM Booking b WHERE ({E} - {S}) NOT IN (30, 60, 90, 120)""")
check("every booking lasts 30 min - 2 h in 30-min units", not bad, f"{len(bad)} bad")
bad = q(f"""SELECT b.booking_id FROM Booking b JOIN AcademicCalendar c USING (date)
            WHERE c.open_time IS NULL OR b.start_time < c.open_time OR b.end_time > c.close_time""")
check("every booking is within opening hours on an open day", not bad, f"{len(bad)} bad")
bad = q(f"""SELECT b.booking_id FROM Booking b JOIN Booking x
            ON x.room_id = b.room_id AND x.date = b.date AND x.booking_id > b.booking_id
            WHERE b.status <> 'cancelled' AND x.status <> 'cancelled'
              AND b.start_time < x.end_time AND x.start_time < b.end_time""")
check("no overlapping bookings in the same room (excl. cancelled)", not bad, f"{len(bad)} bad")
bad = q("""SELECT m1.user_id FROM BookingMember m1 JOIN Booking b ON b.booking_id = m1.booking_id
           JOIN BookingMember m2 ON m2.user_id = m1.user_id AND m2.booking_id > m1.booking_id
           JOIN Booking x ON x.booking_id = m2.booking_id AND x.date = b.date
           WHERE b.status <> 'cancelled' AND x.status <> 'cancelled'
             AND b.start_time < x.end_time AND x.start_time < b.end_time""")
check("nobody is in two spaces at the same time (excl. cancelled)", not bad, f"{len(bad)} bad")

# --- renewals ---------------------------------------------------------------
bad = q("""SELECT r.booking_id FROM Booking r JOIN Booking o ON o.booking_id = r.renewed_from
           WHERE r.start_time <> o.end_time OR r.room_id <> o.room_id OR r.date <> o.date
              OR r.group_id <> o.group_id OR o.status <> 'completed' OR o.renewed_from IS NOT NULL""")
check("renewals continue a completed original in the same room, once only", not bad, f"{len(bad)} bad")
bad = q("SELECT renewed_from FROM Booking WHERE renewed_from IS NOT NULL GROUP BY renewed_from HAVING COUNT(*) > 1")
check("each booking is renewed at most once", not bad, f"{len(bad)} bad")

# --- suspension: 3 no-shows in 30 days -> no booking for 30 days -------------
b = pd.read_sql("SELECT booker_id, date, status FROM Booking WHERE renewed_from IS NULL ORDER BY date, booking_id",
                con, parse_dates=["date"])
violations = 0
for u, g in b.groupby("booker_id"):
    ns, until = [], None
    for _, row in g.iterrows():
        if until is not None and row.date < until:
            violations += 1
        if row.status == "no_show":
            ns = [d for d in ns if (row.date - d).days < 30] + [row.date]
            if len(ns) >= 3:
                until, ns = row.date + pd.Timedelta(days=30), []
check("suspended bookers make no new booking for 30 days", violations == 0, f"{violations} bad")

# --- summary for the README -----------------------------------------------
uses = q("""SELECT COUNT(*) FROM Booking WHERE status = 'completed' AND renewed_from IS NULL
            AND date BETWEEN '2026-01-01' AND '2026-08-31'""")[0][0]
print(f"\nCompleted uses 2026-01-01 .. 2026-08-31: {uses:,} "
      f"(library published 5,463 for 2026-01-01 .. 2026-09-30)")
print(q("SELECT status, COUNT(*) FROM Booking GROUP BY status"))
