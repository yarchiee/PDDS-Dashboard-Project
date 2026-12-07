# Team 05 – Synthetic discussion-room data (NTHU Main Library)

**SYNTHETIC DATA.** These records are generated; they are not real library bookings.
Use them until the library's de-identified data arrives, then replace `data/*.csv` / `team05.db`.

- Period: **2025-01-01 to 2026-08-31** (ROC 114/01/01 – 115/08/31), 608 days
- Scope: NTHU Main Library, 14 discussion rooms
- Size: 18,243 bookings (incl. 1,644 renewals), 2,600 students, 1,500 study groups

## Files

| File | What it is |
|---|---|
| `team05.db` | SQLite database with primary and foreign keys (use this in the dashboard) |
| `data/*.csv` | The same seven tables as CSV |
| `generate_data.py` | Rebuilds everything (`python generate_data.py`, fixed seed, about 1 min) |
| `validate_data.py` | Checks the data against the library's rules (`python validate_data.py`) |

## Schema

Kelly's schema, plus a study-group table so Michael can identify groups.

```
User (user_id)
Room (room_id, room_name, floor, capacity)
AcademicCalendar (date, period_type, open_time, close_time)
StudyGroup (group_id)
StudyGroupMember (group_id → StudyGroup, user_id → User)
Booking (booking_id, room_id → Room, booker_id → User, group_id → StudyGroup,
         date → AcademicCalendar, start_time, end_time, status, renewed_from → Booking)
BookingMember (booking_id → Booking, user_id → User)
```

| Table | Column | Notes |
|---|---|---|
| Room | room_id | `R201` … `R603`; capacity 6 or 8 |
| AcademicCalendar | period_type | `regular`, `midterm`, `final`, `winter_break`, `summer_break` |
| AcademicCalendar | open_time, close_time | `HH:MM`; both empty on closed days (use them for Ivy's denominator) |
| Booking | status | `completed` (checked in), `no_show` (not checked in within 15 min), `cancelled` (cancelled by the group) |
| Booking | renewed_from | Booking that this row extends; empty if not a renewal. A renewal row starts when the original ends, in the same room |
| Booking | booker_id | For a renewal row: the member who requested the renewal |
| Booking | group_id | **Not in the real system.** The real data has no group ID (see Limitations) |
| StudyGroup | group_id | Groups re-form each semester (a semester plus the break after it), so the same students can appear in different groups in different semesters. A group's active period can be found with `MIN(date)` / `MAX(date)` in Booking |

## What is real and what is assumed

**Real (from NTHU sources)**
- Room list: 7 six-person and 7 eight-person rooms (library discussion-room page)
- Rules: at least 3 co-users; 30-minute units, max 2 hours; one renewal of up to 2 hours, only if the next slot is free; one space per person per time slot; 3 no-shows within 30 days → 30-day suspension (讀者討論室使用須知)
- Semester dates: 16-week semesters. 113-2: classes 2025-02-17, finals end 2025-06-06. 114-1: classes 2025-09-01, finals end 2025-12-19. 114-2: classes 2026-02-23, finals end 2026-06-12
- Volume: the library reports 5,463 discussion-room uses for 2026-01-01 to 2026-09-30. The generator also simulates September 2026 (not exported) and is calibrated so that completed, non-renewal bookings in Jan–Sep 2026 come to about 5,405
- Opening hours (library hours page, www.lib.nthu.edu.tw/use/hours.html): term Mon–Fri 08:00–22:00, Sat 10:00–18:00, Sun 10:00–22:00 (18:00–22:00 self-service); breaks Mon–Fri 08:00–20:00, Sat–Sun 10:00–18:00
- Closed on national holidays, make-up holidays and Lunar New Year (library hours page), using the 114/115 government office calendars: 40 closed days in total (see `CLOSED` in `generate_data.py`)

**Assumed (check or change in `generate_data.py`)**
- Exam period = exam week + the two weeks before; midterm exam week = week 8
- Discussion rooms can be booked during the term-time Sunday self-service hours (18:00–22:00)
- Relative demand: regular 1.0, midterm 1.6, final 2.2, winter 0.35, summer 0.3; Mon–Thu highest, Saturday lowest; peak 15:00–18:00 (NC State, Fordham)
- Durations: 30 min 7%, 1 h 22%, 1.5 h 7%, 2 h 64% (NC State)
- Group sizes 3–8, mostly 3–4; groups of 7–8 need an 8-person room; groups form each term
- Registered members: the whole group in 75% of bookings, otherwise a subset of at least 3
- No-show about 13% of non-cancelled bookings, cancellations about 10%; each group has its own tendency
- About 5% of groups book often, rotate the booker and renew often (for Michael's view)

## Resulting patterns (for orientation, not findings)

| Period | Booking rate (non-cancelled room-hours ÷ open room-hours) |
|---|---|
| regular | 30% |
| midterm | 42% |
| final | 51% |
| winter break | 14% |
| summer break | 12% |

- 60 group-weeks (27 groups) have ≥ 3 renewals requested by ≥ 2 different members
- Median registered members in completed bookings: 4 in both room types

## Limitations

- Any pattern in the dashboard reflects these assumptions, not real student behaviour.
- Registered members are not people actually present.
- `group_id` does not exist in the library's system. When the real data arrives, Michael's view must infer groups from shared members, or the team must explain the limitation.
- Cancellation and booking-creation times are not recorded, so the 14-day and 30-minute cancellation rules are not modelled.

## Notes for teammates

- `period_type` now includes `summer_break`; add it to dropdown labels (`PERIOD_LABELS`) if your code has one.
- Room IDs are `R201` style, as in Kelly's data dictionary.
- Do not publish real library data in the GitHub repo; this synthetic data is fine to publish.

Drafted with help from Claude (AI); generated values were checked with `validate_data.py`.
