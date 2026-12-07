"""
Team 05 - synthetic discussion-room booking data for the NTHU Main Library
Covers 2025-01-01 to 2026-08-31 (ROC 114/01/01 - 115/08/31).

Real inputs
  * Room list (14 rooms: 7 six-person, 7 eight-person) - library discussion-room page
  * Booking rules (>= 3 co-users, 30-min units, max 2 h, one renewal of up to 2 h only if
    the next slot is free, 15-min check-in, 3 no-shows in 30 days -> 30-day suspension,
    one space per person per time slot) - "讀者討論室使用須知"
  * Academic calendar (16-week semesters) - NTHU 113/114 academic calendars
  * Volume: 5,463 discussion-room uses, 2026-01-01 to 2026-09-30 - library statistics page

Everything else (group sizes, no-show and cancellation rates, renewal behaviour, time-of-day
and weekday patterns) is an ASSUMPTION; see README.md.

Run:  python generate_data.py           -> writes data/*.csv and team05.db
"""

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 2026
OUT = Path(__file__).parent
DATA_DIR = OUT / "data"

START, END = "2025-01-01", "2026-08-31"
CALIBRATION_END = "2026-09-30"            # simulated for calibration only, not exported
TARGET_USES = 5463                        # published: 2026-01-01 .. 2026-09-30

# ---------------------------------------------------------------------------
# 1. Rooms (real)
# ---------------------------------------------------------------------------
ROOMS = [  # room_id, floor, capacity
    ("R201", 2, 6), ("R202", 2, 6), ("R203", 2, 8), ("R204", 2, 8), ("R205", 2, 8),
    ("R301", 3, 6), ("R302", 3, 6), ("R303", 3, 6), ("R401", 4, 8), ("R501", 5, 6),
    ("R502", 5, 8), ("R601", 6, 8), ("R602", 6, 6), ("R603", 6, 8),
]

# ---------------------------------------------------------------------------
# 2. Academic calendar (real semester dates; exam period = exam week + 2 weeks before)
#    Midterm exam week assumed to be week 8 (NTHU has no fixed midterm week).
# ---------------------------------------------------------------------------
PERIODS = [
    ("2025-01-01", "2025-02-16", "winter_break"),
    ("2025-02-17", "2025-03-23", "regular"),     # 113-2 weeks 1-5
    ("2025-03-24", "2025-04-13", "midterm"),     # weeks 6-8
    ("2025-04-14", "2025-05-18", "regular"),     # weeks 9-13
    ("2025-05-19", "2025-06-08", "final"),       # weeks 14-16 (finals end 6/6)
    ("2025-06-09", "2025-08-31", "summer_break"),
    ("2025-09-01", "2025-10-05", "regular"),     # 114-1 weeks 1-5
    ("2025-10-06", "2025-10-26", "midterm"),
    ("2025-10-27", "2025-11-30", "regular"),
    ("2025-12-01", "2025-12-21", "final"),       # finals end 12/19
    ("2025-12-22", "2026-02-22", "winter_break"),
    ("2026-02-23", "2026-03-29", "regular"),     # 114-2 weeks 1-5
    ("2026-03-30", "2026-04-19", "midterm"),
    ("2026-04-20", "2026-05-24", "regular"),
    ("2026-05-25", "2026-06-14", "final"),       # finals end 6/12
    ("2026-06-15", "2026-09-06", "summer_break"),
    ("2026-09-07", "2026-09-30", "regular"),     # 115-1 starts 9/7 (calibration only)
]
# Closed days (library hours page: closed on national holidays, make-up holidays and Lunar New Year).
# Holiday dates: 114/115 government office calendars (行政院人事行政總處).
CLOSED = [("2025-01-01", "2025-01-01"),                                  # New Year
          ("2025-01-25", "2025-02-02"),                                  # Lunar New Year
          ("2025-02-28", "2025-02-28"),                                  # Peace Memorial Day
          ("2025-04-03", "2025-04-04"),                                  # Children's Day / Tomb Sweeping
          ("2025-05-30", "2025-05-31"),                                  # Dragon Boat (+ make-up day)
          ("2025-09-28", "2025-09-29"),                                  # Teachers' Day (+ make-up day)
          ("2025-10-06", "2025-10-06"),                                  # Mid-Autumn
          ("2025-10-10", "2025-10-10"),                                  # National Day
          ("2025-10-24", "2025-10-25"),                                  # Retrocession Day (+ make-up day)
          ("2025-12-25", "2025-12-25"),                                  # Constitution Day
          ("2026-01-01", "2026-01-01"),                                  # New Year
          ("2026-02-14", "2026-02-22"),                                  # Lunar New Year
          ("2026-02-27", "2026-02-28"),                                  # Peace Memorial Day (+ make-up day)
          ("2026-04-03", "2026-04-06"),                                  # Children's Day / Tomb Sweeping
          ("2026-05-01", "2026-05-01"),                                  # Labour Day
          ("2026-06-19", "2026-06-19")]                                  # Dragon Boat
# Opening hours: library hours page (www.lib.nthu.edu.tw/use/hours.html).
# Term-time Sunday: 10:00-22:00 (18:00-22:00 self-service; discussion rooms assumed bookable).
HOURS = {"term_weekday": ("08:00", "22:00"), "term_saturday": ("10:00", "18:00"),
         "term_sunday": ("10:00", "22:00"),
         "break_weekday": ("08:00", "20:00"), "break_weekend": ("10:00", "18:00")}

# Groups form per term; a term runs from the first class day until the next term starts
TERMS = [("2025-01-01", "2025-02-16"), ("2025-02-17", "2025-08-31"),
         ("2025-09-01", "2026-02-22"), ("2026-02-23", "2026-09-06"),
         ("2026-09-07", "2026-09-30")]

# ---------------------------------------------------------------------------
# 3. Behaviour assumptions
# ---------------------------------------------------------------------------
PERIOD_W = {"regular": 1.0, "midterm": 1.6, "final": 2.2, "winter_break": 0.35, "summer_break": 0.3}
WEEKDAY_W = [1.0, 1.1, 1.1, 1.0, 0.75, 0.45, 0.6]           # Mon..Sun (NC State / Fordham)
GROUP_SIZE_P = {3: 0.32, 4: 0.27, 5: 0.18, 6: 0.12, 7: 0.06, 8: 0.05}
DURATION_P = {30: 0.07, 60: 0.22, 90: 0.07, 120: 0.64}      # NC State: 7% / 29% / 64%
NO_SHOW_MEAN, CANCEL_MEAN = 0.12, 0.10
RENEW_P = {"normal": 0.12, "rotating": 0.8}
HEAVY_SHARE = 0.05                                           # groups that book a lot and rotate members
N_USERS = 2600
GROUPS_PER_TERM = {0: 220, 1: 420, 2: 430, 3: 430, 4: 260}


def hour_weight(h):
    """Booking starts peak 15:00-18:00 (NC State), low in the morning."""
    return 0.35 + 0.9 * np.exp(-((h - 16.5) ** 2) / 10)


def to_min(hhmm):
    return int(hhmm[:2]) * 60 + int(hhmm[3:])


def to_hhmm(m):
    return f"{m // 60:02d}:{m % 60:02d}"


# ---------------------------------------------------------------------------
# 4. Generator
# ---------------------------------------------------------------------------
def build_calendar(end):
    days = pd.date_range(START, end, freq="D")
    rows = []
    for d in days:
        ds = d.strftime("%Y-%m-%d")
        period = next(p for s, e, p in PERIODS if s <= ds <= e)
        closed = any(s <= ds <= e for s, e in CLOSED)
        if "break" in period:
            kind = "break_weekend" if d.weekday() >= 5 else "break_weekday"
        else:
            kind = {5: "term_saturday", 6: "term_sunday"}.get(d.weekday(), "term_weekday")
        o, c = (None, None) if closed else HOURS[kind]
        rows.append({"date": ds, "period_type": period, "open_time": o, "close_time": c})
    return pd.DataFrame(rows)


def make_groups(rng, users):
    groups, members = [], []
    gid = 0
    for t, (ts, te) in enumerate(TERMS):
        for _ in range(GROUPS_PER_TERM[t]):
            gid += 1
            size = int(rng.choice(list(GROUP_SIZE_P), p=list(GROUP_SIZE_P.values())))
            heavy = rng.random() < HEAVY_SHARE
            g = {"group_id": f"G{gid:04d}", "term": t, "size": size,
                 "kind": "rotating" if heavy else "normal",
                 "activity": float(rng.lognormal(0, 0.8)) * (9 if heavy else 1),
                 "no_show_p": float(rng.beta(1.2, 1.2 / NO_SHOW_MEAN - 1.2)),
                 "cancel_p": float(rng.beta(1.5, 1.5 / CANCEL_MEAN - 1.5)),
                 "members": list(rng.choice(users, size=size, replace=False))}
            groups.append(g)
            members += [{"group_id": g["group_id"], "user_id": u} for u in g["members"]]
    return groups, members


def simulate(scale, seed=SEED):
    rng = np.random.default_rng(seed)
    users = [f"U{i:04d}" for i in range(1, N_USERS + 1)]
    cal = build_calendar(CALIBRATION_END)
    groups, group_members = make_groups(rng, users)
    by_term = {t: [g for g in groups if g["term"] == t] for t in range(len(TERMS))}

    bookings, bmembers = [], []
    noshows = {}            # booker -> list of no-show dates
    suspended_until = {}    # user -> date string (exclusive)

    def term_of(ds):
        return next(i for i, (s, e) in enumerate(TERMS) if s <= ds <= e)

    def is_suspended(u, ds):
        return u in suspended_until and ds < suspended_until[u]

    for _, day in cal.iterrows():
        if pd.isna(day["open_time"]):
            continue
        ds, d = day["date"], pd.Timestamp(day["date"])
        o, c = to_min(day["open_time"]), to_min(day["close_time"])
        pool = by_term[term_of(ds)]
        busy = {}            # user -> list of (start, end) today (non-cancelled)
        booked_today = set()  # group ids with a (non-renewal) booking today
        room_free_at = {r: o for r, _, _ in ROOMS}
        room_next = {r: [] for r, _, _ in ROOMS}   # (start, end) of non-cancelled bookings
        base = scale * PERIOD_W[day["period_type"]] * WEEKDAY_W[d.weekday()]

        # walk the day in 30-minute slots; rooms in random order each slot
        for t in range(o, c - 29, 30):
            for ri in rng.permutation(len(ROOMS)):
                room_id, _, cap = ROOMS[ri]
                if room_free_at[room_id] > t:
                    continue
                if rng.random() > min(base * hour_weight(t / 60), 0.9):
                    continue
                # candidate groups: fit the room, not booked today, members free
                cands, w = [], []
                for g in pool:
                    if g["size"] > cap or g["group_id"] in booked_today:
                        continue
                    mult = 1.0
                    if cap == 8:
                        mult = 2.5 if g["size"] >= 7 else (0.8 if g["size"] <= 4 else 1.0)
                    cands.append(g)
                    w.append(g["activity"] * mult)
                if not cands:
                    continue
                w = np.array(w) / sum(w)
                for gi in rng.choice(len(cands), size=min(5, len(cands)), replace=False, p=w):
                    g = cands[gi]
                    dur = int(rng.choice(list(DURATION_P), p=list(DURATION_P.values())))
                    dur = min(dur, c - t)
                    # registered members: usually the whole group, sometimes a subset (>= 3)
                    k = g["size"] if rng.random() < 0.75 else int(rng.integers(3, g["size"] + 1))
                    regs = list(rng.choice(g["members"], size=k, replace=False))
                    if any(s < t + dur and t < e for u in regs for s, e in busy.get(u, [])):
                        continue
                    # booker: normal groups mostly the first member; rotating groups any member
                    if g["kind"] == "rotating" or rng.random() > 0.7:
                        order = list(rng.permutation(regs))
                    else:
                        order = sorted(regs, key=g["members"].index)
                    booker = next((u for u in order if not is_suspended(u, ds)), None)
                    if booker is None:
                        continue
                    r = rng.random()
                    status = ("cancelled" if r < g["cancel_p"]
                              else "no_show" if r < g["cancel_p"] + g["no_show_p"] else "completed")
                    bid = f"B{len(bookings) + 1:06d}"
                    bookings.append({"booking_id": bid, "room_id": room_id, "booker_id": booker,
                                     "group_id": g["group_id"], "date": ds,
                                     "start_time": to_hhmm(t), "end_time": to_hhmm(t + dur),
                                     "status": status, "renewed_from": None})
                    bmembers += [{"booking_id": bid, "user_id": u} for u in regs]
                    booked_today.add(g["group_id"])
                    if status == "cancelled":
                        break                       # room stays free; another group may book
                    for u in regs:
                        busy.setdefault(u, []).append((t, t + dur))
                    end = t + dur
                    if status == "no_show":
                        noshows.setdefault(booker, []).append(d)
                        recent = [x for x in noshows[booker] if (d - x).days < 30]
                        if len(recent) >= 3:
                            suspended_until[booker] = (d + pd.Timedelta(days=30)).strftime("%Y-%m-%d")
                            noshows[booker] = []
                    elif (rng.random() < RENEW_P[g["kind"]] and end < c
                          # blocked if another group has already booked the next slot (more likely at peak)
                          and rng.random() > min(base * hour_weight(end / 60) * 3, 0.9)):
                        # renewal: the group's members must also be free
                        rdur = min(int(rng.choice([30, 60, 90, 120], p=[0.2, 0.35, 0.15, 0.3])), c - end)
                        if all(not (s < end + rdur and end < e) for u in regs for s, e in busy.get(u, [])):
                            if g["kind"] == "rotating" and len(regs) > 1 and rng.random() < 0.8:
                                req = next(u for u in rng.permutation(regs) if u != booker)
                            else:
                                req = booker
                            rid = f"B{len(bookings) + 1:06d}"
                            bookings.append({"booking_id": rid, "room_id": room_id, "booker_id": req,
                                             "group_id": g["group_id"], "date": ds,
                                             "start_time": to_hhmm(end), "end_time": to_hhmm(end + rdur),
                                             "status": "completed", "renewed_from": bid})
                            bmembers += [{"booking_id": rid, "user_id": u} for u in regs]
                            for u in regs:
                                busy[u].append((end, end + rdur))
                            end += rdur
                    room_free_at[room_id] = end
                    break
    room = pd.DataFrame(ROOMS, columns=["room_id", "floor", "capacity"])
    room.insert(1, "room_name", "Room " + room["room_id"].str[1:])
    sg = pd.DataFrame([{"group_id": g["group_id"], "term_start": TERMS[g["term"]][0],
                        "term_end": TERMS[g["term"]][1]} for g in groups])
    return (pd.DataFrame({"user_id": users}), room, cal, sg, pd.DataFrame(group_members),
            pd.DataFrame(bookings), pd.DataFrame(bmembers))


def uses_2026(booking):
    b = booking[(booking["date"] >= "2026-01-01") & (booking["date"] <= "2026-09-30")]
    return int(((b["status"] == "completed") & b["renewed_from"].isna()).sum())


# ---------------------------------------------------------------------------
# 5. Calibrate, cut to the export range, write CSV + SQLite
# ---------------------------------------------------------------------------
SCHEMA = """
CREATE TABLE User (user_id TEXT PRIMARY KEY);
CREATE TABLE Room (room_id TEXT PRIMARY KEY, room_name TEXT NOT NULL, floor INTEGER, capacity INTEGER NOT NULL);
CREATE TABLE AcademicCalendar (date TEXT PRIMARY KEY, period_type TEXT NOT NULL, open_time TEXT, close_time TEXT);
CREATE TABLE StudyGroup (group_id TEXT PRIMARY KEY);
CREATE TABLE StudyGroupMember (
    group_id TEXT NOT NULL REFERENCES StudyGroup(group_id),
    user_id  TEXT NOT NULL REFERENCES User(user_id),
    PRIMARY KEY (group_id, user_id));
CREATE TABLE Booking (
    booking_id   TEXT PRIMARY KEY,
    room_id      TEXT NOT NULL REFERENCES Room(room_id),
    booker_id    TEXT NOT NULL REFERENCES User(user_id),
    group_id     TEXT NOT NULL REFERENCES StudyGroup(group_id),
    date         TEXT NOT NULL REFERENCES AcademicCalendar(date),
    start_time   TEXT NOT NULL,
    end_time     TEXT NOT NULL,
    status       TEXT NOT NULL CHECK (status IN ('completed', 'no_show', 'cancelled')),
    renewed_from TEXT REFERENCES Booking(booking_id));
CREATE TABLE BookingMember (
    booking_id TEXT NOT NULL REFERENCES Booking(booking_id),
    user_id    TEXT NOT NULL REFERENCES User(user_id),
    PRIMARY KEY (booking_id, user_id));
"""

if __name__ == "__main__":
    scale = 0.05
    for i in range(8):
        tables = simulate(scale)
        got = uses_2026(tables[5])
        print(f"scale {scale:.4f}: {got} uses in 2026-01..09 (target {TARGET_USES})")
        if abs(got - TARGET_USES) / TARGET_USES < 0.02:
            break
        scale *= TARGET_USES / got

    user, room, cal, sg, sgm, booking, bmem = tables
    cal = cal[cal["date"] <= END]
    booking = booking[booking["date"] <= END]
    bmem = bmem[bmem["booking_id"].isin(booking["booking_id"])]
    # groups re-form each term; the term is used only to generate data, not exported
    sg = sg[sg["term_start"] <= END][["group_id"]]
    sgm = sgm[sgm["group_id"].isin(sg["group_id"])]

    out = {"user": user, "room": room, "academic_calendar": cal, "study_group": sg,
           "study_group_member": sgm, "booking": booking, "booking_member": bmem}
    DATA_DIR.mkdir(exist_ok=True)
    for name, df in out.items():
        df.to_csv(DATA_DIR / f"{name}.csv", index=False)

    db = OUT / "team05.db"
    db.unlink(missing_ok=True)
    con = sqlite3.connect(db)
    con.executescript(SCHEMA)
    for name, table in [("user", "User"), ("room", "Room"), ("academic_calendar", "AcademicCalendar"),
                        ("study_group", "StudyGroup"), ("study_group_member", "StudyGroupMember"),
                        ("booking", "Booking"), ("booking_member", "BookingMember")]:
        out[name].to_sql(table, con, if_exists="append", index=False)
    con.commit()
    con.close()
    print({k: len(v) for k, v in out.items()})
