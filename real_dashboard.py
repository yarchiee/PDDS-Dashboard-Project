"""
Team 05 - NTHU Main Library discussion rooms, on the REAL library data.

User     : library staff who set the discussion-room rules.
Decision : which booking rules should change, and in which periods?
Layout   : one 1440 x 900 screen (12/18): header with the period, Ivy's week offsets and a Rules button
           -> 4 KPI cards: booking rate, no-show rate, typical cancel time, average stay with renewal
           -> When are rooms busiest? Ivy's heatmap for the whole period; the rules' effects show at once
              as outlines (full hours freed / still full) without covering the values; details in the hover
           -> RULE 1 Kelly (cancellations, rooms left early) · RULE 2 Michael (renewals) · RULE 3 Ready
              (booking cap), each with This period / All periods
           -> the Rules button opens the rule settings in a window over the page: no-show wait
              (heatmap), 1 cancel deadline, 2 renewal limit, 3 booking cap; people limited and room time
              given back per rule and in total. Every view follows these settings.
Colours  : NTHU purple #6D2077 = booking data (heatmap, headline numbers) · amber #E39B2B = where a rule
           applies · grey #D3D1C7 = other. Amber and grey are below 3:1 on white, so their bars are labelled.

Key definitions (all from data/private/team05_real.db, opened read-only)
* Reservation    : a booking or a cancellation.  Used booking: checked in (outcome 'completed').
* Not checked in : no-show cancelled by the system + bookings still 'not checked in'.
* Room held      : a booking holds its room from start to end (renewals included); a no-show holds it
                   from the start until the system cancels the booking.
* Booking rate   : booked room-hours (not cancelled, no-shows included) / open room-hours (see ivy_view.py).
* Full half-hour : an open half-hour in which all 14 rooms were held at some point.
* Booking cap N  : a used booking is over the cap if, for any of its members, it is their (N+1)th or later
                   used booking in the unit, in time order (Ready's view): regular weeks per week (Sun-Sat),
                   the other periods per period and semester.
* Renewal limit L: a renewal may add at most L minutes; renewed time beyond the first L minutes is freed.
* No-show wait W : the system releases a booked room nobody checked into W minutes after the start.
                   Groups that checked in more than W minutes late would lose the room (people limited).
                   Bookings that ended early show their check-out time instead, so that count is a minimum.
* Early release  : no longer a rule (12/18 TA feedback), always off; rooms left early are only shown in Rule 1.
* Cancel deadline X: no cancelling less than X min before the start; late cancellations whose room then
                   stayed empty, in half-hours that were full before the cancel (the cancelled booking counted back
                   in, all 14 rooms booked), count as room time given back; the people who cancelled them as people
                   limited. An upper bound: the bookings may not all have been held at the same moment.
* Room time given back: freed room-minutes inside full half-hours, the same base for every rule.

Run:  python real_dashboard.py   then open http://127.0.0.1:8070
Data: data/private/team05_real.db (REAL, confidential; data/private/ is git-ignored, never commit it)
"""

import sqlite3
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from dash import Dash, Input, Output, ctx, dcc, html, no_update

from periods import set_periods                                                 # the 114 calendar, kept in git
from ivy_view import booking_rate, ivy_layout, period_dates, make_figure as ivy_figure   # Ivy's heatmap, her code
from kelly_view import (all_periods_table as kelly_all, kelly_layout, load_rule1,           # Rule 1: Kelly's view
                        rule1_outputs)
from ready_view import (all_periods_table as ready_all, card_children as ready_card,        # Rule 3: Ready's view
                        cap_summary, load_participation, rank_in_units, ready_layout, unit_text)
from michael_view import (HIDDEN as M_HIDDEN, PANE as M_PANE,      # Rule 2: Michael's view
                          build_table as michael_table, build_chart as michael_chart, TABLE_FOOT as M_FOOT,
                          table_rows as michael_table_rows,
                          empty_reason as michael_empty_reason, hm as michael_hm, load as michael_load,
                          mean_with_limit as michael_mean, michael_layout, plural as michael_plural,
                          summarise as michael_summarise)

DB = Path(__file__).resolve().parent / "data" / "private" / "team05_real.db"
ROOMS, SLOT = 14, 30
EXAM = ["midterm", "final"]
PERIODS = {"regular": "Regular weeks", "midterm": "Midterms", "final": "Final exams",
           "winter_break": "Winter break", "summer_break": "Summer break"}
DEFAULT_PERIOD = "final"
SHORT = {"exam": "exam periods", "final": "final exams", "midterm": "midterms", "regular": "regular weeks",
         "winter_break": "winter break", "summer_break": "summer break", "all": "the whole year"}
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
HOURS = list(range(8, 22))

PURPLE, AMBER, AMBER_INK, GREY = "#6D2077", "#E39B2B", "#8A5300", "#D3D1C7"
INK, MUTED, HAIR, PAGE = "#1a1a1a", "#666666", "#ebebeb", "#f4f3f0"
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"


# ============================================================================ 1. DATA
def _minutes(t):
    return t.str[:2].astype(int) * 60 + t.str[3:5].astype(int)


def _explode(df, s="s", e="e"):
    """One row per (interval, half-hour slot it touches) with the minutes of overlap."""
    df = df[df[e] > df[s]].reset_index(drop=True)
    k0, k1 = df[s] // SLOT, (df[e] - 1) // SLOT
    out = df.loc[df.index.repeat(k1 - k0 + 1)].copy()
    out["slot"] = (k0.loc[out.index].to_numpy() + out.groupby(level=0).cumcount().to_numpy()) * SLOT
    out["ov"] = np.minimum(out[e], out["slot"] + SLOT) - np.maximum(out[s], out["slot"])
    return out.reset_index(drop=True)


def in_period(df, period, col="period_type"):
    if period == "all":
        return df
    return df[df[col].isin(EXAM)] if period == "exam" else df[df[col] == period]


def in_scope(df, scope):
    """Rows on the dashboard's dates: the period, moved by the header's week offsets (Ivy's select_ranges)."""
    return df[df.date.isin(scope["dates"])]


def name(scope, names=None):
    """'final exams', or 'final exams + 2 weeks before' when the header adds weeks around the period."""
    before, after = -scope["start"], scope["end"]
    plural = lambda n: f"{n} week{'s' if n != 1 else ''}"
    extra = " and ".join(t for t in (f"{plural(before)} before" if before else "",
                                     f"{plural(after)} after" if after else "") if t)
    return (names or SHORT)[scope["period"]] + (f" + {extra}" if extra else "")


def semester(d):
    """NTHU semesters: 1st = August to January, 2nd = February to July (academic year in ROC years)."""
    year = d.year - 1911 - (d.month < 8)
    return (year, 1) if d.month >= 8 or d.month == 1 else (year, 2)


def dates_text(dates):
    """The dates actually used, grouped by semester, e.g.
    'Fall 2025 (114-1): 2025-09-01 – 2025-10-05, ... · Spring 2026 (114-2): ... · 140 days of data'."""
    days = sorted(date.fromisoformat(d) for d in dates)
    ranges = []                                            # [first, last] runs of days, split at semester ends
    for d in days:
        if ranges and d == ranges[-1][1] + timedelta(days=1) and semester(d) == semester(ranges[-1][1]):
            ranges[-1][1] = d
        else:
            ranges.append([d, d])
    groups = {}
    for a, b in ranges:
        end = f"{b:%m-%d}" if b.year == a.year else f"{b:%Y-%m-%d}"
        groups.setdefault(semester(a), []).append(f"{a:%Y-%m-%d}" if a == b else f"{a:%Y-%m-%d} – {end}")
    parts = [f"{'Fall' if n == 1 else 'Spring'} {y + 1911 + (n == 2)} ({y}-{n}): " + ", ".join(r)
             for (y, n), r in groups.items()]
    return " · ".join(parts) + f" · {len(days)} days of data"


def make_scope(period, start=0, end=0):
    """{"period", "start", "end", "dates"}; offsets that leave no dates fall back to the period itself."""
    weeks = [int(round(float(v))) if v not in (None, "") else 0 for v in (start, end)]
    dates, _ = period_dates(period, *weeks, db_path=DB)
    note = ""
    if not dates:
        weeks = [0, 0]
        dates, _ = period_dates(period, 0, 0, db_path=DB)
        note = "No dates match those offsets, so the period itself is shown · "
    return ({"period": period, "start": weeks[0], "end": weeks[1], "dates": list(dates)},
            note + "Data used · " + dates_text(dates))


@lru_cache(maxsize=1)
def load():
    con = sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True)
    b = pd.read_sql("SELECT * FROM v_booking", con)
    x = pd.read_sql("SELECT * FROM v_cancellation", con)
    mem = pd.read_sql("SELECT booking_id, user_id FROM booking_member", con)
    cal = pd.read_sql("SELECT * FROM academic_calendar WHERE open_time IS NOT NULL", con)
    con.close()
    for df in (b, x, cal):
        set_periods(df)                              # periods from periods.py (the 114 calendar), not the database

    # bookings
    b["s"], b["e"] = _minutes(b.start_time), _minutes(b.end_time)
    b["oe"] = np.where(b.est_original_end_time.notna(), _minutes(b.est_original_end_time.fillna("00:00")), b.e)
    b["wd"] = pd.to_datetime(b.date).dt.dayofweek
    b["used"] = b.outcome == "completed"
    # minutes after the start that a group checked in: only bookings whose last status is the check-in
    # ("checked in", status 2) keep that time; bookings that ended early show their check-out time instead
    start = pd.to_datetime(b.date + " " + b.start_time)
    b["late"] = np.where(b.status_code == 2, (pd.to_datetime(b.status_at) - start).dt.total_seconds() / 60, np.nan)

    # weekly rank of USED bookings per member; a booking's rank = its members' max
    b["week"] = pd.to_datetime(b.date).dt.strftime("%G-W%V")
    m = mem.merge(b.loc[b.used, ["booking_id", "date", "s", "week", "period_type"]], on="booking_id")
    m = m.sort_values(["date", "s", "booking_id"])
    m["k"] = m.groupby(["user_id", "week"]).cumcount() + 1
    b["rank"] = b.booking_id.map(m.groupby("booking_id")["k"].max())

    # cancellations: no-shows hold the room until the system releases it
    x["s"], x["e"] = _minutes(x.start_time), _minutes(x.end_time)
    x["wd"], x["hour"] = pd.to_datetime(x.date).dt.dayofweek, x.start_hour
    x["held"] = (-x.minutes_before_start).clip(lower=0)
    other = b[["room_id", "date", "s", "e"]].rename(columns={"s": "bs", "e": "be"})
    j = x.merge(other, on=["room_id", "date"])
    reb_ns = j[(j.cancel_type == "no_show") & (j.bs < j.e) & (j.be > j.s + j.held)].cancellation_id
    reb_c = j[(j.cancel_type != "no_show") & (j.bs < j.e) & (j.be > j.s)].cancellation_id
    x["rebooked"] = x.cancellation_id.isin(set(reb_ns) | set(reb_c))
    ns = x[x.cancel_type == "no_show"].copy()
    ns["hold_e"] = ns.s + ns.held

    # rooms given up and rooms left early: Kelly's view computes them (same definitions everywhere)
    r1 = load_rule1(DB)
    gu, ended = r1["gu"], r1["ended"]

    # half-hour grid of open time (calendar hours): how many rooms were held
    cal["o"], cal["c"] = _minutes(cal.open_time), _minutes(cal.close_time)
    grid = cal.merge(pd.DataFrame({"slot": range(8 * 60, 22 * 60, SLOT)}), how="cross")
    grid = grid[(grid.slot >= grid.o) & (grid.slot + SLOT <= grid.c)]
    held = _explode(pd.concat([b[["date", "room_id", "s", "e"]],
                               ns[["date", "room_id", "s", "hold_e"]].rename(columns={"hold_e": "e"})]))
    occ = held.groupby(["date", "slot"]).agg(rooms=("room_id", "nunique"))
    grid = grid.merge(occ, on=["date", "slot"], how="left").fillna({"rooms": 0})
    grid["full"] = grid.rooms >= ROOMS
    grid["wd"], grid["hour"] = pd.to_datetime(grid.date).dt.dayofweek, grid.slot // 60
    grid = grid[["date", "period_type", "wd", "hour", "slot", "rooms", "full"]].reset_index(drop=True)

    # room time each rule could free, per half-hour slot
    parts = {
        "cap": _explode(b.loc[b.used, ["date", "s", "e", "rank"]]),
        "renewal": _explode(b.loc[b.oe < b.e, ["date", "oe", "e"]], s="oe"),
        "noshow": _explode(ns[["date", "s", "hold_e"]], e="hold_e"),
        "early": _explode(ended[["date", "left", "e"]], s="left"),
    }
    return dict(b=b, x=x, ns=ns, m=m, gu=gu, grid=grid, parts=parts)


def in_cell(df, cell, hour="hour"):
    """Rows that start in the clicked heatmap cell (weekday x hour); all rows when nothing is clicked."""
    return df[(df.wd == cell["wd"]) & (df[hour] == cell["hour"])] if cell else df


def full_slots(scope, cell=None):
    g = in_scope(load()["grid"], scope)
    g = g[g.full]
    if cell:
        g = g[(g.wd == cell["wd"]) & (g.hour == cell["hour"])]
    return g[["date", "slot"]]


# ---------------------------------------------------------------------------- the rule sliders
RULE_DEFAULTS = {"cap": 4, "renew": 60, "wait": 10, "early": "off", "deadline": 30}
RENEW_NOW, WAIT_NOW = 120, 13      # current rule: renew up to 2 h; no-show rooms released after a median 13 min


@lru_cache(maxsize=16)
def _cap_ranks(dates, per_week):
    """Ready's ranking of every member's used bookings in the unit (week or period and semester)."""
    data = READY[READY.date.isin(dates)]
    return rank_in_units(data, per_week)


@lru_cache(maxsize=256)
def _simulate(dates, period, cap, renew, wait, early, deadline):
    d = load()
    scope = {"dates": list(dates)}
    fs = full_slots(scope)
    b, m = in_scope(d["b"], scope), in_scope(d["m"], scope)
    used = b[b.used]
    members = lambda ids: set(m[m.booking_id.isin(ids)].user_id)
    hours = lambda iv: iv.merge(fs, on=["date", "slot"]).ov.sum() / 60 if len(iv) else 0.0

    # 1. booking cap (Ready's view)
    ready = cap_summary(_cap_ranks(dates, period == "regular"), cap)
    cap_iv = _explode(used[used.booking_id.isin(ready["over_bookings"])][["date", "s", "e"]])

    # 2. renewal limit: renewed time beyond the first `renew` minutes
    r = used[(used.oe < used.e) & (used.e - used.oe > renew)].copy()
    r["cut"] = r.oe + renew
    ren_iv = _explode(r[["date", "cut", "e"]], s="cut")

    # 3. no-show wait: no-show rooms released `wait` minutes after the start; late groups lose the room
    ns = in_scope(d["ns"], scope)
    ns = ns[ns.held > wait].copy()
    ns["rel"] = ns.s + wait
    ns_iv = _explode(ns[["date", "rel", "hold_e"]], s="rel", e="hold_e")
    late = used[used.late > wait]

    # 4. early release (Kelly's rooms left early), on or off
    early_iv = in_scope(d["parts"]["early"], scope) if early == "on" else d["parts"]["early"].iloc[:0]

    # 5. cancel deadline: no cancelling less than `deadline` minutes before the start. Late cancellations whose
    #    room then stayed empty would have been made earlier, so others could book that time (12/18 decision)
    x = in_scope(d["x"], scope)
    late_c = x[(x.cancel_type != "no_show") & (x.minutes_before_start >= 0) & (x.minutes_before_start < deadline)]
    dl_iv = _explode(late_c.loc[~late_c.rebooked, ["date", "s", "e"]])
    grid = in_scope(d["grid"], scope)
    if len(dl_iv):                       # half-hours that were full before the late cancel (12/18: Ready)
        back = dl_iv.groupby(["date", "slot"]).size().rename("back").reset_index()
        back = back.merge(grid[["date", "slot", "rooms", "full"]], on=["date", "slot"])
        dl_full = back[back.full | (back.rooms + back.back >= ROOMS)][["date", "slot"]]
    else:
        dl_full = pd.DataFrame(columns=["date", "slot"])

    ivs = {"cap": cap_iv, "renew": ren_iv, "wait": ns_iv, "early": early_iv, "deadline": dl_iv}
    freed = pd.concat([iv[["date", "slot"]] for iv in ivs.values()]).drop_duplicates()
    freed_full = fs.merge(freed, on=["date", "slot"])
    people = {"cap": ready["heavy_ids"], "renew": members(r.booking_id), "wait": members(late.booking_id),
              "early": set(), "deadline": set(late_c.user_id)}
    hrs = {k: hours(iv) for k, iv in ivs.items()}
    hrs["deadline"] = dl_iv.merge(dl_full, on=["date", "slot"]).ov.sum() / 60 if len(dl_full) else 0.0
    return {
        "hours": hrs, "deadline_full": dl_full,
        "people": {k: len(v) for k, v in people.items()},
        "people_all": len(set().union(*people.values())), "users": ready["people"],
        "ready": ready, "renewals_cut": len(r), "late_groups": len(late), "noshow_sooner": len(ns),
        "late_cancels": len(late_c), "ns_cells": ns.groupby(["wd", "hour"]).size().to_dict(),
        "full_room_hours": len(fs) * ROOMS * SLOT / 60, "full_hours": len(fs) * SLOT / 60,
        "open_slots": len(grid), "full_slots": int(grid.full.sum()), "freed_full": freed_full,
    }


def simulate(scope, cap, renew, wait, early, deadline):
    """People limited and room time given back (room-hours in full half-hours) for one setting of the rules."""
    return _simulate(tuple(scope["dates"]), scope["period"], int(cap), int(renew), int(wait), early or "off",
                     int(deadline))


# ============================================================================ 2. FIGURES
def _axis_title(t):
    return dict(text=t, font=dict(size=12, color=MUTED))


def _base(fig, height, **kw):
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=8, b=8), font=dict(family=FONT, color=INK, size=13),
                      paper_bgcolor="white", plot_bgcolor="white", showlegend=False, barcornerradius=4,
                      hoverlabel=dict(bgcolor="white", bordercolor="#cccccc", font=dict(color=INK, size=13),
                                      align="left"))
    fig.update_layout(**kw)
    fig.update_xaxes(ticks="", showline=False)
    fig.update_yaxes(ticks="", showline=False, gridcolor=HAIR, zeroline=False)
    return fig


# ============================================================================ 3. TEXT
RULE2_COUNTED = ("Counts renewals with more than 2 h booked in total (first booking + renewal). Time used = "
                 "check-out − booked start, up to the booked end (4 h at most); renewals with no check-out are "
                 "counted but not averaged. Per day = renewals ÷ days the library was open; periods follow "
                 "periods.py.")     # 12/18: the team's wording


def michael_card():
    """Michael's card, with his definition note folded under it."""
    card = michael_layout()
    graph = next(c for c in card.children if getattr(c, "children", None) and isinstance(c.children, list)
                 and any(getattr(x, "id", "") == "michael-chart-pane" for x in c.children))
    graph.children[0].children[0].style = {"height": f"{RULE_CHART_HEIGHT}px"}   # his chart, at the rule-chart height
    card.children.append(html.Details(style={"fontSize": "12px", "color": MUTED, "marginTop": "4px"}, children=[
        html.Summary("How Rule 2 is counted", style={"cursor": "pointer"}),
        html.P(RULE2_COUNTED, style={"margin": "4px 0 0", "lineHeight": 1.45})]))
    return card


def subtitle(scope):
    d = load()
    b, x = in_scope(d["b"], scope), in_scope(d["x"], scope)
    return f"{name(scope, PERIODS)} · {len(b) + len(x):,} reservations · {int(b.used.sum()):,} used · 14 rooms"


# ============================================================================ 4. APP
# one 1440 x 900 screen (a MacBook browser window): header, 3 KPI cards, heatmap, the three rule cards
RULE_CHART_HEIGHT = 118
HEAT_H = 430          # 12/18 (TA): a bigger heatmap; the rule cards may sit just below the fold
CARD = {"background": "white", "borderRadius": "14px", "padding": "10px 16px", "minWidth": 0,
        "border": "1px solid #e7e5df"}
KICKER = {"fontSize": "11px", "fontWeight": 600, "color": PURPLE, "letterSpacing": ".1em", "margin": "0 0 4px"}
H2 = {"fontSize": "18px", "margin": "0 0 10px", "fontWeight": 600}
CAPTION = {"fontSize": "12px", "color": MUTED, "margin": "4px 0 0"}
PAGE_BOX = {"display": "flex", "flexDirection": "column", "gap": "8px", "maxWidth": "1800px", "margin": "0 auto",
            "width": "100%", "boxSizing": "border-box"}
# every card: the same type scale (12/18: one design style for the whole page)
CSS = f"""
body{{margin:0;background:{PAGE}}}
.linked-inner > * {{flex: 1 1 auto}}
#michael-table td, #michael-table th, #kelly-table td, #kelly-table th, #ready-all td, #ready-all th
  {{padding: 2px 8px 2px 0 !important; font-size: 12px !important}}
#michael-table-foot {{margin: 2px 0 0 !important}}
.onoff label {{color: {PURPLE} !important}}
.onoff label:has(input:checked) {{background: {PURPLE}; color: white !important}}
#kelly-view, #michael-view, #ready-view, #ivy-view {{padding: 10px 16px !important; border-radius: 14px !important}}
#kelly-view > p:first-child, #michael-view > p:first-child, #ready-view > p:first-child,
#ivy-view > div:first-child p {{font-size: 16px !important; font-weight: 700 !important; letter-spacing: 0 !important;
  text-transform: none !important; color: {PURPLE} !important; margin: 0 !important}}
#kelly-view h2, #michael-view h2, #ready-view h2, #ivy-view h2 {{font-size: 12px !important; font-weight: 400 !important;
  color: {MUTED} !important; margin: 0 0 2px !important}}
#kelly-hero, #michael-hero, #ready-body .big {{font-size: 30px !important}}
#kelly-view .js-plotly-plot, #kelly-chart {{height: {RULE_CHART_HEIGHT}px !important}}
#ivy-view {{flex: 1 1 auto; min-height: 0; overflow: hidden}}
#ivy-heatmap {{min-height: 0 !important; flex: 1 1 0 !important}}
#ivy-view details {{margin-top: 2px !important}}
#t0-note, #t1-note, #t2-note, #t3-note {{display: none}}
#kelly-view, #michael-view, #ready-view {{display: flex; flex-direction: column}}
#kelly-cap, #michael-cap, #ready-rule {{margin-top: auto !important; padding-top: 6px; font-size: 13px !important;
  color: {MUTED} !important}}
#kelly-cap details {{font-size: 12px; margin-top: 4px}}
#kelly-cap, #michael-cap, #ready-rule {{line-height: 1.5}}
#kelly-where, #michael-where, #ready-where {{display: none}}
"""


def chip(color, label, gradient=False):
    bg = f"linear-gradient(90deg, #f4ecf6, {PURPLE})" if gradient else color
    return html.Span([html.Span(style={"display": "inline-block", "width": "24px" if gradient else "12px",
                                       "height": "10px", "borderRadius": "3px", "background": bg,
                                       "marginRight": "5px", "verticalAlign": "-1px"}), label],
                     style={"marginLeft": "14px", "fontSize": "12px"})


def tile(i):
    """A KPI card: label, big number and note on one line."""
    one_line = {"whiteSpace": "nowrap", "overflow": "hidden", "textOverflow": "ellipsis"}
    return html.Div(style={**CARD, "padding": "6px 16px", "display": "flex", "alignItems": "baseline", "gap": "10px",
                           "minWidth": 0}, children=[
        html.Div(id=f"t{i}-title", style={"fontSize": "13px", "color": "#444", "fontWeight": 600, **one_line,
                                          "flex": "none"}),
        html.Div(id=f"t{i}-value", style={"fontSize": "24px", "fontWeight": 700, "lineHeight": 1.15, "color": PURPLE,
                                          "flex": "none"}),
        html.Div(id=f"t{i}-note", style={"fontSize": "12px", "color": MUTED, **one_line})])


def badge(numbers, text=None):
    """A purple chip: this card follows the rule settings with these numbers."""
    dots = [html.Span(n, style={"background": "white", "color": PURPLE, "borderRadius": "50%", "width": "18px",
                                "height": "18px", "display": "inline-flex", "alignItems": "center",
                                "justifyContent": "center", "fontSize": "11px", "marginRight": "4px"})
            for n in numbers]
    return html.Span(dots + ([text] if text else []), style={
        "background": PURPLE, "color": "white", "fontSize": "11.5px", "fontWeight": 600,
        "padding": ("3px 9px 3px 4px" if numbers else "3px 10px") if text else "3px 0 3px 4px",
        "justifyContent": "center",
        "borderRadius": "14px", "display": "inline-flex", "alignItems": "center", "whiteSpace": "nowrap"})


def linked(card, numbers):
    """A card with a numbered chip on its top border: it follows the rule settings with these numbers."""
    return html.Div(style={"position": "relative", "minWidth": 0, "display": "flex", "flexDirection": "column"},
                    children=[html.Div(badge(numbers), style={"position": "absolute", "zIndex": 2,
                                                              "top": "-9px", "right": "14px"}),
                              html.Div(card, className="linked-inner",
                                       style={"flex": "1", "display": "flex", "flexDirection": "column"})])


DECIDE_COLS = {"display": "grid", "gridTemplateColumns": "minmax(200px, 1fr) minmax(220px, 1fr) 1.2fr 1fr",
               "gap": "24px", "alignItems": "center"}


def rule_row(key, rule, name, desc, setting):
    """One rule: its card number, name (definition on hover), its setting, people limited, room time given back."""
    return html.Div(style={**DECIDE_COLS, "padding": "10px 0", "borderTop": f"1px solid {HAIR}"}, children=[
        html.Div([badge([rule]) if rule else badge([], "Heatmap"), html.Span(name, style={"marginLeft": "8px"}),
                  html.Span("ⓘ", title=desc, style={"color": MUTED, "cursor": "help", "fontWeight": 400,
                                                    "marginLeft": "6px"})],
                 style={"fontSize": "15px", "fontWeight": 700, "display": "flex", "alignItems": "center"}),
        html.Div([html.Div(id=f"lab-{key}", style={"fontSize": "14px", "fontWeight": 700, "marginBottom": "2px"}),
                  setting, html.Div(id=f"now-{key}", style={"fontSize": "12px", "color": AMBER_INK})]),
        html.Div(id=f"people-{key}"),
        html.Div(id=f"hours-{key}"),
    ])


def hbar(value, top, color, label, ink, sub=None):
    """A labelled horizontal bar (width relative to the largest value in its column)."""
    width = f"{max(value / top * 70, 0.8) if top else 0.8:.1f}%"
    bar = html.Div(style={"height": "18px", "width": width, "background": color, "borderRadius": "4px", "flex": "none"})
    return html.Div([html.Div([bar, html.Span(label, style={"fontSize": "14px", "fontWeight": 700, "color": ink,
                                                          "whiteSpace": "nowrap"})],
                              style={"display": "flex", "alignItems": "center", "gap": "8px"}),
                     html.Div(sub, style={"fontSize": "12px", "color": MUTED, "marginTop": "2px"}) if sub else None])


def split_bar(one, multi, top, label, sub):
    """The cap's people bar: solid grey = always the same group, striped = 2 or more groups."""
    stripes = "repeating-linear-gradient(135deg, #B9B6AC 0 3px, #ECEAE3 3px 8px)"
    bars = html.Div([html.Div(style={"width": f"{one / max(one + multi, 1) * 100:.1f}%", "background": GREY}),
                     html.Div(style={"flex": "1", "background": stripes})],
                    style={"display": "flex", "height": "18px", "width": f"{(one + multi) / top * 70 if top else 0:.1f}%",
                           "minWidth": "6px", "borderRadius": "4px", "overflow": "hidden", "flex": "none"})
    return html.Div([html.Div([bars, html.Span(label, style={"fontSize": "14px", "fontWeight": 700,
                                                             "whiteSpace": "nowrap"})],
                              style={"display": "flex", "alignItems": "center", "gap": "8px"}),
                     html.Div(sub, style={"fontSize": "12px", "color": MUTED, "marginTop": "2px"})])


def total_box(key, label, bg, color):
    return html.Div(style={"flex": "1", "background": bg, "borderRadius": "10px", "padding": "8px 14px",
                           "minWidth": "220px"}, children=[
        html.Div(label, style={"fontSize": "12.5px", "color": MUTED}),
        html.Div([html.Span(id=f"total-{key}", style={"fontSize": "28px", "fontWeight": 700, "color": color}),
                  html.Span(id=f"total-{key}-note", style={"fontSize": "13px", "color": "#555", "marginLeft": "8px"})])])


def rules_panel():
    """The rule settings, opened from the header's Rules button: a window in the middle of the screen.
    Every change updates the page behind it (12/18: the control panel is a pop-up)."""
    slider = lambda i, lo, hi, step, marks: dcc.Slider(id=i, min=lo, max=hi, step=step, value=RULE_DEFAULTS[i[5:]],
                                                       marks=marks, updatemode="mouseup", allow_direct_input=False)
    panel = html.Div(style={**CARD, "padding": "18px 24px", "width": "min(1180px, 94vw)", "maxHeight": "90vh",
                            "overflowY": "auto", "boxShadow": "0 12px 40px rgba(0, 0, 0, .25)"}, children=[
        html.Div(style={"display": "flex", "justifyContent": "space-between", "gap": "12px"}, children=[
            html.Div([html.P(id="decide-kicker", style=KICKER),
                      html.H2("Set each rule and see who it affects and how much room time it gives back",
                              style={**H2, "margin": "0 0 2px"}),
                      html.Div("Numbers match the Rule cards; the heatmap outlines show where the rules free a room",
                               style={"fontSize": "13px", "color": AMBER_INK, "fontWeight": 600})]),
            html.Button("Apply rules", id="rules-apply", n_clicks=0, style={**BTN, "alignSelf": "flex-start",
                                                                           "marginLeft": "auto"}),
        ]),
        html.Div(style={"display": "flex", "gap": "12px", "margin": "12px 0 6px", "flexWrap": "wrap"}, children=[
            total_box("hours", "Extra room time when every room is booked", "#f6eef7", PURPLE),
            total_box("people", "People limited by at least one rule", "#f7f6f2", INK),
        ]),
        html.Div(style={**DECIDE_COLS, "fontSize": "12.5px", "color": MUTED, "fontWeight": 600, "padding": "4px 0"},
                 children=[html.Div("Rule"), html.Div("Setting"), html.Div("People limited"),
                           html.Div("Room time given back")]),
        rule_row("wait", None, "No-show wait", "Minutes before an empty booked room is released",
                 slider("rule-wait", 5, 20, 5, {i: str(i) for i in range(5, 21, 5)})),
        rule_row("deadline", "1", "Cancel deadline", "No cancelling less than this many minutes before the start",
                 dcc.Slider(id="rule-deadline", min=0, max=120, step=None, value=RULE_DEFAULTS["deadline"],
                            marks={v: str(v) for v in (0, 15, 30, 60, 120)}, updatemode="mouseup",
                            allow_direct_input=False)),
        rule_row("renew", "2", "Longest renewal", "Max extra time a booking can renew for",
                 slider("rule-renew", 0, 120, 30, {i: str(i) for i in range(0, 121, 30)})),
        rule_row("cap", "3", "Booking cap per person", "Max bookings a person can join (a week in regular weeks, "
                 "a period otherwise)", slider("rule-cap", 1, 15, 1, {i: str(i) for i in (1, 5, 10, 15)})),
        dcc.Store(id="rule-early", data="off"),      # 12/18 (TA): releasing rooms left early is no longer a rule
        html.Details([html.Summary("How it's counted", style={"cursor": "pointer"}), html.P([
            "Room time counts only half-hours when all 14 rooms were booked, so every rule has the same base; it is "
            "the most a rule could give to other students · each member of a booking counts once · a person limited "
            "by two rules is counted once in the total", html.Br(),
            "Cancel deadline: cancellations made later than the deadline whose room then stayed empty, in "
            "half-hours that were full before the cancel (counting the cancelled booking back in) – at most, as the "
            "bookings may not all have been held at once; the people are the ones who cancelled · Booking cap: regular weeks per week (Sun–Sat), other periods per period and "
            "semester · a group = the same 3 people · No-show wait: bookings that ended early have no check-in time, "
            "so the people count is a minimum"], style={"margin": "4px 0 0"})], style=CAPTION),
    ])
    return html.Div(id="rules-modal", style=MODAL_HIDDEN, children=[panel])


BTN = {"background": PURPLE, "color": "white", "border": "none", "borderRadius": "8px", "padding": "8px 18px",
       "fontSize": "14px", "fontWeight": 600, "cursor": "pointer"}
MODAL_SHOWN = {"position": "fixed", "inset": 0, "background": "rgba(20, 10, 25, .45)", "zIndex": 3000,
               "display": "flex", "alignItems": "center", "justifyContent": "center"}
MODAL_HIDDEN = {**MODAL_SHOWN, "display": "none"}


def control(label, child):
    """A header control with its small label above it."""
    return html.Label(style={"display": "grid", "gap": "2px", "fontSize": "11px", "opacity": .95}, children=[label, child])


def week_pick(pick_id, label):
    """How many whole weeks to add before / after the period (Ivy's start / end offsets, without minus signs)."""
    return control(label, dcc.Dropdown(
        id=pick_id, value=0, clearable=False, searchable=False,
        options=[{"label": str(n), "value": n} for n in range(5)],      # the label already says weeks
        style={"width": "72px", "color": INK, "fontSize": "14px"}))


app = Dash(__name__, title="Discussion rooms · real data (Team 05)")
server = app.server
app.index_string = app.index_string.replace("</head>", f"<style>{CSS}</style></head>")

app.layout = html.Div(style={"fontFamily": FONT, "color": INK}, children=[
    dcc.Store(id="scope"),          # {"period", "start", "end", "dates"}: every view uses these dates
    dcc.Store(id="rules-on", data="off"),   # off = the period's own data (the start, and after Reset)
    html.Div(id="header", style={"background": PURPLE, "color": "white", "padding": "8px 24px",
                                 "position": "sticky", "top": 0, "zIndex": 1000,
                                 "boxShadow": "0 2px 6px rgba(0, 0, 0, .15)"}, children=[
        html.Div(style={"display": "flex", "justifyContent": "space-between", "alignItems": "center", "gap": "16px",
                        "flexWrap": "wrap"}, children=[
            html.Div([
                html.Div(style={"display": "flex", "alignItems": "baseline", "gap": "14px"}, children=[
                    html.H1("NTHU Main Library", style={"fontSize": "23px", "margin": 0}),
                    html.Span(id="subtitle", style={"fontSize": "12.5px", "opacity": .95}),
                ]),
                html.Div([chip(None, "Booking data", gradient=True), chip(AMBER, "Where a rule applies"),
                          chip("#C9A3D0", "Key bars (rules off)"),
                          chip(GREY, "Other"),
                          html.Span("ⓘ Dates used", id="dates-label", style={
                              "fontSize": "12px", "opacity": .9, "cursor": "help", "marginLeft": "18px",
                              "borderBottom": "1px dotted white"})],
                         style={"marginTop": "3px", "marginLeft": "-14px"}),
            ]),
            html.Div(style={"display": "flex", "gap": "8px", "alignItems": "flex-end"}, children=[
                # 12/18 (TA): weeks before | period | weeks after, in the order of the calendar
                week_pick("weeks-before", "Weeks before"),
                html.Span("+", style={"fontSize": "18px", "paddingBottom": "6px", "opacity": .9}),
                control("Period", dcc.Dropdown(id="period", value=DEFAULT_PERIOD, clearable=False, searchable=False,
                                               options=[{"label": v, "value": k} for k, v in PERIODS.items()],
                                               style={"width": "170px", "color": INK, "fontSize": "14px"})),
                html.Span("+", style={"fontSize": "18px", "paddingBottom": "6px", "opacity": .9}),
                week_pick("weeks-after", "Weeks after"),
                html.Button("Reset", id="rules-reset", n_clicks=0, title="Back to the period's own data: rules "
                            "off, settings back to their defaults", style={
                    "height": "36px", "marginLeft": "6px", "background": "transparent", "color": "white",
                    "border": "1px solid rgba(255, 255, 255, .8)", "borderRadius": "8px", "padding": "0 14px",
                    "fontSize": "14px", "fontWeight": 600, "cursor": "pointer"}),
                html.Button(["⚙ Rules ", html.Span(id="rules-count", style={"opacity": .85, "fontWeight": 400})],
                            id="rules-open", n_clicks=0, title="Set the booking rules", style={
                    "height": "36px", "marginLeft": "6px", "background": "white", "color": PURPLE,
                    "border": "none", "borderRadius": "8px", "padding": "0 14px", "fontSize": "14px",
                    "fontWeight": 700, "cursor": "pointer"}),
            ]),
        ]),
    ]),
    html.Div(style={**PAGE_BOX, "padding": "8px 24px 16px"}, children=[
        # 1. three KPI cards
        html.Div(style={"display": "grid", "gap": "8px", "gridTemplateColumns": "repeat(4, minmax(0, 1fr))"},
                 children=[tile(i) for i in range(4)]),
        # 2. when are rooms busy? the whole period; outlines show where the rules free a room
        html.Div(ivy_layout(linked=False),
                 style={"height": f"{HEAT_H}px", "display": "flex", "flexDirection": "column"}),
        # 3. the three rules, same width and height
        html.Div(style={"display": "grid", "gap": "8px", "gridTemplateColumns": "repeat(3, minmax(0, 1fr))",
                        "alignItems": "stretch"}, children=[
            linked(kelly_layout(), ["1"]),
            linked(michael_card(), ["2"]),
            linked(ready_layout(cap_control=False), ["3"]),
        ]),
    ]),
    rules_panel(),
])


@app.callback(Output("scope", "data"), Output("dates-label", "title"),
              Input("period", "value"), Input("weeks-before", "value"), Input("weeks-after", "value"))
def update_scope(period, before, after):
    return make_scope(period, -(before or 0), after or 0)        # Ivy's offsets: negative start = earlier


@app.callback(Output("rules-modal", "style"), Output("rules-on", "data"),
              [Output(f"rule-{k}", "value") for k in ("deadline", "wait", "renew", "cap")],
              Input("rules-open", "n_clicks"), Input("rules-apply", "n_clicks"), Input("rules-reset", "n_clicks"),
              prevent_initial_call=True)
def toggle_rules(_open, _apply, _reset):
    """Rules: open the window · Apply rules: use the settings on the page · Reset: the period's own data, rules
    off and every setting back to its default."""
    keep = [no_update] * 4
    if ctx.triggered_id == "rules-open":
        return MODAL_SHOWN, no_update, *keep
    if ctx.triggered_id == "rules-apply":
        return MODAL_HIDDEN, "on", *keep
    return MODAL_HIDDEN, "off", *[RULE_DEFAULTS[k] for k in ("deadline", "wait", "renew", "cap")]


SLIDERS = [Input("rule-cap", "value"), Input("rule-renew", "value"), Input("rule-wait", "value"),
           Input("rule-early", "data"), Input("rule-deadline", "value")]
ON = Input("rules-on", "data")          # the header's Apply rules switch: off = the period's data as it is


@app.callback([Output("subtitle", "children")] +
              [Output(f"t{i}-{k}", "children") for i in range(4) for k in ("title", "value", "note")],
              Input("scope", "data"))
def update_period(scope):
    d = load()
    b, x = in_scope(d["b"], scope), in_scope(d["x"], scope)
    used = int(b.used.sum())
    not_in = int((x.cancel_type == "no_show").sum() + b.outcome.isin(["no_show", "not_checked_in"]).sum())
    s = michael_summarise(michael_scope(scope), None)
    tiles = [
        ("Booking rate", f"{booking_rate(scope['period'], DB, scope['start'], scope['end']):.0%}",
         "of open room-hours were booked (not cancelled)"),
        ("No-show rate", f"{not_in / max(used + not_in, 1):.1%}", f"{not_in:,} of {used + not_in:,} bookings not checked in"),
        ("Typical cancel time", *cancel_time(scope)),
        ("Average stay with renewal", michael_hm(s["mean"]), f"{michael_plural(s['renewed'], 'renewal')} beyond 2 h"),
    ]
    return [subtitle(scope)] + [v for t in tiles for v in t]


@app.callback([Output("decide-kicker", "children"), Output("rules-count", "children")]
              + [Output(f"total-{k}{n}", "children") for k in ("hours", "people") for n in ("", "-note")]
              + [Output(f"{k}-{key}", "children") for key in ("deadline", "wait", "renew", "cap")
                 for k in ("lab", "now", "people", "hours")],
              Input("scope", "data"), *SLIDERS, ON)
def update_rules(scope, cap, renew, wait, early, deadline, on):
    on = on == "on"
    r = simulate(scope, cap, renew, wait, early, deadline)
    h, p, ready = r["hours"], r["people"], r["ready"]
    total, base = sum(h.values()), r["full_room_hours"]
    top_p, top_h = max(max(p.values()), 1), max(max(h.values()), 1)
    hours_bar = lambda v: hbar(v, top_h, AMBER, f"{v:,.1f} h", AMBER_INK)
    people_bar = lambda v, sub=None: hbar(v, top_p, GREY, f"{v:,} {'person' if v == 1 else 'people'}", INK, sub=sub)
    rows = [
        f"{deadline} min before" if deadline else "No deadline", "",
        people_bar(p["deadline"], f"{r['late_cancels']:,} late cancellations" if deadline else "no one is limited"),
        hours_bar(h["deadline"]),
        f"{wait} min", f"Now: about {WAIT_NOW} min (median)",
        people_bar(p["wait"], f"at least {r['late_groups']:,} late groups would lose the room"), hours_bar(h["wait"]),
        f"{renew} min" if renew else "No renewals", f"Current rule: {RENEW_NOW} min",
        people_bar(p["renew"], f"{r['renewals_cut']:,} renewals cut short" if p["renew"] else "no renewal is cut"),
        hours_bar(h["renew"]),
        f"{cap} {unit_text(scope['period'])}", "",
        split_bar(ready["heavy_one"], ready["heavy_multi"], top_p, f"{p['cap']:,} people",
                  [f"{ready['heavy_one']:,} always the same group · ",
                   html.B(f"{ready['heavy_multi']:,} with 2+ groups"), " (may book for classmates)"]),
        hours_bar(h["cap"]),
    ]
    return [f"DECIDE THE RULES · {name(scope, PERIODS).upper()}", f"· on · {total:,.0f} h back" if on else "· off",
            f"{total:,.0f} h", f"of {base:,.0f} room-hours ({total / base:.0%})" if base else "every room was never taken",
            f"{r['people_all']:,}", f"of {r['users']:,} people who used a room ({r['people_all'] / max(r['users'], 1):.0%})",
            ] + rows


# Ivy's heatmap, drawn by her make_figure for the whole period. The rules' effects show at once, like on the
# other cards, without covering her numbers: outlines on the hours when every room was taken (amber = the rules
# free a room, black = still full), and the details in the hover
@app.callback(Output("ivy-heatmap", "figure"), Input("scope", "data"), Input("ivy-metric", "value"), *SLIDERS, ON)
def update_ivy(scope, metric, cap, renew, wait, early, deadline, on):
    on = on == "on"
    fig = ivy_figure(scope["period"], metric, None, False, DB, scope["start"], scope["end"])
    fig.update_layout(margin=dict(t=22, b=24))
    fig.update_annotations(font_size=10)
    fig.layout.annotations[-1].update(text=fig.layout.annotations[-1].text.replace("<br>", " "), y=1.0, yshift=6,
                                      font_size=11)
    if not on:                                                       # rules off: her heatmap as it is
        return fig
    r = simulate(scope, cap, renew, wait, early, deadline)
    hover = [list(row) for row in fig.data[-1].text]                  # Ivy's hover text, one row per hour
    full = full_slots(scope)
    if len(full):
        full = full.merge(r["freed_full"].assign(f=True), on=["date", "slot"], how="left")
        full["freed"] = full.f.fillna(False).astype(bool)
        full["wd"], full["hour"] = pd.to_datetime(full.date).dt.dayofweek, full.slot // 60
        cells = full.groupby(["wd", "hour"]).agg(n=("slot", "size"), left=("freed", lambda v: int((~v).sum())))
        for (wd, hour), c in cells.iterrows():
            row, done = hour - HOURS[0], c.left == 0
            fig.add_shape(type="rect", x0=wd - .47, x1=wd + .47, y0=row - .42, y1=row + .42,
                          line=dict(color=AMBER if done else INK, width=2))
            hover[row][wd] += (f"<br><b>Every room taken {c.n * SLOT / 60:g} h</b>: "
                               + ("the rules free it" if done else f"still full {c.left * SLOT / 60:g} h with the rules"))
    dlf = r["deadline_full"]
    if len(dlf):
        dlf = dlf.assign(wd=pd.to_datetime(dlf.date).dt.dayofweek, hour=dlf.slot // 60)
        drawn = set(cells.index) if len(full) else set()
        for (wd, hour), n in dlf.groupby(["wd", "hour"]).size().items():
            row = hour - HOURS[0]
            if not 0 <= row < len(hover):
                continue
            if (wd, hour) not in drawn:
                fig.add_shape(type="rect", x0=wd - .47, x1=wd + .47, y0=row - .42, y1=row + .42,
                              line=dict(color=AMBER, width=2, dash="dot"))
            hover[row][wd] += (f"<br><b>Full before a late cancel {n * SLOT / 60:g} h</b>: "
                               f"the {deadline}-min deadline frees it sooner")
    for (wd, hour), n in r["ns_cells"].items():
        if 0 <= hour - HOURS[0] < len(hover):
            hover[hour - HOURS[0]][wd] += f"<br>No-show rooms released sooner ({wait}-min wait): {n}"
    for t in fig.data:
        t.text = hover
    fig.add_annotation(xref="paper", yref="paper", x=0, y=1.0, yanchor="bottom", xanchor="left", showarrow=False,
                       font=dict(size=11, color=MUTED), yshift=4,
                       text=f"Hours when every room was taken: <span style='color:{AMBER}'>▢</span> <b>amber outline</b>"
                            f" = the rules free a room · <span style='color:{INK}'>▢</span> <b>black outline</b> = still "
                            f"full · <span style='color:{AMBER}'>┅</span> <b>dotted</b> = full before a late cancel"
                            " · hover for details")
    return fig


# Kelly's Rule 1, drawn by her rule1_outputs: the cancel deadline splits her cancellations, early release
# colours her "ended early" bar
@app.callback(Output("kelly-chart", "figure"), Output("kelly-hero", "children"), Output("kelly-note", "children"),
              Output("kelly-cap", "children"), Output("kelly-where", "children"), Output("kelly-table", "children"),
              Output("kelly-table", "style"), Output("kelly-chart", "style"),
              Input("scope", "data"), Input("kelly-tab", "value"), Input("rule-deadline", "value"),
              Input("rule-early", "data"), ON)
def update_kelly(scope, tab, deadline, early, on):
    on = on == "on"
    if not on:                                          # rules off: her 30-min split, nothing in amber
        deadline, early = 0, "off"
    dl = int(deadline) if deadline else 30
    amber = (("late",) if deadline else ()) + (("ended",) if early == "on" else ())
    fig, hero, note, caption, _ = rule1_outputs(scope["period"], None, DB, dates=scope["dates"], deadline=dl,
                                                amber=amber, purple=("late",))   # purple = the key bar
    hero, note = cancel_time(scope, dl)                 # 12/18: the time people cancel, not the early check-outs
    show = tab == "all"
    top = max(sum(t.x[i] for t in fig.data) for i in range(len(fig.data[0].x))) if fig.data else 0.01
    fig.update_xaxes(range=[0, top * 2.6])     # room for the longest bar's label in the narrower card
    fig.update_layout(height=RULE_CHART_HEIGHT, margin=dict(b=22))
    fig.update_xaxes(title=None)
    line = [badge(["1"]), " ", "Rules off: the period's data as it is"] if not on else [
            badge(["1"]), " ", (f"Deadline {deadline} min" if deadline else "No cancel deadline"),
            " (amber)" if amber else ""]
    how = html.Details([html.Summary("How Rule 1 is counted", style={"cursor": "pointer"}),
                        html.P(caption, style={"margin": "4px 0 0", "lineHeight": 1.45})])
    return (fig, hero, note, [html.Span(line), how], name(scope, PERIODS),
            kelly_all(scope["period"], DB, dl) if show else None, {} if show else {"display": "none"},
            {"display": "none"} if show else {})


# Rule 2: Michael's own functions on the dashboard's dates (periods.py and the page's week offsets)
MICHAEL = set_periods(michael_load(DB).copy())


def _michael_calendar():
    """Open days per period and opening hours per (period, weekday), as Michael's open_days / opening_hours."""
    con = sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True)
    cal = pd.read_sql("SELECT date, period_type, open_time, close_time FROM academic_calendar "
                      "WHERE open_time IS NOT NULL AND open_time <> ''", con)
    con.close()
    cal = set_periods(cal)
    cal["wd"] = pd.to_datetime(cal.date).dt.dayofweek
    cal["o"], cal["c"] = _minutes(cal.open_time), _minutes(cal.close_time)
    hours = cal.groupby(["period_type", "wd"]).agg(o=("o", "min"), c=("c", "max"))
    return cal.period_type.value_counts().to_dict(), {k: (int(r.o), int(r.c)) for k, r in hours.iterrows()}


MICHAEL_DAYS, MICHAEL_HOURS = _michael_calendar()


def michael_scope(scope):
    """Michael's checked-in bookings on the dashboard's dates."""
    return MICHAEL[MICHAEL.date.isin(scope["dates"])]


@app.callback(Output("michael-chart-pane", "style"), Output("michael-table-pane", "style"),
              Input("michael-tab", "value"))
def michael_switch_pane(tab):
    return (M_PANE | M_HIDDEN, M_PANE) if tab == "table" else (M_PANE, M_PANE | M_HIDDEN)


@app.callback(Output("michael-where", "children"), Output("michael-hero", "children"),
              Output("michael-note", "children"), Output("michael-cap", "children"),
              Output("michael-chart", "figure"), Output("michael-table", "children"),
              Output("michael-table-foot", "children"),
              Input("scope", "data"), Input("rule-renew", "value"), ON)
def update_michael(scope, renew, on):
    on = on == "on"
    renew = int(renew) if on else RENEW_NOW            # rules off: as now, nothing cut short
    limit = renew if renew < RENEW_NOW else None
    s = michael_summarise(michael_scope(scope), None)
    fig = michael_chart(s, michael_empty_reason(scope["period"], None, MICHAEL_HOURS), limit=limit,
                        key_over=RULE_DEFAULTS["renew"])        # rules off: stays over 3 h in purple
    fig.update_layout(height=RULE_CHART_HEIGHT, margin=dict(b=22))
    fig.update_xaxes(title=None)
    hero = michael_hm(michael_mean(MICHAEL, None, limit, scope["dates"]))
    note = "average time used" + (f" (limit {renew} min)" if limit is not None else "")
    cap = [badge(["2"]), " ",
           (f"Limit {renew} min: stays over {hm_short(120 + renew)} (amber) cut short"
            if limit is not None else "Limit as now (2 h): no stay is cut short")]
    table = michael_table(michael_table_rows(MICHAEL, MICHAEL_DAYS), scope["period"])
    return name(scope, PERIODS), hero, note, cap, fig, table, M_FOOT


def cancel_time(scope, deadline=None):
    """Rule 1's headline (12/18): how long before the start people cancel, as the median, since a few
    cancellations made days ahead pull the mean far up (final exams: mean 10 h, median 1 h 40 min).
    Returns the time and a note; with a deadline, the share that cancel later than it."""
    x = in_scope(load()["x"], scope)
    m = x[(x.cancel_type != "no_show") & (x.minutes_before_start >= 0)].minutes_before_start
    if not len(m):
        return "–", "no cancellations on these dates"
    note = f"before the start (median of {len(m):,} cancellations)"
    if deadline:
        note = f"median, before start · {(m < deadline).mean():.0%} under {deadline} min"
    return hm_short(m.median()), note


def hm_short(minutes):
    h, m = divmod(int(round(minutes)), 60)
    return f"{m} min" if not h else f"{h} h" + (f" {m} min" if m else "")


# Rule 3: Ready's card on the dashboard's dates; its cap is rule 3 in the Rules window
READY = load_participation(DB)


@app.callback(Output("ready-hero", "children"), Output("ready-body", "children"), Output("ready-where", "children"),
              Output("ready-rule", "children"), Output("ready-body", "style"),
              Output("ready-all", "style"), Output("ready-all", "children"),
              Input("scope", "data"), Input("rule-cap", "value"), Input("ready-tab", "value"), ON)
def update_ready(scope, cap, tab, on):
    on = on == "on"
    cap = int(cap) if on else RULE_DEFAULTS["cap"]      # rules off: the same split, in grey
    ranked = _cap_ranks(tuple(scope["dates"]), scope["period"] == "regular")
    s = cap_summary(ranked, cap)
    where = (f"{name(scope, PERIODS)} · " + ("counted per week (Sun–Sat)" if scope["period"] == "regular"
                                              else "each semester counted separately"))
    show = tab == "all"
    table = ready_all(READY, scope["period"], cap) if show else None
    parts = ready_card(s, cap, unit_text(scope["period"]), ranked, bool(on), RULE_CHART_HEIGHT)
    share = f"{s['people_share']:.0f}% go over, joining {s['seat_share']:.0f}% of bookings"
    rule = [badge(["3"]), " ", (f"Cap {cap}: {share} (amber)" if on else f"Rules off · over {cap}: {share}")]
    return (parts[0], parts[1:], where, rule,
            {"display": "none"} if show else {}, {} if show else {"display": "none"}, table)


if __name__ == "__main__":
    app.run(debug=False, port=8070)
