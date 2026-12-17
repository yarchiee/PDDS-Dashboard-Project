"""
Team 05 - NTHU Main Library discussion rooms, on the REAL library data (trial branch).

User     : library staff who set the discussion-room rules.
Decision : which booking rules should change, and in which periods?
Layout   : header with the period filter and Ivy's week offsets (one set of dates for every view)
           -> 3 headline numbers beside DECIDE: one slider or switch per rule, numbered like the Rule cards
              (1 early release and no-show wait, 2 renewal limit, 3 booking cap): people limited and room time
              given back in full hours, per rule and in total
           -> CONTEXT  when are rooms busiest? Ivy's view (ivy_view.py); outlines show the full hours the rules free
           -> RULE 1   rooms given up: Kelly's view (kelly_view.py) · RULE 2 renewals: Michael's view
              (michael_view.py) · RULE 3 booking cap: Ready's view (ready_view.py). Rules 1 and 2 follow the
              clicked heatmap cell; every view follows the sliders. Definitions sit behind "How ... is counted".
Colours  : NTHU purple #6D2077 = booking data (heatmap, headline numbers) · amber #E39B2B = where a rule
           applies · grey #D3D1C7 = other. Amber and grey are below 3:1 on white, so their bars are labelled.

Key definitions (all from data/private/team05_real.db, opened read-only)
* Reservation    : a booking or a cancellation.  Used booking: checked in (outcome 'completed').
* Not checked in : no-show cancelled by the system + bookings still 'not checked in'.
* Room held      : a booking holds its room from start to end (renewals included); a no-show holds it
                   from the start until the system cancels the booking.
* Booking rate   : checked-in room-hours / open room-hours, Ivy's definition (see ivy_view.py).
* Full half-hour : an open half-hour in which all 14 rooms were held at some point.
* Booking cap N  : a used booking is over the cap if, for any of its members, it is their (N+1)th or later
                   used booking in the unit, in time order (Ready's view): regular weeks per week (Sun-Sat),
                   the other periods per period and semester.
* Renewal limit L: a renewal may add at most L minutes; renewed time beyond the first L minutes is freed.
* No-show wait W : the system releases a booked room nobody checked into W minutes after the start.
                   Groups that checked in more than W minutes late would lose the room (people limited).
                   Bookings that ended early show their check-out time instead, so that count is a minimum.
* Early release  : the room is freed when a group checks out 15+ min early (Kelly's definition).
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
from dash import Dash, Input, Output, State, ctx, dcc, html

from periods import set_periods                                                 # the 114 calendar, kept in git
from ivy_view import (booking_rate, cell_from_click, ivy_layout, period_dates,                  # context: Ivy's heatmap,
                      make_figure as ivy_figure)                                                # drawn by her code
from kelly_view import (AMBER_LIGHT as K_AMBER_LIGHT, GREY_LIGHT as K_GREY_LIGHT,          # Rule 1: Kelly's view,
                        GREY_SOLID as K_GREY_SOLID, kelly_layout, load_rule1, rule1_outputs)     # drawn by her code
from ready_view import (card_children as ready_card, cap_summary, load_participation, rank_in_units,   # Rule 3
                        ready_layout, unit_text)
from michael_view import (METHOD as RULE2_METHOD, CAPTION_TEXT as M_CAPTION, DAYS as M_DAYS, HIDDEN as M_HIDDEN, PANE as M_PANE,   # Rule 2:
                          build_chart as michael_chart, build_table as michael_table,                # Michael's view,
                          empty_reason as michael_empty_reason, hm as michael_hm, load as michael_load,  # unmodified
                          michael_layout, plural as michael_plural, summarise as michael_summarise,
                          table_rows as michael_table_rows, texts as michael_texts, BINS as M_BINS)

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
RULE_DEFAULTS = {"cap": 4, "renew": 60, "wait": 10, "early": "on"}
RENEW_NOW, WAIT_NOW = 120, 13      # current rule: renew up to 2 h; no-show rooms released after a median 13 min


@lru_cache(maxsize=16)
def _cap_ranks(dates, per_week):
    """Ready's ranking of every member's used bookings in the unit (week or period and semester)."""
    data = READY[READY.date.isin(dates)]
    return rank_in_units(data, per_week)


@lru_cache(maxsize=256)
def _simulate(dates, period, cap, renew, wait, early):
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

    ivs = {"cap": cap_iv, "renew": ren_iv, "wait": ns_iv, "early": early_iv}
    freed = pd.concat([iv[["date", "slot"]] for iv in ivs.values()]).drop_duplicates()
    freed_full = fs.merge(freed, on=["date", "slot"])
    people = {"cap": ready["heavy_ids"], "renew": members(r.booking_id), "wait": members(late.booking_id),
              "early": set()}
    grid = in_scope(d["grid"], scope)
    return {
        "hours": {k: hours(iv) for k, iv in ivs.items()},
        "people": {k: len(v) for k, v in people.items()},
        "people_all": len(set().union(*people.values())), "users": ready["people"],
        "ready": ready, "renewals_cut": len(r), "late_groups": len(late), "noshow_sooner": len(ns),
        "full_room_hours": len(fs) * ROOMS * SLOT / 60, "full_hours": len(fs) * SLOT / 60,
        "open_slots": len(grid), "full_slots": int(grid.full.sum()), "freed_full": freed_full,
    }


def simulate(scope, cap, renew, wait, early):
    """People limited and room time given back (room-hours in full half-hours) for one setting of the rules."""
    return _simulate(tuple(scope["dates"]), scope["period"], int(cap), int(renew), int(wait), early or "off")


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
def tiles(scope):
    d = load()
    b, x = in_scope(d["b"], scope), in_scope(d["x"], scope)
    used = int(b.used.sum())
    not_in = int((x.cancel_type == "no_show").sum() + b.outcome.isin(["no_show", "not_checked_in"]).sum())
    return [
        ("Booking rate (checked in)", f"{booking_rate(scope['period'], DB, scope['start'], scope['end']):.0%}", "of open room-hours were used"),
        ("No-show rate", f"{not_in / max(used + not_in, 1):.1%}", f"{not_in:,} of {used + not_in:,} bookings not checked in"),
    ]


def full_tile(r):
    """'Every room taken': now, and at most with the rules set below (tile 3, follows every slider)."""
    if not r["open_slots"]:
        return "Every room taken", "–", "no open hours on these dates"
    now = r["full_slots"] / r["open_slots"]
    after = (r["full_slots"] - len(r["freed_full"])) / r["open_slots"]
    if not r["full_slots"]:
        return "Every room taken", "0%", "there was always a free room"
    return ("Every room taken",
            [html.Span(f"{now:.1%}", style={"color": "#999999", "textDecoration": "line-through", "fontWeight": 600,
                                            "fontSize": "22px"}), " → ", html.Span(f"{after:.1%}", style={"color": PURPLE})],
            f"at most, with the rules below · now {r['full_hours']:,.0f} h with no free room")


def michael_card():
    """Michael's card, with his definition note folded under it."""
    card = michael_layout()
    # his chart at the same height as the other rule charts, so the three cards fit the first screen
    graph = next(c for c in card.children if getattr(c, "children", None) and isinstance(c.children, list)
                 and any(getattr(x, "id", "") == "michael-chart-pane" for x in c.children))
    graph.children[0].children[0].style = {"height": f"{RULE_CHART_HEIGHT}px"}
    card.children.append(html.Details(style={"fontSize": "12px", "color": MUTED, "marginTop": "6px"}, children=[
        html.Summary("How Rule 2 is counted", style={"cursor": "pointer"}),
        html.P(M_CAPTION, style={"margin": "4px 0 0", "lineHeight": 1.45}),
        html.P(RULE2_METHOD, style={"margin": "4px 0 0", "lineHeight": 1.45})]))
    return card


def subtitle(scope):
    d = load()
    b, x = in_scope(d["b"], scope), in_scope(d["x"], scope)
    return f"{name(scope, PERIODS)} · {len(b) + len(x):,} reservations · {int(b.used.sum()):,} used · 14 rooms"


# ============================================================================ 4. APP
RULE_CHART_HEIGHT = 190      # px; header + heatmap + the three rule cards fit one 1900 x 950 screen
CARD = {"background": "white", "borderRadius": "14px", "padding": "12px 18px", "minWidth": 0,
        "border": "1px solid #e7e5df"}
# same type scale as Ready's card (ready_view.py), so the three rule cards match
KICKER = {"fontSize": "11px", "fontWeight": 600, "color": PURPLE, "letterSpacing": ".1em", "margin": "0 0 4px"}
H2 = {"fontSize": "18px", "margin": "0 0 10px", "fontWeight": 600}
HERO = {"fontSize": "34px", "fontWeight": 600, "color": PURPLE, "lineHeight": 1}
HERO_NOTE = {"fontSize": "14px", "color": MUTED, "marginLeft": "10px"}
CAPTION = {"fontSize": "13px", "color": MUTED, "margin": "6px 0 0"}
GRAPH = {"displayModeBar": False}
# the header's height changes with the date line; assets/header_height.js keeps --header-h equal to it
PAGE_BOX = {"display": "flex", "flexDirection": "column", "gap": "10px", "maxWidth": "1800px", "margin": "0 auto",
            "width": "100%", "boxSizing": "border-box"}


def chip(color, label, gradient=False):
    bg = f"linear-gradient(90deg, #f4ecf6, {PURPLE})" if gradient else color
    return html.Span([html.Span(style={"display": "inline-block", "width": "28px" if gradient else "14px",
                                       "height": "12px", "borderRadius": "3px", "background": bg,
                                       "marginRight": "6px", "verticalAlign": "-1px"}), label],
                     style={"marginLeft": "18px", "fontSize": "14px"})


def tile(i):
    return html.Div(style={**CARD, "flex": "1", "padding": "10px 16px", "display": "flex", "flexDirection": "column",
                           "justifyContent": "center"}, children=[
        html.Div(id=f"t{i}-title", style={"fontSize": "13px", "color": "#444"}),
        html.Div(id=f"t{i}-value", style={"fontSize": "28px", "fontWeight": 700, "lineHeight": 1.2}),
        html.Div(id=f"t{i}-note", style={"fontSize": "12px", "color": MUTED, "lineHeight": 1.3}),
    ])


def hero(id_value, id_note):
    return html.Div([html.Span(id=id_value, style=HERO), html.Span(id=id_note, style=HERO_NOTE)],
                    style={"margin": "0 0 8px", "display": "flex", "alignItems": "baseline", "flexWrap": "wrap"})


def rule_card(kicker, title, hero_ids, body, caption_id):
    return html.Div(style=CARD, children=[
        html.P(kicker, style=KICKER), html.H2(title, style={**H2, "margin": "0 0 2px"}),
        html.Div(id=caption_id.replace("-cap", "-where"), style={"fontSize": "12px", "color": MUTED, "margin": "0 0 8px"}),
        hero(*hero_ids), *body,
        html.P(id=caption_id, style=CAPTION)])


def badge(numbers, text=None):
    """A purple chip: this card follows the rule sliders with these numbers."""
    dots = [html.Span(n, style={"background": "white", "color": PURPLE, "borderRadius": "50%", "width": "18px",
                                "height": "18px", "display": "inline-flex", "alignItems": "center",
                                "justifyContent": "center", "fontSize": "11px", "marginRight": "4px"})
            for n in numbers]
    return html.Span(dots + ([text] if text else []), style={
        "background": PURPLE, "color": "white", "fontSize": "11.5px", "fontWeight": 600,
        "padding": "3px 9px 3px 4px" if text else "3px 0 3px 4px",
        "borderRadius": "14px", "display": "inline-flex", "alignItems": "center", "whiteSpace": "nowrap"})


def linked(card, numbers, text, where=None):
    """A card with a chip (top-right by default) that names the sliders it follows."""
    return html.Div(style={"position": "relative", "minWidth": 0, "display": "flex", "flexDirection": "column"},
                    children=[html.Div(badge(numbers, text), style={"position": "absolute", "zIndex": 2,
                                                                     **(where or {"top": "-10px", "right": "14px"})}),
                              html.Div(card, className="linked-inner",
                                       style={"flex": "1", "display": "flex", "flexDirection": "column"})])


DECIDE_COLS = {"display": "grid", "gridTemplateColumns": "minmax(220px, 1.1fr) minmax(220px, 1fr) 1.2fr 1.2fr",
               "gap": "28px", "alignItems": "center"}


def rule_row(n, rule, name, desc, setting):
    """One rule (ids end in n; the chip shows the Rule card it belongs to): name, its slider or switch,
    people limited and room time given back (both filled by the callback)."""
    return html.Div(style={**DECIDE_COLS, "padding": "12px 0", "borderTop": f"1px solid {HAIR}"}, children=[
        html.Div([html.Div([badge([rule]), html.Span(name, style={"marginLeft": "8px"}),
                            html.Span(" ⓘ", title=desc, style={"color": MUTED, "cursor": "help", "fontWeight": 400})],
                           style={"fontSize": "15px", "fontWeight": 700, "display": "flex", "alignItems": "center"})]),
        html.Div([html.Div(id=f"lab-{n}", style={"fontSize": "14px", "fontWeight": 700, "marginBottom": "2px"}),
                  setting, html.Div(id=f"now-{n}", style={"fontSize": "12px", "color": AMBER_INK})]),
        html.Div(id=f"people-{n}"),
        html.Div(id=f"hours-{n}"),
    ])


def hbar(value, top, color, label, ink, pattern=None, sub=None):
    """A labelled horizontal bar in a table cell (width relative to the largest value in its column)."""
    width = f"{max(value / top * 70, 0.8) if top else 0.8:.1f}%"
    bar = html.Div(style={"height": "20px", "width": width, "background": pattern or color, "borderRadius": "4px",
                          "flex": "none"})
    return html.Div([html.Div([bar, html.Span(label, style={"fontSize": "14px", "fontWeight": 700, "color": ink,
                                                          "whiteSpace": "nowrap"})],
                              style={"display": "flex", "alignItems": "center", "gap": "8px"}),
                     html.Div(sub, style={"fontSize": "12px", "color": MUTED, "marginTop": "3px"}) if sub else None])


def split_bar(one, multi, top, label, sub):
    """The cap's people bar: solid grey = always the same group, striped = 2 or more groups."""
    w = lambda v: f"{v / top * 70:.1f}%" if top else "0%"
    stripes = "repeating-linear-gradient(135deg, #B9B6AC 0 3px, #ECEAE3 3px 8px)"
    bars = html.Div([html.Div(style={"width": "100%" if not multi else f"{one / max(one + multi, 1) * 100:.1f}%",
                                     "background": GREY}),
                     html.Div(style={"flex": "1", "background": stripes})],
                    style={"display": "flex", "height": "20px", "width": w(max(one + multi, 0.01)), "minWidth": "6px",
                           "borderRadius": "4px", "overflow": "hidden", "flex": "none"})
    return html.Div([html.Div([bars, html.Span(label, style={"fontSize": "14px", "fontWeight": 700,
                                                             "whiteSpace": "nowrap"})],
                              style={"display": "flex", "alignItems": "center", "gap": "8px"}),
                     html.Div(sub, style={"fontSize": "12px", "color": MUTED, "marginTop": "3px"})])


def total_box(id_value, id_note, label, bg, color):
    return html.Div(style={"flex": "1", "background": bg, "borderRadius": "10px", "padding": "10px 16px",
                           "minWidth": "260px"}, children=[
        html.Div(label, style={"fontSize": "13px", "color": MUTED}),
        html.Div([html.Span(id=id_value, style={"fontSize": "34px", "fontWeight": 700, "color": color}),
                  html.Span(id=id_note, style={"fontSize": "14px", "color": "#555", "marginLeft": "8px"})])])


def decide_card():
    """DECIDE: one slider or switch per rule; the cards above with the same number follow it."""
    slider = lambda i, lo, hi, step, marks: dcc.Slider(id=i, min=lo, max=hi, step=step, value=RULE_DEFAULTS[i[5:]],
                                                       marks=marks, updatemode="mouseup", allow_direct_input=False)
    return html.Div(style=CARD, children=[
        html.Div(style={"display": "flex", "justifyContent": "space-between", "gap": "12px", "flexWrap": "wrap"}, children=[
            html.Div([html.P(id="decide-kicker", style=KICKER),
                      html.H2("Set each rule and see who it affects and how much room time it gives back",
                              style={**H2, "margin": "0 0 2px"}),
                      html.Div("Numbers match the Rule cards below",
                               style={"fontSize": "13px", "color": AMBER_INK, "fontWeight": 600})]),
            html.Div([html.Span(id="focus", style={"fontSize": "13px", "color": MUTED, "marginRight": "8px"}),
                      html.Button("Show all hours", id="clear", n_clicks=0)], style={"alignSelf": "flex-start"}),
        ]),
        html.Div(style={"display": "flex", "gap": "14px", "margin": "12px 0 8px", "flexWrap": "wrap"}, children=[
            total_box("total-hours", "total-hours-note", "Extra room time when every room is booked",
                      "#f6eef7", PURPLE),
            total_box("total-people", "total-people-note", "People limited by at least one rule", "#f7f6f2", INK),
        ]),
        html.Div(style={**DECIDE_COLS, "fontSize": "12.5px", "color": MUTED, "fontWeight": 600, "padding": "4px 0"},
                 children=[html.Div("Rule"), html.Div("Setting"), html.Div("People limited"),
                           html.Div("Room time given back")]),
        # same order and numbers as the Rule cards above: Rule 1 (Kelly) has two settings, then Rule 2, Rule 3
        rule_row(4, "1", "Release rooms left early", "Free the room when a group checks out 15+ min early",
                 dcc.RadioItems(id="rule-early", value=RULE_DEFAULTS["early"], inline=True,
                                options=[{"label": " On", "value": "on"}, {"label": " Off", "value": "off"}],
                                labelStyle={"marginRight": "16px", "fontSize": "14px"})),
        rule_row(3, "1", "No-show wait", "Minutes before an empty booked room is released",
                 slider("rule-wait", 5, 20, 5, {i: str(i) for i in range(5, 21, 5)})),
        rule_row(2, "2", "Longest renewal", "Max extra time a booking can renew for",
                 slider("rule-renew", 0, 120, 30, {i: str(i) for i in range(0, 121, 30)})),
        rule_row(1, "3", "Booking cap per person", "Max bookings a person can join",
                 slider("rule-cap", 1, 15, 1, {i: str(i) for i in (1, 5, 10, 15)})),
        html.Details([html.Summary("How it's counted", style={"cursor": "pointer"}), html.P(["Room time counts only half-hours when all 14 rooms were booked, so every rule has the same base; "
                "it is the most a rule could give to other students · each member of a booking counts once · "
                "a person limited by two rules is counted once in the total", html.Br(),
                "Booking cap: regular weeks per week (Sun–Sat), other periods per period and semester · a group = the "
                "same 3 people · No-show wait: bookings that ended early have no check-in time, so the people count "
                "is a minimum"], style={"margin": "4px 0 0"})], style=CAPTION),
    ])


def control(label, child):
    """A header control with its small label above it."""
    return html.Label(style={"display": "grid", "gap": "2px", "fontSize": "11px", "opacity": .95}, children=[label, child])


def week_pick(pick_id, label):
    """How many whole weeks to add before / after the period (Ivy's start / end offsets, without minus signs)."""
    return control(label, dcc.Dropdown(
        id=pick_id, value=0, clearable=False, searchable=False,
        options=[{"label": f"{n} week{'s' if n > 1 else ''}", "value": n} for n in range(5)],
        style={"width": "140px", "color": INK, "fontSize": "15px"}))


app = Dash(__name__, title="Discussion rooms · real data (Team 05)")
server = app.server
app.index_string = app.index_string.replace(
    "</head>", f"<style>body{{margin:0;background:{PAGE}}} .linked-inner > * {{flex: 1 1 auto}}</style></head>")

app.layout = html.Div(style={"fontFamily": FONT, "color": INK}, children=[
    dcc.Store(id="cell"),
    dcc.Store(id="scope"),          # {"period", "start", "end", "dates"}: every view uses these dates
    # header stays at the top of the window while the page scrolls
    html.Div(id="header", style={"background": PURPLE, "color": "white", "padding": "10px 32px 10px",
                                 "position": "sticky", "top": 0, "zIndex": 1000,
                                 "boxShadow": "0 2px 6px rgba(0, 0, 0, .15)"}, children=[
        html.Div(style={"display": "flex", "justifyContent": "space-between", "gap": "20px", "flexWrap": "wrap"}, children=[
            html.Div([
                html.Div(style={"display": "flex", "alignItems": "baseline", "gap": "18px", "marginTop": "2px"}, children=[
                    html.H1("NTHU Main Library", style={"fontSize": "27px", "margin": 0}),
                    html.Span(id="subtitle", style={"fontSize": "13px", "opacity": .95}),
                ]),
                html.Div([chip(None, "Booking data", gradient=True), chip(AMBER, "Where a rule applies"),
                          chip(GREY, "Other")], style={"marginTop": "6px", "marginLeft": "-18px"}),
            ]),
            html.Div(style={"display": "flex", "flexDirection": "column", "alignItems": "flex-end", "gap": "6px"}, children=[
                # reads left to right: period + weeks before + weeks after
                html.Div(style={"display": "flex", "gap": "10px", "alignItems": "flex-end"}, children=[
                    control("Period", dcc.Dropdown(id="period", value=DEFAULT_PERIOD, clearable=False,
                                                   searchable=False,
                                                   options=[{"label": v, "value": k} for k, v in PERIODS.items()],
                                                   style={"width": "220px", "color": INK, "fontSize": "15px"})),
                    html.Span("+", style={"fontSize": "20px", "paddingBottom": "6px", "opacity": .9}),
                    week_pick("weeks-before", "Add weeks before"),
                    html.Span("+", style={"fontSize": "20px", "paddingBottom": "6px", "opacity": .9}),
                    week_pick("weeks-after", "Add weeks after"),
                ]),
                # the dates the numbers use, right under the menus that set them
                html.Span("ⓘ Dates used", id="dates-label", style={"fontSize": "12px", "opacity": .9, "cursor": "help",
                                                                   "borderBottom": "1px dotted white"}),
            ]),
        ]),
    ]),
    # top to bottom, the way the filters act: header (period) -> numbers + rule settings -> heatmap -> the 3 rules
    html.Div(style={**PAGE_BOX, "padding": "10px 32px 32px"}, children=[
        # 1. the numbers beside the rule settings (the sliders drive everything below them)
        html.Div(style={"display": "grid", "gap": "10px", "gridTemplateColumns": "300px minmax(0, 1fr)",
                        "alignItems": "stretch"}, children=[
            html.Div(style={"display": "flex", "flexDirection": "column", "gap": "10px"},
                     children=[tile(i) for i in (0, 1, 3)]),
            decide_card(),
        ]),
        # 2. when are rooms busiest? Ivy's heatmap, full width
        html.Div(linked(ivy_layout(), ["1", "2", "3"], None, {"top": "14px", "left": "260px"}),
                 style={"display": "flex", "flexDirection": "column"}),
        # 3. the three rules, same width and height
        html.Div(style={"display": "grid", "gap": "10px", "gridTemplateColumns": "repeat(3, minmax(0, 1fr))",
                        "alignItems": "stretch"}, children=[
            linked(kelly_layout(), ["1"], None),
            linked(michael_card(), ["2"], None),
            linked(ready_layout(cap_control=False), ["3"], None),
        ]),
    ]),
])


@app.callback(Output("scope", "data"), Output("dates-label", "title"),
              Input("period", "value"), Input("weeks-before", "value"), Input("weeks-after", "value"))
def update_scope(period, before, after):
    return make_scope(period, -(before or 0), after or 0)        # Ivy's offsets: negative start = earlier


@app.callback(Output("cell", "data"), Input("ivy-heatmap", "clickData"), Input("clear", "n_clicks"),
              Input("scope", "data"), State("cell", "data"), prevent_initial_call=True)
def pick_cell(click, _n, _p, current):
    if ctx.triggered_id != "ivy-heatmap" or not click:
        return None
    picked = cell_from_click(click)
    return None if picked == current else picked          # clicking the selected cell again clears it


@app.callback([Output("subtitle", "children")] +
              [Output(f"t{i}-{k}", "children") for i in range(2) for k in ("title", "value", "note")],
              Input("scope", "data"))
def update_period(scope):
    return [subtitle(scope)] + [v for tl in tiles(scope) for v in tl]




SLIDERS = [Input("rule-cap", "value"), Input("rule-renew", "value"), Input("rule-wait", "value"),
           Input("rule-early", "value")]


@app.callback([Output("decide-kicker", "children"), Output("total-hours", "children"),
               Output("total-hours-note", "children"), Output("total-people", "children"),
               Output("total-people-note", "children")]
              + [Output(f"{k}-{n}", "children") for n in range(1, 5) for k in ("lab", "now", "people", "hours")]
              + [Output(f"t3-{k}", "children") for k in ("title", "value", "note")],
              Input("scope", "data"), *SLIDERS)
def update_decide(scope, cap, renew, wait, early):
    r = simulate(scope, cap, renew, wait, early)
    h, p, ready = r["hours"], r["people"], r["ready"]
    total = sum(h.values())
    base = r["full_room_hours"]
    unit = unit_text(scope["period"])
    top_p = max(max(p.values()), 1)
    top_h = max(max(h.values()), 1)
    hours_bar = lambda v: hbar(v, top_h, AMBER, f"{v:,.1f} h", AMBER_INK)
    people_bar = lambda v, sub=None: hbar(v, top_p, GREY, f"{v:,} {'person' if v == 1 else 'people'}", INK, sub=sub)
    rows = [
        # 1. booking cap
        f"{cap} {unit}",
        "",
        split_bar(ready["heavy_one"], ready["heavy_multi"], top_p, f"{p['cap']:,} people",
                  [f"{ready['heavy_one']:,} always the same group · ",
                   html.B(f"{ready['heavy_multi']:,} with 2+ groups"), " (may book for classmates)"]),
        hours_bar(h["cap"]),
        # 2. renewal limit
        f"{renew} min" if renew else "No renewals",
        f"Current rule: {RENEW_NOW} min",
        people_bar(p["renew"], f"{r['renewals_cut']:,} renewals cut short" if p["renew"] else "no renewal is cut"),
        hours_bar(h["renew"]),
        # 3. no-show wait
        f"{wait} min",
        f"Now: about {WAIT_NOW} min (median)",
        people_bar(p["wait"], f"at least {r['late_groups']:,} late groups would lose the room"),
        hours_bar(h["wait"]),
        # 4. early release
        "On" if early == "on" else "Off",
        "",
        html.Span("No one is limited", style={"fontSize": "14px", "color": MUTED}),
        hours_bar(h["early"]),
    ]
    kicker = f"DECIDE THE RULES · {name(scope, PERIODS).upper()}"
    note_h = (f"of {base:,.0f} room-hours ({total / base:.0%})" if base
              else "every room was never taken at the same time here")
    return [kicker, f"{total:,.0f} h", note_h, f"{r['people_all']:,}",
            f"of {r['users']:,} people who used a room ({r['people_all'] / max(r['users'], 1):.0%})"] \
        + rows + list(full_tile(r))


@app.callback(Output("focus", "children"), Output("clear", "style"), Input("cell", "data"))
def update_focus(cell):
    style = {"fontSize": "13px", "padding": "3px 10px", "borderRadius": "6px", "cursor": "pointer",
             "border": "1px solid #ccc", "background": "white", "display": "inline-block" if cell else "none"}
    text = (f"Rules 1 and 2 show only {DAYS[cell['wd']]} {cell['hour']}:00 (clicked in the heatmap)" if cell else "")
    return text, style


# Ivy's heatmap, drawn by her make_figure; outlines show the full hours the rules below would free
@app.callback(Output("ivy-heatmap", "figure"), Input("scope", "data"), Input("ivy-metric", "value"),
              Input("cell", "data"), *SLIDERS)
def update_ivy(scope, metric, cell, cap, renew, wait, early):
    fig = ivy_figure(scope["period"], metric, cell, True, DB, scope["start"], scope["end"])
    r = simulate(scope, cap, renew, wait, early)
    full = full_slots(scope).assign(freed=False)
    if len(full):
        freed = r["freed_full"].assign(f=True)
        full = full.merge(freed, on=["date", "slot"], how="left")
        full["freed"] = full.f.fillna(False).astype(bool)
        full["wd"], full["hour"] = pd.to_datetime(full.date).dt.dayofweek, full.slot // 60
        cells = full.groupby(["wd", "hour"]).agg(n=("slot", "size"), left=("freed", lambda v: int((~v).sum())))
        for (wd, hour), c in cells.iterrows():
            row = hour - HOURS[0]
            done = c.left == 0
            color = AMBER if done else INK
            fig.add_shape(type="rect", x0=wd - .47, x1=wd + .47, y0=row - .44, y1=row + .44,
                          line=dict(color=color, width=3))
            text = (f"{c.n * SLOT / 60:g} h → 0" if done else f"still full {c.left * SLOT / 60:g} h")
            fig.add_annotation(x=wd + .45, y=row, text=f"<b>{text}</b>", showarrow=False, xanchor="right",
                               font=dict(size=10.5, color=AMBER_INK if done else INK), bgcolor="white",
                               borderpad=1)
    fig.add_annotation(xref="paper", yref="paper", x=0, y=1.0, yanchor="bottom", xanchor="left", showarrow=False,
                       align="left", font=dict(size=11, color=MUTED), yshift=4,
                       text=f"<span style='color:{AMBER_INK}'><b>Amber</b></span> = full hours the rules free "
                            "(before → after) · <b>black</b> = still full")
    fig.update_layout(margin=dict(t=34))
    return fig


# Kelly's Rule 1, drawn by her rule1_outputs; switch 4 greys out her amber row, slider 3 adds a line
@app.callback(Output("kelly-chart", "figure"), Output("kelly-hero", "children"), Output("kelly-note", "children"),
              Output("kelly-cap", "children"), Output("kelly-where", "children"),
              Input("scope", "data"), Input("cell", "data"), *SLIDERS)
def update_kelly(scope, cell, cap, renew, wait, early):
    fig, hero, note, caption, where = rule1_outputs(scope["period"], cell, DB, linked=True, dates=scope["dates"])
    if early != "on":                                      # the rule is off: her amber bar turns grey
        solid, light = fig.data[0], fig.data[1]
        solid.marker.color = [K_GREY_SOLID if c == AMBER else c for c in solid.marker.color]
        light.marker.color = [K_GREY_LIGHT if c == K_AMBER_LIGHT else c for c in light.marker.color]
        light.textfont.color = [INK for _ in light.textfont.color]
    r = simulate(scope, cap, renew, wait, early)
    extra = [badge(["1"]), " ", html.B(f"No-show wait {wait} min: "),
             f"{r['noshow_sooner']:,} no-show room{'s' if r['noshow_sooner'] != 1 else ''} released sooner than now"]
    if early != "on":
        extra += [html.Br(), badge(["1"]), " Early release is off, so rooms left early are shown in grey"]
    how = html.Details([html.Summary("How Rule 1 is counted", style={"cursor": "pointer"}),
                        html.P(caption, style={"margin": "4px 0 0", "lineHeight": 1.45})], style={"marginTop": "4px"})
    return fig, hero, note, [html.Span(extra), how], where.replace(" · click a heatmap cell to narrow", "")


# Rule 2: Michael's own functions on the dashboard's dates (his register_michael_callbacks filters by the
# database's period_type and has no week offsets; this does the same with the page's dates and periods.py)
MICHAEL = set_periods(michael_load(DB).copy())


def _michael_calendar():
    """Open days per period and opening hours per (period, weekday), as Michael's open_days / opening_hours,
    with the periods from periods.py."""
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
              Input("scope", "data"), Input("cell", "data"), Input("rule-renew", "value"))
def update_michael(scope, cell, renew):
    s = michael_summarise(michael_scope(scope), None, cell)
    t = michael_texts(s, scope["period"], cell)
    where = (f"{name(scope, PERIODS)} · only {M_DAYS[cell['wd']]} {cell['hour']}:00 (clicked in the heatmap)" if cell
             else f"{name(scope, PERIODS)} · all hours")
    foot = ("Per day is shown for all hours only (one hour has too few renewals)" if cell else
            "Per day = renewals ÷ days the library was open")
    fig = michael_chart(s, michael_empty_reason(scope["period"], cell, MICHAEL_HOURS))
    fig.update_layout(height=RULE_CHART_HEIGHT)         # Michael's chart, only shorter to fit the screen
    # slider 2: stays longer than 2 h + the renewal limit would be cut short -> amber ("where a rule applies")
    if fig.data:
        cut = {b[0] for b in M_BINS[1:] if b[1] >= 120 + int(renew)}
        fig.data[0].marker.color = [AMBER if y in cut else c for y, c in zip(fig.data[0].y, fig.data[0].marker.color)]
    cap = [badge(["2"]), " ",
           (f"Renewal limit {renew} min: stays over {hm_short(120 + int(renew))} are amber, they would be cut short"
            if int(renew) < RENEW_NOW else "Renewal limit as now (2 h): no stay is cut short")]
    return (where, t["hero"], t["note"], cap, fig,
            michael_table(michael_table_rows(MICHAEL, MICHAEL_DAYS, cell), scope["period"]), foot)


def michael_tile(scope):
    """Rule 2's headline for the tile on the left (same text as Michael's michael_kpi)."""
    s = michael_summarise(michael_scope(scope), None)
    return "Average stay with renewal", michael_hm(s["mean"]), f"{michael_plural(s['renewed'], 'renewal')} beyond 2 h"


def hm_short(minutes):
    h, m = divmod(int(minutes), 60)
    return f"{h} h" + (f" {m} min" if m else "")


# Rule 3: Ready's card on the dashboard's dates; its cap is slider 1
READY = load_participation(DB)


@app.callback(Output("ready-body", "children"), Output("ready-where", "children"),
              Input("scope", "data"), Input("rule-cap", "value"))
def update_ready(scope, cap):
    s = cap_summary(_cap_ranks(tuple(scope["dates"]), scope["period"] == "regular"), int(cap))
    where = (f"{name(scope, PERIODS)} · " + ("counted per week (Sun–Sat)" if scope["period"] == "regular"
                                              else "each semester counted separately"))
    return ready_card(s, int(cap), unit_text(scope["period"])), where


if __name__ == "__main__":
    app.run(debug=False, port=8070)
