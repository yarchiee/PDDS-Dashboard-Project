"""
Team 05 - NTHU Main Library discussion rooms, on the REAL library data (trial branch).

User     : library staff who set the discussion-room rules.
Decision : which booking rules should change, and in which periods?
Layout   : header with the period filter and Ivy's week offsets (one set of dates for every view) -> 4 headline numbers
           -> CONTEXT  when are rooms busiest? Ivy's view (ivy_view.py): booking rate / no-shows; click = focus
           -> RULE 1   rooms given up: Kelly's view (kelly_view.py), follows the clicked heatmap cell
              RULE 2   renewals: Michael's view (michael_view.py), follows the clicked heatmap cell
              RULE 3   weekly cap: Ready's view (ready_view.py), imported unchanged; its slider also drives COMPARE
           -> COMPARE  every rule on ONE unit: room-hours freed when all 14 rooms are taken
Colours  : NTHU purple #6D2077 = booking data (heatmap, headline numbers) · amber #E39B2B = where a rule
           applies · grey #D3D1C7 = other. Amber and grey are below 3:1 on white, so their bars are labelled.

Key definitions (all from data/private/team05_real.db, opened read-only)
* Reservation    : a booking or a cancellation.  Used booking: checked in (outcome 'completed').
* Not checked in : no-show cancelled by the system + bookings still 'not checked in'.
* Room held      : a booking holds its room from start to end (renewals included); a no-show holds it
                   from the start until the system cancels the booking.
* Booking rate   : checked-in room-hours / open room-hours, Ivy's definition (see ivy_view.py).
* Full half-hour : an open half-hour in which all 14 rooms were held at some point.
* Weekly cap N   : a used booking is over the cap if, for any of its members, it is their (N+1)th or later
                   used booking that ISO week (Mon-Sun), in time order (same as Ready's view).

Run:  python real_dashboard.py   then open http://127.0.0.1:8070
Data: data/private/team05_real.db (REAL, confidential; data/private/ is git-ignored, never commit it)
"""

import sqlite3
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dcc, html

from periods import set_periods                                                 # the 114 calendar, kept in git
from ivy_view import booking_rate, cell_from_click, ivy_layout, period_dates, register_ivy_callbacks             # context: Ivy's heatmap
from kelly_view import ENDED, kelly_layout, load_rule1, register_kelly_callbacks   # Rule 1: Kelly's view
from ready_view import build_figure, load_participation, ready_layout, weekly_cap_summary   # Rule 3: Ready's view, unmodified
from michael_view import (METHOD as RULE2_METHOD, DAYS as M_DAYS, HIDDEN as M_HIDDEN, PANE as M_PANE,   # Rule 2:
                          build_chart as michael_chart, build_table as michael_table,                # Michael's view,
                          empty_reason as michael_empty_reason, hm as michael_hm, load as michael_load,  # unmodified
                          michael_layout, plural as michael_plural, summarise as michael_summarise,
                          table_rows as michael_table_rows, texts as michael_texts)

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


def rule_hours(scope, cap, cell=None):
    """Room-hours each rule would free inside full half-hours."""
    parts = load()["parts"]
    fs = full_slots(scope, cell)
    hrs = lambda df: df.merge(fs, on=["date", "slot"]).ov.sum() / 60
    return {"cap": hrs(parts["cap"][parts["cap"]["rank"] > cap]), "renewal": hrs(parts["renewal"]),
            "noshow": hrs(parts["noshow"]), "early": hrs(parts["early"]),
            "full_room_hours": len(fs) * ROOMS * SLOT / 60, "full_hours": len(fs) * SLOT / 60}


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


RULES = {
    "cap": ("Weekly cap of {cap}", "used bookings over the cap that fall in full hours"),
    "early": ("Release rooms when groups leave early", "time after an early check-out, in full hours"),
    "renewal": ("No renewals while every room is taken", "renewal extensions that fall in full hours"),
    "noshow": ("Release no-show rooms at the start time", "time no-show rooms sat empty before release"),
}


def compare_chart(r, cap):
    keys = sorted(RULES, key=lambda k: r[k])
    vals = [r[k] for k in keys]
    top = max(vals)
    share = [v / r["full_room_hours"] if r["full_room_hours"] else 0 for v in vals]
    best = [v == top and v > 0 for v in vals]
    fig = go.Figure(go.Bar(
        y=[RULES[k][0].format(cap=cap) for k in keys], x=vals, orientation="h", width=0.6,
        marker_color=[AMBER if bb else GREY for bb in best],
        text=[f"<b>{v:,.0f} h</b> · {s:.0%}" for v, s in zip(vals, share)], textposition="outside",
        cliponaxis=False, textfont=dict(color=[AMBER_INK if bb else INK for bb in best]),
        customdata=[RULES[k][1] for k in keys],
        hovertemplate="<b>%{y}</b><br>%{x:,.1f} room-hours = %{customdata}<extra></extra>"))
    fig = _base(fig, 250, margin=dict(l=8, r=8, t=8, b=40))
    fig.update_yaxes(showgrid=False)
    fig.update_xaxes(gridcolor=HAIR, showgrid=True, rangemode="tozero", range=[0, top * 1.3 if top else 10],
                     title=_axis_title("Room-hours freed in hours when all 14 rooms were taken"))
    return fig


# ============================================================================ 3. TEXT
def tiles(scope):
    d = load()
    g, b, x = in_scope(d["grid"], scope), in_scope(d["b"], scope), in_scope(d["x"], scope)
    used = int(b.used.sum())
    not_in = int((x.cancel_type == "no_show").sum() + b.outcome.isin(["no_show", "not_checked_in"]).sum())
    return [
        ("Booking rate (checked in)", f"{booking_rate(scope['period'], DB, scope['start'], scope['end']):.0%}", "of open room-hours were used"),
        ("No-show rate", f"{not_in / max(used + not_in, 1):.1%}", f"{not_in:,} of {used + not_in:,} bookings not checked in"),
        michael_tile(scope),                         # Rule 2's headline: average stay with a renewal beyond 2 h
        ("Every room taken", f"{g.full.mean():.1%}" if len(g) else "–",
         f"of open hours ({g.full.sum() * SLOT / 60:,.0f} h) had no free room"),
    ]


def michael_card():
    """Michael's card, with his definition note folded under it."""
    card = michael_layout()
    # his chart at the same height as the other rule charts, so the three cards fit the first screen
    graph = next(c for c in card.children if getattr(c, "children", None) and isinstance(c.children, list)
                 and any(getattr(x, "id", "") == "michael-chart-pane" for x in c.children))
    graph.children[0].children[0].style = {"height": f"{RULE_CHART_HEIGHT}px"}
    card.children.append(html.Details(style={"fontSize": "12px", "color": MUTED, "marginTop": "6px"}, children=[
        html.Summary("How Rule 2 is counted", style={"cursor": "pointer"}),
        html.P(RULE2_METHOD, style={"margin": "4px 0 0", "lineHeight": 1.45})]))
    return card


def subtitle(scope):
    d = load()
    b, x = in_scope(d["b"], scope), in_scope(d["x"], scope)
    return f"{name(scope, PERIODS)} · {len(b) + len(x):,} reservations · {int(b.used.sum()):,} used · 14 rooms"


def considerations(scope, cap, cell, r):
    where = f"{DAYS[cell['wd']]} {cell['hour']}:00 in {name(scope)}" if cell else name(scope)
    if r["full_hours"] == 0:
        return [html.Li([html.B("No new rule needed here. "),
                         f"In {where}, all 14 rooms were never taken at the same time. "
                         "A stricter rule would only turn students away."])]
    tot = r["full_room_hours"]
    d = load()
    ns, gu = in_scope(d["ns"], scope), in_scope(d["gu"], scope)
    early = gu[gu.kind == ENDED]
    text = {
        "cap": f"Weekly cap of {cap}: frees {r['cap']:,.0f} room-hours ({r['cap'] / tot:.0%}). It limits the few "
               "people who book most; a group meeting twice a week is never affected by a cap of 2 or more.",
        "early": f"Release rooms on early check-out: {r['early']:,.0f} room-hours ({r['early'] / tot:.0%}). "
                 + (f"Only {early.rebooked.mean():.0%} of rooms left early were used again; ask the library whether "
                    "the system frees them for others." if len(early) else ""),
        "renewal": f"No renewals while full: {r['renewal']:,.0f} room-hours ({r['renewal'] / tot:.0%}). "
                   "Groups lose extra time exactly when they study hardest.",
        "noshow": f"Faster no-show release: at most {r['noshow']:,.0f} room-hours ({r['noshow'] / tot:.0%}). "
                  + (f"Rooms are already released after a median {ns.held.median():.0f} min and "
                     f"{ns.rebooked.mean():.0%} are rebooked." if len(ns) else ""),
    }
    order = sorted(text, key=lambda k: -r[k])
    return [html.Li(text[k], style={"marginBottom": "6px", "fontWeight": 600 if i == 0 else 400})
            for i, k in enumerate(order)]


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
app.index_string = app.index_string.replace("</head>", f"<style>body{{margin:0;background:{PAGE}}}</style></head>")

app.layout = html.Div(style={"fontFamily": FONT, "color": INK}, children=[
    dcc.Store(id="cell"),
    dcc.Store(id="scope"),          # {"period", "start", "end", "dates"}: every view uses these dates
    # header stays at the top of the window while the page scrolls
    html.Div(id="header", style={"background": PURPLE, "color": "white", "padding": "10px 32px 10px",
                                 "position": "sticky", "top": 0, "zIndex": 1000,
                                 "boxShadow": "0 2px 6px rgba(0, 0, 0, .15)"}, children=[
        html.Div(style={"display": "flex", "justifyContent": "space-between", "gap": "20px", "flexWrap": "wrap"}, children=[
            html.Div([
                html.Div(html.Span("WHICH BOOKING RULES SHOULD CHANGE, AND WHEN? · DISCUSSION ROOMS · ACADEMIC YEAR 114 (114-1 & 114-2)",
                                   style={"letterSpacing": ".12em", "opacity": .85}),
                         style={"fontSize": "13px"}),
                html.Div(style={"display": "flex", "alignItems": "baseline", "gap": "18px", "marginTop": "4px"}, children=[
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
                html.Div(id="dates-label", style={"fontSize": "12px", "opacity": .9, "textAlign": "right",
                                                  "maxWidth": "760px", "lineHeight": 1.35}),
            ]),
        ]),
    ]),
    # first screen = numbers + heatmap + the three rules: at least the window's height minus the header, and the
    # heatmap takes the space left, so the screen ends right below the three rule cards on any window size
    html.Div(style={"minHeight": "calc(100vh - var(--header-h, 96px))", "display": "flex", "flexDirection": "column"},
             children=[
    html.Div(style={**PAGE_BOX, "flex": "1 0 auto", "padding": "10px 32px"}, children=[
        # numbers stacked beside the heatmap; this row grows with the window
        html.Div(style={"display": "grid", "gap": "10px", "gridTemplateColumns": "300px minmax(0, 1fr)",
                        "flex": "1 0 auto", "minHeight": "340px"}, children=[
            html.Div(style={"display": "flex", "flexDirection": "column", "gap": "10px"},
                     children=[tile(i) for i in range(4)]),
            ivy_layout(),
        ]),

        html.Div(style={"display": "grid", "gap": "10px", "gridTemplateColumns": "repeat(auto-fit, minmax(440px, 1fr))",
                        "alignItems": "stretch"}, children=[
            kelly_layout(),
            michael_card(),
            ready_layout(),
        ]),
    ]),
    ]),

    html.Div(style={**PAGE_BOX, "padding": "0 32px 32px"}, children=[

        html.Div(style=CARD, children=[
            html.P("COMPARE THE RULES ON ONE UNIT", style=KICKER),
            html.H2("Which rule gives back the most room time when students cannot get a room?", style=H2),
            html.Div(style={"display": "flex", "alignItems": "center", "gap": "10px", "flexWrap": "wrap",
                            "margin": "2px 0 6px"}, children=[
                html.Span(id="focus", style={"fontSize": "15px", "color": MUTED}),
                html.Button("Show all full hours", id="clear", n_clicks=0),
            ]),
            html.Div(style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit, minmax(440px, 1fr))",
                            "gap": "26px", "alignItems": "start"}, children=[
                dcc.Graph(id="compare", config=GRAPH),
                html.Div([html.P("What to consider", style={"fontWeight": 700, "margin": "4px 0 8px", "fontSize": "16px"}),
                          html.Ol(id="consider", style={"margin": 0, "paddingLeft": "20px", "fontSize": "14px",
                                                        "lineHeight": 1.55})]),
            ]),
            html.P("Each rule's bookings are counted only inside the half-hours when all 14 rooms were taken, so the "
                   "rules share one base. It is the most a rule could give to other students.", style=CAPTION),
        ]),
    ]),
])


@app.callback(Output("scope", "data"), Output("dates-label", "children"),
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
              [Output(f"t{i}-{k}", "children") for i in range(4) for k in ("title", "value", "note")],
              Input("scope", "data"))
def update_period(scope):
    return [subtitle(scope)] + [v for tl in tiles(scope) for v in tl]




@app.callback(Output("compare", "figure"), Output("consider", "children"), Output("focus", "children"),
              Output("clear", "style"),
              Input("scope", "data"), Input("ready-cap", "value"), Input("cell", "data"))
def update_compare(scope, cap, cell):
    r = rule_hours(scope, cap, cell)
    where = f"{DAYS[cell['wd']]} {cell['hour']}:00 in {name(scope)}" if cell else f"All of {name(scope)}"
    focus = f"{where}: every room was taken for {r['full_hours']:,.1f} hours = {r['full_room_hours']:,.0f} room-hours"
    style = {"fontSize": "13px", "padding": "3px 10px", "borderRadius": "6px", "cursor": "pointer",
             "border": "1px solid #ccc", "background": "white", "display": "inline-block" if cell else "none"}
    return compare_chart(r, cap), considerations(scope, cap, cell, r), focus, style


register_ivy_callbacks(app, db_path=DB, cell_id="cell", scope_id="scope")
register_kelly_callbacks(app, db_path=DB, cell_id="cell", scope_id="scope")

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
              Input("scope", "data"), Input("cell", "data"))
def update_michael(scope, cell):
    s = michael_summarise(michael_scope(scope), None, cell)
    t = michael_texts(s, scope["period"], cell)
    where = (f"{name(scope, PERIODS)} · only {M_DAYS[cell['wd']]} {cell['hour']}:00 (clicked in the heatmap)" if cell
             else f"{name(scope, PERIODS)} · all hours · click a heatmap cell to narrow")
    foot = ("Per day is shown for all hours only (one hour has too few renewals)" if cell else
            "Per day = renewals ÷ days the library was open")
    fig = michael_chart(s, michael_empty_reason(scope["period"], cell, MICHAEL_HOURS))
    fig.update_layout(height=RULE_CHART_HEIGHT)         # Michael's chart, only shorter to fit the screen
    return (where, t["hero"], t["note"], t["cap"], fig,
            michael_table(michael_table_rows(MICHAEL, MICHAEL_DAYS, cell), scope["period"]), foot)


def michael_tile(scope):
    """Rule 2's headline for the tile on the left (same text as Michael's michael_kpi)."""
    s = michael_summarise(michael_scope(scope), None)
    return "Average stay with renewal", michael_hm(s["mean"]), f"{michael_plural(s['renewed'], 'renewal')} beyond 2 h"


# Rule 3: Ready's own functions on the dashboard's dates (her register_ready_callbacks filters by period_type)
READY = load_participation(DB)


@lru_cache(maxsize=128)
def ready_summary(dates, cap):
    return weekly_cap_summary(READY[READY.date.isin(dates)], cap)


@app.callback(Output("ready-freed", "children"), Output("ready-chart", "figure"),
              Input("scope", "data"), Input("ready-cap", "value"))
def update_ready(scope, cap):
    r = ready_summary(tuple(scope["dates"]), cap)
    fig = build_figure(r["dist"], cap)
    fig.update_layout(height=RULE_CHART_HEIGHT + 10)       # Ready's chart, only shorter to fit the screen
    return f"{r['over_share']:.0f}%", fig

if __name__ == "__main__":
    app.run(debug=False, port=8070)
