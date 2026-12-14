"""
Team 05 - NTHU Main Library discussion rooms, on the REAL library data (trial branch).

User     : library staff who set the discussion-room rules.
Decision : which booking rules should change, and in which periods?
Layout   : header with the period filter -> 4 headline numbers
           -> CONTEXT  when are rooms busiest? (heatmap; hover = full days + no-shows; click = focus)
           -> RULE 1   rooms given up: Kelly's view (kelly_view.py), follows the clicked heatmap cell
              RULE 2   renewals (do a few groups renew again and again?)
              RULE 3   weekly cap: Ready's view (ready_view.py), imported unchanged; its slider also drives COMPARE
           -> COMPARE  every rule on ONE unit: room-hours freed when all 14 rooms are taken
Colours  : NTHU purple #6D2077 = booking data (heatmap, headline numbers) · amber #E39B2B = where a rule
           applies · grey #D3D1C7 = other. Amber and grey are below 3:1 on white, so their bars are labelled.

Key definitions (all from data/private/team05_real.db, opened read-only)
* Reservation    : a booking or a cancellation.  Used booking: checked in (outcome 'completed').
* Not checked in : no-show cancelled by the system + bookings still 'not checked in'.
* Room held      : a booking holds its room from start to end (renewals included); a no-show holds it
                   from the start until the system cancels the booking.
* Booking rate   : booked room-hours (booking rows, renewals included) / open room-hours.
* Full half-hour : an open half-hour in which all 14 rooms were held at some point.
* Group          : the same 3 registered card numbers (the data has no group id).
* Weekly cap N   : a used booking is over the cap if, for any of its members, it is their (N+1)th or later
                   used booking that ISO week (Mon-Sun), in time order (same as Ready's view).

Run:  python real_dashboard.py   then open http://127.0.0.1:8070
Data: data/private/team05_real.db (REAL, confidential; data/private/ is git-ignored, never commit it)
"""

import sqlite3
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dcc, html

from kelly_view import ENDED, kelly_layout, load_rule1, register_kelly_callbacks   # Rule 1: Kelly's view
from ready_view import ready_layout, register_ready_callbacks     # Rule 3: Ready's view, unmodified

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
SEQ = [[0, "#f4ecf6"], [0.25, "#dcc2e2"], [0.5, "#b47fc0"], [0.75, "#8c3f9c"], [1, PURPLE]]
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


@lru_cache(maxsize=1)
def load():
    con = sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True)
    b = pd.read_sql("SELECT * FROM v_booking", con)
    x = pd.read_sql("SELECT * FROM v_cancellation", con)
    mem = pd.read_sql("SELECT booking_id, user_id FROM booking_member", con)
    cal = pd.read_sql("SELECT * FROM academic_calendar WHERE open_time IS NOT NULL", con)
    con.close()

    # bookings
    b["s"], b["e"] = _minutes(b.start_time), _minutes(b.end_time)
    b["oe"] = np.where(b.est_original_end_time.notna(), _minutes(b.est_original_end_time.fillna("00:00")), b.e)
    b["wd"] = pd.to_datetime(b.date).dt.dayofweek
    b["used"] = b.outcome == "completed"
    b["grp"] = b.booking_id.map(mem.groupby("booking_id").user_id.apply(lambda s: "|".join(sorted(s))))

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

    # half-hour grid of open time: rooms held and room-minutes held
    cal["o"], cal["c"] = _minutes(cal.open_time), _minutes(cal.close_time)
    # rooms close at 18:00 on Sundays: none of the 823 Sunday bookings ends later, even when the library is open to 22:00
    sunday = pd.to_datetime(cal.date).dt.dayofweek == 6
    cal.loc[sunday, "c"] = cal.loc[sunday, "c"].clip(upper=18 * 60)
    grid = cal.merge(pd.DataFrame({"slot": range(8 * 60, 22 * 60, SLOT)}), how="cross")
    grid = grid[(grid.slot >= grid.o) & (grid.slot + SLOT <= grid.c)]
    held = _explode(pd.concat([b[["date", "room_id", "s", "e"]],
                               ns[["date", "room_id", "s", "hold_e"]].rename(columns={"hold_e": "e"})]))
    occ = held.groupby(["date", "slot"]).agg(rooms=("room_id", "nunique"))
    booked = _explode(b[["date", "s", "e"]]).groupby(["date", "slot"]).agg(mins=("ov", "sum"))   # booking rows only
    grid = grid.merge(occ, on=["date", "slot"], how="left").merge(booked, on=["date", "slot"], how="left")
    grid = grid.fillna({"rooms": 0, "mins": 0})
    grid["full"] = grid.rooms >= ROOMS
    grid["wd"], grid["hour"] = pd.to_datetime(grid.date).dt.dayofweek, grid.slot // 60
    grid = grid[["date", "period_type", "wd", "hour", "slot", "rooms", "mins", "full"]].reset_index(drop=True)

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


def full_slots(period, cell=None):
    g = in_period(load()["grid"], period)
    g = g[g.full]
    if cell:
        g = g[(g.wd == cell["wd"]) & (g.hour == cell["hour"])]
    return g[["date", "slot"]]


def rule_hours(period, cap, cell=None):
    """Room-hours each rule would free inside full half-hours."""
    parts = load()["parts"]
    fs = full_slots(period, cell)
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


def heat_table(period):
    d = load()
    g = in_period(d["grid"], period)
    day = g.groupby(["date", "wd", "hour"]).agg(full=("full", "any"), mins=("mins", "sum"),
                                                n=("slot", "size")).reset_index()
    t = day.groupby(["wd", "hour"]).agg(days=("date", "size"), full=("full", "sum"), mins=("mins", "sum"),
                                        open_min=("n", "sum")).reset_index()
    t["rate"] = t.mins / (t.open_min * SLOT * ROOMS)
    nsc = in_period(d["ns"], period).groupby(["wd", "hour"]).agg(ns=("rebooked", "size"), reb=("rebooked", "mean"))
    return t.merge(nsc, on=["wd", "hour"], how="left").fillna({"ns": 0})


def heatmap(period, cell):
    t = heat_table(period)
    z = np.full((7, len(HOURS)), np.nan)
    text = np.full((7, len(HOURS)), "–", dtype=object)
    cd = np.full((7, len(HOURS), 3), "", dtype=object)
    for r in t.itertuples():
        j = r.hour - HOURS[0]
        z[r.wd, j], text[r.wd, j] = r.rate, f"{r.rate * 100:.0f}"
        nst = (f"No-shows: <b>{r.ns:.0f}</b> ({r.ns / r.days:.1f} per open day), "
               f"{r.reb:.0%} of those rooms rebooked after release" if r.ns else "No-shows: none")
        cd[r.wd, j] = [f"{int(r.full)} of {int(r.days)}", nst, f"{r.full / r.days:.0%}"]
    dark = np.where(np.isnan(z), False, z >= 0.6)
    fig = go.Figure(go.Heatmap(
        z=z, x=[f"{h}:00" for h in HOURS], y=DAYS, text=np.where(dark, "", text), texttemplate="%{text}",
        customdata=cd, textfont=dict(size=13, color=INK), colorscale=SEQ, zmin=0, zmax=1, xgap=3, ygap=3,
        showscale=False,
        hovertemplate=("<b>%{y} %{x}</b><br><b>%{z:.0%}</b> of open room-hours booked"
                       "<br>All 14 rooms taken on %{customdata[0]} open days (%{customdata[2]})"
                       "<br>%{customdata[1]}<br><i>Click to compare the rules for this hour</i><extra></extra>")))
    for i, jx in zip(*np.nonzero(dark)):                     # white numbers on dark cells
        fig.add_annotation(x=int(jx), y=int(i), text=text[i, jx], showarrow=False,
                           font=dict(color="white", size=13), captureevents=False)
    if cell:
        fig.add_shape(type="rect", x0=cell["hour"] - HOURS[0] - .5, x1=cell["hour"] - HOURS[0] + .5,
                      y0=cell["wd"] - .5, y1=cell["wd"] + .5, line=dict(color=INK, width=2.5))
    fig = _base(fig, 228, plot_bgcolor="#efede8")
    fig.update_xaxes(side="top", showgrid=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


RENEW_BINS = ["1", "2", "3", "4", "5", "6+"]


def renewal_groups(period, cell=None):
    """Renewals per group in the period; with a clicked cell, only the groups that renewed in that hour
    (still counting all their renewals in the period, so a heavy renewer stays visible)."""
    b = in_period(load()["b"], period)
    r = b[b.renewed == 1].groupby("grp").size()
    if cell:
        r = r[r.index.isin(in_cell(b[b.renewed == 1], cell, hour="start_hour").grp)]
    return r


def renewal_chart(period, cell=None):
    r = renewal_groups(period, cell)
    counts = r.clip(upper=6).value_counts().reindex(range(1, 7), fill_value=0)
    heavy = [i >= 3 for i in range(1, 7)]
    fig = go.Figure(go.Bar(
        x=RENEW_BINS, y=counts.values, marker_color=[AMBER if h else GREY for h in heavy], width=0.7,
        text=[f"{v:,}" for v in counts.values], textposition="outside", cliponaxis=False,
        textfont=dict(color=[AMBER_INK if h else INK for h in heavy]),
        hovertemplate="%{y:,} groups renewed %{x} times<extra></extra>"))
    fig = _base(fig, 262, margin=dict(l=8, r=8, t=16, b=36))
    fig.update_xaxes(title=_axis_title("Renewals per group"), type="category")
    fig.update_yaxes(title=_axis_title("Groups"), rangemode="tozero")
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
def tiles(period):
    d = load()
    g, b, x = in_period(d["grid"], period), in_period(d["b"], period), in_period(d["x"], period)
    used = int(b.used.sum())
    not_in = int((x.cancel_type == "no_show").sum() + b.outcome.isin(["no_show", "not_checked_in"]).sum())
    renewed = int(b[b.used].renewed.sum())
    return [
        ("Booking rate", f"{g.mins.sum() / max(len(g) * SLOT * ROOMS, 1):.0%}", "of open room-hours were booked"),
        ("No-show rate", f"{not_in / max(used + not_in, 1):.1%}", f"{not_in:,} of {used + not_in:,} bookings not checked in"),
        ("Renewal rate", f"{renewed / max(used, 1):.0%}", f"{renewed:,} of {used:,} used bookings were renewed"),
        ("Every room taken", f"{g.full.mean():.1%}" if len(g) else "–",
         f"of open hours ({g.full.sum() * SLOT / 60:,.0f} h) had no free room"),
    ]


def subtitle(period):
    d = load()
    b, x = in_period(d["b"], period), in_period(d["x"], period)
    return f"{PERIODS[period]} · {len(b) + len(x):,} reservations · {int(b.used.sum()):,} used · 14 rooms"


def considerations(period, cap, cell, r):
    where = f"{DAYS[cell['wd']]} {cell['hour']}:00 in {SHORT[period]}" if cell else SHORT[period]
    if r["full_hours"] == 0:
        return [html.Li([html.B("No new rule needed here. "),
                         f"In {where}, all 14 rooms were never taken at the same time. "
                         "A stricter rule would only turn students away."])]
    tot = r["full_room_hours"]
    d = load()
    ns, gu = in_period(d["ns"], period), in_period(d["gu"], period)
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
CARD = {"background": "white", "borderRadius": "14px", "padding": "18px 20px", "minWidth": 0,
        "border": "1px solid #e7e5df"}
# same type scale as Ready's card (ready_view.py), so the three rule cards match
KICKER = {"fontSize": "11px", "fontWeight": 600, "color": PURPLE, "letterSpacing": ".1em", "margin": "0 0 4px"}
H2 = {"fontSize": "18px", "margin": "0 0 10px", "fontWeight": 600}
HERO = {"fontSize": "40px", "fontWeight": 600, "color": PURPLE, "lineHeight": 1}
HERO_NOTE = {"fontSize": "14px", "color": MUTED, "marginLeft": "10px"}
CAPTION = {"fontSize": "13px", "color": MUTED, "margin": "6px 0 0"}
GRAPH = {"displayModeBar": False}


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


app = Dash(__name__, title="Discussion rooms · real data (Team 05)")
server = app.server
app.index_string = app.index_string.replace("</head>", f"<style>body{{margin:0;background:{PAGE}}}</style></head>")

app.layout = html.Div(style={"fontFamily": FONT, "color": INK}, children=[
    dcc.Store(id="cell"),
    html.Div(style={"background": PURPLE, "color": "white", "padding": "12px 32px 14px"}, children=[
        html.Div(style={"display": "flex", "justifyContent": "space-between", "gap": "20px", "flexWrap": "wrap"}, children=[
            html.Div([
                html.Div([html.Span("NTHU MAIN LIBRARY · DISCUSSION ROOMS · 2025/26",
                                    style={"letterSpacing": ".12em", "opacity": .85}),
                          html.Span(id="subtitle", style={"marginLeft": "18px", "opacity": .95})],
                         style={"fontSize": "13px"}),
                html.H1("Which booking rules should change, and when?",
                        style={"fontSize": "27px", "margin": "4px 0 0"}),
            ]),
            html.Div(style={"display": "flex", "flexDirection": "column", "alignItems": "flex-end", "gap": "8px"}, children=[
                dcc.Dropdown(id="period", value=DEFAULT_PERIOD, clearable=False, searchable=False,
                             options=[{"label": v, "value": k} for k, v in PERIODS.items()],
                             style={"width": "260px", "color": INK, "fontSize": "15px"}),
                html.Div([chip(None, "Booking data", gradient=True), chip(AMBER, "Where a rule applies"),
                          chip(GREY, "Other")]),
            ]),
        ]),
    ]),
    html.Div(style={"padding": "12px 32px 32px", "display": "flex", "flexDirection": "column", "gap": "14px",
                    "maxWidth": "1800px", "margin": "0 auto"}, children=[
        # numbers stacked beside the heatmap, so header + context + the three rules fit on one screen
        html.Div(style={"display": "grid", "gap": "14px", "gridTemplateColumns": "300px minmax(0, 1fr)"}, children=[
            html.Div(style={"display": "flex", "flexDirection": "column", "gap": "10px"},
                     children=[tile(i) for i in range(4)]),
            html.Div(style={**CARD, "padding": "14px 20px 12px"}, children=[
                html.Div(style={"display": "flex", "alignItems": "baseline", "gap": "18px", "flexWrap": "wrap"}, children=[
                    html.Div([html.P("CONTEXT", style=KICKER), html.H2("When are rooms busiest?", style={**H2, "margin": 0})]),
                    html.Div([html.Span(id="ctx-hero", style={**HERO, "fontSize": "34px"}),
                              html.Span(id="ctx-note", style=HERO_NOTE)]),
                    html.Button("Show all hours", id="clear-top", n_clicks=0, style={"display": "none"}),
                ]),
                dcc.Graph(id="heat", config=GRAPH),
                html.P("Numbers = % of open room-hours booked · darker = busier · grey = closed · hover a cell for the days "
                       "when every room was taken and its no-shows · click a cell to filter Rules 1–2 and the comparison to that hour (click it again to clear)",
                       style={**CAPTION, "margin": "2px 0 0", "fontSize": "12px"}),
            ]),
        ]),

        html.Div(style={"display": "grid", "gap": "14px", "gridTemplateColumns": "repeat(auto-fit, minmax(440px, 1fr))",
                        "alignItems": "stretch"}, children=[
            kelly_layout(),
            rule_card("RULE 2 · RENEWALS", "Do a few groups renew again and again?",
                      ("r2-hero", "r2-note"), [dcc.Graph(id="r2", config=GRAPH)], "r2-cap"),
            ready_layout(),
        ]),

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

        html.Details(style={**CARD, "fontSize": "14px", "lineHeight": 1.6}, children=[
            html.Summary("Definitions & data notes", style={"fontWeight": 700, "cursor": "pointer"}),
            html.Ul(style={"margin": "10px 0 0"}, children=[html.Li(t) for t in [
                "Data: the library's de-identified booking records, 2025-08-01 to 2026-07-31, 14 rooms (S1–S14). "
                "Each booking lists 3 registered card numbers. Room size and written cancellation reasons are not in the data.",
                "Reservation = booking or cancellation. Used = checked in. Not checked in = no-show cancelled by the "
                "system, or still 'not checked in'.",
                "Booking rate (tiles and heatmap) = booked room-hours ÷ open room-hours, from the booking rows "
                "(renewals included; no-shows cancelled by the system are not booking rows).",
                "Room hours follow the calendar, except Sundays end at 18:00: no Sunday booking in the data ends later, "
                "even on the 30 Sundays the calendar lists as open until 22:00.",
                "Every room taken = an open half-hour in which all 14 rooms were held at some point. Here a no-show "
                "also holds its room, from the start until the system releases it.",
                "Rule 1 is Kelly's view (kelly_view.py): cancellations use the database's own cancel_type (v_cancellation): early = cancelled 30 min or "
                "more before the start, late = less than 30 min before. No-shows are not in this chart (they are in the "
                "heatmap hover). 'Ended early' = checked out at least 15 min before the booked end. "
                "'Used again' = another booking used that room in the freed time.",
                "Rule 2: a group = the same 3 card numbers. Renewal = a booking extended with renewed_at; the original end "
                "is estimated as the next half-hour after the renewal (renewals made before the start cannot be split "
                "and are left out of the comparison).",
                "Rule 3 is Ready's view (ready_view.py): for each person and ISO week (Mon–Sun), completed bookings in "
                "time order; a booking is over the cap if it is any member's (cap+1)th or later. Its slider also sets "
                "the weekly cap in the comparison below, which uses the same definition.",
            ]]),
        ]),
    ]),
])


@app.callback(Output("cell", "data"), Input("heat", "clickData"), Input("clear", "n_clicks"),
              Input("clear-top", "n_clicks"), Input("period", "value"), State("cell", "data"),
              prevent_initial_call=True)
def pick_cell(click, _n, _n2, _p, current):
    if ctx.triggered_id != "heat" or not click:
        return None
    p = click["points"][0]
    picked = {"wd": DAYS.index(p["y"]), "hour": int(str(p["x"]).split(":")[0])}
    return None if picked == current else picked          # clicking the selected cell again clears it


@app.callback([Output("subtitle", "children")] +
              [Output(f"t{i}-{k}", "children") for i in range(4) for k in ("title", "value", "note")] +
              [Output("ctx-hero", "children"), Output("ctx-note", "children")],
              Input("period", "value"))
def update_period(period):
    d = load()
    t = heat_table(period)
    top = t.loc[t.rate.idxmax()]
    peak16 = t[(t.hour == 16) & (t.wd < 5)].rate.mean()
    ctx_note = (f"of rooms booked at the busiest hour ({DAYS[int(top.wd)]} {int(top.hour)}:00)"
                + (f" · weekdays at 16:00 are {peak16:.0%} booked on average" if peak16 == peak16 else ""))

    return [subtitle(period)] + [v for tl in tiles(period) for v in tl] + [f"{top.rate:.0%}", ctx_note]


@app.callback(Output("r2", "figure"), Output("r2-hero", "children"), Output("r2-note", "children"),
              Output("r2-cap", "children"), Output("r2-where", "children"),
              Input("period", "value"), Input("cell", "data"))
def update_rule2(period, cell):
    """Rule 2 follows the heatmap: a clicked cell keeps only the groups that renewed in that hour."""
    where = (f"Only {DAYS[cell['wd']]} {cell['hour']}:00 (clicked in the heatmap)" if cell
             else f"All hours of {SHORT[period]} · click a heatmap cell to narrow")
    r = renewal_groups(period, cell)
    heavy = r[r >= 3]
    r2_cap = (f"Groups (same 3 members) by renewals in {SHORT[period]}"
              + (" · only groups that renewed at this hour, counting all their renewals" if cell else "")
              + f" · amber = 3 or more · {int(r.sum()):,} renewals in all")

    return (renewal_chart(period, cell), f"{heavy.sum() / max(r.sum(), 1):.0%}",
            f"of renewals came from {len(heavy):,} group{'' if len(heavy) == 1 else 's'}", r2_cap, where)


@app.callback(Output("heat", "figure"), Input("period", "value"), Input("cell", "data"))
def update_heat(period, cell):
    return heatmap(period, cell)


@app.callback(Output("compare", "figure"), Output("consider", "children"), Output("focus", "children"),
              Output("clear", "style"), Output("clear-top", "style"),
              Input("period", "value"), Input("ready-cap", "value"), Input("cell", "data"))
def update_compare(period, cap, cell):
    r = rule_hours(period, cap, cell)
    where = f"{DAYS[cell['wd']]} {cell['hour']}:00 in {SHORT[period]}" if cell else f"All of {SHORT[period]}"
    focus = f"{where}: every room was taken for {r['full_hours']:,.1f} hours = {r['full_room_hours']:,.0f} room-hours"
    style = {"fontSize": "13px", "padding": "3px 10px", "borderRadius": "6px", "cursor": "pointer",
             "border": "1px solid #ccc", "background": "white", "display": "inline-block" if cell else "none"}
    return compare_chart(r, cap), considerations(period, cap, cell, r), focus, style, {**style, "marginLeft": "auto"}


register_kelly_callbacks(app, period_id="period", db_path=DB, cell_id="cell")
register_ready_callbacks(app, period_id="period", db_path=DB)

if __name__ == "__main__":
    app.run(debug=False, port=8070)
