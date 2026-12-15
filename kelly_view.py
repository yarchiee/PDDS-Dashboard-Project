"""
Team 05 dashboard - Kelly's view, Rule 1: why are booked rooms given up?

Question : When students give up a booked room, does someone else get to use it?
Groups   : the database's own cancel_type (v_cancellation), no-shows left out (they are in the heatmap hover)
             - Cancelled early : 30 min or more before the start
             - Cancelled late  : less than 30 min before the start
           plus
             - Checked in, then ended 15+ min early : status 提早離開 / 提早結束 and the check-out time
               (status_at) is at least 15 min before the booked end
Bar      : share of all reservations (bookings + cancellations) in the period, split in two:
             solid = the room stayed empty, light hatched = another booking used that room in the freed time
Amber    : only "ended early": cancelled rooms are mostly used again, rooms left early mostly are not
Filter   : the team's shared period dropdown; optionally the heatmap's clicked cell (weekday x start hour)
Data     : data/private/team05_real.db (the library data, never commit it). On the synthetic database the
           view says it needs the library data: that database has no cancellation or check-out times.

---------------------------------------------------------------------------------------------
整合說明
---------------------------------------------------------------------------------------------
    from kelly_view import kelly_layout, register_kelly_callbacks
    app.layout = html.Div([..., kelly_layout(), ...])
    register_kelly_callbacks(app, period_id="period", db_path=DB, cell_id="cell")   # cell_id is optional
"""
import sqlite3
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, dcc, html

from periods import set_periods

DEFAULT_DB = Path(__file__).resolve().parent / "data" / "private" / "team05_real.db"

EXAM = ["midterm", "final"]
SHORT = {"all": "the whole year", "exam": "exam periods", "regular": "regular weeks", "midterm": "midterms",
         "final": "final exams", "winter_break": "winter break", "summer_break": "summer break"}
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

GIVE_UP = ["Cancelled early (30+ min before)", "Cancelled late (under 30 min before)",
           "Checked in, then ended 15+ min early"]
CANCEL_KIND = {"early_cancel": GIVE_UP[0], "late_cancel": GIVE_UP[1]}     # v_cancellation.cancel_type
ENDED = GIVE_UP[2]
RULE_KINDS = [ENDED]                 # amber: releasing rooms on early check-out
EARLY_END = ("提早結束", "提早離開")  # statuses of checked-in bookings that ended before the booked end
EARLY_MIN = 15                       # "ended early" = checked out at least this many minutes early


# ---------------------------------------------------------------- 1. DATA
def _minutes(t):
    return t.str[:2].astype(int) * 60 + t.str[3:5].astype(int)


def is_library_db(db_path):
    with sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True) as con:
        return con.execute("SELECT 1 FROM sqlite_master WHERE name = 'booking_status'").fetchone() is not None


@lru_cache(maxsize=2)
def load_rule1(db_path=DEFAULT_DB):
    """gu  : one row per room given up (kind, rebooked = someone else used the freed time)
       res : one row per reservation (the denominator)
       ended: bookings left early, with the check-out minute (also used by the team's rule comparison)"""
    con = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)
    b = pd.read_sql("SELECT booking_id, room_id, date, start_time, end_time, start_hour, status_name, status_at, "
                    "period_type FROM v_booking", con)
    x = pd.read_sql("SELECT cancellation_id, room_id, date, start_time, end_time, start_hour, cancel_type, "
                    "period_type FROM v_cancellation", con)
    con.close()
    for df in (b, x):
        set_periods(df)                              # periods from periods.py (the 114 calendar), not the database
        df["s"], df["e"] = _minutes(df.start_time), _minutes(df.end_time)
        df["wd"] = pd.to_datetime(df.date).dt.dayofweek
        df["hour"] = df.start_hour
    other = b[["room_id", "date", "s", "e"]].rename(columns={"s": "bs", "e": "be"})

    # cancellations (no-shows left out): used again if another booking overlaps the cancelled time
    c = x[x.cancel_type != "no_show"].copy()
    c["kind"] = c.cancel_type.map(CANCEL_KIND)
    j = c.merge(other, on=["room_id", "date"])
    c["rebooked"] = c.cancellation_id.isin(j[(j.bs < j.e) & (j.be > j.s)].cancellation_id)

    # checked in, then left 15+ min early: used again if another booking starts after check-out, before the end
    ended = b[b.status_name.isin(EARLY_END) & b.status_at.str[:10].eq(b.date)].copy()
    ended["left"] = _minutes(ended.status_at.str[11:16])
    ended = ended[ended.left <= ended.e - EARLY_MIN].copy()
    ended["kind"] = ENDED
    j = ended.merge(other, on=["room_id", "date"])
    ended["rebooked"] = ended.booking_id.isin(j[(j.bs >= j.left) & (j.bs < j.e)].booking_id)

    cols = ["date", "period_type", "wd", "hour", "kind", "rebooked"]
    gu = pd.concat([c[cols], ended[cols]], ignore_index=True)
    res = pd.concat([b[cols[:4]], x[cols[:4]]], ignore_index=True)
    return {"gu": gu, "res": res, "ended": ended[["date", "period_type", "wd", "hour", "left", "e", "rebooked"]]}


def in_period(df, period, dates=None):
    if dates is not None:                                    # the dashboard's dates (period +- week offsets)
        return df[df.date.isin(dates)]
    if period in (None, "all"):
        return df
    return df[df.period_type.isin(EXAM)] if period == "exam" else df[df.period_type == period]


def in_cell(df, cell):
    """Only rows starting in the heatmap's clicked cell; all rows when nothing is clicked."""
    return df[(df.wd == cell["wd"]) & (df.hour == cell["hour"])] if cell else df


# ---------------------------------------------------------------- 2. STYLE (same as Ready's card)
PURPLE, AMBER, AMBER_INK = "#6D2077", "#E39B2B", "#8A5300"
GREY_SOLID, AMBER_LIGHT, GREY_LIGHT = "#A8A59B", "#F3D3A3", "#E4E2DB"
INK, MUTED, HAIR = "#1a1a1a", "#666666", "#ebebeb"
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
CARD = {"background": "white", "borderRadius": "14px", "padding": "18px 20px", "minWidth": 0,
        "border": "1px solid #e7e5df"}
KICKER = {"fontSize": "11px", "fontWeight": 600, "color": PURPLE, "letterSpacing": ".1em", "margin": "0 0 4px"}
TITLE = {"fontSize": "18px", "margin": "0 0 2px", "fontWeight": 600}
HERO = {"fontSize": "40px", "fontWeight": 600, "color": PURPLE, "lineHeight": 1}
HERO_NOTE = {"fontSize": "14px", "color": MUTED, "marginLeft": "10px"}
SMALL = {"fontSize": "12px", "color": MUTED}
CAPTION = {"fontSize": "13px", "color": MUTED, "margin": "6px 0 0"}


# ---------------------------------------------------------------- 3. CHART
CHART_HEIGHT = 190      # px, the same height as the other rule charts on the dashboard


def make_figure(gu, n):
    """Each bar = share of all reservations, split: solid = room left empty, hatched = used again."""
    agg = gu.groupby("kind").agg(k=("rebooked", "size"), reb=("rebooked", "sum")).reindex(GIVE_UP).fillna(0)
    k, reb = agg.k, agg.reb
    rule = [g in RULE_KINDS for g in GIVE_UP]
    reused = [f"{r / t:.0%}" if t else "–" for r, t in zip(reb, k)]
    cd = np.column_stack([k.astype(int), (k - reb).astype(int), reb.astype(int), reused,
                          [f"{v:.1%}" for v in k / n]])
    common = dict(y=GIVE_UP, orientation="h", width=0.62, customdata=cd, showlegend=False,
                  marker_line=dict(color="white", width=2),
                  hovertemplate=("<b>%{y}</b><br>%{customdata[0]:,} reservations (%{customdata[4]} of all)"
                                 "<br>Left empty: %{customdata[1]:,} · used again by someone else: "
                                 "%{customdata[2]:,} (%{customdata[3]})<extra></extra>"))
    fig = go.Figure([
        go.Bar(x=(k - reb) / n, marker_color=[AMBER if r else GREY_SOLID for r in rule], **common),
        go.Bar(x=reb / n, marker_color=[AMBER_LIGHT if r else GREY_LIGHT for r in rule],
               marker_pattern=dict(shape="/", fgcolor="white", size=6, solidity=0.25),
               text=[f"{t:.1%} · {u} reused" if t else "" for t, u in zip(k / n, reused)],
               textposition="outside", cliponaxis=False,
               textfont=dict(color=[AMBER_INK if r else INK for r in rule], size=12), **common),
    ])
    top = float((k / n).max()) or 0.01
    fig.update_layout(height=CHART_HEIGHT, barmode="stack", barcornerradius=4, showlegend=False,
                      margin=dict(l=8, r=8, t=4, b=36), font=dict(family=FONT, color=INK, size=13),
                      paper_bgcolor="white", plot_bgcolor="white",
                      hoverlabel=dict(bgcolor="white", bordercolor="#cccccc", font=dict(color=INK, size=13),
                                      align="left"))
    fig.update_yaxes(categoryorder="array", categoryarray=GIVE_UP[::-1], showgrid=False, ticks="", showline=False)
    # leave room on the right of the longest bar for its label, so no label is cut off
    fig.update_xaxes(range=[0, top * 1.75], tickformat=".0%", gridcolor=HAIR, showgrid=True, ticks="",
                     showline=False, zeroline=False,
                     title=dict(text="Share of all reservations", font=dict(size=12, color=MUTED)))
    return fig


def rule1_outputs(period, cell=None, db_path=DEFAULT_DB, linked=False, dates=None):
    """figure, headline number, headline note, caption, 'which hours' line."""
    d = load_rule1(db_path)
    gu = in_cell(in_period(d["gu"], period, dates), cell)
    n = max(len(in_cell(in_period(d["res"], period, dates), cell)), 1)
    canc, early = gu[gu.kind != ENDED], gu[gu.kind == ENDED]
    where = (f"Only {DAYS[cell['wd']]} {cell['hour']}:00 (clicked in the heatmap)" if cell
             else f"All hours of {SHORT[period or 'all']}" + (" · click a heatmap cell to narrow" if linked else ""))
    caption = ("Share of all reservations · solid = the room stayed empty, light = someone else booked it again · "
               "amber = a rule could apply"
               + (f" · cancelled rooms were used again in {canc.rebooked.mean():.0%} of cases, rooms left early in "
                  f"only {early.rebooked.mean():.0%}" if len(canc) and len(early) else ""))
    return (make_figure(gu, n), f"{gu.kind.isin(RULE_KINDS).sum() / n:.0%}",
            "were checked in, then ended 15+ min early", caption, where)


# ---------------------------------------------------------------- 4. LAYOUT AND CALLBACK
def _legend():
    key = lambda bg: html.Span(style={"display": "inline-block", "width": "14px", "height": "10px",
                                      "borderRadius": "2px", "background": bg, "margin": "0 5px 0 0",
                                      "verticalAlign": "middle"})
    hatch = f"repeating-linear-gradient(135deg, {GREY_LIGHT} 0 3px, #ffffff 3px 5px)"
    return html.Div(style={**SMALL, "display": "flex", "gap": "16px", "margin": "0 0 2px"},
                    children=[html.Span([key(GREY_SOLID), "Room left empty"]),
                              html.Span([key(hatch), "Used again by someone else"])])


def kelly_layout():
    """Kelly's view as one card (no period dropdown: it uses the team's shared one)."""
    return html.Section(id="kelly-view", style={**CARD, "fontFamily": FONT, "color": INK}, children=[
        html.P("RULE 1 · CANCELLATION AND CHECK-OUT", style=KICKER),
        html.H2("Why are booked rooms given up?", style=TITLE),
        html.Div(id="kelly-where", style={**SMALL, "margin": "0 0 8px"}),
        html.Div(style={"margin": "0 0 8px", "display": "flex", "alignItems": "baseline", "flexWrap": "wrap"},
                 children=[html.Span(id="kelly-hero", style=HERO), html.Span(id="kelly-note", style=HERO_NOTE)]),
        _legend(),
        dcc.Graph(id="kelly-chart", config={"displayModeBar": False}),
        html.P(id="kelly-cap", style=CAPTION),
    ])


def register_kelly_callbacks(app, period_id="period", db_path=DEFAULT_DB, cell_id=None, scope_id=None):
    """Connect Kelly's view to the shared period dropdown and, if given, the heatmap's clicked cell
    (a dcc.Store holding {"wd": 0-6 Monday first, "hour": 8-21} or None)."""
    outputs = [Output("kelly-chart", "figure"), Output("kelly-hero", "children"), Output("kelly-note", "children"),
               Output("kelly-cap", "children"), Output("kelly-where", "children")]
    # scope_id (optional): a dcc.Store holding {"period", "start", "end", "dates"} when the page has week offsets
    source = Input(scope_id, "data") if scope_id else Input(period_id, "value")
    inputs = [source] + ([Input(cell_id, "data")] if cell_id else [])

    if not is_library_db(db_path):
        @app.callback(*outputs, *inputs)
        def kelly_needs_library_data(*_):
            return ({}, "–", "", "This view needs the library data: the synthetic database has no cancellation "
                    "or check-out times.", "")
        return kelly_needs_library_data

    @app.callback(*outputs, *inputs)
    def update_kelly_view(scope, cell=None):
        period, dates = (scope["period"], scope["dates"]) if scope_id else (scope, None)
        return rule1_outputs(period, cell, db_path, linked=bool(cell_id), dates=dates)

    return update_kelly_view


# ---------------------------------------------------------------- 5. RUN ON ITS OWN FOR TESTING
if __name__ == "__main__":
    from dash import Dash

    app = Dash(__name__)
    app.title = "Team 05 - Kelly - Rooms given up"
    app.index_string = app.index_string.replace(
        "</head>", "<style>body{margin:0;background:#f4f3f0}</style></head>")
    app.layout = html.Div(style={"fontFamily": FONT, "maxWidth": "640px", "margin": "0 auto",
                                 "padding": "32px 16px"}, children=[
        dcc.Dropdown(id="period", value="final", clearable=False, searchable=False,
                     options=[{"label": v, "value": k} for k, v in SHORT.items()],
                     style={"width": "240px", "marginBottom": "20px"}),
        kelly_layout(),
    ])
    register_kelly_callbacks(app, period_id="period")
    app.run(debug=False, port=8051)
