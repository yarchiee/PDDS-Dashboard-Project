"""
Team 05 dashboard - Kelly's view: booked but empty, the 10 worst time slots

Question : In which weekday x hour slots are the most booked rooms left empty (no-show)?
Metric   : rooms booked but not used, average per open day (out of 14 rooms).
           No-show time is split by the minutes that overlap each hour (same as Ivy's heatmap),
           then divided by the number of open days of that slot in the selected period,
           so slots with more open days are not favoured.
Chart    : horizontal bar chart, top 10 slots
Filter   : academic period - uses the team's shared period dropdown
Data     : data/team05.db (SYNTHETIC until the library data arrives)
Read with: Ivy's booking-rate heatmap (how full each slot is)

---------------------------------------------------------------------------------------------
整合說明
---------------------------------------------------------------------------------------------
    from kelly_view import kelly_layout, register_kelly_callbacks
    app.layout = html.Div([..., kelly_layout(), ...])
    register_kelly_callbacks(app, period_id="period", db_path="data/team05.db")
"""
import sqlite3
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from dash import dcc, html, Input, Output

DEFAULT_DB = Path(__file__).resolve().parent / "data" / "team05.db"

TOP_N = 10
PERIOD_NAMES = {"all": "All periods", "regular": "Regular weeks", "midterm": "Midterm period",
                "final": "Final exam period", "winter_break": "Winter break",
                "summer_break": "Summer break"}
DAY_SHORT = {0: "Sun", 1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri", 6: "Sat"}

# ---------------------------------------------------------------- 1. DATA
# One row per day x 1-hour slot (08-22) while the library is open: room-hours left empty by
# no-shows. A booking is split by the minutes that overlap each hour (Ivy's definition).
# strftime('%s') is used instead of unixepoch() so it also works on older SQLite versions.
SQL = """
WITH RECURSIVE hours(hour) AS (
    SELECT 8 UNION ALL SELECT hour + 1 FROM hours WHERE hour < 21
), slots AS (
    SELECT c.date, c.period_type, h.hour,
           printf('%02d:00', h.hour)     AS slot_start,
           printf('%02d:00', h.hour + 1) AS slot_end,
           max(0, coalesce(
               strftime('%s', c.date || ' ' || min(c.close_time, printf('%02d:00', h.hour + 1))) -
               strftime('%s', c.date || ' ' || max(c.open_time,  printf('%02d:00', h.hour))), 0
           )) AS open_seconds
    FROM AcademicCalendar c CROSS JOIN hours h
), noshow AS (
    SELECT s.date, s.hour,
           sum(strftime('%s', s.date || ' ' || min(s.slot_end, b.end_time)) -
               strftime('%s', s.date || ' ' || max(s.slot_start, b.start_time))) AS seconds
    FROM slots s JOIN Booking b
      ON b.date = s.date AND b.start_time < s.slot_end AND b.end_time > s.slot_start
    WHERE b.status = 'no_show'
    GROUP BY s.date, s.hour
)
SELECT s.date, s.period_type, CAST(strftime('%w', s.date) AS INTEGER) AS weekday, s.hour,
       coalesce(n.seconds, 0) / 3600.0 AS empty_room_hours
FROM slots s LEFT JOIN noshow n ON n.date = s.date AND n.hour = s.hour
WHERE s.open_seconds > 0
"""


def load(db_path=DEFAULT_DB):
    with sqlite3.connect(db_path) as con:
        return pd.read_sql_query(SQL, con)


def top_slots(df, period, n=TOP_N):
    """Weekday x hour slots ranked by rooms booked but empty, per open day."""
    d = df if period == "all" else df[df["period_type"] == period]
    t = (d.groupby(["weekday", "hour"])
          .agg(days=("date", "size"), empty=("empty_room_hours", "sum"))
          .reset_index())
    t["per_day"] = t["empty"] / t["days"]       # a 1-hour slot: room-hours per day = rooms
    t["label"] = [f"{DAY_SHORT[w]} {h:02d}:00" for w, h in zip(t["weekday"], t["hour"])]
    t["day_order"] = (t["weekday"] + 6) % 7      # Monday first, for a fixed order among ties
    return t.sort_values(["per_day", "day_order", "hour"], ascending=[False, True, True]).head(n)


# ---------------------------------------------------------------- 2. STYLE
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
TEXT = "#191919"
GREY_TEXT = "#666666"
BAR = "#c4889d"          # muted dusty rose (low saturation)


# ---------------------------------------------------------------- 3. CHART
def make_figure(top, period="all"):
    top = top.iloc[::-1]                         # largest at the top
    fig = go.Figure(go.Bar(
        y=top["label"], x=top["per_day"], orientation="h", marker_color=BAR,
        customdata=top[["days", "empty"]],
        text=[f"{v:.1f} rooms" for v in top["per_day"]],
        textposition="outside", cliponaxis=False, textfont=dict(color=TEXT, size=12),
        hovertemplate=(f"<b>%{{y}}</b>  ·  {PERIOD_NAMES[period]}<br><br>"
                       "<b>%{x:.1f}</b> of 14 rooms booked but empty, per day<br>"
                       "Total: %{customdata[1]:.0f} room-hours over %{customdata[0]} open days"
                       "<extra></extra>")))
    fig.update_layout(
        height=420, bargap=0.3, margin=dict(l=10, r=70, t=10, b=10),
        paper_bgcolor="white", plot_bgcolor="white", showlegend=False,
        font=dict(family=FONT, color=TEXT, size=13),
        xaxis=dict(title=dict(text="Rooms booked but empty (average per day)",
                              font=dict(size=12, color=GREY_TEXT)),
                   gridcolor="#ececec", rangemode="tozero", tickfont=dict(color=GREY_TEXT)),
        yaxis=dict(title=None),
        hoverlabel=dict(bgcolor="white", bordercolor="#c4889d", align="left",
                        font=dict(family=FONT, size=14, color=TEXT)))
    return fig


def headline(top, period):
    first = top.iloc[0]
    return (f"{PERIOD_NAMES[period]}: most rooms left empty at {first.label}, "
            f"{first.per_day:.1f} of 14 rooms booked but unused per day.")


# ---------------------------------------------------------------- 4. LAYOUT AND CALLBACK
def kelly_layout():
    """Kelly's view as one block (no period dropdown: it uses the team's shared one)."""
    return html.Div(id="kelly-view", style={"fontFamily": FONT, "color": TEXT}, children=[
        html.H3(f"Booked but empty: the {TOP_N} worst time slots",
                style={"margin": "0 0 4px", "fontSize": "22px", "fontWeight": 700}),
        html.P("Rooms booked but nobody showed up, average per day (out of 14)",
               style={"margin": "0 0 8px", "fontSize": "14px", "color": GREY_TEXT}),
        html.P(id="kelly-headline", style={"margin": "0 0 4px", "fontSize": "15px"}),
        dcc.Graph(id="kelly-top10", config={"displayModeBar": False}),
        html.P("Synthetic data · bar = how many rooms, on average, were booked but left empty in "
               "that hour each day · see the busy-time heatmap for how full each slot is",
               style={"color": GREY_TEXT, "fontSize": "12px", "marginTop": "8px"}),
    ])


def register_kelly_callbacks(app, period_id="period", db_path=DEFAULT_DB):
    """Connect Kelly's view to the shared period dropdown."""
    df = load(db_path)

    @app.callback(
        Output("kelly-top10", "figure"), Output("kelly-headline", "children"),
        Input(period_id, "value"),
    )
    def update_kelly_view(period):
        period = period or "all"
        top = top_slots(df, period)
        return make_figure(top, period), headline(top, period)

    return update_kelly_view


# ---------------------------------------------------------------- 5. RUN ON ITS OWN FOR TESTING
if __name__ == "__main__":
    from dash import Dash

    app = Dash(__name__)
    app.title = "Team 05 - Kelly - Booked but empty"
    app.index_string = app.index_string.replace(
        "</head>", "<style>body{margin:0;background:#f5f5f3}</style></head>")
    app.layout = html.Div(style={"fontFamily": FONT, "maxWidth": "1100px", "margin": "0 auto",
                                 "padding": "32px 16px"}, children=[
        html.Label("Period (stands in for the team's shared filter)",
                   style={"display": "block", "fontWeight": 600, "fontSize": "13px",
                          "color": GREY_TEXT, "marginBottom": "6px"}),
        dcc.Dropdown(id="period", value="final", clearable=False, searchable=False,
                     options=[{"label": v, "value": k} for k, v in PERIOD_NAMES.items()],
                     style={"width": "240px", "marginBottom": "20px"}),
        kelly_layout(),
    ])
    register_kelly_callbacks(app, period_id="period")
    app.run(debug=False, port=8051)
