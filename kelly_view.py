"""
Team 05 dashboard - Kelly's view: how many booked rooms go unused?

Question : During exam periods, are no-shows higher than in regular weeks, and in which
           busy weekday x hour slots are booked rooms most often wasted?
Metric   : no-show rate = no-shows / (completed + no-show) original bookings (renewals excluded);
           rooms booked = booked room-hours / open room-hours (Ivy's heatmap definition)
Chart    : donut (no-show share of the period) + scatter (one dot per weekday x 1-hour slot)
Filter   : academic period - uses the team's shared period dropdown
Data     : data/team05.db (SYNTHETIC until the library data arrives)

---------------------------------------------------------------------------------------------
整合說明
---------------------------------------------------------------------------------------------
    from kelly_view import kelly_layout, register_kelly_callbacks
    app.layout = html.Div([..., kelly_layout(), ...])
    register_kelly_callbacks(app, period_id="period", db_path="data/team05.db")

* period_id：全組共用期間選單的 id，值是 "all" 或 period_type。
* 這個 view 的元件 id 都以 "kelly-" 開頭；沒有自己的期間選單。

單獨測試：python kelly_view.py -> http://127.0.0.1:8051（會附一個臨時的期間選單）
"""
import sqlite3
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from dash import dcc, html, Input, Output

DEFAULT_DB = Path(__file__).resolve().parent / "data" / "team05.db"

THRESHOLD = 1.5   # provisional: no-show rate >= 1.5 x regular weeks is a concern
MIN_N = 30        # provisional: fewer bookings than this is too small to judge
BUSY = 0.6        # provisional: >= 60% of open room-hours booked (team to agree on one definition)

PERIODS = ["regular", "midterm", "final", "winter_break", "summer_break"]
PERIOD_NAMES = {"all": "All periods", "regular": "Regular weeks", "midterm": "Midterm period",
                "final": "Final exam period", "winter_break": "Winter break",
                "summer_break": "Summer break"}
DAY_SHORT = {"1": "Mon", "2": "Tue", "3": "Wed", "4": "Thu",
             "5": "Fri", "6": "Sat", "0": "Sun"}

# ---------------------------------------------------------------- 1. DATA
# No-shows: one row per ORIGINAL booking (renewals are always 'completed' and are not a
# separate check-in, so they are left out). Slot = weekday x hour the booking starts.
BOOKINGS_SQL = """
SELECT c.period_type,
       strftime('%w', b.date)                    AS weekday,
       CAST(substr(b.start_time, 1, 2) AS INTEGER) AS hour,
       b.status
FROM Booking b
JOIN AcademicCalendar c ON c.date = b.date
WHERE b.renewed_from IS NULL
"""

# Rooms booked: Ivy's definition. Booked room-seconds (completed + no-show, split by the
# minutes that overlap each hour) / open room-seconds (opening hours x number of rooms).
# strftime('%s') is used instead of unixepoch() so it also works on older SQLite versions.
OCCUPANCY_SQL = """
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
), booked AS (
    SELECT s.date, s.hour,
           sum(strftime('%s', s.date || ' ' || min(s.slot_end, b.end_time)) -
               strftime('%s', s.date || ' ' || max(s.slot_start, b.start_time))) AS seconds
    FROM slots s JOIN Booking b
      ON b.date = s.date AND b.start_time < s.slot_end AND b.end_time > s.slot_start
    WHERE b.status IN ('completed', 'no_show')
    GROUP BY s.date, s.hour
)
SELECT s.period_type, strftime('%w', s.date) AS weekday, s.hour,
       sum(coalesce(b.seconds, 0))                          AS booked_seconds,
       sum(s.open_seconds) * (SELECT count(*) FROM Room)    AS open_seconds
FROM slots s LEFT JOIN booked b ON b.date = s.date AND b.hour = s.hour
GROUP BY s.period_type, weekday, s.hour
"""


def load(db_path=DEFAULT_DB):
    """Per period x weekday x hour: bookings, no-shows and room-seconds booked / open."""
    with sqlite3.connect(db_path) as con:
        bookings = pd.read_sql(BOOKINGS_SQL, con)
        occupancy = pd.read_sql(OCCUPANCY_SQL, con)
    bookings["no_show"] = bookings["status"] == "no_show"
    bookings["counted"] = bookings["status"] != "cancelled"     # cancelled = room given back
    slots = (bookings.groupby(["period_type", "weekday", "hour"], as_index=False)
             .agg(n=("counted", "sum"), no_shows=("no_show", "sum"))
             .merge(occupancy, on=["period_type", "weekday", "hour"]))
    return slots[slots["open_seconds"] > 0]                      # drop hours the library is closed


def select(slots, period):
    """Rows for one period, or all periods added together (one row per weekday x hour)."""
    if period != "all":
        data = slots[slots["period_type"] == period]
    else:
        data = slots.groupby(["weekday", "hour"], as_index=False)[
            ["n", "no_shows", "booked_seconds", "open_seconds"]].sum()
    data = data.copy()
    data["rate"] = data["no_shows"] / data["n"]
    data["booking_rate"] = data["booked_seconds"] / data["open_seconds"]
    return data


def overall_rate(slots, period):
    data = slots if period == "all" else slots[slots["period_type"] == period]
    return data["no_shows"].sum(), data["n"].sum()


# ---------------------------------------------------------------- 2. STYLE
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
TEXT = "#191919"
GREY_TEXT = "#666666"
BLUE = "#257de0"
RED = "#dc3c3d"
GREY = "#9c9c9c"
SHOW = "#d6dde6"
CARD = {"background": "white", "borderRadius": "12px", "padding": "20px 24px",
        "boxShadow": "0 1px 3px rgba(0,0,0,.06), 0 1px 2px rgba(0,0,0,.04)"}
CARD_TITLE = {"margin": "0 0 4px", "fontSize": "16px", "fontWeight": 600}
CARD_NOTE = {"margin": "0", "fontSize": "13px", "color": GREY_TEXT}


# ---------------------------------------------------------------- 3. CHARTS
def make_donut(slots, period):
    no_shows, n = overall_rate(slots, period)
    rate = no_shows / n
    reg_no_shows, reg_n = overall_rate(slots, "regular")
    base = reg_no_shows / reg_n
    shows = int(n - no_shows)

    fig = go.Figure(go.Pie(
        labels=["Showed up", "No-show"], values=[shows, int(no_shows)],
        hole=0.68, sort=False, direction="clockwise", rotation=0,
        marker=dict(colors=[SHOW, RED], line=dict(color="white", width=2)),
        textinfo="none",
        hovertemplate="%{label}: %{value:,} bookings (%{percent})<extra></extra>"))

    compare = "baseline" if period == "regular" else f"{rate / base:.1f}× regular ({base:.1%})"
    fig.add_annotation(text=f"<b>{rate:.1%}</b>", x=0.5, y=0.56, showarrow=False,
                       font=dict(size=34, color=TEXT))
    fig.add_annotation(text="no-shows", x=0.5, y=0.43, showarrow=False,
                       font=dict(size=13, color=GREY_TEXT))
    fig.add_annotation(text=compare, x=0.5, y=0.33, showarrow=False,
                       font=dict(size=12, color=RED if rate >= THRESHOLD * base else GREY_TEXT))

    fig.update_layout(
        height=360, margin=dict(l=10, r=10, t=20, b=50),
        paper_bgcolor="white", font=dict(family=FONT, color=TEXT),
        legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.08,
                    font=dict(size=12, color=GREY_TEXT)),
        hoverlabel=dict(bgcolor="white", bordercolor="#dddddd", font=dict(family=FONT)))
    return fig, f"{int(no_shows):,} of {int(n):,} bookings"


def make_scatter(slots, period):
    data = select(slots, period)
    reg_no_shows, reg_n = overall_rate(slots, "regular")
    limit = THRESHOLD * reg_no_shows / reg_n
    data["label"] = data["weekday"].map(DAY_SHORT) + data["hour"].map(" {:02d}:00".format)

    small = data["n"] < MIN_N
    flagged = ~small & (data["rate"] >= limit) & (data["booking_rate"] >= BUSY)
    if period == "regular":
        flagged[:] = False
    normal = ~small & ~flagged

    y_max = max(0.35, data["rate"].max() * 1.15)

    fig = go.Figure()
    fig.add_shape(type="rect", x0=BUSY, x1=1, y0=limit, y1=y_max,
                  fillcolor="#fdeeee", line_width=0, layer="below")
    fig.add_hline(y=limit, line_dash="dash", line_color="#8a8a8a", line_width=1, layer="below")
    fig.add_vline(x=BUSY, line_dash="dash", line_color="#8a8a8a", line_width=1, layer="below")
    fig.add_annotation(x=1, y=y_max, xanchor="right", yanchor="top", showarrow=False,
                       text="Busy and often wasted", font=dict(size=12, color=RED))
    fig.add_annotation(x=0, y=limit, xanchor="left", yanchor="bottom", showarrow=False,
                       text=f"{THRESHOLD}× regular ({limit:.1%})",
                       font=dict(size=11, color=GREY_TEXT))
    fig.add_annotation(x=BUSY, y=0, xanchor="left", yanchor="bottom", xshift=4, showarrow=False,
                       text=f"{BUSY:.0%} booked", font=dict(size=11, color=GREY_TEXT))

    groups = [(small, f"Too few bookings (n < {MIN_N})", "white", GREY),
              (normal, "Other slots", BLUE, "white"),
              (flagged, "Busy and often wasted", RED, "white")]
    for mask, name, fill, edge in groups:
        part = data[mask]
        fig.add_trace(go.Scatter(
            x=part["booking_rate"], y=part["rate"], mode="markers", name=name,
            marker=dict(size=10, color=fill, opacity=0.85,
                        line=dict(color=edge, width=1.5 if fill == "white" else 1)),
            customdata=part[["label", "no_shows", "n"]].values,
            hovertemplate="<b>%{customdata[0]}</b><br>No-show rate: %{y:.1%}<br>"
                          "%{customdata[1]} no-shows of %{customdata[2]} bookings<br>"
                          "Rooms booked: %{x:.0%}<extra></extra>"))

    for _, row in data[flagged].nlargest(3, "rate").iterrows():
        fig.add_annotation(x=row["booking_rate"], y=row["rate"], text=row["label"],
                           showarrow=False, xanchor="left", xshift=8,
                           font=dict(size=11, color=TEXT))

    fig.update_layout(
        height=420, margin=dict(l=10, r=20, t=10, b=10),
        paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family=FONT, color=TEXT),
        xaxis=dict(title=dict(text="Rooms booked (share of open room-hours)",
                              font=dict(size=12, color=GREY_TEXT)),
                   tickformat=".0%", range=[-0.03, 1.02], gridcolor="#ececec", zeroline=False,
                   tickfont=dict(color=GREY_TEXT)),
        yaxis=dict(title=dict(text="No-show rate", font=dict(size=12, color=GREY_TEXT)),
                   tickformat=".0%", range=[-0.01, y_max], gridcolor="#ececec", zeroline=False,
                   tickfont=dict(color=GREY_TEXT)),
        legend=dict(orientation="h", x=0, y=-0.15, font=dict(size=12, color=GREY_TEXT)),
        hoverlabel=dict(bgcolor="white", bordercolor="#dddddd", font=dict(family=FONT)))
    return fig, f"{int(flagged.sum())} slots flagged"


# ---------------------------------------------------------------- 4. LAYOUT AND CALLBACK
def kelly_layout():
    """Kelly's view as one block (no period dropdown: it uses the team's shared one)."""
    return html.Div(id="kelly-view", style={"fontFamily": FONT, "color": TEXT}, children=[
        html.H3("How many booked rooms go unused?",
                style={"margin": "0 0 16px", "fontSize": "22px", "fontWeight": 700}),
        html.Div(style={"display": "flex", "gap": "20px", "flexWrap": "wrap"}, children=[
            html.Div(style={**CARD, "flex": "1 1 280px"}, children=[
                html.H3("No-show share", style=CARD_TITLE),
                html.P(id="kelly-donut-note", style=CARD_NOTE),
                dcc.Graph(id="kelly-donut", config={"displayModeBar": False}),
            ]),
            html.Div(style={**CARD, "flex": "3 1 520px"}, children=[
                html.H3("Which slots are busy and often wasted?", style=CARD_TITLE),
                html.P(id="kelly-scatter-note", style=CARD_NOTE),
                dcc.Graph(id="kelly-scatter", config={"displayModeBar": False}),
            ]),
        ]),
        html.P("Synthetic data · no-show rate excludes cancelled bookings and renewals · "
               "slot = weekday × hour the booking starts · rooms booked uses the same "
               "definition as the booking-rate heatmap",
               style={"color": GREY_TEXT, "fontSize": "12px", "marginTop": "8px"}),
    ])


def register_kelly_callbacks(app, period_id="period", db_path=DEFAULT_DB):
    """Connect Kelly's view to the shared period dropdown."""
    slots = load(db_path)

    @app.callback(
        Output("kelly-donut", "figure"), Output("kelly-donut-note", "children"),
        Output("kelly-scatter", "figure"), Output("kelly-scatter-note", "children"),
        Input(period_id, "value"),
    )
    def update_kelly_view(period):
        period = period or "all"
        donut, donut_note = make_donut(slots, period)
        scatter, scatter_note = make_scatter(slots, period)
        return donut, donut_note, scatter, f"Each dot is a weekday × 1-hour slot · {scatter_note}"

    return update_kelly_view


# ---------------------------------------------------------------- 5. RUN ON ITS OWN FOR TESTING
if __name__ == "__main__":
    from dash import Dash

    app = Dash(__name__)
    app.title = "Team 05 - Kelly - No-show overview"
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
