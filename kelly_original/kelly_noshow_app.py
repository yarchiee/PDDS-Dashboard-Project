"""
Team 05 – Kelly: No-show rate for one weekday × time slot, compared across periods.

Question: During exam periods, are no-shows in the busiest time slots clearly
higher than in regular weeks? If so, is the current suspension rule
(3 no-shows within 30 days -> 30-day suspension) strong enough during exams?

Data: kelly_rooms.db (synthetic, Aug 2025 – Jul 2026), made by generate_kelly_data.py.
Run:  python3 kelly_noshow_app.py   then open http://127.0.0.1:8050
"""
import sqlite3
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output

# ---------------------------------------------------------------- 1. DATA
DB_PATH = Path(__file__).resolve().parent / "kelly_rooms.db"
if not DB_PATH.is_file():
    raise FileNotFoundError("Run generate_kelly_data.py first to create kelly_rooms.db")

with sqlite3.connect(DB_PATH) as con:
    bookings = pd.read_sql("""
        SELECT strftime('%w', b.date) AS weekday, b.start_time, c.period_type, b.status
        FROM Booking b JOIN AcademicCalendar c ON b.date = c.date""", con)
    days = pd.read_sql("""
        SELECT period_type, strftime('%w', date) AS weekday, COUNT(*) AS days
        FROM AcademicCalendar GROUP BY period_type, weekday""", con)
    n_rooms = pd.read_sql("SELECT COUNT(*) AS n FROM Room", con)["n"][0]

# One row per period × weekday × time slot (weekday: '0' = Sunday … '6' = Saturday).
#   booking_rate = all bookings ÷ (rooms × days)   -> how busy the slot is
#   n            = completed + no-show bookings    -> cancelled in advance = room returned
#   rate         = no-shows ÷ n                    -> the no-show rate
summary = (bookings
           .assign(no_show=bookings["status"].eq("no_show"),
                   counted=bookings["status"].ne("cancelled"))
           .groupby(["period_type", "weekday", "start_time"], as_index=False)
           .agg(booked=("status", "size"), n=("counted", "sum"), no_shows=("no_show", "sum"))
           .merge(days, on=["period_type", "weekday"]))
summary["rate"] = summary["no_shows"] / summary["n"]
summary["booking_rate"] = summary["booked"] / (n_rooms * summary["days"])

THRESHOLD = 1.5      # provisional: exam rate >= 1.5 × regular rate is a concern
MIN_N = 30           # provisional: fewer bookings than this is too small to judge
BUSY = 0.6           # provisional: a slot counts as busy when >= 60% of rooms are booked

PERIODS = ["regular", "midterm", "final", "winter_break", "summer_break"]
PERIOD_LABELS = {"regular": "Regular weeks", "midterm": "Midterm period",
                 "final": "Final exam period", "winter_break": "Winter break",
                 "summer_break": "Summer break"}
SLOTS = sorted(summary["start_time"].unique())
WEEKDAY_LABELS = {"1": "Monday", "2": "Tuesday", "3": "Wednesday", "4": "Thursday",
                  "5": "Friday", "6": "Saturday", "0": "Sunday"}   # Mon first, like the heatmap

# ---------------------------------------------------------------- 2. STYLE
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
TEXT, MUTED, GRID, PAGE = "#191919", "#666666", "#ececec", "#f5f5f3"
BLUE, RED, GREY = "#257de0", "#dc3c3d", "#9c9c9c"     # dot colours
ZONE = "#fdeeee"                                      # threshold zone
STEM = "#e3e3e3"
CARD = {"background": "white", "borderRadius": "12px", "padding": "20px 24px",
        "boxShadow": "0 1px 3px rgba(0,0,0,.06), 0 1px 2px rgba(0,0,0,.04)"}


def slot_label(start: str) -> str:
    h = int(start[:2])
    return f"{h:02d}:00–{h + 1:02d}:00"


def slot_data(weekday: str, slot: str) -> pd.DataFrame:
    """All periods for one weekday × time slot, in a fixed order."""
    rows = summary[(summary["weekday"] == weekday) & (summary["start_time"] == slot)]
    rows = rows.set_index("period_type")
    return rows.reindex(PERIODS)


def dot_colour(p: str, row: pd.Series, limit: float) -> str:
    if row["n"] < MIN_N:
        return GREY
    if p != "regular" and row["rate"] >= limit and row["booking_rate"] >= BUSY:
        return RED
    return BLUE


def build_figure(weekday: str, slot: str, period: str) -> go.Figure:
    data = slot_data(weekday, slot)
    when = f"{WEEKDAY_LABELS[weekday]} {slot_label(slot)}"
    base = data.loc["regular", "rate"]
    limit = THRESHOLD * base
    x_max = max(0.35, data["rate"].max() * 1.25)

    fig = go.Figure()
    # Threshold zone (no-show rate at least 1.5 × regular) and regular-week baseline.
    fig.add_vrect(x0=limit, x1=x_max, fillcolor=ZONE, line_width=0, layer="below")
    fig.add_vline(x=base, line_dash="dash", line_color="#8a8a8a", line_width=1.5, layer="below")
    fig.add_annotation(x=limit, y=1, yref="paper", xanchor="left", yanchor="bottom",
                       text=f"≥ {THRESHOLD}× regular ({limit:.1%})", showarrow=False,
                       xshift=4, font=dict(size=12, color=MUTED))
    fig.add_annotation(x=base, y=1, yref="paper", xanchor="right", yanchor="bottom",
                       text=f"Regular {base:.1%}", showarrow=False,
                       xshift=-4, font=dict(size=12, color=MUTED))

    for p in PERIODS:
        row = data.loc[p]
        selected = p == period
        colour = dot_colour(p, row, limit)
        y = PERIOD_LABELS[p]
        # Stem from 0 to the dot (lollipop).
        fig.add_trace(go.Scatter(x=[0, row["rate"]], y=[y, y], mode="lines",
                                 line=dict(color=STEM, width=2), hoverinfo="skip",
                                 showlegend=False))
        if selected:   # soft halo behind the selected dot
            fig.add_trace(go.Scatter(x=[row["rate"]], y=[y], mode="markers", hoverinfo="skip",
                                     showlegend=False,
                                     marker=dict(size=36, color=colour, opacity=0.16)))
        rate_txt = f"<b>{row['rate']:.1%}</b>" if selected else f"{row['rate']:.1%}"
        fig.add_trace(go.Scatter(
            x=[row["rate"]], y=[y], mode="markers+text", showlegend=False,
            marker=dict(size=18 if selected else 12, color=colour,
                        opacity=1 if selected else 0.55,
                        line=dict(color="white", width=2)),
            text=[f"    {rate_txt}  <span style='color:{MUTED}'>n={int(row['n'])}</span>"],
            textposition="middle right",
            textfont=dict(size=15 if selected else 13, color=TEXT if selected else MUTED),
            customdata=[[int(row["no_shows"]), int(row["n"]), row["booking_rate"]]],
            hovertemplate=f"<b>{PERIOD_LABELS[p]}</b> · {when}<br>"
                          "No-show rate: %{x:.1%}<br>%{customdata[0]} no-shows of "
                          "%{customdata[1]} bookings<br>Rooms booked: %{customdata[2]:.0%}"
                          "<extra></extra>"))

    fig.update_layout(
        height=440, margin=dict(l=10, r=30, t=36, b=50),
        paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family=FONT, color=TEXT),
        xaxis=dict(title=dict(text=f"No-show rate · {when}",
                              font=dict(size=12, color=MUTED)),
                   tickformat=".0%", range=[0, x_max], showgrid=True, gridcolor=GRID,
                   zeroline=False, showline=False, ticks="", tickfont=dict(color=MUTED)),
        yaxis=dict(categoryorder="array", categoryarray=[PERIOD_LABELS[p] for p in reversed(PERIODS)],
                   tickfont=dict(size=14, color=TEXT), ticksuffix="   ", showgrid=False,
                   automargin=True),
        hoverlabel=dict(bgcolor="white", bordercolor="#dddddd", font=dict(family=FONT, color=TEXT)))
    return fig


# ---------------------------------------------------------------- 3. LAYOUT
app = Dash(__name__)
app.title = "Team 05 – No-shows by period"
app.index_string = app.index_string.replace(
    "</head>", f"<style>body{{margin:0;background:{PAGE}}}</style></head>")

label_style = {"fontWeight": 600, "fontSize": "13px", "color": MUTED, "marginBottom": "6px",
               "display": "block"}
app.layout = html.Div(style={"fontFamily": FONT, "color": TEXT, "padding": "32px 16px"}, children=[
    html.Div(style={"maxWidth": "960px", "margin": "0 auto"}, children=[
        html.H2("Are rooms wasted in busy exam-period slots?",
                style={"margin": "0 0 20px", "fontSize": "26px", "fontWeight": 700}),
        html.Div(style=CARD, children=[
            html.Div(style={"display": "flex", "gap": "20px", "flexWrap": "wrap",
                            "marginBottom": "8px"}, children=[
                html.Div([html.Label("Day", htmlFor="weekday-dropdown", style=label_style),
                          dcc.Dropdown(id="weekday-dropdown", clearable=False, searchable=False,
                                       style={"width": "170px"},
                                       options=[{"label": v, "value": k}
                                                for k, v in WEEKDAY_LABELS.items()],
                                       value="3")]),
                html.Div([html.Label("Time slot", htmlFor="slot-dropdown", style=label_style),
                          dcc.Dropdown(id="slot-dropdown", clearable=False, searchable=False,
                                       style={"width": "200px"},
                                       options=[{"label": slot_label(s), "value": s} for s in SLOTS],
                                       value="14:00")]),
                html.Div([html.Label("Period", htmlFor="period-dropdown", style=label_style),
                          dcc.Dropdown(id="period-dropdown", clearable=False, searchable=False,
                                       style={"width": "220px"},
                                       options=[{"label": PERIOD_LABELS[p], "value": p} for p in PERIODS],
                                       value="final")]),
            ]),
            dcc.Graph(id="noshow-chart", config={"displayModeBar": False}),
        ]),
    ]),
])


# ---------------------------------------------------------------- 4. CALLBACK
@app.callback(
    Output("noshow-chart", "figure"),
    Input("weekday-dropdown", "value"),
    Input("slot-dropdown", "value"),
    Input("period-dropdown", "value"),
)
def update(weekday, slot, period):
    return build_figure(weekday, slot, period)


if __name__ == "__main__":
    app.run(debug=False, port=8050)
