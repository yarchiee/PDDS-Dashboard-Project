import sqlite3
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output

DB_PATH = Path(__file__).resolve().parent / "kelly_rooms.db"

con = sqlite3.connect(DB_PATH)
bookings = pd.read_sql("""
    SELECT strftime('%w', b.date) AS weekday, b.start_time, c.period_type, b.status
    FROM Booking b JOIN AcademicCalendar c ON b.date = c.date""", con)
days = pd.read_sql("""
    SELECT period_type, strftime('%w', date) AS weekday, COUNT(*) AS days
    FROM AcademicCalendar GROUP BY period_type, weekday""", con)
n_rooms = pd.read_sql("SELECT COUNT(*) AS n FROM Room", con)["n"][0]
con.close()

bookings["no_show"] = bookings["status"] == "no_show"
bookings["counted"] = bookings["status"] != "cancelled"

totals = bookings.groupby("period_type").agg(
    n=("counted", "sum"), no_shows=("no_show", "sum"))
totals["rate"] = totals["no_shows"] / totals["n"]

df = bookings.groupby(["period_type", "weekday", "start_time"], as_index=False).agg(
    booked=("status", "size"), n=("counted", "sum"), no_shows=("no_show", "sum"))
df = df.merge(days, on=["period_type", "weekday"])
df["rate"] = df["no_shows"] / df["n"]
df["booking_rate"] = df["booked"] / (n_rooms * df["days"])

THRESHOLD = 1.5
MIN_N = 30
BUSY = 0.6

PERIODS = ["regular", "midterm", "final", "winter_break", "summer_break"]
PERIOD_NAMES = {"regular": "Regular weeks", "midterm": "Midterm period",
                "final": "Final exam period", "winter_break": "Winter break",
                "summer_break": "Summer break"}
DAY_SHORT = {"1": "Mon", "2": "Tue", "3": "Wed", "4": "Thu",
             "5": "Fri", "6": "Sat", "0": "Sun"}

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


def make_donut(period):
    t = totals.loc[period]
    base = totals.loc["regular", "rate"]
    shows = int(t["n"] - t["no_shows"])
    no_shows = int(t["no_shows"])

    fig = go.Figure(go.Pie(
        labels=["Showed up", "No-show"], values=[shows, no_shows],
        hole=0.68, sort=False, direction="clockwise", rotation=0,
        marker=dict(colors=[SHOW, RED], line=dict(color="white", width=2)),
        textinfo="none",
        hovertemplate="%{label}: %{value:,} bookings (%{percent})<extra></extra>"))

    if period == "regular":
        compare = "baseline"
    else:
        compare = f"{t['rate'] / base:.1f}× regular ({base:.1%})"
    fig.add_annotation(text=f"<b>{t['rate']:.1%}</b>", x=0.5, y=0.56, showarrow=False,
                       font=dict(size=34, color=TEXT))
    fig.add_annotation(text="no-shows", x=0.5, y=0.43, showarrow=False,
                       font=dict(size=13, color=GREY_TEXT))
    fig.add_annotation(text=compare, x=0.5, y=0.33, showarrow=False,
                       font=dict(size=12, color=RED if t["rate"] >= THRESHOLD * base else GREY_TEXT))

    fig.update_layout(
        height=360, margin=dict(l=10, r=10, t=20, b=50),
        paper_bgcolor="white", font=dict(family=FONT, color=TEXT),
        legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.08,
                    font=dict(size=12, color=GREY_TEXT)),
        hoverlabel=dict(bgcolor="white", bordercolor="#dddddd", font=dict(family=FONT)))
    return fig, f"{no_shows:,} of {int(t['n']):,} bookings"


def make_scatter(period):
    data = df[df["period_type"] == period].copy()
    base = totals.loc["regular", "rate"]
    limit = THRESHOLD * base
    data["label"] = data["weekday"].map(DAY_SHORT) + " " + data["start_time"]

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

    groups = [(small, "Too few bookings (n < 30)", "white", GREY),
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
        xaxis=dict(title=dict(text="Rooms booked", font=dict(size=12, color=GREY_TEXT)),
                   tickformat=".0%", range=[-0.03, 1.02], gridcolor="#ececec", zeroline=False,
                   tickfont=dict(color=GREY_TEXT)),
        yaxis=dict(title=dict(text="No-show rate", font=dict(size=12, color=GREY_TEXT)),
                   tickformat=".0%", range=[-0.01, y_max], gridcolor="#ececec", zeroline=False,
                   tickfont=dict(color=GREY_TEXT)),
        legend=dict(orientation="h", x=0, y=-0.15, font=dict(size=12, color=GREY_TEXT)),
        hoverlabel=dict(bgcolor="white", bordercolor="#dddddd", font=dict(family=FONT)))
    return fig, f"{int(flagged.sum())} slots flagged"


app = Dash(__name__)
app.title = "Team 05 – No-show overview"
app.index_string = app.index_string.replace(
    "</head>", "<style>body{margin:0;background:#f5f5f3}</style></head>")

app.layout = html.Div(style={"fontFamily": FONT, "color": TEXT, "padding": "32px 16px"}, children=[
    html.Div(style={"maxWidth": "1100px", "margin": "0 auto"}, children=[
        html.Div(style={"display": "flex", "justifyContent": "space-between",
                        "alignItems": "flex-end", "flexWrap": "wrap", "gap": "16px",
                        "marginBottom": "20px"}, children=[
            html.H2("How many booked rooms go unused?",
                    style={"margin": "0", "fontSize": "26px"}),
            html.Div([
                html.Label("Period", htmlFor="period-dropdown",
                           style={"display": "block", "fontWeight": 600, "fontSize": "13px",
                                  "color": GREY_TEXT, "marginBottom": "6px"}),
                dcc.Dropdown(id="period-dropdown", clearable=False, searchable=False,
                             options=[{"label": PERIOD_NAMES[p], "value": p} for p in PERIODS],
                             value="final", style={"width": "220px"}),
            ]),
        ]),
        html.Div(style={"display": "flex", "gap": "20px", "flexWrap": "wrap"}, children=[
            html.Div(style={**CARD, "flex": "1 1 280px"}, children=[
                html.H3("No-show share", style=CARD_TITLE),
                html.P(id="donut-note", style=CARD_NOTE),
                dcc.Graph(id="donut", config={"displayModeBar": False}),
            ]),
            html.Div(style={**CARD, "flex": "3 1 520px"}, children=[
                html.H3("Which slots are busy and often wasted?", style=CARD_TITLE),
                html.P(id="scatter-note", style=CARD_NOTE),
                dcc.Graph(id="scatter", config={"displayModeBar": False}),
            ]),
        ]),
    ]),
])


@app.callback(
    Output("donut", "figure"), Output("donut-note", "children"),
    Output("scatter", "figure"), Output("scatter-note", "children"),
    Input("period-dropdown", "value"),
)
def update(period):
    donut, donut_note = make_donut(period)
    scatter, scatter_note = make_scatter(period)
    note = f"Each dot is a weekday × 1-hour slot · {scatter_note}"
    return donut, donut_note, scatter, note


if __name__ == "__main__":
    app.run(debug=False, port=8051)
