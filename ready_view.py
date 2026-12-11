"""
Team 05 dashboard - Ready's view: weekly booking cap per person

Question : If each person could join at most N bookings a week, how many bookings would go over
           the cap, and how many people would that affect?
Metric   : for every person and ISO week (Mon-Sun), count the completed bookings they are registered
           in (any of the 3 co-users). A booking is "over the cap" if, for at least one member,
           it is their (N+1)th or later booking that week (in time order).
           - per person, not per group (the system identifies card numbers, not groups)
           - completed bookings only (no-shows and cancellations are Kelly's view)
           - all time slots; the period filter switches between exam periods, regular weeks and breaks
Chart    : "Rule 3" card of the team dashboard: one large number (share of bookings freed up = over the
           cap), a slider for N, and a bar chart of people by the number of bookings in their busiest week.
           Bars over the cap are amber (team colour for "where a rule applies"); a bracket labels them
           with the number of people affected (amber bars add up to that number).
Colours  : NTHU purple #6D2077 = booking data / headline number · amber #E39B2B = where a rule applies ·
           grey #D3D1C7 = other
Data     : team05_real.db (REAL de-identified library data, 2025-08-01 to 2026-07-31; keep it out of
           the public repo). Also runs on the synthetic data/team05.db, so app.py works without real data.

---------------------------------------------------------------------------------------------
整合說明（給負責總 dashboard 的組員）
---------------------------------------------------------------------------------------------
    from ready_view import ready_layout, register_ready_callbacks      # 1. 匯入

    app.layout = html.Div([
        dcc.Dropdown(id="period", value="exam", options=[...]),        # 全組共用的期間選單
        ...,
        ready_layout(),                                                 # 2. 放進版面
        ...,
    ])
    register_ready_callbacks(app, period_id="period", db_path="team05_real.db")   # 3. 接上 callback

參數說明
* period_id ：全組共用期間選單的 id。選單的值可以是：
              "exam"（期中考 + 期末考，建議當預設值）、"all"，
              或 academic_calendar 的 period_type（regular、midterm、final、winter_break、summer_break），
              也可以是這些值組成的 list（多選）。
* db_path   ：team05_real.db 的路徑（預設是跟這個檔案放在同一個資料夾）。
* 這個 view 的所有元件 id 都以 "ready-" 開頭，不會跟其他人的元件撞名。
* 真實資料：team05_real.db 不能上傳到公開的 GitHub repo。

單獨測試：python ready_view.py   -> http://127.0.0.1:8050（會附一個臨時的期間選單）
驗證數字：python check_ready_view.py（用獨立的 SQL 算預期值）
需要套件：pip install dash plotly pandas

Acknowledgement: drafted with help from Claude (AI); I have run, checked and can modify the code.
"""

import sqlite3
from functools import lru_cache
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from dash import dcc, html, Input, Output

DEFAULT_DB = Path(__file__).parent / "team05_real.db"
PURPLE, AMBER, AMBER_INK, GREY, INK, MUTED = "#6D2077", "#E39B2B", "#8A5300", "#D3D1C7", "#1a1a1a", "#666666"
MAX_BIN = 10                                            # 10 or more bookings a week shown as one bar
MAX_CAP = MAX_BIN - 1                                   # so the "10+" bar is always over the cap
DEFAULT_CAP = 4
EXAM = ["midterm", "final"]

# ---------------------------------------------------------------------------
# 1. Data: one row per (person, completed booking)
# ---------------------------------------------------------------------------
SQL = """
SELECT m.user_id, b.booking_id, b.date, b.start_time, c.period_type
FROM booking_member m
JOIN booking b           ON b.booking_id = m.booking_id
JOIN booking_status s    ON s.status_code = b.status_code
JOIN academic_calendar c ON c.date = b.date
WHERE s.outcome = 'completed'
"""
# Same query for the synthetic team05.db (Kelly's schema); renewal rows extend a booking, so they are skipped
SQL_SYNTHETIC = """
SELECT m.user_id, b.booking_id, b.date, b.start_time, c.period_type
FROM BookingMember m
JOIN Booking b          ON b.booking_id = m.booking_id
JOIN AcademicCalendar c ON c.date = b.date
WHERE b.status = 'completed' AND b.renewed_from IS NULL
"""


def load_participation(db_path=DEFAULT_DB):
    """Works with the real library database (team05_real.db) and the synthetic team05.db."""
    with sqlite3.connect(db_path) as con:
        real = con.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'booking_status'").fetchone()
        df = pd.read_sql(SQL if real else SQL_SYNTHETIC, con)
    df["week"] = pd.to_datetime(df["date"]).dt.strftime("%G-W%V")      # ISO week, Monday to Sunday
    return df


def periods_of(value):
    """Shared dropdown value -> list of period_type values (None = all)."""
    if value in (None, "all", []):
        return None
    values = value if isinstance(value, list) else [value]
    out = []
    for v in values:
        out += EXAM if v == "exam" else [v]
    return out


def rank_in_week(data):
    """For each person and week: 1 for their first booking (by time), 2 for the second, ..."""
    data = data.sort_values(["date", "start_time", "booking_id"])
    return data.assign(nth=data.groupby(["user_id", "week"]).cumcount() + 1)


def weekly_cap_summary(data, cap):
    """Share of bookings over the cap, people affected, and bookings per person-week."""
    ranked = rank_in_week(data)
    over = ranked[ranked["nth"] > cap]
    n_bookings, n_people = ranked["booking_id"].nunique(), ranked["user_id"].nunique()
    busiest = ranked.groupby(["user_id", "week"]).size().groupby(level="user_id").max()
    dist = busiest.clip(upper=MAX_BIN).value_counts().reindex(range(1, MAX_BIN + 1), fill_value=0)
    return {
        "bookings": n_bookings,
        "people": n_people,
        "over_bookings": over["booking_id"].nunique(),
        "over_share": over["booking_id"].nunique() / n_bookings * 100 if n_bookings else 0,
        "affected": over["user_id"].nunique(),
        "affected_share": over["user_id"].nunique() / n_people * 100 if n_people else 0,
        "dist": dist,
    }


# ---------------------------------------------------------------------------
# 2. Chart
# ---------------------------------------------------------------------------
def build_figure(dist, cap):
    """People by bookings in their busiest week; a bracket over the bars above the cap."""
    x = list(dist.index)
    labels = [str(i) if i < MAX_BIN else f"{MAX_BIN}+" for i in x]
    fig = go.Figure(go.Bar(
        x=x, y=dist.values, customdata=labels,
        marker=dict(color=[AMBER if i > cap else GREY for i in x], cornerradius=3),
        hovertemplate="%{customdata} bookings in their busiest week<br>%{y:,} people<extra></extra>",
    ))
    affected = int(dist[dist.index > cap].sum())
    step = dist.max() * 0.025
    y = max(dist[dist.index > cap].max(), 1) + dist.max() * 0.07
    left, right = cap + 0.6, MAX_BIN + 0.4
    for x0, y0, x1, y1 in [(left, y, right, y), (left, y, left, y - step), (right, y, right, y - step)]:
        fig.add_shape(type="line", x0=x0, y0=y0, x1=x1, y1=y1, line=dict(color=AMBER_INK, width=1.3))
    fig.add_annotation(x=(left + right) / 2, y=y, text=f"<b>{affected:,} people</b>", showarrow=False,
                       yshift=11, font=dict(color=AMBER_INK, size=12))
    fig.update_layout(
        xaxis=dict(title="Bookings in their busiest week", tickvals=x, ticktext=labels, showgrid=False),
        yaxis=dict(title="People", gridcolor="#eeeeee", rangemode="tozero", tickformat=","),
        plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", height=250, bargap=0.3,
        margin=dict(l=55, r=10, t=24, b=45), showlegend=False,
        font=dict(family="Inter, Helvetica, Arial, sans-serif", color=MUTED, size=11),
    )
    return fig


# ---------------------------------------------------------------------------
# 3. Layout and callbacks (what the team dashboard imports)
# ---------------------------------------------------------------------------
CARD = {"background": "#ffffff", "border": "1px solid #e7e5df", "borderRadius": "14px", "padding": "18px 20px",
        "fontFamily": "Inter, Helvetica, Arial, sans-serif", "color": INK}
TAG = {"fontSize": "11px", "letterSpacing": ".1em", "textTransform": "uppercase", "color": PURPLE,
       "fontWeight": 600, "margin": "0 0 4px"}
TITLE = {"fontSize": "18px", "fontWeight": 600, "margin": "0 0 10px"}
BIG = {"fontSize": "40px", "fontWeight": 600, "color": PURPLE, "lineHeight": 1}
MUTED_TEXT = {"fontSize": "14px", "color": MUTED}
FOOT = {"fontSize": "11.5px", "color": MUTED, "margin": "8px 0 0"}


def ready_layout():
    """Ready's view as one card (no period dropdown: it uses the team's shared one)."""
    return html.Section(id="ready-view", style=CARD, children=[
        html.P("Rule 3 · Weekly cap (new)", style=TAG),
        html.H2("How much would a weekly cap free up?", style=TITLE),
        html.Div(style={"display": "flex", "alignItems": "baseline", "gap": "10px", "margin": "0 0 8px"}, children=[
            html.Span(id="ready-freed", style=BIG),
            html.Span("of bookings would be freed up", style=MUTED_TEXT),
        ]),
        html.Div(style={"display": "flex", "alignItems": "center", "gap": "10px"}, children=[
            html.Span("Weekly cap", style={"fontSize": "13px", "color": MUTED}),
            html.Div(style={"flex": "1"}, children=[
                dcc.Slider(id="ready-cap", min=1, max=MAX_CAP, step=1, value=DEFAULT_CAP,
                           marks={i: str(i) for i in range(1, MAX_CAP + 1)})]),
        ]),
        dcc.Graph(id="ready-chart", config={"displayModeBar": False}),
        html.P("People by bookings in their busiest week (Mon–Sun) · amber = over the cap · completed bookings "
               "only · freed-up share is an upper bound", style=FOOT),
    ])


def register_ready_callbacks(app, period_id="period", db_path=DEFAULT_DB):
    """Connect Ready's view to the shared period dropdown and its own slider."""
    df = load_participation(db_path)

    @lru_cache(maxsize=64)
    def summary_for(period_key, cap):
        periods = periods_of(list(period_key) if isinstance(period_key, tuple) else period_key)
        data = df if periods is None else df[df["period_type"].isin(periods)]
        return weekly_cap_summary(data, cap)

    @app.callback(
        [Output("ready-freed", "children"), Output("ready-chart", "figure")],
        [Input(period_id, "value"), Input("ready-cap", "value")],
    )
    def update_ready_view(period, cap):
        key = tuple(period) if isinstance(period, list) else period
        s = summary_for(key, cap)
        return f"{s['over_share']:.0f}%", build_figure(s["dist"], cap)

    return update_ready_view


# ---------------------------------------------------------------------------
# 4. Run on its own for testing
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from dash import Dash

    options = {"exam": "Exam periods (midterm + final)", "all": "All periods", "regular": "Regular weeks",
               "midterm": "Midterm period", "final": "Final exam period",
               "winter_break": "Winter break", "summer_break": "Summer break"}
    app = Dash(__name__)
    app.title = "Team 05 - Ready - Weekly booking cap"
    app.layout = html.Div(style={"fontFamily": "Inter, Helvetica, Arial, sans-serif", "background": "#f4f3ef",
                                 "padding": "20px 28px", "minHeight": "100vh"}, children=[
        html.Label("Time period (stands in for the team's shared filter)"),
        dcc.Dropdown(id="period", value="exam", clearable=False,
                     style={"width": "300px", "marginBottom": "12px"},
                     options=[{"label": v, "value": k} for k, v in options.items()]),
        html.Div(ready_layout(), style={"maxWidth": "680px"}),
    ])
    register_ready_callbacks(app, period_id="period")
    app.run(debug=False)
