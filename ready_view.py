"""
Team 05 dashboard - Ready's view: minimum group size for 6- and 8-person rooms

Question : In the busiest slots, how many bookings would a minimum group size block?
Metric   : registered members per completed booking (renewals excluded)
Chart    : bar chart of registered members per booking, one per room type, with a slider for a
           proposed minimum (bookings below it in NTHU purple, median outlined), a large
           "would be blocked" percentage and a one-sentence takeaway
Filter   : academic period - uses the team's shared period dropdown
Data     : team05.db (SYNTHETIC until the library data arrives)

---------------------------------------------------------------------------------------------
整合說明（給負責總 dashboard 的組員）
---------------------------------------------------------------------------------------------
只要三步就能把 Ready 的圖加進總 dashboard：

    from ready_view import ready_layout, register_ready_callbacks      # 1. 匯入

    app.layout = html.Div([
        dcc.Dropdown(id="period", value="all", options=[...]),         # 全組共用的期間選單
        ...,
        ready_layout(),                                                 # 2. 放進版面
        ...,
    ])
    register_ready_callbacks(app, period_id="period", db_path="team05.db")   # 3. 接上 callback

參數說明
* period_id ：全組共用期間選單的 id。如果不是 "period"，改這裡就好。
              選單的值必須是 "all"，或 AcademicCalendar 裡的 period_type
              （regular、midterm、final、winter_break、summer_break）。
* db_path   ：team05.db 的路徑（預設是跟這個檔案放在同一個資料夾）。
* busiest_slots_fn（選填）：尖峰時段的判斷函式。目前用的是暫時版本（default_busiest_slots），
              整合時請換成 Ivy 熱力圖的定義，四張圖才會用同一批尖峰時段。
              函式要接收一個含 weekday、hour、date、status 欄位的 DataFrame，
              回傳落在尖峰時段的那些列。
* 這個 view 的所有元件 id 都以 "ready-" 開頭，不會跟其他人的元件撞名。
* 這個 view 沒有自己的期間選單，不用另外處理。

單獨測試：python ready_view.py   -> http://127.0.0.1:8050（會附一個臨時的期間選單）
需要套件：pip install dash plotly pandas

Acknowledgement: drafted with help from Claude (AI); I have run, checked and can modify the code.
"""

import sqlite3
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from dash import dcc, html, Input, Output

DEFAULT_DB = Path(__file__).parent / "team05.db"

PURPLE, GREY, INK = "#6D2077", "#c9c7bf", "#191919"   # NTHU purple (PANTONE 259 C)
ROOM_TYPES = [(6, 4), (8, 5)]                           # (capacity, default minimum on the slider)

# ---------------------------------------------------------------------------
# 1. Data
# ---------------------------------------------------------------------------
SQL = """
SELECT b.booking_id, b.date, b.start_time, b.status, b.renewed_from,
       r.capacity, c.period_type,
       COUNT(m.user_id) AS registered_members
FROM Booking b
JOIN Room r             ON r.room_id = b.room_id
JOIN AcademicCalendar c ON c.date = b.date
JOIN BookingMember m    ON m.booking_id = b.booking_id
GROUP BY b.booking_id
"""


def load_bookings(db_path=DEFAULT_DB):
    """One row per booking: registered members, room capacity, period, weekday and hour."""
    with sqlite3.connect(db_path) as con:
        df = pd.read_sql(SQL, con)
        n_rooms = con.execute("SELECT COUNT(*) FROM Room").fetchone()[0]
    df["weekday"] = pd.to_datetime(df["date"]).dt.day_name().str[:3]
    df["hour"] = df["start_time"].str[:2].astype(int)
    df.attrs["n_rooms"] = n_rooms
    return df


def default_busiest_slots(data, top_share=0.25):
    """PLACEHOLDER - replace with Ivy's definition (reserved room-hours / available room-hours).
    Weekday x hour slots in the top 25% by number of non-cancelled bookings per room-day."""
    valid = data[data["status"] != "cancelled"]
    n_days = data.groupby("weekday")["date"].nunique()
    rate = valid.groupby(["weekday", "hour"]).size().rename("n").reset_index()
    rate["rate"] = rate["n"] / (rate["weekday"].map(n_days) * data.attrs.get("n_rooms", 14))
    top = rate[rate["rate"] >= rate["rate"].quantile(1 - top_share)]
    return data.merge(top[["weekday", "hour"]], on=["weekday", "hour"])


def subset(df, period, busiest_slots_fn=default_busiest_slots):
    """Completed, non-renewal bookings in the busiest slots of the selected period."""
    data = df if period == "all" else df[df["period_type"] == period]
    data = busiest_slots_fn(data)
    return data[(data["status"] == "completed") & data["renewed_from"].isna()]


def summary(data, capacity, minimum):
    """Share of bookings by group size (%), median size, % below the minimum and n."""
    sizes = data.loc[data["capacity"] == capacity, "registered_members"]
    share = sizes.value_counts(normalize=True).reindex(range(3, capacity + 1), fill_value=0) * 100
    return share, sizes.median(), (sizes < minimum).mean() * 100, len(sizes)


def describe(capacity, minimum, blocked):
    """One-sentence takeaway that updates with the slider and period."""
    if minimum <= 3:
        return f"The current rule (at least 3 people) blocks no bookings in {capacity}-person rooms."
    sizes = "3" if minimum == 4 else f"3–{minimum - 1}"
    return (f"If {capacity}-person rooms require at least {minimum} people, about {blocked:.0f} of every "
            f"100 bookings in the busiest slots would be blocked (groups of {sizes} people).")


# ---------------------------------------------------------------------------
# 2. Chart
# ---------------------------------------------------------------------------
def build_figure(share, median, minimum, capacity):
    x = list(share.index)
    fig = go.Figure(go.Bar(
        x=x, y=share.values,
        marker=dict(color=[PURPLE if s < minimum else GREY for s in x],
                    line=dict(color=[INK if s == median else "rgba(0,0,0,0)" for s in x], width=2.5)),
        hovertemplate="%{x} registered members<br>%{y:.0f}% of bookings<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text=f"{capacity}-person rooms", x=0, font_size=15),
        xaxis=dict(title="Registered members per booking", dtick=1),
        yaxis=dict(title="Share of bookings", ticksuffix="%", range=[0, max(45, share.max() + 5)],
                   gridcolor="#e7e7e7"),
        plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", height=320, bargap=0.45,
        margin=dict(l=60, r=10, t=40, b=50), showlegend=False,
        font=dict(family="Inter, Helvetica, Arial, sans-serif", color=INK, size=13),
    )
    return fig


# ---------------------------------------------------------------------------
# 3. Layout and callbacks (what the team dashboard imports)
# ---------------------------------------------------------------------------
CARD = {"background": "#f3f3f1", "borderRadius": "8px", "padding": "10px 14px", "flex": "1"}
LABEL = {"color": "#666666", "fontSize": "13px", "margin": 0}
VALUE = {"fontSize": "24px", "fontWeight": 500, "margin": 0}
BIG = {"fontSize": "40px", "fontWeight": 500, "margin": 0, "color": PURPLE, "lineHeight": 1.1}
SENTENCE = {"fontSize": "15px", "margin": "4px 0 0", "lineHeight": 1.5, "minHeight": "45px"}


def _room_column(capacity, default_min):
    c = str(capacity)
    return html.Div(style={"flex": "1", "minWidth": "320px"}, children=[
        html.Label(f"Proposed minimum for {capacity}-person rooms", style=LABEL),
        dcc.Slider(id=f"ready-min{c}", min=3, max=capacity, step=1, value=default_min,
                   marks={i: str(i) for i in range(3, capacity + 1)}),
        html.Div(style={"display": "flex", "gap": "8px", "margin": "6px 0"}, children=[
            html.Div(style=CARD, children=[html.P("Median group size", style=LABEL),
                                           html.P(id=f"ready-median{c}", style=VALUE)]),
            html.Div(style=CARD, children=[html.P("Bookings that would be blocked", style=LABEL),
                                           html.P(id=f"ready-blocked{c}", style=BIG),
                                           html.P(id=f"ready-n{c}", style=LABEL)]),
        ]),
        html.P(id=f"ready-sentence{c}", style=SENTENCE),
        dcc.Graph(id=f"ready-chart{c}", config={"displayModeBar": False}),
    ])


def ready_layout():
    """Ready's view as one block (no period dropdown: it uses the team's shared one)."""
    return html.Div(id="ready-view", style={"fontFamily": "Inter, Helvetica, Arial, sans-serif"}, children=[
        html.H3("Minimum group size for larger rooms", style={"fontWeight": 500, "margin": "0 0 8px"}),
        html.Div(style={"display": "flex", "gap": "28px", "flexWrap": "wrap"},
                 children=[_room_column(cap, m) for cap, m in ROOM_TYPES]),
        html.Div([html.Span("■ ", style={"color": PURPLE}), "Below the proposed minimum (would be blocked)   ",
                  html.Span("■ ", style={"color": GREY}), "Allowed   ",
                  html.Span("□ ", style={"color": INK}), "Median group size"],
                 style={"fontSize": "12px", "color": "#666666", "marginTop": "4px"}),
        html.Div("Synthetic data · completed bookings in the busiest weekday × hour slots · renewals excluded · "
                 "registered members may be higher than people actually present",
                 style={"color": "#666666", "fontSize": "12px", "marginTop": "6px"}),
    ])


def register_ready_callbacks(app, period_id="period", db_path=DEFAULT_DB,
                             busiest_slots_fn=default_busiest_slots):
    """Connect Ready's view to the shared period dropdown and its own sliders."""
    df = load_bookings(db_path)
    parts = ("chart", "median", "blocked", "n", "sentence")

    @app.callback(
        [Output(f"ready-{p}{cap}", "figure" if p == "chart" else "children")
         for cap, _ in ROOM_TYPES for p in parts],
        [Input(period_id, "value")] + [Input(f"ready-min{cap}", "value") for cap, _ in ROOM_TYPES],
    )
    def update_ready_view(period, *minimums):
        data = subset(df, period, busiest_slots_fn)
        out = []
        for (capacity, _), minimum in zip(ROOM_TYPES, minimums):
            share, median, blocked, n = summary(data, capacity, minimum)
            out += [build_figure(share, median, minimum, capacity),
                    f"{median:g} of {capacity} ({median / capacity:.0%})",
                    f"{blocked:.0f}%",
                    f"of {n:,} completed bookings",
                    describe(capacity, minimum, blocked)]
        return out

    return update_ready_view


# ---------------------------------------------------------------------------
# 4. Run on its own for testing
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from dash import Dash

    PERIOD_LABELS = {"all": "All periods", "regular": "Regular weeks", "midterm": "Midterm period",
                     "final": "Final exam period", "winter_break": "Winter break",
                     "summer_break": "Summer break"}
    app = Dash(__name__)
    app.title = "Team 05 - Ready - Minimum group size"
    app.layout = html.Div(style={"fontFamily": "Inter, Helvetica, Arial, sans-serif",
                                 "padding": "20px 28px", "maxWidth": "1100px"}, children=[
        html.Label("Time period (stands in for the team's shared filter)"),
        dcc.Dropdown(id="period", value="all", clearable=False,
                     style={"width": "260px", "marginBottom": "12px"},
                     options=[{"label": v, "value": k} for k, v in PERIOD_LABELS.items()]),
        ready_layout(),
    ])
    register_ready_callbacks(app, period_id="period")
    app.run(debug=False)
