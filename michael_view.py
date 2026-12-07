"""
Team 05 dashboard - Michael's view: renewal rate by day of week, time of day or academic period

Question : When do groups renew a discussion room?
Metric   : renewal rate = renewed original bookings / checked-in original bookings, by room size
Chart    : grouped bar chart; "Compare by" picks the x-axis (day of week, time of day, academic period)
Filters  : academic period - uses the team's shared period dropdown (linked with Ivy's heatmap);
           Days and Start time - this view's own dropdowns
Data     : team05.db, Ready's synthetic data v1.2 (SYNTHETIC until the library data arrives)

---------------------------------------------------------------------------------------------
整合說明（給負責總 dashboard 的組員）
---------------------------------------------------------------------------------------------
    from michael_view import michael_layout, register_michael_callbacks        # 1. 匯入

    app.layout = html.Div([
        dcc.Dropdown(id="period", value="all", options=[...]),                  # 全組共用的期間選單
        ...,
        michael_layout(),                                                       # 2. 放進版面
        ...,
    ])
    register_michael_callbacks(app, period_id="period", db_path="team05.db")   # 3. 接上 callback

* period_id：全組共用期間選單的 id。值必須是 "all" 或 AcademicCalendar 的 period_type
  （regular、midterm、final、winter_break、summer_break）。
* db_path：team05.db 的路徑（預設是這個檔案旁邊的 data/team05.db）。
* 這個 view 的元件 id 都以 "michael-" 開頭，不會跟其他人撞名；沒有自己的期間選單。
* Compare by = Academic period 時，x 軸仍顯示全部期間，共用選單選中的期間全彩、其他變淡。

單獨測試：python michael_view.py -> http://127.0.0.1:8050（會附一個臨時的期間選單）
需要套件：pip install dash plotly pandas
(The earlier stand-alone version, with its own Period dropdown, is kept as michael_renewal_rate.py.)
"""
import sqlite3
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, dash_table, dcc, html

DEFAULT_DB = Path(__file__).parent / "data" / "team05.db"
RULES_URL = "https://www.lib.nthu.edu.tw/use/policies/policy18.html"

# ---------------------------------------------------------------------------
# 1. Data. SQL: one row per ORIGINAL checked-in booking with a 0/1 "renewed" flag
#    (LEFT JOIN keeps never-renewed bookings; renewed_from is UNIQUE, so no duplicates).
#    Opening hours are read too, to tell "library closed" from "no bookings".
# ---------------------------------------------------------------------------
SQL = """
SELECT b0.booking_id, b0.date, b0.start_time, r.capacity, c.period_type,
       (b1.booking_id IS NOT NULL) AS renewed
FROM Booking AS b0
JOIN Room             AS r  ON r.room_id = b0.room_id
JOIN AcademicCalendar AS c  ON c.date    = b0.date
LEFT JOIN Booking     AS b1 ON b1.renewed_from = b0.booking_id
WHERE b0.renewed_from IS NULL AND b0.status = 'completed'
"""
CALENDAR_SQL = "SELECT date, period_type, open_time, close_time FROM AcademicCalendar"

PERIODS = {"regular": "Regular weeks", "midterm": "Midterm period", "final": "Final exam period",
           "winter_break": "Winter break", "summer_break": "Summer break"}
PERIOD_LABELS = {"all": "All periods", **PERIODS}
DAYS_X = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}
SLOTS_X = {h: f"{h:02d}–{h + 1:02d}" for h in range(8, 22)}       # 1-hour slots, same as Kelly / Ivy
for h in (20, 21):
    SLOTS_X[h] += "*"                                                # footnote: closes at 22:00
DAY_FILTER = {"all": "All days", "weekday": "Mon–Fri", "weekend": "Sat–Sun"}
TIME_FILTER = {"all": "Any time", "morning": "Morning 08–12",
               "afternoon": "Afternoon 12–18", "evening": "Evening 18–22"}
TIME_BANDS = {"all": (8, 21), "morning": (8, 11), "afternoon": (12, 17), "evening": (18, 21)}
COMPARE = {   # x-axis choice -> (booking column, categories, axis title, chart-title phrase)
    "day": ("weekday", DAYS_X, "Day of week", "day of week"),
    "time": ("slot", SLOTS_X, "Booking start time", "booking start time"),
    "period": ("period_type", PERIODS, "Academic period", "academic period"),
}
ROOMS = {6: "6-person rooms", 8: "8-person rooms"}
COLORS = {6: "#257de0", 8: "#f47230"}
MIN_N = 30
FONT = "system-ui, 'Segoe UI', 'Microsoft JhengHei', sans-serif"
INK, MUTED = "#1f2328", "#57606a"


def load(db_path=DEFAULT_DB):
    """Bookings (one row per checked-in original booking) and the calendar with opening minutes."""
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query(SQL, conn)
        cal = pd.read_sql_query(CALENDAR_SQL, conn)
    df["hour"] = df["start_time"].str[:2].astype(int)
    df["slot"] = df["hour"]
    df["weekday"] = pd.to_datetime(df["date"]).dt.dayofweek          # Monday = 0
    cal["weekday"] = pd.to_datetime(cal["date"]).dt.dayofweek
    to_min = lambda s: s.str[:2].astype(float) * 60 + s.str[3:5].astype(float)
    cal["open_min"], cal["close_min"] = to_min(cal["open_time"]), to_min(cal["close_time"])
    return df, cal


# ---------------------------------------------------------------------------
# 2. Calculations (pandas)
# ---------------------------------------------------------------------------
def filter_bookings(df, compare, period, days, time):
    """Apply the filters that are NOT on the x-axis. period comes from the shared dropdown."""
    if compare != "period" and period != "all":
        df = df[df["period_type"] == period]
    if compare != "day" and days != "all":
        df = df[df["weekday"] <= 4] if days == "weekday" else df[df["weekday"] >= 5]
    if compare != "time" and time != "all":
        df = df[df["hour"].between(*TIME_BANDS[time])]
    return df


def library_open(cal, compare, x, period, days, time):
    """Is the library open on at least one day and start hour this bar covers (30-min minimum)?"""
    p = x if compare == "period" else period
    if p != "all":
        cal = cal[cal["period_type"] == p]
    if compare == "day":
        cal = cal[cal["weekday"] == x]
    elif days != "all":
        cal = cal[cal["weekday"] <= 4] if days == "weekday" else cal[cal["weekday"] >= 5]
    lo, hi = (x, x) if compare == "time" else TIME_BANDS[time]
    return any(((cal["open_min"] <= h * 60) & (cal["close_min"] >= h * 60 + 30)).any()
               for h in range(lo, hi + 1))


def rates(df, cal, compare, period="all", days="all", time="all"):
    """One row per x category x room size: checked_in, renewed, rate (%), closed flag."""
    col, cats, *_ = COMPARE[compare]
    full = pd.MultiIndex.from_product([list(cats), list(ROOMS)], names=["x", "capacity"])
    out = (df.groupby([col, "capacity"])["renewed"]
             .agg(checked_in="size", renewed="sum")
             .rename_axis(["x", "capacity"])
             .reindex(full, fill_value=0)
             .reset_index())
    out["rate"] = (out["renewed"] / out["checked_in"] * 100).where(out["checked_in"] > 0)
    out["label"] = out["x"].map(cats)
    is_open = {x: library_open(cal, compare, x, period, days, time) for x in cats}
    out["closed"] = (out["checked_in"] == 0) & ~out["x"].map(is_open)
    return out


def bar_label(row, short=False):
    """Text on top of a bar. short=True (14 hourly slots, 28 bars): whole percent, so labels don't overlap."""
    if row.checked_in == 0:
        return "closed" if row.closed else ("none" if short else "no bookings")
    if row.checked_in < MIN_N:
        return "few" if short else "too few"
    return f"{row.rate:.0f}%" if short else f"{row.rate:.1f}%"


def hover(row):
    if row.checked_in == 0:
        return "Library closed at this time" if row.closed else "No bookings"
    s = f"Renewal rate: {row.rate:.1f}%<br>Renewed / checked-in: {int(row.renewed):,} / {int(row.checked_in):,}"
    return s + ("<br>Too few bookings to judge" if row.checked_in < MIN_N else "")


# ---------------------------------------------------------------------------
# 3. Chart and the text around it
# ---------------------------------------------------------------------------
def build_figure(r, compare, subtitle="", highlight="all"):
    """highlight: the shared period. When the x-axis is the period, other periods are faded."""
    _, _, axis_title, phrase = COMPARE[compare]
    fig = go.Figure()
    short = compare == "time"                                    # 28 narrow bars
    for cap in ROOMS:
        part = r[r["capacity"] == cap]
        opacity = [0.35 if n < MIN_N else 1 for n in part["checked_in"]]
        if compare == "period" and highlight != "all":
            opacity = [o if x == highlight else 0.25 for o, x in zip(opacity, part["x"])]
        fig.add_bar(
            name=ROOMS[cap], x=part["label"], y=part["rate"].fillna(0),
            marker=dict(color=COLORS[cap], cornerradius=4, opacity=opacity),
            text=[bar_label(row, short) for row in part.itertuples()],
            textposition="outside", textfont=dict(color=INK, size=12 if short else 13), cliponaxis=False,
            hovertext=[hover(row) for row in part.itertuples()], hoverinfo="text",
        )
    for i, lab in enumerate(dict.fromkeys(r["label"])):          # closed for both room sizes
        if r.loc[r["label"] == lab, "closed"].all():
            fig.add_vrect(x0=i - 0.45, x1=i + 0.45, fillcolor="#eef0f3", line_width=0, layer="below",
                          annotation_text="Closed", annotation_position="bottom",
                          annotation_font=dict(size=13, color=MUTED), annotation_yshift=24)
            for tr in fig.data:
                tr.text = tuple("" if k == i else t for k, t in enumerate(tr.text))
    top = r["rate"].max()
    fig.update_layout(
        font=dict(family=FONT, size=14, color=INK),
        title=dict(text=f"<b>Renewal rate by {phrase}</b><br><span style='font-size:13px;color:{MUTED}'>"
                        f"{subtitle}Hover over a bar for exact numbers</span>",
                   x=0, xanchor="left", y=0.97, yanchor="top", font=dict(size=17)),
        barmode="group", bargap=0.18 if short else 0.28, bargroupgap=0.08, template="plotly_white", height=460,
        margin=dict(l=64, r=12, t=96, b=56),
        yaxis=dict(title=dict(text="Renewal rate (%)", font=dict(size=14, color=MUTED)), ticksuffix="%",
                   gridcolor="#eceff2", tickfont=dict(size=13, color=MUTED), zeroline=False,
                   range=[0, (top if pd.notna(top) else 10) * 1.18]),
        xaxis=dict(title=dict(text=axis_title, font=dict(size=14, color=MUTED)),
                   tickfont=dict(size=14, color=INK)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title="",
                    font=dict(size=13)),
        hoverlabel=dict(bgcolor="white", font=dict(family=FONT, size=14)),
    )
    return fig


def subtitle(compare, period, days, time):
    parts = []
    if compare == "period":
        if period != "all":
            parts.append(f"{PERIODS[period]} highlighted (team period filter)")
    else:
        parts.append(PERIOD_LABELS[period])
    if compare != "day":
        parts.append(DAY_FILTER[days])
    if compare != "time":
        parts.append(TIME_FILTER[time])
    return "".join(p + " · " for p in parts)


def extremes(r):
    per = r.groupby("label", sort=False)[["renewed", "checked_in"]].sum()
    per = per[per["checked_in"] >= MIN_N]
    if len(per) < 2:
        return "Too few bookings to compare. Choose a wider filter."
    rate = per["renewed"] / per["checked_in"] * 100
    return [html.B("Lowest: "), f"{rate.idxmin()} {rate.min():.1f}%", html.Span("   ·   "),
            html.B("Highest: "), f"{rate.idxmax()} {rate.max():.1f}%",
            html.Span("  (both room sizes combined)", style={"color": MUTED})]


def notes(r, compare):
    out = []
    if compare == "time":
        out.append("* The library closes at 22:00 (earlier at weekends and in breaks), so bookings "
                   "starting at 20:00 or later have little time left to renew.")
    if r["closed"].any():
        out.append("Closed: the library is not open at this time (weekends open 10:00–18:00 in breaks "
                   "and on Saturdays; breaks close at 20:00 on weekdays).")
    if ((r["checked_in"] > 0) & (r["checked_in"] < MIN_N)).any():
        out.append(f"Faded bars{' (few)' if compare == 'time' else ''}: fewer than {MIN_N} bookings, too few to judge.")
    return [html.Li(n) for n in out]


def table_rows(r):
    rows = []
    for label, part in r.groupby("label", sort=False):
        row = {"x": label}
        for cap in ROOMS:
            p = part[part["capacity"] == cap].iloc[0]
            row[f"r{cap}"] = bar_label(p) if p.checked_in < MIN_N else f"{p.rate:.1f}%"
            row[f"n{cap}"] = f"{int(p.renewed):,} / {int(p.checked_in):,}"
        rows.append(row)
    return rows


def build_view(df, cal, compare, period, days, time):
    """Everything the callback returns, for one combination of controls."""
    r = rates(filter_bookings(df, compare, period, days, time), cal, compare, period, days, time)
    fig = build_figure(r, compare, subtitle(compare, period, days, time), highlight=period)
    return fig, extremes(r), notes(r, compare), table_rows(r)


# ---------------------------------------------------------------------------
# 4. Layout and callbacks (what the team dashboard imports)
# ---------------------------------------------------------------------------
LABEL = {"fontWeight": 600, "fontSize": "14px", "display": "block", "marginBottom": "6px", "color": INK}
SECTION = {"fontSize": "17px", "fontWeight": 600, "margin": "28px 0 8px"}
SHOW, HIDE = {"flex": "1", "minWidth": "180px"}, {"display": "none"}


def _filter_box(name, label, options):
    return html.Div(id=f"michael-{name}-box", style=SHOW, children=[
        html.Label(label, htmlFor=f"michael-{name}", style=LABEL),
        dcc.Dropdown(id=f"michael-{name}", value="all", clearable=False, style={"fontSize": "15px"},
                     options=[{"label": v, "value": k} for k, v in options.items()]),
    ])


def michael_layout():
    """Michael's view as one block (no period dropdown: it uses the team's shared one)."""
    return html.Div(id="michael-view", style={"fontFamily": FONT, "fontSize": "16px", "lineHeight": "1.5",
                                              "color": INK}, children=[
        html.H3("When do groups renew a discussion room?",
                style={"fontSize": "22px", "fontWeight": 700, "margin": "0 0 12px"}),
        html.Div(style={"display": "flex", "gap": "24px", "flexWrap": "wrap", "alignItems": "flex-start",
                        "background": "#f6f8fa", "border": "1px solid #e5e8eb", "borderRadius": "8px",
                        "padding": "14px 18px"}, children=[
            html.Div(style={"minWidth": "320px"}, children=[
                html.Label("Compare by", style=LABEL),
                dcc.RadioItems(id="michael-compare", value="day", inline=True,
                               options=[{"label": "Day of week", "value": "day"},
                                        {"label": "Time of day", "value": "time"},
                                        {"label": "Academic period", "value": "period"}],
                               inputStyle={"marginRight": "6px"},
                               labelStyle={"marginRight": "18px", "fontSize": "15px", "cursor": "pointer"}),
            ]),
            _filter_box("days", "Days", DAY_FILTER),
            _filter_box("time", "Start time", TIME_FILTER),
        ]),
        dcc.Graph(id="michael-chart", config={"displayModeBar": False}, style={"marginTop": "16px"}),
        html.Div(style={"borderTop": "1px solid #e5e8eb", "paddingTop": "10px"}, children=[
            html.Div(id="michael-extremes", style={"fontSize": "16px"}),
            html.Ul(id="michael-notes", style={"color": MUTED, "fontSize": "14px", "margin": "6px 0 0",
                                               "paddingLeft": "0", "listStyle": "none"}),
        ]),
        html.Div("Numbers behind the chart", style=SECTION),
        dash_table.DataTable(
            id="michael-table",
            columns=[{"name": ["", ""], "id": "x"},
                     {"name": ["6-person rooms", "Renewal rate"], "id": "r6"},
                     {"name": ["6-person rooms", "Renewed / checked-in"], "id": "n6"},
                     {"name": ["8-person rooms", "Renewal rate"], "id": "r8"},
                     {"name": ["8-person rooms", "Renewed / checked-in"], "id": "n8"}],
            merge_duplicate_headers=True,
            style_table={"border": "1px solid #e5e8eb", "borderRadius": "6px", "overflow": "hidden"},
            style_cell={"fontFamily": FONT, "fontSize": "15px", "padding": "8px 12px", "textAlign": "right",
                        "color": INK, "border": "none", "borderBottom": "1px solid #eef0f2"},
            style_cell_conditional=[{"if": {"column_id": "x"}, "textAlign": "left", "fontWeight": 600}],
            style_header={"fontWeight": 600, "background": "#f6f8fa", "color": INK},
            style_data_conditional=[{"if": {"row_index": "odd"}, "background": "#fbfcfd"}],
        ),
        html.Details(style={"margin": "28px 0 10px", "fontSize": "15px"}, children=[
            html.Summary("How the renewal rate is calculated",
                         style={"cursor": "pointer", "fontWeight": 600, "fontSize": "16px"}),
            html.Ul(style={"lineHeight": "1.8", "marginTop": "8px"}, children=[
                html.Li("Renewal rate = renewed bookings ÷ checked-in bookings (renewals themselves are not "
                        "counted as bookings)."),
                html.Li("Cancelled and no-show bookings are left out: they cannot be renewed."),
                html.Li("A booking can be renewed at most once, so the rate is never above 100%."),
                html.Li("Day and start time are those of the original booking. "
                        "Final exam period = exam week + the two weeks before."),
                html.Li(f"Bars with fewer than {MIN_N} bookings are faded and marked “too few” (“few” in the hourly view)."),
            ]),
        ]),
        html.P(["Source: Team 05 synthetic data v1.2 (generated, not real library bookings; patterns "
                "reflect its assumptions). Rules: ",
                html.A("NTHU Library discussion-room rules", href=RULES_URL, target="_blank")],
               style={"color": MUTED, "fontSize": "13px", "margin": "8px 0 24px"}),
    ])


def register_michael_callbacks(app, period_id="period", db_path=DEFAULT_DB):
    """Connect Michael's view to the shared period dropdown and its own controls."""
    df, cal = load(db_path)

    @app.callback(Output("michael-days-box", "style"), Output("michael-time-box", "style"),
                  Input("michael-compare", "value"))
    def michael_show_filters(compare):
        return (HIDE if compare == "day" else SHOW), (HIDE if compare == "time" else SHOW)

    @app.callback(Output("michael-chart", "figure"), Output("michael-extremes", "children"),
                  Output("michael-notes", "children"), Output("michael-table", "data"),
                  Input(period_id, "value"), Input("michael-compare", "value"),
                  Input("michael-days", "value"), Input("michael-time", "value"))
    def update_michael_view(period, compare, days, time):
        return build_view(df, cal, compare, period or "all", days, time)

    return update_michael_view


# ---------------------------------------------------------------------------
# 5. Run on its own for testing
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from dash import Dash

    app = Dash(__name__)
    app.title = "Team 05 - Michael - Renewal rate"
    app.layout = html.Div(style={"fontFamily": FONT, "maxWidth": "1000px", "margin": "24px auto",
                                 "padding": "0 20px"}, children=[
        html.Label("Period (stands in for the team's shared filter)", style=LABEL),
        dcc.Dropdown(id="period", value="all", clearable=False,
                     style={"width": "260px", "marginBottom": "20px", "fontSize": "15px"},
                     options=[{"label": v, "value": k} for k, v in PERIOD_LABELS.items()]),
        michael_layout(),
    ])
    register_michael_callbacks(app, period_id="period")
    app.run(debug=False, port=8050)
