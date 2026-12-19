"""
Team 05 dashboard - Rule 2, Michael's view: how long do students stay when they renew?

Question : A booking is up to 2 hours and can be renewed once, for up to 2 more hours (4 hours in total).
           When a group needs more than 2 hours, how long do they really use the room, and how often?
Counted  : renewals whose total booked time (first booking + renewal) is MORE than 2 hours, whatever the
           length of the first booking. A 30-min booking renewed for 30 min (1 h in total) is left out:
           it never reached the 2-hour limit.
Metric   : time used = check-out time - booked start time (average)
Chart    : renewals that used the room 2 h or more, by time used, as a SHARE of them (horizontal bars, same
           form as Rule 1). Left before 2 h (Rule 1 has rooms left early) and no check-out are not drawn (12/18).
           Amber = stays the dashboard's renewal limit would cut short, grey = the rest (no purple, 12/18).
Switch   : This period (chart) / All periods (a table: renewals, rate, per open day, average time),
           in the same space, so the card keeps its height.
           The table shows renewals per OPEN DAY, not a rate: breaks have the highest renewal rate, partly because
           so few bookings are made, but per open day they have the fewest renewals.
Filters  : academic period - the team's shared dropdown (periods from periods.py); time slot - the heatmap's clicked cell (optional)
Colours  : amber #E39B2B = where a rule applies, grey = other (team design, 12/18)
Data     : team05_real.db (REAL, de-identified library data: keep it out of the public repo).
           Also runs on the synthetic data/team05.db, so app.py works without the real data.

---------------------------------------------------------------------------------------------
整合說明（給負責總 dashboard 的組員）
---------------------------------------------------------------------------------------------
    from michael_view import michael_layout, register_michael_callbacks, michael_kpi, METHOD   # 1. 匯入

    app.layout = html.Div([
        dcc.Dropdown(id="period", value="final", options=[...]),       # 全組共用的期間選單
        dcc.Store(id="cell"),                                           # 熱力圖點到的格子
        ...,
        michael_layout(),                                               # 2. 放進版面（Rule 2 卡片）
        ...,
    ])
    register_michael_callbacks(app, period_id="period", db_path=DB,    # 3. 接上 callback
                               cell_id="cell")

    michael_kpi("final", DB)                                            # 4.（選用）左邊 KPI 卡的三行字
    # -> ("Average stay with renewal", "2 h 49 min", "70 renewals beyond 2 h")

參數說明
* period_id ：全組共用期間選單的 id。選單的值可以是 "all"，
              或 academic_calendar 的 period_type（regular、midterm、final、winter_break、summer_break）。
* cell_id   ：熱力圖點選格子的 dcc.Store 的 id，內容是 {"wd": 0-6（星期一 = 0）, "hour": 8-21}，
              沒點時是 None。點了以後，這張卡只看「在那個小時開始」的預約；
              不給 cell_id 就一直顯示整個期間。
* db_path   ：team05_real.db 的路徑。不給的話，會依序找 data/private/、data/、這個檔案旁邊的
              team05_real.db；都找不到就用合成資料 data/team05.db（所以 app.py 也能跑）。
* METHOD    ：Rule 2 的定義說明（一段英文），放進總 dashboard 最下面的「Definitions & data notes」。
* 這個 view 的所有元件 id 都以 "michael-" 開頭，不會跟其他人的元件撞名。
* 真實資料：team05_real.db 不能上傳到公開的 GitHub repo（放在 data/private/，已被 .gitignore 排除）。

單獨測試：python michael_view.py   -> http://127.0.0.1:8050（會附一個臨時的期間選單）
驗證數字：python check_michael_view.py（從圖書館原始 csv 重新計算預期值）
需要套件：pip install dash plotly pandas

Acknowledgement: drafted with help from Claude (AI); I have run, checked and can modify the code.
"""
import sqlite3
from functools import lru_cache
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, dcc, html

try:                                     # the team's calendar of periods (periods.py, in the repo)
    from periods import set_periods
except ImportError:                      # without it, keep the database's period_type
    def set_periods(df, col="period_type"):
        return df

HERE = Path(__file__).resolve().parent
DEFAULT_DB = next((p for p in (HERE / "data" / "private" / "team05_real.db", HERE / "data" / "team05_real.db",
                               HERE / "team05_real.db") if p.is_file()), HERE / "data" / "team05.db")

# ---------------------------------------------------------------------------
# 1. Data (SQL). One row per booking that was checked in (= used).
#    status_at means different things for different statuses (checked against the data):
#      4 提早離開, 8 提早結束 -> the moment the group CHECKED OUT -> time used is known
#      2 預約簽到             -> the moment the group CHECKED IN  -> nobody checked out, time used unknown
#    end_time is the final end, after the renewal, so end - start = total booked time.
# ---------------------------------------------------------------------------
SQL = """
SELECT b.date, b.start_time, b.end_time, c.period_type,
       b.renewed_at IS NOT NULL                              AS renewed,
       CASE WHEN b.status_code IN (4, 8) THEN b.status_at END AS left_at
FROM booking AS b
JOIN booking_status    AS s ON s.status_code = b.status_code
JOIN academic_calendar AS c ON c.date        = b.date
WHERE s.outcome = 'completed'
"""
# Synthetic team05.db: a renewal is its own row, and there is no check-out time, so the booked end is used.
SQL_SYNTHETIC = """
SELECT o.date, o.start_time, coalesce(r.end_time, o.end_time) AS end_time, c.period_type,
       r.booking_id IS NOT NULL AS renewed,
       o.date || ' ' || coalesce(r.end_time, o.end_time) AS left_at
FROM Booking AS o
LEFT JOIN Booking     AS r ON r.renewed_from = o.booking_id AND r.status = 'completed'
JOIN AcademicCalendar AS c ON c.date = o.date
WHERE o.renewed_from IS NULL AND o.status = 'completed'
"""

PERIODS = {"regular": "Regular weeks", "midterm": "Midterms", "final": "Final exams",
           "winter_break": "Winter break", "summer_break": "Summer break"}      # same names as the team header
PERIOD_LABELS = {"all": "All periods", **PERIODS}
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
LIMIT, FULL = 120, 240                       # minutes: one booking is up to 2 h; with one renewal up to 4 h
BINS = [("Left before 2 h", 0, 120), ("2–2.5 h", 120, 150), ("2.5–3 h", 150, 180),
        ("3–3.5 h", 180, 210), ("3.5–4 h", 210, 241)]       # from (included) - to (not included), minutes
NO_CHECKOUT = "No check-out"
CHART_H = 212                                # px; the chart and the table use the same space


@lru_cache(maxsize=4)
def load(db_path=DEFAULT_DB):
    """Used (checked-in) bookings: renewed?, total booked minutes, minutes used (if checked out), weekday, hour."""
    with sqlite3.connect(db_path) as con:
        real = con.execute("SELECT 1 FROM sqlite_master WHERE name = 'booking_status'").fetchone()
        df = pd.read_sql_query(SQL if real else SQL_SYNTHETIC, con)
    df = set_periods(df)                                 # periods from periods.py (the team's 114 calendar)
    start = pd.to_datetime(df["date"] + " " + df["start_time"])
    end = pd.to_datetime(df["date"] + " " + df["end_time"])
    left = pd.to_datetime(df["left_at"])
    # A check-out can be recorded up to ~15-25 min after the booked end. Count only up to the booked end,
    # so that nobody is shown with more than the 4 hours the rules allow. No check-out -> stays empty.
    left = left.where(left.isna() | (left <= end), end)
    df["renewed"] = df["renewed"].astype(bool)
    df["booked"] = (end - start).dt.total_seconds() / 60
    df["used"] = (left - start).dt.total_seconds() / 60
    df["long"] = df["renewed"] & (df["booked"] > LIMIT)  # the renewals this view counts
    df["wd"] = start.dt.dayofweek                        # Monday = 0, same as the team's heatmap
    df["hour"] = start.dt.hour
    return df


@lru_cache(maxsize=4)
def calendar(db_path=DEFAULT_DB):
    """Open days (closed days have no opening time) with their period from periods.py and opening hours in minutes."""
    with sqlite3.connect(db_path) as con:
        real = con.execute("SELECT 1 FROM sqlite_master WHERE name = 'booking_status'").fetchone()
        cal = pd.read_sql_query(f"SELECT date, period_type, open_time, close_time "
                                f"FROM {'academic_calendar' if real else 'AcademicCalendar'} "
                                "WHERE open_time IS NOT NULL AND open_time <> ''", con)
    cal = set_periods(cal)
    cal["wd"] = pd.to_datetime(cal["date"]).dt.dayofweek
    mins = lambda s: s.str[:2].astype(int) * 60 + s.str[3:5].astype(int)
    cal["open"], cal["close"] = mins(cal["open_time"]), mins(cal["close_time"])
    return cal


def open_days(db_path=DEFAULT_DB):
    """Days the library was open, per period."""
    return calendar(db_path)["period_type"].value_counts().to_dict()


def opening_hours(db_path=DEFAULT_DB):
    """{(period, weekday 0 = Monday): (earliest opening, latest closing)} in minutes after midnight."""
    g = calendar(db_path).groupby(["period_type", "wd"]).agg(o=("open", "min"), c=("close", "max"))
    return {k: (int(r.o), int(r.c)) for k, r in g.iterrows()}


def empty_reason(period, cell, hours):
    """Why there is nothing to show. Near closing time a renewal beyond 2 h cannot fit: bookings come in
    30-min units, so 'more than 2 h' means at least 2 h 30 min from the start."""
    if not cell:
        return "No renewals beyond 2 h in this period"
    times = [v for (p, wd), v in hours.items() if wd == cell["wd"] and period in (None, "all", p)]
    start = cell["hour"] * 60
    if not times or start < min(o for o, _ in times) or start >= max(c for _, c in times):
        return "The library is closed at this hour"
    close = max(c for _, c in times)
    if start + LIMIT + 30 > close:
        return (f"A booking that starts at {cell['hour']}:00 cannot go beyond 2 h:<br>"
                f"the library closes at {close // 60}:{close % 60:02d}")
    return "No renewals beyond 2 h at this hour"


# ---------------------------------------------------------------------------
# 2. Calculations (pandas)
# ---------------------------------------------------------------------------
def summarise(df, period, cell=None):
    """All numbers for one period (and the heatmap's clicked cell, if any)."""
    if period not in (None, "all"):
        df = df[df["period_type"] == period]
    if cell:                                             # bookings that started in that hour (same as Rule 1)
        df = df[(df["wd"] == cell["wd"]) & (df["hour"] == cell["hour"])]
    long = df[df["long"]]
    used = long["used"].dropna()
    return {"renewed": len(long), "bookings": len(df),
            "rate": len(long) / len(df) * 100 if len(df) else None,
            "known": len(used), "mean": used.mean() if len(used) else None,
            "counts": [int(((used >= lo) & (used < hi)).sum()) for _, lo, hi in BINS]}


def hm(minutes):
    """161.6 -> '2 h 42 min'"""
    if minutes is None or pd.isna(minutes):
        return "–"
    m = int(round(minutes))
    return f"{m // 60} h {m % 60:02d} min"


def plural(n, word):
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def michael_kpi(period, db_path=DEFAULT_DB):
    """(title, value, note) for the KPI card on the left of the heatmap."""
    s = summarise(load(db_path), period)
    return "Average stay with renewal", hm(s["mean"]), f"{plural(s['renewed'], 'renewal')} beyond 2 h"


# ---------------------------------------------------------------------------
# 3. Chart, texts and table
# ---------------------------------------------------------------------------
PURPLE, GREY, INK, MUTED = "#6D2077", "#D3D1C7", "#1a1a1a", "#666666"
AMBER, AMBER_INK, GREY_SOLID, HAIR = "#E39B2B", "#8A5300", "#A8A59B", "#ebebeb"     # same as Rule 1 (12/18)
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"   # same as the team


def build_chart(s, reason="No renewals beyond 2 h here", limit=None, key_over=None):
    """Renewals that used the room 2 h or more, by time used, as a share of them (same form as Rule 1).
    Left before 2 h (Rule 1 shows rooms left early) and no check-out (time unknown) are left out (12/18).
    limit = the dashboard's renewal limit in minutes: bars beyond 2 h + limit are amber (they would be cut short)."""
    fig = go.Figure()
    fig.update_layout(height=CHART_H, showlegend=False, plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", bargap=0.35,
                      font=dict(family=FONT, size=12, color=MUTED), margin=dict(l=10, r=10, t=6, b=36),
                      hoverlabel=dict(bgcolor="white", font=dict(family=FONT, size=13, color=INK)))
    bins, counts = BINS[1:], s["counts"][1:]
    total = sum(counts)
    if not total:
        fig.add_annotation(text=reason, showarrow=False, x=0.5, y=0.5, xref="paper",
                           yref="paper", font=dict(size=14))
        return fig.update_xaxes(visible=False).update_yaxes(visible=False)
    names = [b[0] for b in bins]
    share = [c / total for c in counts]
    cut = [limit is not None and hi > LIMIT + limit + 1 for _, lo, hi in bins]
    key = [limit is None and key_over is not None and hi > LIMIT + key_over + 1 for _, lo, hi in bins]
    solid = [AMBER if c else PURPLE if k else GREY_SOLID for c, k in zip(cut, key)]
    ink = [AMBER_INK if c else PURPLE if k else INK for c, k in zip(cut, key)]
    fig.add_trace(go.Bar(
        x=share, y=names, orientation="h", width=.62,
        marker=dict(color=solid, cornerradius=4),
        text=[f"{p:.0%} · {c:,}" for c, p in zip(counts, share)],
        textposition="outside", textfont=dict(size=12, color=ink),
        cliponaxis=False, hoverinfo="text",
        hovertext=[f"<b>Used the room {n}</b><br>{c:,} of {total:,} renewals ({p:.1%})"
                   for n, c, p in zip(names, counts, share)]))
    fig.update_xaxes(title=dict(text="Share of renewals that used the room 2 h or more", font=dict(size=12)),
                     gridcolor=HAIR, zeroline=False, tickformat=".0%", range=[0, max(share) * 1.35], nticks=5)
    return fig.update_yaxes(categoryorder="array", categoryarray=names[::-1], showgrid=False, automargin=True,
                            ticksuffix="  ")


def mean_with_limit(df, period, limit=None, dates=None):
    """Average time used by renewals beyond 2 h; with a renewal limit (minutes), each stay counts only up to
    2 h + the limit, so the number matches the limit set on the dashboard. limit=None: as now."""
    d = df[df["date"].isin(dates)] if dates is not None else (
        df if period in (None, "all") else df[df["period_type"] == period])
    used = d.loc[d["long"], "used"].dropna()
    if limit is not None:
        used = used.clip(upper=LIMIT + limit)
    return used.mean() if len(used) else None


def all_periods_chart(df, days, selected=None):
    """All periods: renewals beyond 2 h as a share of checked-in bookings (bar), and per open day (label)."""
    rows = []
    for p, name in PERIODS.items():
        s, d = summarise(df, p), days.get(p, 0)
        rows.append((f"<b>{name}</b>" if p == selected else name, (s["rate"] or 0) / 100,
                     s["renewed"] / d if d else 0, s["renewed"]))
    names = [r[0] for r in rows]
    fig = go.Figure(go.Bar(
        y=names, x=[r[1] for r in rows], orientation="h", width=.62,
        marker=dict(color=GREY_SOLID, cornerradius=4),
        text=[f"{r[1]:.0%} · {r[2]:.1f} a day" for r in rows], textposition="outside", cliponaxis=False,
        textfont=dict(size=12, color=INK), hoverinfo="text",
        hovertext=[f"{n}: {r[3]:,} renewals beyond 2 h ({r[1]:.1%} of checked-in bookings), {r[2]:.1f} per open day"
                   for n, r in zip(names, rows)]))
    fig.update_layout(height=CHART_H, showlegend=False, plot_bgcolor="#ffffff", paper_bgcolor="#ffffff",
                      font=dict(family=FONT, size=12, color=MUTED), margin=dict(l=10, r=10, t=6, b=36))
    fig.update_xaxes(title=dict(text="Renewal rate (share of checked-in bookings)", font=dict(size=12)),
                     gridcolor=HAIR, zeroline=False, tickformat=".0%",
                     range=[0, max(r[1] for r in rows) * 1.6 or 0.1], nticks=5)
    return fig.update_yaxes(categoryorder="array", categoryarray=names[::-1], showgrid=False, automargin=True,
                            ticksuffix="  ")


def texts(s, period, cell):
    """All text on the card that changes with the filters."""
    name = PERIOD_LABELS[period or "all"]
    where = (f"{name} · only {DAYS[cell['wd']]} {cell['hour']}:00 (clicked in the heatmap)" if cell
             else f"{name} · all hours · click a heatmap cell to narrow")
    return {"where": where, "hero": hm(s["mean"]),
            "note": f"average time used · {plural(s['renewed'], 'renewal')} beyond 2 h",
            "cap": CAPTION_TEXT}


CAPTION_TEXT = [
    "Renewals with more than 2 h booked in total (first booking + renewal) · time used = check-out − start, up to 4 h",
    html.Br(), html.B("Left before 2 h"), " = booked more than 2 h but checked out within 2 h · ",
    html.B("No check-out"), " = never checked out, so time used is unknown and left out of the average"]


def table_rows(df, days, cell=None):
    """One row per period: open days, renewals beyond 2 h, renewals per open day, average time used.
    Per day is left out ('–') for a heatmap cell: a few renewals spread over many days give tiny, unstable numbers."""
    rows = []
    for p, name in PERIODS.items():
        s, d = summarise(df, p, cell), days.get(p, 0)
        rows.append({"key": p, "period": name, "days": f"{d:,}", "count": f"{s['renewed']:,}",
                     "rate": f"{s['rate']:.0f}%" if s["rate"] is not None else "–",
                     "per_day": "–" if cell or not d else f"{s['renewed'] / d:.1f}", "mean": hm(s["mean"])})
    return rows


# For the team's "Definitions & data notes" section (not shown on the card)
METHOD = ("Rule 2 is Michael's view (michael_view.py): it counts renewals whose total booked time (first booking + "
          "renewal) is more than 2 hours, whatever the length of the first booking; a 30-min booking renewed for "
          "30 min is left out. Periods follow periods.py (midterm and final = the exam week). Per day = these renewals ÷ "
          "days the library was open in the period; it is not shown for a single heatmap cell. Time used = check-out time − booked start, "
          "counted up to the booked end (4 h at most); renewals without a check-out (status 'checked in') are counted "
          "but left out of the average. 'Left before 2 h' = booked more than 2 h in total but checked out within 2 h.")

# ---------------------------------------------------------------------------
# 4. Layout and callbacks (what the team dashboard imports). Same type scale as the other rule cards.
# ---------------------------------------------------------------------------
CARD = {"background": "white", "borderRadius": "14px", "padding": "18px 20px", "minWidth": 0,
        "border": "1px solid #e7e5df", "fontFamily": FONT, "color": INK}
KICKER = {"fontSize": "11px", "fontWeight": 600, "color": PURPLE, "letterSpacing": ".1em", "margin": "0 0 4px"}
TITLE = {"fontSize": "18px", "margin": "0 0 2px", "fontWeight": 600}
HERO = {"fontSize": "40px", "fontWeight": 600, "color": PURPLE, "lineHeight": 1}
HERO_NOTE = {"fontSize": "14px", "color": MUTED, "marginLeft": "10px"}
SMALL = {"fontSize": "12px", "color": MUTED}
CAPTION = {"fontSize": "13px", "color": MUTED, "margin": "6px 0 0"}
PANE = {"gridArea": "1 / 1", "minWidth": 0}            # chart and table share one grid cell
HIDDEN = {"visibility": "hidden"}                      # hidden but keeps its space: the card never changes height
TABS = {"chart": "This period", "table": "All periods"}
TABLE_FOOT = "Per day = renewals ÷ days the library was open"
CELL = {"padding": "6px 8px 6px 0", "borderBottom": "1px solid #eeeeee", "textAlign": "left", "whiteSpace": "nowrap"}


TABLE_COLS = [("period", "Period"), ("count", "Renewals"), ("days", "Open days"), ("per_day", "Per day"),
              ("mean", "Average time")]          # 12/18 (TA): open days instead of the rate


def build_table(rows, chosen):
    """Every period at once; the selected period is bold and purple."""
    def row(r):
        on = chosen in (None, "all", r["key"])
        style = CELL | {"fontWeight": 600 if on else 400, "color": PURPLE if on and chosen not in (None, "all") else INK}
        return html.Tr([html.Td(r[k], style=style) for k, _ in TABLE_COLS])
    head = [html.Th(t, style=CELL | {"color": MUTED, "fontWeight": 500}) for _, t in TABLE_COLS]
    return html.Table([html.Thead(html.Tr(head)), html.Tbody([row(r) for r in rows])],
                      style={"width": "100%", "borderCollapse": "collapse", "fontSize": "13px"})


def michael_layout():
    """Michael's view as one card (no period dropdown: it uses the team's shared one)."""
    return html.Section(id="michael-view", style=CARD, children=[
        html.P("Rule 2 · Renewals", style=KICKER),
        html.H2("How long do students stay when they renew?", style=TITLE),
        html.Div(id="michael-where", style={**SMALL, "margin": "0 0 8px"}),
        html.Div(style={"margin": "0 0 8px", "display": "flex", "alignItems": "baseline", "flexWrap": "wrap"},
                 children=[html.Span(id="michael-hero", style=HERO), html.Span(id="michael-note", style=HERO_NOTE)]),
        dcc.RadioItems(id="michael-tab", value="chart", options=[{"label": t, "value": k} for k, t in TABS.items()],
                       inline=True, inputStyle={"marginRight": "4px"},
                       labelStyle={"marginRight": "14px", "cursor": "pointer", "fontSize": "13px"}),
        html.Div(style={"display": "grid", "gridTemplateColumns": "minmax(0, 1fr)", "marginTop": "4px"}, children=[
            html.Div(id="michael-chart-pane", style=PANE, children=[
                dcc.Graph(id="michael-chart", config={"displayModeBar": False}, style={"height": f"{CHART_H}px"})]),
            html.Div(id="michael-table-pane", style=PANE | HIDDEN, children=[
                html.Div(id="michael-table"), html.P(id="michael-table-foot", style={**SMALL, "margin": "6px 0 0"})])]),
        html.P(id="michael-cap", style=CAPTION),
    ])


def register_michael_callbacks(app, period_id="period", db_path=DEFAULT_DB, cell_id=None):
    """Connect the view to the shared period dropdown and, if given, the heatmap's clicked cell
    (a dcc.Store holding {"wd": 0-6 Monday first, "hour": 8-21} or None)."""
    df, days, hours = load(db_path), open_days(db_path), opening_hours(db_path)

    @app.callback(Output("michael-chart-pane", "style"), Output("michael-table-pane", "style"),
                  Input("michael-tab", "value"))
    def switch_pane(tab):
        return (PANE | HIDDEN, PANE) if tab == "table" else (PANE, PANE | HIDDEN)

    @app.callback(Output("michael-where", "children"), Output("michael-hero", "children"),
                  Output("michael-note", "children"), Output("michael-cap", "children"),
                  Output("michael-chart", "figure"), Output("michael-table", "children"),
                  Output("michael-table-foot", "children"),
                  Input(period_id, "value"), *([Input(cell_id, "data")] if cell_id else []))
    def update_michael_view(period, cell=None):
        s = summarise(df, period, cell)
        t = texts(s, period, cell)
        return (t["where"], t["hero"], t["note"], t["cap"], build_chart(s, empty_reason(period, cell, hours)),
                build_table(table_rows(df, days, cell), period), TABLE_FOOT)

    return update_michael_view


if __name__ == "__main__":
    from dash import Dash

    app = Dash(__name__)
    app.title = "Team 05 - Michael - Renewals"
    app.layout = html.Div(style={"fontFamily": FONT, "background": "#f4f3f0", "padding": "20px 28px",
                                 "minHeight": "100vh"}, children=[
        html.Label("Period (stands in for the team's shared filter)"),
        dcc.Dropdown(id="period", value="final", clearable=False, style={"width": "260px", "margin": "6px 0 14px"},
                     options=[{"label": v, "value": k} for k, v in PERIODS.items()]),
        html.Div(michael_layout(), style={"maxWidth": "520px"}),
    ])
    register_michael_callbacks(app, period_id="period")
    app.run(debug=False, port=8050)
