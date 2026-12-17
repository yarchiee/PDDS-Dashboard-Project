"""
Team 05 dashboard - Ready's view: do a few people take most of the rooms? (Rule 3, booking cap)

Question : Who books more than the cap, and what share of the bookings do they join?
Metric   : every member of a completed booking counts once (one "seat" per member).
           Each person's seats are counted per unit:
             - regular weeks: per week, Sunday to Saturday (the school calendar's weeks)
             - midterms, final exams, winter and summer break: per period, each semester counted separately
           A person is "over the cap" if they joined more than N bookings in at least one unit.
           Group = the same 3 people. A person over the cap who booked with 2 or more groups in those units
           may be booking for classmates (people who know the booking system often book for other groups).
Chart    : one card, no slider: the cap N comes from the team dashboard's "Decide the rules" chart.
           Big number = share of users over the cap; two bars = their share of people and of seats;
           the seats bar is split into "always the same group" (solid amber) and "2 or more groups" (striped).
Colours  : NTHU purple #6D2077 = headline number · amber #E39B2B = where a rule applies · grey #D3D1C7 = other
Data     : team05_real.db (REAL de-identified library data; keep it out of the public repo).
           Also runs on the synthetic data/team05.db, so app.py works without real data.

---------------------------------------------------------------------------------------------
整合說明（給負責總 dashboard 的組員）
---------------------------------------------------------------------------------------------
* real_dashboard.py：卡片本身沒有滑桿，上限 N 來自最下方「Decide the rules」的滑桿。
      ready_layout(cap_control=False)                         # 放進版面
      ranked = rank_in_units(data, per_week)                  # data = load_participation(DB) 篩選日期後
      s = cap_summary(ranked, cap)                            # 數字
      card_children(s, cap, unit_text)                        # 卡片內容 -> Output("ready-body", "children")
* app.py（合成資料）：卡片內附一個上限滑桿，用法不變：
      ready_layout()  +  register_ready_callbacks(app, period_id="period", db_path=...)
* 所有元件 id 都以 "ready-" 開頭。真實資料 team05_real.db 不能上傳到公開的 GitHub repo。

單獨測試：python ready_view.py   -> http://127.0.0.1:8050
需要套件：pip install dash plotly pandas

Acknowledgement: drafted with help from Claude (AI); I have run, checked and can modify the code.
"""

import sqlite3
from functools import lru_cache
from pathlib import Path

import pandas as pd
from dash import dcc, html, Input, Output

DEFAULT_DB = Path(__file__).parent / "team05_real.db"
PURPLE, AMBER, AMBER_INK, GREY, INK, MUTED = "#6D2077", "#E39B2B", "#8A5300", "#D3D1C7", "#1a1a1a", "#666666"
AMBER_LIGHT = "#F6D9A8"
STRIPES = f"repeating-linear-gradient(135deg, {AMBER} 0 3px, {AMBER_LIGHT} 3px 8px)"
MAX_CAP, DEFAULT_CAP = 15, 4
EXAM = ["midterm", "final"]
PER_PERIOD = {"midterm", "final", "winter_break", "summer_break"}   # counted per period; the rest per week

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
    """One row per member of each completed booking, with the booking's group (its sorted member ids)."""
    with sqlite3.connect(db_path) as con:
        real = con.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'booking_status'").fetchone()
        df = pd.read_sql(SQL if real else SQL_SYNTHETIC, con)
    df["group"] = df.booking_id.map(df.groupby("booking_id").user_id.apply(lambda s: "|".join(sorted(map(str, s)))))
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


def unit_of(dates, per_week):
    """The counting unit of each date: its Sunday-to-Saturday week, or its semester (Aug-Jan / Feb-Jul)."""
    d = pd.to_datetime(dates)
    if per_week:
        return (d - pd.to_timedelta((d.dt.dayofweek + 1) % 7, unit="D")).dt.strftime("%Y-%m-%d")
    first = (d.dt.month >= 8) | (d.dt.month == 1)
    year = d.dt.year - (d.dt.month < 8)
    return year.astype(str) + "-" + (2 - first.astype(int)).astype(str)


def rank_in_units(data, per_week):
    """For each person and unit: 1 for their first booking (in time order), 2 for the second, ..."""
    data = data.sort_values(["date", "start_time", "booking_id"]).copy()
    data["unit"] = unit_of(data["date"], per_week).to_numpy()
    data["nth"] = data.groupby(["user_id", "unit"]).cumcount() + 1
    return data


def cap_summary(ranked, cap):
    """People over the cap, their share of seats (split by one group / 2+ groups) and the bookings over it."""
    seats = len(ranked)
    people = ranked.user_id.nunique()
    per_unit = ranked.groupby(["user_id", "unit"]).agg(n=("booking_id", "size"), groups=("group", "nunique"))
    over_units = per_unit[per_unit.n > cap]
    heavy = over_units.index.get_level_values("user_id").unique()
    # a person over the cap booked with "2 or more groups" if any unit over the cap had 2+ different groups
    multi = set(over_units[over_units.groups >= 2].index.get_level_values("user_id"))
    keys = set(over_units.index)
    in_over = ranked[[k in keys for k in zip(ranked.user_id, ranked.unit)]]
    seats_multi = int(in_over.user_id.isin(multi).sum())
    over_bookings = ranked.loc[ranked.nth > cap, "booking_id"].unique()
    counts = ranked.groupby("user_id").size()
    return {
        "people": people, "heavy": len(heavy), "heavy_ids": set(heavy),
        "heavy_multi": len(multi), "heavy_one": len(heavy) - len(multi),
        "people_share": len(heavy) / people * 100 if people else 0,
        "seat_share": len(in_over) / seats * 100 if seats else 0,
        "seat_share_multi": seats_multi / seats * 100 if seats else 0,
        "seat_share_one": (len(in_over) - seats_multi) / seats * 100 if seats else 0,
        "once": int((counts == 1).sum()), "once_share": (counts == 1).mean() * 100 if people else 0,
        "bookings": ranked.booking_id.nunique(), "over_bookings": set(over_bookings),
    }


# ---------------------------------------------------------------------------
# 2. Card content
# ---------------------------------------------------------------------------
CARD = {"background": "#ffffff", "border": "1px solid #e7e5df", "borderRadius": "14px", "padding": "18px 20px",
        "fontFamily": "Inter, Helvetica, Arial, sans-serif", "color": INK, "minWidth": 0}
TAG = {"fontSize": "11px", "letterSpacing": ".1em", "textTransform": "uppercase", "color": PURPLE,
       "fontWeight": 600, "margin": "0 0 4px"}
TITLE = {"fontSize": "18px", "fontWeight": 600, "margin": "0 0 2px"}
BIG = {"fontSize": "40px", "fontWeight": 600, "color": PURPLE, "lineHeight": 1}
MUTED_TEXT = {"fontSize": "14px", "color": MUTED}
SMALL = {"fontSize": "12px", "color": MUTED}
FOOT = {"fontSize": "11.5px", "color": MUTED, "margin": "10px 0 0"}


def _bar(parts):
    """A 100% bar from (share, background, label, label colour) parts."""
    segs = []
    for share, bg, label, color in parts:
        if share <= 0:
            continue
        segs.append(html.Div(label if share >= 7 else "", style={
            "width": f"{share}%", "background": bg, "color": color, "fontSize": "12.5px", "fontWeight": 700,
            "display": "flex", "alignItems": "center", "justifyContent": "center", "whiteSpace": "nowrap",
            "overflow": "hidden"}))
    return html.Div(segs, style={"display": "flex", "height": "26px", "borderRadius": "5px", "overflow": "hidden",
                                 "background": GREY, "flex": "1", "minWidth": 0})


def _key(bg, text):
    return html.Span([html.Span(style={"display": "inline-block", "width": "12px", "height": "12px",
                                       "background": bg, "borderRadius": "2px", "marginRight": "6px",
                                       "verticalAlign": "-1px"}), text])


def card_children(s, cap, unit_text):
    """Everything inside the card below the title, for cap N and a unit like 'during final exams' / 'a week'."""
    if not s["people"]:
        return [html.P("No completed bookings on these dates.", style=MUTED_TEXT)]
    p, one, multi = s["people_share"], s["seat_share_one"], s["seat_share_multi"]
    label = lambda v: f"{v:.0f}%"
    row = lambda name, bar: html.Div([html.Span(name, style={"width": "70px", "fontSize": "13px", "fontWeight": 700,
                                                             "color": "#333", "flex": "none"}), bar],
                                     style={"display": "flex", "alignItems": "center", "gap": "8px",
                                            "margin": "8px 0"})
    heavy = s["heavy"]
    return [
        html.Div(style={"display": "flex", "alignItems": "baseline", "gap": "10px", "flexWrap": "wrap",
                        "margin": "4px 0 6px"}, children=[
            html.Span(label(p), style=BIG),
            html.Span(["of users book over ", html.B(f"{cap} times", style={"color": AMBER_INK}),
                       " · they join ", html.B(label(s["seat_share"]), style={"color": INK}),
                       " of bookings"], style=MUTED_TEXT, title=f"More than {cap} bookings {unit_text}")]),
        row("People", _bar([(p, AMBER, label(p), "#ffffff")])),
        row("Bookings", _bar([(one, AMBER, label(one), "#ffffff"), (multi, STRIPES, label(multi), AMBER_INK)])),
        html.Div(style={**SMALL, "display": "flex", "flexDirection": "column", "gap": "4px",
                        "margin": "4px 0 0 78px", "color": "#444"}, children=[
            _key(AMBER, f"Always the same group ({s['heavy_one']:,} {'person' if s['heavy_one'] == 1 else 'people'})"),
            _key(STRIPES, f"2 or more groups ({s['heavy_multi']:,} {'person' if s['heavy_multi'] == 1 else 'people'})"
                          ": some may be booking for classmates")]),
        html.Div(f"{heavy:,} of {s['people']:,} people go over the cap · {s['once_share']:.0f}% of users "
                 f"({s['once']:,}) booked only once",
                 style={"background": "#f7f6f2", "borderRadius": "8px", "padding": "8px 12px", "fontSize": "13px",
                        "color": "#333", "marginTop": "12px"}),
    ]


FOOTNOTE = ("Each member of a booking counts once · completed bookings only · a group = the same 3 people · "
            "regular weeks count per week (Sun–Sat), other periods per period and semester")


def ready_layout(cap_control=True):
    """Ready's card. cap_control=False on the real-data dashboard, whose rule sliders set the cap."""
    control = [html.Div(style={"display": "flex", "alignItems": "center", "gap": "10px", "margin": "6px 0"}, children=[
        html.Span("Cap", style={"fontSize": "13px", "color": MUTED}),
        html.Div(style={"flex": "1"}, children=[
            dcc.Slider(id="ready-cap", min=1, max=MAX_CAP, step=1, value=DEFAULT_CAP,
                       marks={i: str(i) for i in range(1, MAX_CAP + 1)})])])] if cap_control else []
    return html.Section(id="ready-view", style=CARD, children=[
        html.P("Rule 3 · Booking cap (new)", style=TAG),
        html.H2("Do a few people take most of the rooms?", style=TITLE),
        html.Div(id="ready-where", style={**SMALL, "margin": "0 0 4px"}),
        *control,
        html.Div(id="ready-body"),
        html.Details([html.Summary("How Rule 3 is counted", style={"cursor": "pointer"}),
                      html.P(FOOTNOTE, style={"margin": "4px 0 0"})], style=FOOT),
    ])


def unit_text(period):
    """'a week' for regular weeks, 'during final exams' for the other periods."""
    names = {"midterm": "during midterms", "final": "during final exams", "winter_break": "during winter break",
             "summer_break": "during summer break", "exam": "during an exam period"}
    return "a week" if period == "regular" else names.get(period, "in a period")


def register_ready_callbacks(app, period_id="period", db_path=DEFAULT_DB):
    """For app.py and testing: the card with its own cap slider, on the shared period dropdown."""
    df = load_participation(db_path)

    @lru_cache(maxsize=64)
    def summary_for(period_key, cap):
        periods = periods_of(list(period_key) if isinstance(period_key, tuple) else period_key)
        data = df if periods is None else df[df["period_type"].isin(periods)]
        return cap_summary(rank_in_units(data, per_week(period_key)), cap)

    def per_week(period):
        """Per period only for one single period (midterms, final exams, a break); otherwise per week."""
        return not (isinstance(period, str) and period in PER_PERIOD)

    @app.callback([Output("ready-body", "children"), Output("ready-where", "children")],
                  [Input(period_id, "value"), Input("ready-cap", "value")])
    def update_ready_view(period, cap):
        key = tuple(period) if isinstance(period, list) else period
        weekly = per_week(key)
        return (card_children(summary_for(key, cap), cap, "a week" if weekly else unit_text(period)),
                "Counted per week (Sun–Sat)" if weekly else "Each semester counted separately")

    return update_ready_view


# ---------------------------------------------------------------------------
# 3. Run on its own for testing
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from dash import Dash

    options = {"final": "Final exam period", "midterm": "Midterm period", "regular": "Regular weeks",
               "winter_break": "Winter break", "summer_break": "Summer break"}
    app = Dash(__name__)
    app.title = "Team 05 - Ready - Booking cap"
    app.layout = html.Div(style={"fontFamily": "Inter, Helvetica, Arial, sans-serif", "background": "#f4f3ef",
                                 "padding": "20px 28px", "minHeight": "100vh"}, children=[
        html.Label("Time period (stands in for the team's shared filter)"),
        dcc.Dropdown(id="period", value="final", clearable=False,
                     style={"width": "300px", "marginBottom": "12px"},
                     options=[{"label": v, "value": k} for k, v in options.items()]),
        html.Div(ready_layout(), style={"maxWidth": "620px"}),
    ])
    register_ready_callbacks(app, period_id="period")
    app.run(debug=False)
