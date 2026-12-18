"""
Team 05 dashboard - Ivy's view: when are discussion rooms busiest?

Section 1 is Ivy's own heatmap code, copied as she wrote it (only her colour scale is renamed PURPLE_SCALE):
  load_records()  : date x hour counts (her definitions, below)
  select_ranges() : the dates of a period
  build_heatmap() : the Plotly heatmap (weekdays across, time slots down, N/A when closed, her purple)
The rest puts her chart in a dashboard card and links it to the rest of the page:
  * it follows the team's shared period dropdown (her own Period dropdown and Dash app are not used),
  * on the team dashboard the heatmap shows the whole period; "Rule mode" shows the rules' effects on the cells,
  * booking_rate() gives the page's booking-rate tile.
Ivy's definitions:
  Booking rate  : booked room-hours / available room-hours. Booked = every reservation that was not
                  cancelled (v_reservation result not early_cancel / late_cancel): checked-in bookings
                  (renewals included) and no-shows (team decision 12/18; before, only checked-in bookings
                  counted, which is a check-in rate); overlapping bookings of one room are counted once; available =
                  open minutes in the hour (academic_calendar) x number of rooms.
  No-show count : v_reservation rows with result 'no_show', counted in the hour the booking was to start.
  Year          : academic year 114 (2025-08-01 to 2026-07-31).
Her start / end week offsets are used too: period_dates() gives the dates for a period and offsets, and the
dashboard puts the offset boxes in its header so every view uses the same dates.
If Ivy changes her heatmap code, change section 1 here.
Data: data/private/team05_real.db (the library data, never commit it). On the synthetic database the
view says it needs the library data.

---------------------------------------------------------------------------------------------
整合說明
---------------------------------------------------------------------------------------------
    from ivy_view import ivy_layout, register_ivy_callbacks
    app.layout = html.Div([..., ivy_layout(), ...])
    register_ivy_callbacks(app, period_id="period", db_path=DB, cell_id="cell")   # cell_id is optional
    # or, with the header's week offsets: scope_id = a dcc.Store holding {"period", "start", "end", "dates"}
    register_ivy_callbacks(app, db_path=DB, cell_id="cell", scope_id="scope")
    # clicks: cell_from_click(Input("ivy-heatmap", "clickData")) -> {"wd": 0-6 Monday first, "hour": 8-21}
"""
import sqlite3
from collections import defaultdict
from contextlib import closing
from datetime import date
from functools import lru_cache
from pathlib import Path

import pandas as pd
from dash import Input, Output, dcc, html

from periods import set_row_periods

HERE = Path(__file__).resolve().parent
DEFAULT_DB = HERE / "data" / "private" / "team05_real.db"


# ================================================================ 1. IVY'S HEATMAP CODE (as she wrote it)
ACADEMIC_YEAR = 114
HOURS = range(8, 22)
TIME_SLOTS = [f"{hour:02d}:00–{hour + 1:02d}:00" for hour in HOURS]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
PERIODS = {
    "regular": "Regular Weeks",
    "midterm": "Midterm Period",
    "final": "Final Exam Period",
    "winter_break": "Winter Break",
    "summer_break": "Summer Break",
}
PURPLE_SCALE = [
    [0, "#f7f2fb"], [0.25, "#dcc8ee"], [0.5, "#b986d0"],
    [0.75, "#8751ae"], [1, "#4b2270"],
]


def minute(value):
    hour, minutes = map(int, value.split(":")[:2])
    return hour * 60 + minutes


def load_records(db):
    """Return date-level counts and durations only, with no booking or user IDs."""
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        room_count = conn.execute("SELECT COUNT(*) FROM room").fetchone()[0]
        calendar = conn.execute(
            "SELECT date, period_type, open_time, close_time FROM academic_calendar ORDER BY date"
        ).fetchall()
        intervals = defaultdict(list)
        # booking rate = room-time that was BOOKED: every reservation that was not cancelled, so checked-in
        # bookings and no-shows count, cancellations made before the start do not (12/18 team decision)
        for day, room, start, end in conn.execute(
            "SELECT date, room_id, start_time, end_time FROM v_reservation "
            "WHERE result NOT IN ('early_cancel', 'late_cancel') ORDER BY date, room_id, start_time"
        ):
            start, end = minute(start), minute(end)
            overlaps = intervals[day, room]
            if overlaps and start <= overlaps[-1][1]:
                overlaps[-1] = (overlaps[-1][0], max(overlaps[-1][1], end))
            else:
                overlaps.append((start, end))

        no_shows = {
            (day, hour): count
            for day, hour, count in conn.execute(
                "SELECT date, start_hour, COUNT(*) FROM v_reservation "
                "WHERE result = 'no_show' GROUP BY date, start_hour"
            )
        }

    used = defaultdict(int)
    for (day, _), spans in intervals.items():
        for start, end in spans:
            for hour in HOURS:
                used[day, hour] += max(0, min(end, (hour + 1) * 60) - max(start, hour * 60))

    records = []
    for day, period, opens, closes in calendar:
        parsed = date.fromisoformat(day)
        school_year = parsed.year - 1911 - (parsed.month < 8)
        slots = []
        for hour in HOURS:
            available = (max(0, min(minute(closes), (hour + 1) * 60)
                             - max(minute(opens), hour * 60)) * room_count
                         if opens and closes else 0)
            booked = used[day, hour]
            if booked > available:
                raise ValueError(f"Booked minutes exceed available minutes on {day}, {hour}:00.")
            slots.append([available, booked, no_shows.get((day, hour), 0)])
        records.append([day, school_year, parsed.weekday(), period, slots])
    return records


def select_ranges(rows, period, start_offset, end_offset):
    ranges = []
    for index, row in enumerate(rows):
        if row[3] != period:
            continue
        if ranges and ranges[-1][1] == index - 1:
            ranges[-1][1] = index
        else:
            ranges.append([index, index])

    merged = []
    for start, end in ranges:
        start = max(0, start + start_offset * 7)
        end = min(len(rows) - 1, end + end_offset * 7)
        if start > end:
            continue
        if merged and start <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def summarize(rows, ranges):
    totals = [[[0, 0, 0] for _ in WEEKDAYS] for _ in HOURS]
    for start, end in ranges:
        for _, _, weekday, _, slots in rows[start:end + 1]:
            for hour, (capacity, used, incidents, *_) in enumerate(slots):
                cell = totals[hour][weekday]
                cell[0] += capacity
                cell[1] += used
                cell[2] += incidents

    rates = [[100 * used / capacity if capacity else None for capacity, used, _ in row]
             for row in totals]
    counts = [[incidents if capacity else None for capacity, _, incidents in row]
              for row in totals]
    return rates, counts


def build_heatmap(rows, period="regular", start_offset=0, end_offset=0, metric="rate"):
    """Return a Plotly figure and date-range label for the selected controls."""
    import plotly.graph_objects as go

    figure = go.Figure()
    figure.update_layout(
        template="plotly_white", height=570, margin=dict(l=108, r=85, t=12, b=56),
        xaxis=dict(title="Day of the Week", showgrid=False, categoryorder="array",
                   categoryarray=WEEKDAYS),
        yaxis=dict(title="Time Slot", showgrid=False, autorange="reversed",
                   categoryorder="array", categoryarray=TIME_SLOTS),
    )
    if any(offset != int(offset) for offset in (start_offset, end_offset)):
        figure.update_xaxes(visible=False)
        figure.update_yaxes(visible=False)
        return figure, "Enter a whole number of weeks."
    ranges = select_ranges(rows, period, int(start_offset), int(end_offset))
    if not ranges:
        figure.update_xaxes(visible=False)
        figure.update_yaxes(visible=False)
        return figure, "No dates match the selected offsets."

    rates, counts = summarize(rows, ranges)
    is_rate = metric == "rate"
    values = rates if is_rate else counts
    maximum = 100 if is_rate else max(1, max(
        (value for row in counts for value in row if value is not None), default=0
    ))
    hover_text = []
    for hour, row in enumerate(values):
        hover_row = []
        for weekday, value in enumerate(row):
            rate, count = rates[hour][weekday], counts[hour][weekday]
            if value is None:
                label, color = "N/A", "#173254"
                rate_text, count_text = "N/A", "N/A"
            else:
                label = f"{value:.1f}%" if is_rate else str(value)
                color = "white" if value > maximum * 0.68 else "#020304"
                rate_text, count_text = f"{rate:.2f}%", str(count)
            figure.add_annotation(x=WEEKDAYS[weekday], y=TIME_SLOTS[hour], text=label,
                                  showarrow=False, font=dict(color=color))
            hover_row.append(f"Booking Rate: {rate_text}<br>No-Show Count: {count_text}")
        hover_text.append(hover_row)

    common = dict(x=WEEKDAYS, y=TIME_SLOTS, xgap=1, ygap=1, hoverongaps=False,
                  text=hover_text, hovertemplate="%{x} %{y}<br>%{text}<extra></extra>")
    figure.add_heatmap(
        z=[[1 if value is None else None for value in row] for row in values],
        zmin=0, zmax=1, colorscale=[[0, "#e7ebf0"], [1, "#e7ebf0"]], showscale=False, **common,
    )
    colorbar = dict(title="Booking Rate" if is_rate else "No-Show Count")
    if is_rate:
        colorbar.update(ticksuffix="%", tick0=0, dtick=20)
    figure.add_heatmap(z=values, zmin=0, zmax=maximum, colorscale=PURPLE_SCALE,
                       colorbar=colorbar, **common)
    dates = "; ".join(f"{rows[start][0]} to {rows[end][0]}" for start, end in ranges)
    return figure, f"Dates included: {dates}"


# ================================================================ 2. THE DASHBOARD CARD
METRICS = {"rate": "Booking rate", "noshow": "No-show count"}
IVY_METRIC = {"rate": "rate", "noshow": "count"}          # this card's switch -> her metric names
HEAT_HEIGHT = 300          # px, the least height; in the dashboard the chart grows to fill the screen (Ivy's page: 570)


# ---------------------------------------------------------------- 2a. DATA (Ivy's load_records)
def is_library_db(db_path):
    with sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True) as con:
        return con.execute("SELECT 1 FROM sqlite_master WHERE name = 'booking_status'").fetchone() is not None


@lru_cache(maxsize=2)
def ivy_rows(db_path=DEFAULT_DB):
    """Ivy's records for academic year 114: [date, year, weekday, period, [[available, used, no-shows] x 14]]."""
    rows = [row for row in load_records(Path(db_path)) if row[1] == ACADEMIC_YEAR]
    return set_row_periods(rows)                     # periods from periods.py (the 114 calendar), not the database


@lru_cache(maxsize=64)
def period_dates(period, start=0, end=0, db_path=DEFAULT_DB):
    """The dates of a period, moved by whole weeks at the start / end (Ivy's select_ranges), and her
    "Dates included" line. No dates -> ((), message)."""
    rows = ivy_rows(db_path)
    ranges = select_ranges(rows, period, int(start), int(end))
    if not ranges:
        return (), "No dates match the selected offsets."
    dates = tuple(rows[i][0] for a, b in ranges for i in range(a, b + 1))
    return dates, "Dates included: " + "; ".join(f"{rows[a][0]} to {rows[b][0]}" for a, b in ranges)


def cell_table(period, db_path=DEFAULT_DB, start=0, end=0):
    """Weekday x hour totals over the period's dates (her select_ranges), for the booking-rate tile.
    Closed cells are left out."""
    rows = ivy_rows(db_path)
    recs = [(weekday, hour, available, used, ns)
            for a, b in select_ranges(rows, period, int(start), int(end))
            for _, _, weekday, _, slots in rows[a:b + 1]
            for hour, (available, used, ns, *_) in zip(HOURS, slots)]
    t = (pd.DataFrame(recs, columns=["wd", "hour", "available", "used", "ns"])
         .groupby(["wd", "hour"], as_index=False).sum())
    t = t[t.available > 0].copy()
    t["rate"] = t.used / t.available
    return t


def booking_rate(period, db_path=DEFAULT_DB, start=0, end=0):
    """Booking rate for the whole period (Ivy's definition), for the tile."""
    t = cell_table(period, db_path, start, end)
    return t.used.sum() / max(t.available.sum(), 1)


# ---------------------------------------------------------------- 2b. STYLE (the card around her chart)
PURPLE, INK, MUTED = "#6D2077", "#1a1a1a", "#666666"
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
CARD = {"background": "white", "borderRadius": "14px", "padding": "12px 20px 10px", "minWidth": 0,
        "border": "1px solid #e7e5df"}
KICKER = {"fontSize": "11px", "fontWeight": 600, "color": PURPLE, "letterSpacing": ".1em", "margin": "0 0 4px"}
TITLE = {"fontSize": "18px", "margin": 0, "fontWeight": 600}
CAPTION = {"fontSize": "12px", "color": MUTED, "margin": "8px 0 0"}


# ---------------------------------------------------------------- 2c. CHART (Ivy's build_heatmap)
def make_figure(period, metric="rate", cell=None, linked=False, db_path=DEFAULT_DB, start=0, end=0):
    """Ivy's heatmap as she draws it; only the clicked-cell outline, the click hint and the font are added."""
    fig, _dates = build_heatmap(ivy_rows(db_path), period, int(start), int(end), IVY_METRIC.get(metric, "rate"))
    if linked:
        fig.update_traces(hovertemplate="%{x} %{y}<br>%{text}<br><i>Click to compare the rules for this hour</i>"
                                        "<extra></extra>")
    if cell:
        row = cell["hour"] - HOURS[0]
        fig.add_shape(type="rect", x0=cell["wd"] - .5, x1=cell["wd"] + .5, y0=row - .5, y1=row + .5,
                      line=dict(color=INK, width=2.5))
    # fit the dashboard's one-screen layout: shorter rows, no x-axis title (the weekday names say it)
    fig.update_layout(font=dict(family=FONT, size=12), hoverlabel=dict(align="left"), height=None,  # fills its card
                      margin=dict(l=118, r=96, t=16, b=30))
    fig.update_xaxes(title=None, ticklabelstandoff=6)
    fig.update_yaxes(title=dict(text="Time Slot", standoff=12), ticklabelstandoff=10)
    fig.update_annotations(font_size=11)
    # colour bar: title above the bar (not on top of the 100% label), a little away from the cells
    bar = fig.data[-1].colorbar
    name = bar.title.text
    bar.update(title=dict(text=""), len=0.86, lenmode="fraction", y=0, yanchor="bottom", ypad=0,
               thickness=14, xpad=14)
    # its name as a label of its own, clear of the 100% tick label
    fig.add_annotation(text=name.replace(" ", "<br>", 1), align="left", xref="paper", yref="paper", x=1.02, y=0.86, xanchor="left", yanchor="bottom",
                       yshift=16, showarrow=False, font=dict(size=12, color=INK))
    return fig


def cell_from_click(click):
    """The clicked cell as {"wd": 0-6 Monday first, "hour": 8-21}, or None."""
    if not click:
        return None
    p = click["points"][0]
    if p.get("curveNumber") == 0:          # Ivy's first layer is the grey N/A cells: closed, nothing to filter
        return None
    return {"wd": WEEKDAYS.index(p["x"]), "hour": int(str(p["y"])[:2])}


# ---------------------------------------------------------------- 2d. LAYOUT AND CALLBACK
def ivy_layout(linked=True, rule_mode=False):
    """Ivy's view as one card (no period dropdown: it uses the team's shared one).
    rule_mode=True adds a "Rule mode" switch: the team dashboard then draws the rules' effects on the cells."""
    return html.Section(id="ivy-view", style={**CARD, "fontFamily": FONT, "color": INK, "display": "flex",
                                              "flexDirection": "column"}, children=[
        html.Div(style={"display": "flex", "alignItems": "baseline", "gap": "24px", "flexWrap": "wrap",
                        "marginBottom": "4px"}, children=[
            html.Div([html.P("Room use by hour", style=KICKER), html.H2("When are rooms busiest?", style=TITLE)]),
            dcc.RadioItems(id="ivy-metric", value="rate", inline=True,
                           options=[{"label": v, "value": k} for k, v in METRICS.items()],
                           style={"fontSize": "13px", "color": MUTED, "marginLeft": "auto"},
                           inputStyle={"margin": "0 5px 0 14px", "accentColor": PURPLE}),
            *([dcc.Checklist(id="ivy-rulemode", value=[], options=[{"label": " Rule mode", "value": "on"}],
                             style={"fontSize": "13px", "fontWeight": 600, "color": PURPLE,
                                    "border": f"1px solid {PURPLE}", "borderRadius": "14px", "padding": "1px 10px"},
                             inputStyle={"accentColor": PURPLE})] if rule_mode else []),
        ]),
        dcc.Graph(id="ivy-heatmap", config={"displayModeBar": False, "responsive": True},
                  style={"flex": "1 1 0", "minHeight": f"{HEAT_HEIGHT}px"}),
        html.Details([html.Summary("How the heatmap is counted", style={"cursor": "pointer"}),   # 12/18: folded
                      html.P(id="ivy-caption", style={"margin": "4px 0 0"},
               children="Booking rate = booked room-hours (not cancelled, no-shows included) ÷ open room-hours · "
                        "no-show count = no-shows by booked start hour · grey = closed · hover for both numbers"
                        + (" · click a cell to filter the rules (click again to clear)" if linked else ""))],
                     style=CAPTION),
    ])


def register_ivy_callbacks(app, period_id="period", db_path=DEFAULT_DB, cell_id=None, scope_id=None):
    """Connect Ivy's view to the shared period dropdown (or the scope store with week offsets) and, if given,
    the clicked-cell store."""
    outputs = [Output("ivy-heatmap", "figure")]
    source = Input(scope_id, "data") if scope_id else Input(period_id, "value")
    inputs = [source, Input("ivy-metric", "value")] + ([Input(cell_id, "data")] if cell_id else [])

    if not is_library_db(db_path):
        @app.callback(*outputs, *inputs)
        def ivy_needs_library_data(*_):
            return {}
        return ivy_needs_library_data

    @app.callback(*outputs, *inputs)
    def update_ivy_view(scope, metric, cell=None):
        period, start, end = (scope["period"], scope["start"], scope["end"]) if scope_id else (scope, 0, 0)
        return make_figure(period, metric, cell, bool(cell_id), db_path, start, end)

    return update_ivy_view


# ---------------------------------------------------------------- 2e. RUN ON ITS OWN FOR TESTING
if __name__ == "__main__":
    from dash import Dash

    app = Dash(__name__)
    app.title = "Team 05 - Ivy - When are rooms busiest?"
    app.index_string = app.index_string.replace("</head>", "<style>body{margin:0;background:#f4f3f0}</style></head>")
    app.layout = html.Div(style={"fontFamily": FONT, "maxWidth": "1300px", "margin": "0 auto",
                                 "padding": "32px 16px"}, children=[
        dcc.Dropdown(id="period", value="final", clearable=False, searchable=False,
                     options=[{"label": v, "value": k} for k, v in PERIODS.items()],
                     style={"width": "240px", "marginBottom": "20px"}),
        ivy_layout(linked=False),
    ])
    register_ivy_callbacks(app, period_id="period")
    app.run(debug=False, port=8052)
