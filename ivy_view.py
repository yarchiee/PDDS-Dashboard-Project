"""
TEMPORARY PREVIEW ADAPTER - Ivy's heatmap as a Dash view that follows the shared period dropdown.

The SQL and chart settings are copied from ivy_team05_heatmap.py (Ivy's original, unchanged).
Only two things differ: the period comes from the shared dropdown instead of Plotly buttons,
and "All periods" is added. Ivy should review / replace this file.
"""
import sqlite3
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, dcc, html

DEFAULT_DB = Path(__file__).resolve().parent / "data" / "team05.db"

# Ivy's query (strftime('%s') instead of unixepoch() so older SQLite versions also work).
QUERY = """
WITH RECURSIVE hours(hour) AS (
    SELECT 8 UNION ALL SELECT hour + 1 FROM hours WHERE hour < 21
), slots AS (
    SELECT c.date, c.period_type, h.hour,
           printf('%02d:00', h.hour) AS slot_start,
           printf('%02d:00', h.hour + 1) AS slot_end,
           max(0, coalesce(
               strftime('%s', c.date || ' ' || min(c.close_time, printf('%02d:00', h.hour + 1))) -
               strftime('%s', c.date || ' ' || max(c.open_time, printf('%02d:00', h.hour))), 0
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
SELECT s.period_type,
       (CAST(strftime('%w', s.date) AS INTEGER) + 6) % 7 AS day_order,
       s.slot_start || '–' || s.slot_end AS time_slot,
       s.hour,
       coalesce(b.seconds, 0) / 3600.0 AS booked_room_hours,
       s.open_seconds * (SELECT count(*) FROM Room) / 3600.0 AS bookable_room_hours
FROM slots s LEFT JOIN booked b ON b.date = s.date AND b.hour = s.hour
"""
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def load(db_path=DEFAULT_DB):
    with sqlite3.connect(db_path) as con:
        df = pd.read_sql_query(QUERY, con)
    df["day_of_week"] = df["day_order"].map(dict(enumerate(WEEKDAYS)))
    return df


def build_figure(df, period):
    selected = df if period == "all" else df[df["period_type"] == period]
    slots = df[["time_slot", "hour"]].drop_duplicates().sort_values("hour")["time_slot"]
    totals = selected.groupby(["time_slot", "day_of_week"])[
        ["booked_room_hours", "bookable_room_hours"]].sum()
    bookable = totals["bookable_room_hours"]
    rates = totals["booked_room_hours"].div(bookable.where(bookable.gt(0))) * 100
    grid = rates.unstack().reindex(index=slots, columns=WEEKDAYS)

    fig = go.Figure(go.Heatmap(
        x=grid.columns.tolist(), y=grid.index.tolist(), z=grid.to_numpy(),
        zmin=0, zmax=100, colorscale="Blues",
        colorbar=dict(title="Booking rate", tick0=0, dtick=20, ticksuffix="%"),
        hovertemplate="%{x}<br>%{y}<br>Booking rate: %{z:.1f}%<extra></extra>",
        hoverongaps=False))
    fig.update_layout(
        annotations=[dict(x=day, y=slot, showarrow=False,
                          text="N/A" if pd.isna(rate) else f"{rate:.0f}%",
                          font=dict(color="white" if rate >= 65 else "#172B45"))
                     for slot, row in grid.iterrows() for day, rate in row.items()],
        xaxis_title="Day of the week", yaxis_title="Time slot", yaxis_autorange="reversed",
        plot_bgcolor="#eeeeee", height=620, margin=dict(t=20),
        xaxis_showgrid=False, yaxis_showgrid=False)
    return fig


def ivy_layout():
    return html.Div(id="ivy-view", children=[
        html.H3("When are discussion rooms busiest?",
                style={"fontSize": "22px", "fontWeight": 700, "margin": "0 0 8px"}),
        html.P("Booking rate = booked room-hours ÷ open room-hours (completed + no-show bookings)",
               style={"color": "#666666", "fontSize": "13px", "margin": "0"}),
        dcc.Graph(id="ivy-heatmap", config={"displayModeBar": False}),
    ])


def register_ivy_callbacks(app, period_id="period", db_path=DEFAULT_DB):
    df = load(db_path)

    @app.callback(Output("ivy-heatmap", "figure"), Input(period_id, "value"))
    def update_ivy_view(period):
        return build_figure(df, period or "all")

    return update_ivy_view
