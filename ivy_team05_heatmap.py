from pathlib import Path
import sqlite3

import pandas as pd
import plotly.graph_objects as go

folder = Path(__file__).resolve().parent
db_path = folder / "team05.db"
if not db_path.is_file():
    db_path = folder / "team05(1).db"

# 以每日開放時間建立每小時的分母，預約跨時段則按重疊分鐘分配。
query = """
WITH RECURSIVE hours(hour) AS (
    SELECT 8 UNION ALL SELECT hour + 1 FROM hours WHERE hour < 21
), slots AS (
    SELECT c.date, c.period_type, h.hour,
           printf('%02d:00', h.hour) AS slot_start,
           printf('%02d:00', h.hour + 1) AS slot_end,
           max(0, coalesce(
               unixepoch(c.date || ' ' || min(c.close_time, printf('%02d:00', h.hour + 1))) -
               unixepoch(c.date || ' ' || max(c.open_time, printf('%02d:00', h.hour))), 0
           )) AS open_seconds
    FROM AcademicCalendar c CROSS JOIN hours h
), booked AS (
    SELECT s.date, s.hour,
           sum(unixepoch(s.date || ' ' || min(s.slot_end, b.end_time)) -
               unixepoch(s.date || ' ' || max(s.slot_start, b.start_time))) AS seconds
    FROM slots s JOIN Booking b
      ON b.date = s.date AND b.start_time < s.slot_end AND b.end_time > s.slot_start
    WHERE b.status IN ('completed', 'no_show')
    GROUP BY s.date, s.hour
)
SELECT CASE s.period_type
    WHEN 'regular' THEN 'Regular Weeks'
    WHEN 'midterm' THEN 'Midterm Period'
    WHEN 'final' THEN 'Final Exam Period'
    WHEN 'winter_break' THEN 'Winter Break'
    WHEN 'summer_break' THEN 'Summer Break'
END AS academic_period,
       (CAST(strftime('%w', s.date) AS INTEGER) + 6) % 7 AS day_order,
       s.slot_start || '–' || s.slot_end AS time_slot,
       s.hour,
       coalesce(b.seconds, 0) / 3600.0 AS booked_room_hours,
       s.open_seconds * (SELECT count(*) FROM Room) / 3600.0 AS bookable_room_hours
FROM slots s LEFT JOIN booked b ON b.date = s.date AND b.hour = s.hour
"""

with sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True) as connection:
    df = pd.read_sql_query(query, connection)

weekdays = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
df["day_of_week"] = df["day_order"].map(dict(enumerate(weekdays)))

periods = ["Regular Weeks","Midterm Period","Final Exam Period","Winter Break","Summer Break",]
days = df[["day_of_week", "day_order"]].drop_duplicates().sort_values("day_order")
slots = df[["time_slot", "hour"]].drop_duplicates().sort_values("hour")

fig = go.Figure()
buttons = []

for index, period in enumerate(periods):
    selected = df[df["academic_period"] == period]

    # 先加總同一個「星期幾 × 時段」的房間時數，再算預約率。
    totals = selected.groupby(["time_slot", "day_of_week"])[
        ["booked_room_hours", "bookable_room_hours"]
    ].sum()
    bookable = totals["bookable_room_hours"]
    rates = totals["booked_room_hours"].div(bookable.where(bookable.gt(0))) * 100
    grid = rates.unstack().reindex(
        index=slots["time_slot"], columns=days["day_of_week"]
    )

    fig.add_trace(go.Heatmap(
        x=grid.columns.tolist(),
        y=grid.index.tolist(),
        z=grid.to_numpy(),
        zmin=0,
        zmax=100,
        colorscale="Blues",
        colorbar=dict(title="Booking rate", tick0=0, dtick=20, ticksuffix="%"),
        hovertemplate="%{x}<br>%{y}<br>Booking rate: %{z:.1f}%<extra></extra>",
        hoverongaps=False,
        visible=index == 0,
    ))

    labels = [
        dict(
            x=day, y=slot, showarrow=False,
            text="N/A" if pd.isna(rate) else f"{rate:.0f}%",
            font=dict(color="white" if rate >= 65 else "#172B45"),
        )
        for slot, row in grid.iterrows()
        for day, rate in row.items()
    ]
    if index == 0:
        fig.update_layout(annotations=labels)

    buttons.append(dict(
        label=period,
        method="update",
        args=[
            {"visible": [option == period for option in periods]},
            {"annotations": labels},
        ],
    ))

fig.update_layout(
    title="Discussion Room Booking Rates · Synthetic Data",
    xaxis_title="Day of the week",
    yaxis_title="Time slot",
    yaxis_autorange="reversed",
    plot_bgcolor="#eeeeee",
    height=670,
    margin=dict(t=120),
    updatemenus=[dict(buttons=buttons, x=0, xanchor="left", y=1.10)],
    xaxis_showgrid=False,
    yaxis_showgrid=False,
)

if __name__ == "__main__":
    fig.show(renderer="browser")
