"""
Team 05 - NTHU Main Library discussion-room dashboard (integrated preview).

Layout follows the Studio 2 paper prototype:
  period filter -> three KPI cards -> busy-time heatmap (full width)
  -> no-show | group size | renewal views side by side

Run:  python app.py   then open http://127.0.0.1:8060
"""
import sqlite3
from pathlib import Path

from dash import Dash, Input, Output, dcc, html

from ivy_view import ivy_layout, register_ivy_callbacks
from kelly_view import kelly_layout, register_kelly_callbacks
from michael_view import michael_layout, register_michael_callbacks
from ready_view import ready_layout, register_ready_callbacks

DB_PATH = Path(__file__).resolve().parent / "data" / "team05.db"
PERIOD_LABELS = {"all": "All periods", "regular": "Regular weeks", "midterm": "Midterm period",
                 "final": "Final exam period", "winter_break": "Winter break",
                 "summer_break": "Summer break"}
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
MUTED = "#666666"
CARD = {"background": "white", "borderRadius": "12px", "padding": "20px 24px",
        "boxShadow": "0 1px 3px rgba(0,0,0,.06)", "minWidth": 0}

# ---------------------------------------------------------------- KPI numbers (one SQL each)
# No-show rate: no-shows / (completed + no-show) original bookings   (same as Kelly's view)
# Booking rate: booked room-hours / open room-hours                   (same as Ivy's heatmap)
# Renewal rate: renewed / checked-in original bookings                (same as Michael's view)
KPI_SQL = """
WITH b AS (
    SELECT b.*, c.period_type FROM Booking b JOIN AcademicCalendar c ON c.date = b.date
    WHERE :period = 'all' OR c.period_type = :period
)
SELECT
  (SELECT 1.0 * sum(status = 'no_show') / sum(status != 'cancelled')
     FROM b WHERE renewed_from IS NULL),
  (SELECT sum(status = 'no_show') FROM b WHERE renewed_from IS NULL),
  (SELECT 1.0 * count(r.booking_id) / count(*)
     FROM b o LEFT JOIN Booking r ON r.renewed_from = o.booking_id
     WHERE o.renewed_from IS NULL AND o.status = 'completed'),
  (SELECT count(*) FROM b WHERE renewed_from IS NOT NULL),
  (SELECT 1.0 * sum((strftime('%s', date || ' ' || end_time) -
                     strftime('%s', date || ' ' || start_time)))
     FROM b WHERE status IN ('completed', 'no_show')),
  (SELECT sum(strftime('%s', date || ' ' || close_time) - strftime('%s', date || ' ' || open_time))
          * (SELECT count(*) FROM Room)
     FROM AcademicCalendar WHERE (:period = 'all' OR period_type = :period)
                             AND open_time IS NOT NULL AND open_time != '')
"""


def kpis(period):
    with sqlite3.connect(DB_PATH) as con:
        noshow, n_noshow, renew, n_renew, booked, open_ = con.execute(
            KPI_SQL, {"period": period}).fetchone()
    return noshow, int(n_noshow), renew, int(n_renew), booked / open_


def kpi_card(title, value_id, note_id):
    return html.Div(style={**CARD, "flex": "1 1 240px"}, children=[
        html.Div(title, style={"fontSize": "14px", "color": MUTED, "fontWeight": 600}),
        html.Div(id=value_id, style={"fontSize": "40px", "fontWeight": 700, "lineHeight": 1.2}),
        html.Div(id=note_id, style={"fontSize": "13px", "color": MUTED}),
    ])


# ---------------------------------------------------------------- APP
app = Dash(__name__)
server = app.server            # for gunicorn / Render
app.title = "Team 05 - Discussion-room dashboard"
app.index_string = app.index_string.replace(
    "</head>", "<style>body{margin:0;background:#f5f5f3}</style></head>")

app.layout = html.Div(style={"fontFamily": FONT, "color": "#191919"}, children=[
    # 1. Header + shared period filter (sticky)
    html.Div(style={"position": "sticky", "top": 0, "zIndex": 10, "background": "#ffffff",
                    "borderBottom": "1px solid #e5e5e5", "padding": "12px 28px",
                    "display": "flex", "justifyContent": "space-between", "alignItems": "center",
                    "flexWrap": "wrap", "gap": "12px"}, children=[
        html.Div([
            html.H1("NTHU Main Library · Discussion rooms", style={"fontSize": "22px", "margin": 0}),
            html.Div("Team 05 · SYNTHETIC DATA (not real library bookings)",
                     style={"fontSize": "13px", "color": MUTED}),
        ]),
        html.Div(style={"display": "flex", "alignItems": "center", "gap": "10px"}, children=[
            html.Label("Time period", htmlFor="period", style={"fontWeight": 600, "fontSize": "14px"}),
            dcc.Dropdown(id="period", value="all", clearable=False, searchable=False,
                         options=[{"label": v, "value": k} for k, v in PERIOD_LABELS.items()],
                         style={"width": "220px"}),
        ]),
    ]),

    html.Div(style={"padding": "20px 28px", "display": "flex", "flexDirection": "column",
                    "gap": "20px"}, children=[
        # 2. KPI cards
        html.Div(style={"display": "flex", "gap": "20px", "flexWrap": "wrap"}, children=[
            kpi_card("No-show rate", "kpi-noshow", "kpi-noshow-note"),
            kpi_card("Booking rate (rooms booked)", "kpi-booking", "kpi-booking-note"),
            kpi_card("Renewal rate", "kpi-renew", "kpi-renew-note"),
        ]),
        # 3. Busy time slots (full width)
        html.Div(ivy_layout(), style=CARD),
        # 4. Three views side by side
        html.Div(style={"display": "grid", "gap": "20px", "alignItems": "start",
                        "gridTemplateColumns": "repeat(auto-fit, minmax(420px, 1fr))"}, children=[
            html.Div(kelly_layout(), style=CARD),
            html.Div(ready_layout(), style=CARD),
            html.Div(michael_layout(), style=CARD),
        ]),
    ]),
])


@app.callback(
    Output("kpi-noshow", "children"), Output("kpi-noshow-note", "children"),
    Output("kpi-booking", "children"), Output("kpi-booking-note", "children"),
    Output("kpi-renew", "children"), Output("kpi-renew-note", "children"),
    Input("period", "value"),
)
def update_kpis(period):
    noshow, n_noshow, renew, n_renew, booking = kpis(period or "all")
    return (f"{noshow:.1%}", f"{n_noshow:,} booked rooms not used",
            f"{booking:.0%}", "of open room-hours were booked",
            f"{renew:.1%}", f"{n_renew:,} renewals of checked-in bookings")


register_ivy_callbacks(app, period_id="period", db_path=DB_PATH)
register_kelly_callbacks(app, period_id="period", db_path=DB_PATH)
register_michael_callbacks(app, period_id="period", db_path=DB_PATH)
register_ready_callbacks(app, period_id="period", db_path=DB_PATH)

if __name__ == "__main__":
    app.run(debug=False, port=8060)
