# Team 05 – NTHU Main Library Discussion-Room Dashboard

PDDS 2026 Fall team dashboard project. An interactive Dash dashboard that helps library staff decide which
discussion-room booking rules to review, and in which periods.

## Run locally

Needs Python 3.12 or later.

1. Check that the database is at `data/private/team05_real.db`. It is included in the ZIP submitted to
   teaching staff. It is confidential, so it is **not** in this public repository.
2. Install the packages: `pip install -r requirements.txt`
3. Start the dashboard: `python real_dashboard.py`
4. Open http://127.0.0.1:8070

Press Ctrl+C in the terminal to stop it.

## Files

| File | What it is |
|---|---|
| `real_dashboard.py` | The team dashboard: layout, header controls, Rules window and callbacks |
| `ivy_view.py` | Room use by hour (heatmap), Ivy |
| `kelly_view.py` | Rule 1 · Cancellation and check-out, Kelly |
| `michael_view.py` | Rule 2 · Renewals, Michael |
| `ready_view.py` | Rule 3 · Booking cap, Ready |
| `periods.py` | Study periods from the 114 academic calendar |
| `app.py`, `data/team05.db` | An earlier prototype on **synthetic** data; some charts are empty there |

Never commit `data/private/`: it holds the real library data and is git-ignored.
