# IPL Analytics Dashboard

[Open the live dashboard](https://ipl-analytics-vnssn.onrender.com)

Explore 1,243 IPL matches from 2008 to 2026. Compare teams, players and match phases, or estimate the chance of completing a chase.

## Run locally

Use Python 3.12 in a virtual environment from the repository root.

    python -m pip install -r dashboard-requirements.txt
    python -m streamlit run dashboard.py

## Match data

The dashboard uses [Cricsheet IPL match records](https://cricsheet.org/downloads/ipl_json.zip) under the [Open Data Commons Attribution License](CRICSHEET-LICENSE.txt). To rebuild the delivery table from a downloaded archive, run:

    python prepare.py ipl_json.zip

The predictor trains on earlier seasons and tests on the most recent season. It excludes revised targets, unknown winners and super overs.
