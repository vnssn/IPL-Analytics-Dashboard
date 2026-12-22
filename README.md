# IPL Analytics Dashboard

[Open the live dashboard](https://ipl-analytics-vnssn.onrender.com)

Explore 1,243 IPL matches from 2008 to 2026. Compare teams, players and match phases, or estimate the chance of completing a chase.

## Run locally

Use Python 3.12 in a virtual environment from the repository root.

    python -m pip install -r dashboard-requirements.txt
    python -m streamlit run dashboard.py

## Data and scope

The compact delivery table uses selected columns from [AyushRaj2506/IPL-Analytics-Dashboard](https://github.com/AyushRaj2506/IPL-Analytics-Dashboard/tree/cc6cb44b2652611d7fdd0632c7df26b1e87f9b29/data), originally committed by [anishTB](https://github.com/anishTB). The predictor trains on earlier seasons and tests on the most recent season. It excludes revised targets, unknown winners and super overs.
